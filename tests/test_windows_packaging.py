# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: Apache-2.0

"""Check how the Windows worker is packaged and started, without Windows, a GPU, or a compiler."""

import asyncio
import json
import logging
import os
import platform
import runpy
import struct
import sys
import tomllib
import types
import zipfile
from pathlib import Path

import pytest
from muse_inference import glimmer
from muse_inference.cli import main
from muse_inference.config import load_settings

ROOT = Path(__file__).resolve().parents[1]
WORKER = "muse_glimmer_batching_worker.exe"


def write_pe(path: Path, imports=(), delayed=(), machine=0x8664) -> Path:
    """A minimal 64-bit Windows image whose import tables name these DLLs."""
    address, offset = 0x1000, 0x200
    body = bytearray()

    def table(names, size, field):
        start = len(body)
        body.extend(bytes(size * (len(names) + 1)))
        for index, name in enumerate(names):
            struct.pack_into("<I", body, start + size * index + field, address + len(body))
            body.extend(name.encode() + b"\0")
        return address + start if names else 0

    optional = bytearray(240)
    struct.pack_into("<H", optional, 0, 0x20B)
    struct.pack_into("<I", optional, 112 + 8 * 1, table(imports, 20, 12))
    struct.pack_into("<I", optional, 112 + 8 * 13, table(delayed, 32, 4))
    header = b"MZ" + bytes(58) + struct.pack("<I", 0x40) + b"PE\0\0"
    header += struct.pack("<HHIIIHH", machine, 1, 0, 0, 0, len(optional), 0x22)
    section = b".rdata\0\0" + struct.pack("<IIII", len(body), address, len(body), offset) + bytes(16)
    data = header + bytes(optional) + section
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data + bytes(offset - len(data)) + bytes(body))
    return path


@pytest.fixture
def windows():
    return runpy.run_path(str(ROOT / "packaging/windows.py"))


def test_imports_are_read_from_both_import_tables(tmp_path, windows):
    image = write_pe(tmp_path / "a.exe", ["KERNEL32.dll", "aoti_cuda_shims.dll"], ["cudart64_13.dll"])
    assert windows["pe_imports"](image) == ["aoti_cuda_shims.dll", "cudart64_13.dll", "KERNEL32.dll"]
    assert windows["pe_machine"](image) == windows["AMD64"]
    assert windows["pe_imports"](write_pe(tmp_path / "b.dll")) == []
    (tmp_path / "script").write_text("#!/bin/sh\n" * 20)
    with pytest.raises(ValueError, match="Not a Windows executable"):
        windows["pe_imports"](tmp_path / "script")


@pytest.mark.parametrize(
    ("name", "system"),
    [
        ("KERNEL32.dll", True),
        ("api-ms-win-crt-runtime-l1-1-0.dll", True),
        ("VCRUNTIME140_1.dll", True),
        ("MSVCP140.dll", True),
        ("nvcuda.dll", True),
        ("cudart64_13.dll", False),
        ("aoti_cuda_shims.dll", False),
    ],
)
def test_only_windows_the_driver_and_the_msvc_runtime_stay_on_the_system(monkeypatch, windows, name, system):
    monkeypatch.delenv("SystemRoot", raising=False)
    assert windows["provided_by_system"](name) is system


def build_tree(tmp_path: Path) -> tuple[Path, Path]:
    """A finished Visual Studio build and a CUDA toolkit, as the bundler finds them."""
    build = tmp_path / "build"
    worker_dir = build / "examples/models/muse-glimmer-batching"
    write_pe(worker_dir / "Release" / WORKER, ["KERNEL32.dll", "VCRUNTIME140.dll", "aoti_cuda_shims.dll"])
    write_pe(build / "executorch/backends/cuda/Release/aoti_cuda_shims.dll", ["KERNEL32.dll", "cudart64_13.dll"])
    # The Debug copy and the source snapshot are never the ones to package.
    write_pe(build / "executorch/backends/cuda/Debug/aoti_cuda_shims.dll", ["missing.dll"])
    write_pe(build / "sources/abc/executorch/aoti_cuda_shims.dll", ["missing.dll"])
    toolkit = tmp_path / "CUDA/v13.2"
    write_pe(toolkit / "bin/x64/cudart64_13.dll", ["KERNEL32.dll", "nvcuda.dll"])
    (toolkit / "EULA.txt").write_text("CUDA license\n")
    return worker_dir, toolkit


def test_the_worker_is_bundled_with_the_libraries_windows_lacks(tmp_path, monkeypatch, windows):
    monkeypatch.delenv("SystemRoot", raising=False)
    worker_dir, toolkit = build_tree(tmp_path)
    worker = windows["find_worker"](worker_dir)
    assert worker == worker_dir / "Release" / WORKER
    native = tmp_path / "native"
    native.mkdir()
    redistributed = windows["bundle"](worker, native, build=worker_dir.parents[2], toolkit=toolkit)
    assert sorted(path.name for path in native.iterdir()) == [
        "aoti_cuda_shims.dll", "cudart64_13.dll", WORKER,
    ]
    assert redistributed == [toolkit / "bin/x64/cudart64_13.dll"]
    assert windows["pe_imports"](native / "aoti_cuda_shims.dll") == ["cudart64_13.dll", "KERNEL32.dll"]
    # A library nobody provides stops the build instead of failing on the user's PC.
    write_pe(worker, ["unknown_runtime.dll"])
    with pytest.raises(ValueError, match="needs unknown_runtime.dll"):
        windows["bundle"](worker, native, build=worker_dir.parents[2], toolkit=toolkit)
    write_pe(worker, machine=0xAA64)
    with pytest.raises(ValueError, match="Expected an x86-64 worker"):
        windows["bundle"](worker, native, build=worker_dir.parents[2], toolkit=toolkit)


def test_a_ninja_build_keeps_its_worker_beside_the_build_files(tmp_path, windows):
    assert windows["find_worker"](tmp_path) == tmp_path / WORKER
    write_pe(tmp_path / WORKER)
    assert windows["find_worker"](tmp_path) == tmp_path / WORKER


SERVE_BATCHING = (
    "from executorch.examples.llm_server.python.hud.worker_logs import capture_worker_logs\n"
    "def build_app_from_args(args):\n    def chats():\n        if args:\n            if args:\n"
    "                yield legacy.MuseGlimmerServingChat(\n                    args)\n"
    "    template = ChatTemplate(\n        args)\n    return launch(\n                _worker_command(args),\n    )\n"
)
LICENSED = (
    "third-party/json",
    "extension/llm/tokenizers/third-party/abseil-cpp",
    "extension/llm/tokenizers/third-party/sentencepiece",
    "extension/llm/tokenizers/third-party/re2",
    "extension/llm/tokenizers/third-party/pcre2",
)


def stage_windows(tmp_path: Path, monkeypatch) -> Path:
    """Stage a Windows build into an empty package directory and return it."""
    worker_dir, toolkit = build_tree(tmp_path)
    (worker_dir.parents[2] / "_deps/stb-src").mkdir(parents=True)
    (worker_dir.parents[2] / "_deps/stb-src/LICENSE").write_text("stb license\n")
    source = tmp_path / "executorch"
    files = {
        "LICENSE": "ExecuTorch license\n",
        "examples/llm_server/python/server.py": "READY = True\n",
        "examples/models/muse-glimmer/serving/serve_batching.py": SERVE_BATCHING,
        **{f"{relative}/LICENSE": f"{relative} license\n" for relative in LICENSED},
    }
    for name, text in files.items():
        (source / name).parent.mkdir(parents=True, exist_ok=True)
        (source / name).write_text(text)
    nvcc = toolkit / "bin/nvcc"
    nvcc.write_text("#!/bin/sh\n")
    nvcc.chmod(0o755)
    monkeypatch.setenv("PATH", str(nvcc.parent) + os.pathsep + os.environ["PATH"])
    monkeypatch.delenv("SystemRoot", raising=False)
    monkeypatch.delenv("MUSE_INFERENCE_STB_INCLUDE_DIR", raising=False)
    monkeypatch.delenv("TORCH_CUDA_ARCH_LIST", raising=False)
    monkeypatch.setattr(platform, "system", lambda: "Windows")
    stage = runpy.run_path(str(ROOT / "packaging/stage.py"))["stage"]
    run_path = runpy.run_path
    acquisition = {
        "source_metadata": lambda: {"repository": "https://example.invalid/executorch.git", "revision": "a" * 40},
        "validate_checkout": lambda *args, **kwargs: None,
        "required_submodules": lambda: ["third-party/json"],
        "MLX_SUBMODULES": ["backends/mlx/third-party/mlx"],
    }
    monkeypatch.setattr(
        runpy, "run_path", lambda path: acquisition if Path(path).name == "source.py" else run_path(path)
    )
    package = tmp_path / "package"
    package.mkdir()
    monkeypatch.setitem(stage.__globals__, "PACKAGE", package)
    stage(source, worker_dir)
    return package


def windows_wheel(tmp_path: Path, package: Path) -> Path:
    version = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    wheel = tmp_path / f"muse_inference-{version}-py3-none-win_amd64.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        for path in sorted(package.rglob("*")):
            if path.is_file():
                archive.write(path, f"muse_inference/{path.relative_to(package).as_posix()}")
        for name in ("windows_logs.py", "default_config.toml", "models.yaml", *(
            f"tokenizers/{model}/{asset}"
            for model in ("glimmer_1_0", "glimmer_1_5")
            for asset in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja")
        )):
            archive.writestr(f"muse_inference/{name}", "resource\n")
        info = f"muse_inference-{version}.dist-info"
        archive.writestr(f"{info}/WHEEL", "Wheel-Version: 1.0\nTag: py3-none-win_amd64\n")
        archive.writestr(f"{info}/METADATA", f"Metadata-Version: 2.4\nName: muse-inference\nVersion: {version}\n")
    return wheel


def test_a_windows_build_stages_and_passes_the_wheel_check(tmp_path, monkeypatch, capsys):
    package = stage_windows(tmp_path, monkeypatch)
    native = package / "_native"
    assert sorted(path.name for path in native.iterdir()) == [
        "THIRD_PARTY_NOTICES", "aoti_cuda_shims.dll", "cudart64_13.dll", WORKER,
    ]
    notices = (native / "THIRD_PARTY_NOTICES").read_text()
    assert "--- third-party/json/LICENSE ---" in notices and "--- stb/LICENSE ---" in notices
    assert "--- CUDA Toolkit EULA ---\n\nCUDA license\n" in notices
    # Windows carries neither the GNU runtime nor FFmpeg, and nothing of the Mac build.
    assert "GNU runtime" not in notices and "ffmpeg" not in notices.lower() and "mlx" not in notices
    assert json.loads((package / "_vendor/provenance.json").read_text()) == {
        "repository": "https://example.invalid/executorch.git",
        "revision": "a" * 40,
        "backend": "cuda",
        "cuda_version": "13.2",
        "cuda_architectures": "native",
    }
    served = (package / "_vendor/glimmer/serve_batching.py").read_text()
    assert "from muse_inference.windows_logs import capture_worker_logs\n" in served
    assert "hud.worker_logs" not in served and "env=worker_env" in served
    check = runpy.run_path(str(ROOT / "packaging/check_wheel.py"))["check_wheel"]
    check(windows_wheel(tmp_path, package))
    assert "Verified muse_inference-" in capsys.readouterr().out
    # A wheel that lost a library, or its license, is rejected.
    (native / "cudart64_13.dll").rename(tmp_path / "cudart64_13.dll")
    with pytest.raises(ValueError, match="unbundled library: cudart64_13.dll .needed by aoti_cuda_shims.dll"):
        check(windows_wheel(tmp_path, package))
    (tmp_path / "cudart64_13.dll").rename(native / "cudart64_13.dll")
    (native / "THIRD_PARTY_NOTICES").write_text(notices.replace("CUDA Toolkit EULA", "removed"))
    with pytest.raises(ValueError, match="must carry the CUDA Toolkit EULA"):
        check(windows_wheel(tmp_path, package))


def test_a_changed_upstream_log_import_stops_the_windows_staging():
    rewrite = runpy.run_path(str(ROOT / "packaging/stage.py"))["_use_windows_worker_logs"]
    with pytest.raises(ValueError, match="review the Windows worker log capture"):
        rewrite("from muse_inference._vendor.llm_server.hud import worker_logs\n")


def test_windows_builds_need_utf8_mode(monkeypatch):
    build = runpy.run_path(str(ROOT / "packaging/build_native.py"))
    monkeypatch.setattr(platform, "system", lambda: "Windows")
    monkeypatch.setattr(platform, "machine", lambda: "AMD64")
    monkeypatch.delenv("MUSE_INFERENCE_NATIVE_BACKEND", raising=False)
    monkeypatch.setattr(sys, "flags", types.SimpleNamespace(utf8_mode=0))
    with pytest.raises(RuntimeError, match="PYTHONUTF8=1"):
        build["main"]()


def test_a_link_windows_cannot_create_is_copied(tmp_path, monkeypatch):
    copy_sources = runpy.run_path(str(ROOT / "packaging/source.py"))["copy_sources"]
    source = tmp_path / "source"
    (source / "real").mkdir(parents=True)
    (source / "real/file.txt").write_text("contents\n")
    (source / "alias.txt").symlink_to("real/file.txt")
    (source / "linked").symlink_to("real")
    requested = []

    def refuse(self, target, target_is_directory=False):
        requested.append((self.name, str(target), target_is_directory))
        raise OSError("A required privilege is not held by the client")

    monkeypatch.setattr(Path, "symlink_to", refuse)
    monkeypatch.setattr(platform, "system", lambda: "Windows")
    copy_sources(source, tmp_path / "copy")
    assert sorted(requested) == [("alias.txt", "real/file.txt", False), ("linked", "real", True)]
    assert (tmp_path / "copy/alias.txt").read_text() == "contents\n"
    assert not (tmp_path / "copy/alias.txt").is_symlink()
    assert (tmp_path / "copy/real/file.txt").read_text() == "contents\n"
    assert not (tmp_path / "copy/linked").exists()


def test_the_windows_worker_finds_cuda_libraries_through_path(tmp_path, monkeypatch):
    settings = load_settings({})
    monkeypatch.setenv("PATH", "/system")
    monkeypatch.setenv("CUDA_PATH", str(tmp_path))
    monkeypatch.delenv("CUDA_HOME", raising=False)
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    linux = glimmer.worker_environment(settings)
    assert linux == {**os.environ, glimmer.CUDA_HELION_KERNELS_ENV: linux[glimmer.CUDA_HELION_KERNELS_ENV]}
    monkeypatch.setattr(platform, "system", lambda: "Windows")
    environment = glimmer.worker_environment(settings)
    assert environment["PATH"].split(os.pathsep) == [
        str(glimmer.native_dir()), str(tmp_path / "bin" / "x64"), str(tmp_path / "bin"), "/system",
    ]
    assert {key: value for key, value in environment.items() if key != "PATH"} == {
        key: value for key, value in linux.items() if key != "PATH"
    }
    monkeypatch.delenv("CUDA_PATH")
    assert glimmer.worker_environment(settings)["PATH"].split(os.pathsep) == [str(glimmer.native_dir()), "/system"]


@pytest.mark.parametrize("target", ["pi", "open-webui"])
def test_windows_serve_does_not_start_clients_yet(monkeypatch, capsys, target):
    monkeypatch.setattr(platform, "system", lambda: "Windows")
    assert main(["serve", "--model", "/missing/model.pte", "--launch", target]) == 1
    assert "not available on Windows yet" in capsys.readouterr().err


def test_windows_relays_worker_diagnostics_through_a_thread(monkeypatch, caplog):
    from muse_inference import windows_logs

    logger = logging.getLogger("fixture.worker_logs")

    async def relay(reader):
        while line := await reader.readline():
            logger.info("%s", line.decode().rstrip())

    available = True
    for name, module in (
        ("muse_inference._vendor", types.ModuleType("_vendor")),
        ("muse_inference._vendor.llm_server", types.ModuleType("llm_server")),
        ("muse_inference._vendor.llm_server.hud", types.ModuleType("hud")),
        ("muse_inference._vendor.llm_server.hud.terminal",
         types.SimpleNamespace(terminal_available=lambda stream: available)),
        ("muse_inference._vendor.llm_server.hud.worker_logs", types.SimpleNamespace(_relay=relay)),
    ):
        monkeypatch.setitem(sys.modules, name, module)

    async def run():
        async with windows_logs.capture_worker_logs() as stderr:
            if stderr is not None:
                os.write(stderr, b"E worker failed\nI second line\n")
            return stderr

    with caplog.at_level(logging.INFO, logger="fixture.worker_logs"):
        assert isinstance(asyncio.run(run()), int)
    assert caplog.messages == ["E worker failed", "I second line"]
    # Without a terminal the worker keeps the server's own stderr, as upstream does.
    available = False
    assert asyncio.run(run()) is None
