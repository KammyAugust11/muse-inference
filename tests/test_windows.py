# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: Apache-2.0

"""Check the Windows CUDA branches without Windows, a GPU, or a compiler."""

import errno
import platform
import runpy
import sys
import types
from pathlib import Path

import pytest
from muse_inference import resources, runtime
from muse_inference.config import load_settings

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    ("system", "name"),
    [
        ("Windows", "muse_glimmer_batching_worker.exe"),
        ("Linux", "muse_glimmer_batching_worker"),
        ("Darwin", "muse_glimmer_batching_worker"),
    ],
)
def test_only_the_windows_worker_carries_the_exe_suffix(monkeypatch, system, name):
    monkeypatch.setattr(platform, "system", lambda: system)
    assert resources.worker_name("muse_glimmer_batching_worker") == name


def test_windows_serves_the_cuda_backend_with_its_data_file(tmp_path, monkeypatch):
    monkeypatch.setattr(platform, "system", lambda: "Windows")
    model = tmp_path / "solo.pte"
    data = tmp_path / "aoti_cuda_blob.ptd"
    data.write_bytes(b"data")
    settings = load_settings({})
    # Windows follows the CUDA defaults, the same as Linux.
    assert (settings.dflash, settings.dflash_n_draft) == (False, 15)
    options = runtime.server_options(model, settings)
    assert options[options.index("--backend") + 1] == "cuda"
    assert options[options.index("--data-path") + 1] == str(data)
    assert any(Path(option).name == f"{settings.worker}.exe" for option in options)
    data.unlink()
    with pytest.raises(ValueError, match="CUDA export data missing"):
        runtime.server_options(model, settings)


@pytest.mark.parametrize(("system", "cuda"), [("Windows", True), ("Linux", True), ("Darwin", False)])
def test_windows_checks_out_the_cuda_submodules(monkeypatch, system, cuda):
    source = runpy.run_path(str(ROOT / "packaging/source.py"))
    monkeypatch.setattr(platform, "system", lambda: system)
    monkeypatch.delenv("MUSE_INFERENCE_NATIVE_BACKEND", raising=False)
    expected = source["CUDA_SUBMODULES"] if cuda else source["MLX_SUBMODULES"]
    assert source["required_submodules"]() == expected


def test_windows_finds_nvcc_exe_in_the_toolkit(tmp_path, monkeypatch):
    select = runpy.run_path(str(ROOT / "packaging/build_native.py"))["cuda_compiler"]
    toolkit = tmp_path / "CUDA/v13.2"
    nvcc = toolkit / "bin/nvcc.exe"
    nvcc.parent.mkdir(parents=True)
    nvcc.write_text("#!/bin/sh\necho 'Cuda compilation tools, release 13.2, V13.2.86'\n")
    nvcc.chmod(0o755)
    monkeypatch.setattr(platform, "system", lambda: "Windows")
    monkeypatch.setenv("CUDA_PATH", str(toolkit))
    monkeypatch.delenv("CUDA_HOME", raising=False)
    monkeypatch.delenv("CUDACXX", raising=False)
    assert select()[:2] == (nvcc, "")
    # An explicit compiler path keeps its backslashes on Windows.
    monkeypatch.setenv("CUDACXX", str(nvcc))
    assert select()[:2] == (nvcc, "")


def test_windows_build_accepts_only_x86_64_cuda(monkeypatch):
    build = runpy.run_path(str(ROOT / "packaging/build_native.py"))
    monkeypatch.setattr(platform, "system", lambda: "Windows")
    monkeypatch.setattr(platform, "machine", lambda: "ARM64")
    with pytest.raises(RuntimeError, match="Source installation supports"):
        build["main"]()
    monkeypatch.setattr(platform, "machine", lambda: "AMD64")
    monkeypatch.setenv("MUSE_INFERENCE_NATIVE_BACKEND", "rocm")
    with pytest.raises(RuntimeError, match="must be cuda on Windows"):
        build["main"]()


def test_windows_build_lock_waits_through_msvcrt_timeouts(tmp_path, monkeypatch):
    lock_build_cache = runpy.run_path(str(ROOT / "packaging/build_native.py"))["lock_build_cache"]
    calls = []

    def locking(descriptor, mode, size):
        calls.append((mode, size))
        if len(calls) == 1:
            raise OSError(errno.EDEADLK, "Resource deadlock avoided")
        if len(calls) == 3:
            raise OSError(errno.EBADF, "Bad file descriptor")

    monkeypatch.setitem(sys.modules, "msvcrt", types.SimpleNamespace(locking=locking, LK_LOCK=1))
    monkeypatch.setattr(platform, "system", lambda: "Windows")
    with (tmp_path / "lock").open("w") as lock:
        lock_build_cache(lock)
        assert calls == [(1, 1), (1, 1)]
        # Any other failure is reported instead of retried.
        with pytest.raises(OSError, match="Bad file descriptor"):
            lock_build_cache(lock)


def test_other_platforms_keep_the_flock_build_lock(tmp_path, monkeypatch):
    fcntl = pytest.importorskip("fcntl")
    lock_build_cache = runpy.run_path(str(ROOT / "packaging/build_native.py"))["lock_build_cache"]
    calls = []
    monkeypatch.setattr(fcntl, "flock", lambda lock, mode: calls.append(mode))
    with (tmp_path / "lock").open("w") as lock:
        lock_build_cache(lock)
    assert calls == [fcntl.LOCK_EX]
