# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: Apache-2.0

"""Collect the Windows worker and the DLLs it loads from its own directory."""

from __future__ import annotations

import os
import shutil
import struct
from pathlib import Path

WORKER = "muse_glimmer_batching_worker.exe"
AMD64 = 0x8664
# Windows itself, the GPU driver and the Visual C++ runtime provide these; the wheel does not carry them.
SYSTEM_DLLS = frozenset(
    {
        "advapi32.dll",
        "bcrypt.dll",
        "bcryptprimitives.dll",
        "cfgmgr32.dll",
        "comdlg32.dll",
        "crypt32.dll",
        "dbghelp.dll",
        "gdi32.dll",
        "iphlpapi.dll",
        "kernel32.dll",
        "kernelbase.dll",
        "mswsock.dll",
        "msvcrt.dll",
        "normaliz.dll",
        "ntdll.dll",
        "nvcuda.dll",
        "ole32.dll",
        "oleaut32.dll",
        "pdh.dll",
        "powrprof.dll",
        "psapi.dll",
        "rpcrt4.dll",
        "secur32.dll",
        "setupapi.dll",
        "shell32.dll",
        "shlwapi.dll",
        "ucrtbase.dll",
        "user32.dll",
        "userenv.dll",
        "version.dll",
        "winmm.dll",
        "wldap32.dll",
        "ws2_32.dll",
    }
)
SYSTEM_PREFIXES = ("api-ms-win-", "ext-ms-", "vcruntime140", "msvcp140", "concrt140", "vcomp140")


def is_system_dll(name: str) -> bool:
    name = name.lower()
    return name in SYSTEM_DLLS or name.startswith(SYSTEM_PREFIXES)


def _read_pe(path: Path) -> tuple[bytes, int, list[tuple[int, int, int, int]], int]:
    """A PE file's bytes, machine type, sections and the offset of its data directories."""
    data = path.read_bytes()
    if len(data) < 0x40 or data[:2] != b"MZ":
        raise ValueError(f"Not a Windows executable: {path}")
    (header,) = struct.unpack_from("<I", data, 0x3C)
    if data[header : header + 4] != b"PE\0\0":
        raise ValueError(f"Not a Windows executable: {path}")
    machine, section_count = struct.unpack_from("<HH", data, header + 4)
    (optional_size,) = struct.unpack_from("<H", data, header + 20)
    optional = header + 24
    (magic,) = struct.unpack_from("<H", data, optional)
    if magic not in (0x10B, 0x20B):
        raise ValueError(f"Unknown executable format in {path}")
    directories = optional + (112 if magic == 0x20B else 96)
    sections = []
    for index in range(section_count):
        entry = optional + optional_size + 40 * index
        virtual_size, virtual_address, raw_size, raw_offset = struct.unpack_from("<IIII", data, entry + 8)
        sections.append((virtual_address, max(virtual_size, raw_size), raw_offset, raw_size))
    return data, machine, sections, directories


def pe_machine(path: Path) -> int:
    return _read_pe(path)[1]


def pe_imports(path: Path) -> list[str]:
    """The DLL names a Windows executable or DLL imports, delay-loaded ones included."""
    data, _, sections, directories = _read_pe(path)

    def offset(address: int) -> int:
        for virtual_address, size, raw_offset, raw_size in sections:
            if virtual_address <= address < virtual_address + size and address - virtual_address < raw_size:
                return raw_offset + address - virtual_address
        raise ValueError(f"Import table of {path} points outside its sections")

    def name(address: int) -> str:
        start = offset(address)
        return data[start : data.index(b"\0", start)].decode("ascii")

    names = []
    # (data directory index, descriptor size, offset of the name field in a descriptor)
    for index, size, field in ((1, 20, 12), (13, 32, 4)):
        (table,) = struct.unpack_from("<I", data, directories + 8 * index)
        if not table:
            continue
        entry = offset(table)
        while any(data[entry : entry + size]):
            (address,) = struct.unpack_from("<I", data, entry + field)
            names.append(name(address))
            entry += size
    return sorted(set(names), key=str.lower)


def toolkit_dll_directories(toolkit: Path) -> list[Path]:
    """Where a CUDA toolkit keeps its runtime DLLs; CUDA 13 moved them to bin\\x64."""
    return [path for path in (toolkit / "bin" / "x64", toolkit / "bin") if path.is_dir()]


def find_worker(worker_dir: Path) -> Path:
    """Visual Studio generators add a per-configuration directory; Ninja does not."""
    for directory in (worker_dir / "Release", worker_dir):
        if (directory / WORKER).is_file():
            return directory / WORKER
    return worker_dir / WORKER


def provided_by_system(name: str) -> bool:
    """Whether Windows, the GPU driver or the Visual C++ runtime provides this DLL."""
    root = os.environ.get("SystemRoot")
    return is_system_dll(name) or (bool(root) and (Path(root) / "System32" / name).is_file())


def _find(name: str, directories: list[Path], build: Path | None) -> Path | None:
    for directory in directories:
        if (directory / name).is_file():
            return directory / name
    if build is None:
        return None
    # A library the build itself made can be anywhere in its tree (aoti_cuda_shims.dll).
    found = [path for path in build.rglob(name) if path.is_file() and "sources" not in path.relative_to(build).parts]
    release = [path for path in found if path.parent.name == "Release"]
    found = release or found
    if len(found) > 1:
        raise ValueError(f"The build produced {name} more than once: {', '.join(map(str, found))}")
    return found[0] if found else None


def bundle(worker: Path, native: Path, *, build: Path | None, toolkit: Path) -> list[Path]:
    """Copy the worker and every DLL it needs that Windows does not provide; return the CUDA toolkit's ones."""
    if pe_machine(worker) != AMD64:
        raise ValueError(f"Expected an x86-64 worker: {worker}")
    toolkit_directories = toolkit_dll_directories(toolkit)
    directories = [worker.parent, *toolkit_directories]
    shutil.copy2(worker, native / worker.name)
    redistributed = []
    pending = [worker]
    seen = {worker.name.lower()}
    while pending:
        current = pending.pop()
        for name in pe_imports(current):
            if name.lower() in seen or is_system_dll(name):
                continue
            seen.add(name.lower())
            library = _find(name, directories, build)
            if library is None:
                if provided_by_system(name):
                    continue
                raise ValueError(
                    f"{current.name} needs {name}, which is neither part of Windows nor found in "
                    f"{', '.join(map(str, directories))}"
                )
            if pe_machine(library) != AMD64:
                raise ValueError(f"Expected an x86-64 library: {library}")
            shutil.copy2(library, native / library.name)
            if library.parent in toolkit_directories:
                redistributed.append(library)
            pending.append(library)
    return redistributed


# The CUDA toolkit's runtime libraries, which its EULA lets a wheel redistribute with its notice.
CUDA_RUNTIME_PREFIXES = ("cudart", "cublas", "cufft", "curand", "cusolver", "cusparse", "nvrtc", "nvjitlink")


def cuda_eula(toolkit: Path) -> Path | None:
    for path in (toolkit / "EULA.txt", toolkit / "doc" / "EULA.txt"):
        if path.is_file():
            return path
    return None
