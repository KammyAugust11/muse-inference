"""Build the private shared FFmpeg libraries used by the CUDA MP4 decoder."""

from __future__ import annotations

import hashlib
import os
import shlex
import shutil
import subprocess
import tempfile
import urllib.request
from pathlib import Path

VERSION = "8.0.4"
ARCHIVE = f"ffmpeg-{VERSION}.tar.xz"
URL = f"https://ffmpeg.org/releases/{ARCHIVE}"
SHA256 = "4ac09a40b68b0d5328c195b264ed92021d821bfc26dfba80c3be25c47aec2e3a"
LIBRARIES = ("avformat", "avcodec", "swscale", "avutil")
LIBRARY_RPATH = "$ORIGIN"
LICENSE = "COPYING.LGPLv2.1"
CONFIGURE = (
    "--disable-autodetect", "--disable-everything", "--disable-programs",
    "--disable-doc", "--disable-network", "--disable-x86asm",
    "--disable-avdevice", "--disable-avfilter", "--disable-swresample",
    "--disable-static", "--enable-shared",
    "--enable-demuxer=mov", "--enable-decoder=h264", "--enable-parser=h264",
)


def supports_mp4(source: Path) -> bool:
    return (source / "examples/models/muse-glimmer/runtime/engine/muse_glimmer_video_ffmpeg.cpp").is_file()


def verify_archive(path: Path) -> None:
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256:
            raise ValueError(f"FFmpeg archive does not match {URL}: {path}")


def prepare_archive(directory: Path) -> Path:
    archive = directory / ARCHIVE
    if not archive.is_file():
        directory.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=directory) as scratch:
            download = Path(scratch) / ARCHIVE
            with urllib.request.urlopen(URL, timeout=60) as source, download.open("wb") as output:
                shutil.copyfileobj(source, output)
            verify_archive(download)
            download.replace(archive)
    verify_archive(archive)
    return archive


def build_ffmpeg(build: Path, jobs: str) -> Path:
    recipe = "\0".join((VERSION, SHA256, *CONFIGURE, f"rpath={LIBRARY_RPATH}")).encode()
    key = hashlib.sha256(recipe).hexdigest()[:16]
    prefix = build / f"ffmpeg-{VERSION}-{key}"
    cached_archive = prefix / ARCHIVE
    if (prefix / LICENSE).is_file() and cached_archive.is_file():
        verify_archive(cached_archive)
        return prefix
    prepared = os.environ.get("MUSE_INFERENCE_FFMPEG_ARCHIVE")
    archive = (
        Path(prepared)
        if prepared
        else prepare_archive(build / "ffmpeg-sources" / SHA256)
    )
    if prepared:
        verify_archive(archive)
    with tempfile.TemporaryDirectory(dir=build) as scratch:
        subprocess.run(["tar", "-xf", str(archive.resolve())], cwd=scratch, check=True)
        source = Path(scratch) / f"ffmpeg-{VERSION}"
        subprocess.run(["./configure", f"--prefix={prefix}", *CONFIGURE], cwd=source, check=True)
        subprocess.run(["make", "-j", jobs], cwd=source, check=True)
        subprocess.run(["make", "install"], cwd=source, check=True)
        # The wheel bundler runs ldd on these libraries before relocating them.
        for name in LIBRARIES:
            library = (prefix / "lib" / f"lib{name}.so").resolve()
            subprocess.run(
                ["patchelf", "--set-rpath", LIBRARY_RPATH, str(library)], check=True
            )
        shutil.copyfile(archive, cached_archive)
        # Write the completion marker only after installation succeeds.
        shutil.copyfile(source / LICENSE, prefix / LICENSE)
    return prefix


def cmake_options(prefix: Path) -> list[str]:
    return [
        "-DMUSE_GLIMMER_USE_FFMPEG=ON",
        f"-DFFMPEG_INCLUDE_DIR:PATH={prefix / 'include'}",
        *(f"-DFFMPEG_{name}_LIBRARY:FILEPATH={prefix / f'lib/lib{name}.so'}" for name in LIBRARIES),
    ]


def notices(prefix: Path) -> list[str]:
    return [
        f"--- FFmpeg {VERSION}/source ---\n\n"
        f"FFmpeg {VERSION} is dynamically linked to decode MP4 video.\n"
        f"Corresponding source: {ARCHIVE} inside this wheel, from {URL}\nSHA-256: {SHA256}\n"
        f"Build recipe: ./configure {shlex.join(CONFIGURE)} && make && make install\n",
        f"--- FFmpeg {VERSION}/{LICENSE} ---\n\n{(prefix / LICENSE).read_text()}\n",
    ]
