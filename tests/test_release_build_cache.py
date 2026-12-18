# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: Apache-2.0

"""Run the release build cache setup under Bash without starting a native build."""

import os
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / ".github/scripts/native-build-cache.sh"


@pytest.mark.parametrize(("ending", "code"), [("true", 0), ("exit 17", 17), ("kill -TERM $$", 143)])
@pytest.mark.parametrize("use_tmpdir", [True, False])
def test_private_native_cache_placement_and_cleanup(tmp_path, ending, code, use_tmpdir):
    scratch = tmp_path / "scratch with spaces"
    runner = tmp_path / "runner temp"
    developer = tmp_path / "developer cache"
    for directory in (scratch, runner, developer):
        directory.mkdir()
        (directory / "keep").touch()
    env = {"PATH": os.defpath, "RUNNER_TEMP": str(runner), "MUSE_INFERENCE_BUILD_CACHE": str(developer)}
    if use_tmpdir:
        env["TMPDIR"] = str(scratch)
    command = 'source "$1"; test -d "$MUSE_INFERENCE_BUILD_CACHE"; touch "$MUSE_INFERENCE_BUILD_CACHE/object"; '
    # Launch a child to exercise the environment a build frontend will actually inherit.
    command += "bash -c 'printf \"%s\\n\" \"$MUSE_INFERENCE_BUILD_CACHE\"'; " + ending
    paths = []
    for _ in range(2):
        result = subprocess.run(["/bin/bash", "-eu", "-c", command, "build", str(SCRIPT)],
                                env=env, capture_output=True, text=True)
        assert result.returncode == code, result.stderr
        path = Path(result.stdout.strip())
        assert path.parent == (scratch if use_tmpdir else runner)
        assert path.name.startswith("muse-inference-build.") and not path.exists()
        paths.append(path)
    assert paths[0] != paths[1]
    for directory in (scratch, runner, developer):
        assert list(directory.iterdir()) == [directory / "keep"]
