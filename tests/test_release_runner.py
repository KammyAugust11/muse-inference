# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: Apache-2.0

"""The release watcher must not register, remove, or cancel persistent runners."""

import importlib.util
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest


@pytest.mark.parametrize("exit_code", [0, 1, 130])
def test_watch_only_and_return_status(monkeypatch, exit_code):
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("release_runner", root / "packaging/release_runner.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    watch = Mock(return_value=subprocess.CompletedProcess([], exit_code))
    monkeypatch.setattr(module.subprocess, "run", watch)
    monkeypatch.setattr(sys, "argv", ["release_runner.py", "123"])
    assert module.main() == exit_code
    watch.assert_called_once_with(["gh", "run", "watch", "123", "--exit-status"], cwd=root)
