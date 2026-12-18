# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: Apache-2.0

"""Watch a wheel workflow using gh; persistent release runners are configured separately.

    python packaging/release_runner.py RUN_ID

The run ID selects which run to watch, never a runner label. Stopping this
watcher does not stop either runner or cancel the workflow.
"""

import argparse
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id", type=int, help="GitHub Actions run ID to watch")
    args = parser.parse_args()
    return subprocess.run(["gh", "run", "watch", str(args.run_id), "--exit-status"], cwd=ROOT).returncode


if __name__ == "__main__":
    raise SystemExit(main())
