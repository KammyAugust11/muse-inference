#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: Apache-2.0

# Install AMD's ROCm packages from AMD's index alone: amd-pip-install.sh [uv pip install arguments].
# --index-url replaces only uv's default index, so nothing on the runner may add another:
# --no-config skips uv.toml files and pyproject settings, and every UV_* variable but the cache
# location is dropped (extra indexes, find-links, a config file, an index strategy and the rest).
set -euo pipefail
: "${ROCM_INDEX:?ROCM_INDEX must name the AMD package index}"
for name in $(compgen -e | grep '^UV_' || true); do
  [ "$name" = UV_CACHE_DIR ] || unset "$name"
done
exec uv pip install --no-config --index-url "$ROCM_INDEX" "$@"
