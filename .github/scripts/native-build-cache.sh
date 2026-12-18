# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: Apache-2.0

# Source from the native build step. Only remove the private directory we create,
# never the listener's TMPDIR or an inherited developer build cache.
scratch_root=${TMPDIR:-${RUNNER_TEMP:?Set TMPDIR or RUNNER_TEMP to a build scratch volume}}
case "$scratch_root" in
  /*) ;;
  *) echo 'Native build scratch root must be an absolute path' >&2; exit 1 ;;
esac
muse_native_cache=$(mktemp -d "${scratch_root%/}/muse-inference-build.XXXXXXXX") || exit 1
readonly muse_native_cache
trap 'rm -rf -- "$muse_native_cache"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
export MUSE_INFERENCE_BUILD_CACHE="$muse_native_cache"
