#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: Apache-2.0

# Print the architecture of the AMD GPUs visible to the job, e.g. gfx942, from KFD topology.
# Visibility follows the HIP runtime, as muse_inference.glimmer.gpu_architectures() does:
# ROCR_VISIBLE_DEVICES selects among the GPUs, then HIP_VISIBLE_DEVICES (else
# CUDA_VISIBLE_DEVICES) among those, by index or GPU-<unique id>; a list ends at its first
# entry that names no GPU. Only several architectures still visible after that are an error.
# MUSE_INFERENCE_ROCM_GPU, when set, must name the same architecture.
set -euo pipefail
set -f  # visible-device lists are split on commas, never globbed
topology=${KFD_TOPOLOGY:-/sys/class/kfd/kfd/topology/nodes}
ids=()
archs=()
# Nodes in numeric order, as the runtime enumerates them.
for index in $(ls "$topology" 2>/dev/null | grep -E '^[0-9]+$' | sort -n); do
  node="$topology/$index/properties"
  # A container refuses the nodes of GPUs not assigned to the job (EPERM): skip them.
  version=$(awk '$1 == "gfx_target_version" { print $2 }' "$node" 2>/dev/null) || continue
  unique=$(awk '$1 == "unique_id" { print $2 }' "$node" 2>/dev/null) || continue
  [[ ${version:-0} =~ ^[0-9]+$ && ${unique:-0} =~ ^[0-9]+$ ]] || continue
  [ "$((10#${version:-0}))" != 0 ] || continue
  # The 64-bit unique id wraps in shell arithmetic, but prints as the same hex digits.
  ids+=("$(printf 'gpu-%016x' "$((10#${unique:-0}))")")
  # gfx_target_version 90402 is gfx942: major, then minor and stepping in hex.
  archs+=("$(printf 'gfx%d%x%x' $((version / 10000)) $((version / 100 % 100)) $((version % 100)))")
done
if [ ${#archs[@]} -eq 0 ]; then
  echo "No readable AMD GPU found in $topology" >&2
  exit 1
fi

# visible LIST: keep the GPUs a *_VISIBLE_DEVICES list names, in its order.
visible() {
  local entry lower index kept_ids=() kept_archs=() IFS=,
  for entry in $1; do
    entry=${entry#"${entry%%[![:space:]]*}"}
    entry=${entry%"${entry##*[![:space:]]}"}
    index=-1
    if [[ $entry =~ ^[0-9]+$ ]]; then
      if [ ${#entry} -le 9 ] && [ $((10#$entry)) -lt ${#ids[@]} ]; then
        index=$((10#$entry))
      fi
    else
      lower=$(printf '%s' "$entry" | tr '[:upper:]' '[:lower:]')
      for i in ${ids[@]+"${!ids[@]}"}; do
        if [ "${ids[$i]}" = "$lower" ]; then
          index=$i
          break
        fi
      done
    fi
    [ "$index" -ge 0 ] || break
    kept_ids+=("${ids[$index]}")
    kept_archs+=("${archs[$index]}")
  done
  ids=(${kept_ids[@]+"${kept_ids[@]}"})
  archs=(${kept_archs[@]+"${kept_archs[@]}"})
}
if [ -n "${ROCR_VISIBLE_DEVICES+set}" ]; then
  visible "$ROCR_VISIBLE_DEVICES"
fi
if [ -n "${HIP_VISIBLE_DEVICES+set}" ]; then
  visible "$HIP_VISIBLE_DEVICES"
elif [ -n "${CUDA_VISIBLE_DEVICES+set}" ]; then
  visible "$CUDA_VISIBLE_DEVICES"
fi
if [ ${#archs[@]} -eq 0 ]; then
  echo "No AMD GPU in $topology is visible to the job (ROCR_VISIBLE_DEVICES, HIP_VISIBLE_DEVICES or CUDA_VISIBLE_DEVICES hide them)" >&2
  exit 1
fi
# A read loop, not mapfile, so the script also runs under macOS's bash 3.2.
found=()
while IFS= read -r arch; do
  found+=("$arch")
done < <(printf '%s\n' "${archs[@]}" | sort -u)
if [ ${#found[@]} -gt 1 ]; then
  echo "The job sees several GPU architectures (${found[*]}); expose one with ROCR_VISIBLE_DEVICES or use a runner with one" >&2
  exit 1
fi
if [ -n "${MUSE_INFERENCE_ROCM_GPU:-}" ] && [ "$MUSE_INFERENCE_ROCM_GPU" != "${found[0]}" ]; then
  echo "MUSE_INFERENCE_ROCM_GPU is $MUSE_INFERENCE_ROCM_GPU, but the runner's GPU is ${found[0]}" >&2
  exit 1
fi
echo "${found[0]}"
