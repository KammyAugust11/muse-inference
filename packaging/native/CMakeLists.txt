# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.26)
project(muse_inference_package LANGUAGES C CXX)

if(NOT EXECUTORCH_SOURCE_DIR)
  message(FATAL_ERROR "EXECUTORCH_SOURCE_DIR must name the ExecuTorch checkout")
endif()

# Consume upstream targets directly, without building/installing the full SDK.
set(CMAKE_SKIP_INSTALL_RULES ON)
add_subdirectory("${EXECUTORCH_SOURCE_DIR}" executorch EXCLUDE_FROM_ALL)

# The standalone model looks up installed packages. CMake's package redirects
# let it consume the targets above without installing an SDK or editing upstream.
foreach(package IN ITEMS executorch gflags)
  file(WRITE "${CMAKE_FIND_PACKAGE_REDIRECTS_DIR}/${package}-config.cmake"
       "if(NOT TARGET ${package})\n  message(FATAL_ERROR \"Missing ${package} target\")\nendif()\n")
endforeach()
add_subdirectory(
  "${EXECUTORCH_SOURCE_DIR}/examples/models/muse-glimmer"
  examples/models/muse-glimmer-batching EXCLUDE_FROM_ALL
)

if(WIN32)
  # ExecuTorch's JSONL worker transport and the worker's main() use POSIX
  # descriptors. The pinned sources stay untouched: on Windows these targets
  # find windows/posix/unistd.h and poll.h first, and the transport also
  # compiles their Win32 definitions.
  set(_muse_inference_windows "${CMAKE_CURRENT_LIST_DIR}/windows")
  set(_muse_inference_transport "")
  foreach(_target muse_glimmer_batching_transport multiplexed_worker)
    if(TARGET ${_target} AND NOT _muse_inference_transport)
      set(_muse_inference_transport ${_target})
    endif()
  endforeach()
  if(NOT _muse_inference_transport OR NOT TARGET muse_glimmer_batching_worker)
    message(
      FATAL_ERROR
        "ExecuTorch's batching worker targets changed; review packaging/native/windows."
    )
  endif()
  foreach(_target ${_muse_inference_transport} muse_glimmer_batching_worker)
    target_include_directories(
      ${_target} BEFORE PRIVATE "${_muse_inference_windows}/posix"
    )
    target_compile_definitions(${_target} PRIVATE _CRT_NONSTDC_NO_WARNINGS)
  endforeach()
  target_sources(
    ${_muse_inference_transport}
    PRIVATE "${_muse_inference_windows}/posix_pipe.cpp"
  )
  target_include_directories(
    ${_muse_inference_transport} PRIVATE "${_muse_inference_windows}"
  )
endif()
