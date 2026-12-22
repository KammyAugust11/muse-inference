// Copyright (c) Meta Platforms, Inc. and affiliates.
// SPDX-License-Identifier: Apache-2.0

// Win32 definitions of the POSIX descriptor calls declared in posix/unistd.h.
//
// The worker talks to its Python server over the pipes it inherits as standard
// input and output. The transport expects three things of them: a read that can
// be polled with a timeout, a write that never blocks while the server is slow
// to read, and an end of stream once the server closes its side.

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <errno.h>
#include <io.h>
#include <stdint.h>

#include "posix/unistd.h"

namespace {

// A no-wait pipe takes what fits in its buffer. Small writes fit whichever way the
// system rounds, so a frame larger than the pipe's buffer still drains piece by piece.
const DWORD kMaxChunk = 4096;

HANDLE handle_of(int fd) {
  const intptr_t handle = _get_osfhandle(fd);
  // -2 marks a standard descriptor that is not attached to any stream.
  if (handle == -1 || handle == -2) {
    return INVALID_HANDLE_VALUE;
  }
  return reinterpret_cast<HANDLE>(handle);
}

bool pipe_state(HANDLE handle, DWORD* state) {
  return GetNamedPipeHandleStateW(handle, state, nullptr, nullptr, nullptr, nullptr, 0) != 0;
}

bool stream_ended(DWORD error) {
  return error == ERROR_BROKEN_PIPE || error == ERROR_PIPE_NOT_CONNECTED ||
      error == ERROR_HANDLE_EOF;
}

} // namespace

namespace muse_inference_posix {

int descriptor_flags(int fd) {
  const HANDLE handle = handle_of(fd);
  if (handle == INVALID_HANDLE_VALUE) {
    errno = EBADF;
    return -1;
  }
  DWORD state = 0;
  if (!pipe_state(handle, &state)) {
    return 0; // A file or a console: always blocking.
  }
  return (state & PIPE_NOWAIT) ? O_NONBLOCK : 0;
}

int set_descriptor_flags(int fd, int flags) {
  const HANDLE handle = handle_of(fd);
  if (handle == INVALID_HANDLE_VALUE) {
    errno = EBADF;
    return -1;
  }
  DWORD state = 0;
  if (!pipe_state(handle, &state)) {
    return 0; // A file or a console: nothing to switch.
  }
  DWORD mode = (state & PIPE_READMODE_MESSAGE) | ((flags & O_NONBLOCK) ? PIPE_NOWAIT : PIPE_WAIT);
  // A pipe that refuses the switch keeps blocking writes, which still deliver every frame.
  SetNamedPipeHandleState(handle, &mode, nullptr, nullptr);
  return 0;
}

int wait_descriptors(pollfd* descriptors, unsigned long count, int timeout_ms) {
  const ULONGLONG start = GetTickCount64();
  for (;;) {
    int ready = 0;
    for (unsigned long i = 0; i < count; ++i) {
      pollfd& descriptor = descriptors[i];
      descriptor.revents = 0;
      const HANDLE handle = handle_of(descriptor.fd);
      if (handle == INVALID_HANDLE_VALUE) {
        descriptor.revents = POLLNVAL;
        ++ready;
        continue;
      }
      if (descriptor.events & POLLOUT) {
        // write_descriptor reports a full pipe itself and pauses before it does.
        descriptor.revents |= POLLOUT;
      }
      if (descriptor.events & POLLIN) {
        DWORD available = 0;
        if (!PeekNamedPipe(handle, nullptr, 0, nullptr, &available, nullptr)) {
          // A closed pipe: the read reports the end of the stream. A file or a
          // console: the read itself waits.
          descriptor.revents |= POLLIN;
        } else if (available > 0) {
          descriptor.revents |= POLLIN;
        }
      }
      if (descriptor.revents) {
        ++ready;
      }
    }
    if (ready > 0 || timeout_ms == 0) {
      return ready;
    }
    if (timeout_ms > 0 && GetTickCount64() - start >= static_cast<ULONGLONG>(timeout_ms)) {
      return 0;
    }
    Sleep(1);
  }
}

ssize_t read_descriptor(int fd, void* buffer, size_t count) {
  const HANDLE handle = handle_of(fd);
  if (handle == INVALID_HANDLE_VALUE) {
    errno = EBADF;
    return -1;
  }
  const DWORD wanted = count > 0x7fffffffu ? 0x7fffffffu : static_cast<DWORD>(count);
  DWORD done = 0;
  if (ReadFile(handle, buffer, wanted, &done, nullptr)) {
    return static_cast<ssize_t>(done);
  }
  const DWORD error = GetLastError();
  if (stream_ended(error)) {
    return 0;
  }
  // ERROR_NO_DATA: a no-wait pipe with nothing to read yet.
  errno = error == ERROR_NO_DATA ? EAGAIN : EIO;
  return -1;
}

ssize_t write_descriptor(int fd, const void* buffer, size_t count) {
  const HANDLE handle = handle_of(fd);
  if (handle == INVALID_HANDLE_VALUE) {
    errno = EBADF;
    return -1;
  }
  const DWORD wanted = count > kMaxChunk ? kMaxChunk : static_cast<DWORD>(count);
  DWORD done = 0;
  if (WriteFile(handle, buffer, wanted, &done, nullptr)) {
    if (done > 0 || wanted == 0) {
      return static_cast<ssize_t>(done);
    }
    // A full no-wait pipe accepts nothing. Give the reader a moment, then let the
    // caller try again within its own deadline.
    Sleep(1);
    errno = EAGAIN;
    return -1;
  }
  const DWORD error = GetLastError();
  // ERROR_NO_DATA: the reader is closing its end of the pipe.
  errno = (stream_ended(error) || error == ERROR_NO_DATA) ? EPIPE : EIO;
  return -1;
}

} // namespace muse_inference_posix
