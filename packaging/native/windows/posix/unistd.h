// Copyright (c) Meta Platforms, Inc. and affiliates.
// SPDX-License-Identifier: Apache-2.0

// Stands in for <unistd.h>, <poll.h> and the fcntl() of <fcntl.h> on Windows.
//
// ExecuTorch's JSONL worker transport (examples/llm_server/cpp/multiplexed_worker.cpp)
// and the batching worker's main() are written against POSIX descriptors. This
// repository never edits the ExecuTorch sources, so packaging/native/CMakeLists.txt
// puts this directory first on the include path of those two targets on Windows only.
// The functions below map the handful of POSIX calls they make onto Win32 pipes;
// their definitions are in ../posix_pipe.cpp.

#pragma once

#ifndef _WIN32
#error "This header replaces <unistd.h> on Windows only."
#endif

#include <errno.h>
#include <io.h> // dup, dup2 and close keep their C runtime definitions.
#include <signal.h>
#include <stddef.h>

#ifdef _MSC_VER
// The same alias as executorch/runtime/platform/compiler.h.
using ssize_t = ptrdiff_t;
#else
#include <sys/types.h>
#endif

#ifndef STDIN_FILENO
#define STDIN_FILENO 0
#endif
#ifndef STDOUT_FILENO
#define STDOUT_FILENO 1
#endif
#ifndef STDERR_FILENO
#define STDERR_FILENO 2
#endif

// A closed pipe never raises a signal on Windows: the write fails instead. The
// worker ignores SIGPIPE at startup, so give it a signal number the C runtime
// accepts and the system never sends on its own.
#ifndef SIGPIPE
#define SIGPIPE SIGTERM
#endif

#ifndef O_NONBLOCK
#define O_NONBLOCK 0x4000
#endif
#ifndef F_GETFL
#define F_GETFL 3
#endif
#ifndef F_SETFL
#define F_SETFL 4
#endif

#ifndef MUSE_INFERENCE_POSIX_POLL
#define MUSE_INFERENCE_POSIX_POLL
#define POLLIN 0x0001
#define POLLOUT 0x0004
#define POLLERR 0x0008
#define POLLHUP 0x0010
#define POLLNVAL 0x0020

struct pollfd {
  int fd;
  short events;
  short revents;
};
#endif

namespace muse_inference_posix {

// O_NONBLOCK if the descriptor is a pipe in no-wait mode, 0 otherwise, -1 on a bad descriptor.
int descriptor_flags(int fd);
// Switches a pipe between waiting and no-wait mode. Files and consoles stay blocking.
int set_descriptor_flags(int fd, int flags);
// poll() for pipes: POLLIN once bytes or the end of the stream can be read; POLLOUT always.
int wait_descriptors(pollfd* descriptors, unsigned long count, int timeout_ms);
// read() and write() on the descriptor's own handle, without text-mode translation.
ssize_t read_descriptor(int fd, void* buffer, size_t count);
ssize_t write_descriptor(int fd, const void* buffer, size_t count);

} // namespace muse_inference_posix

inline int fcntl(int fd, int command, int flags = 0) {
  if (command == F_GETFL) {
    return muse_inference_posix::descriptor_flags(fd);
  }
  if (command == F_SETFL) {
    return muse_inference_posix::set_descriptor_flags(fd, flags);
  }
  errno = EINVAL;
  return -1;
}

inline int poll(pollfd* descriptors, unsigned long count, int timeout_ms) {
  return muse_inference_posix::wait_descriptors(descriptors, count, timeout_ms);
}

// Templates, so that these are chosen over the C runtime's read(int, void*, unsigned)
// and write(int, const void*, unsigned) for the transport's calls without a macro.
template <class Buffer, class Count>
ssize_t read(int fd, Buffer* buffer, Count count) {
  return muse_inference_posix::read_descriptor(
      fd, static_cast<void*>(buffer), static_cast<size_t>(count));
}

template <class Buffer, class Count>
ssize_t write(int fd, Buffer* buffer, Count count) {
  return muse_inference_posix::write_descriptor(
      fd, static_cast<const void*>(buffer), static_cast<size_t>(count));
}
