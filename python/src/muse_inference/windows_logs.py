# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: Apache-2.0

"""Relay the worker's diagnostics through logging on Windows.

ExecuTorch's capture_worker_logs() hands an os.pipe() to the event loop, which the
Windows event loop cannot read. A thread reads the pipe here and feeds the same relay.
"""

import asyncio
import os
import sys
import threading
from contextlib import asynccontextmanager, suppress


def _pump(read_fd: int, loop: asyncio.AbstractEventLoop, reader: asyncio.StreamReader) -> None:
    try:
        while chunk := os.read(read_fd, 64 * 1024):
            loop.call_soon_threadsafe(reader.feed_data, chunk)
    except (OSError, RuntimeError):
        pass  # The pipe broke, or the event loop closed first.
    finally:
        with suppress(RuntimeError):
            loop.call_soon_threadsafe(reader.feed_eof)
        os.close(read_fd)


@asynccontextmanager
async def capture_worker_logs():
    from ._vendor.llm_server.hud.terminal import terminal_available
    from ._vendor.llm_server.hud.worker_logs import _relay

    if not terminal_available(sys.stderr):
        yield None
        return
    read_fd, write_fd = os.pipe()
    reader = asyncio.StreamReader()
    threading.Thread(
        target=_pump,
        args=(read_fd, asyncio.get_running_loop(), reader),
        name="hud-worker-logs",
        daemon=True,
    ).start()
    relay = asyncio.create_task(_relay(reader), name="hud-worker-logs")
    try:
        yield write_fd
    finally:
        os.close(write_fd)
        try:
            with suppress(asyncio.TimeoutError):
                await asyncio.wait_for(relay, timeout=1)
        finally:
            relay.cancel()
            await asyncio.gather(relay, return_exceptions=True)
