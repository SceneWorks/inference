#!/usr/bin/env python3
"""Hold the memory of a CUDA card until only so much of it is free, so that another process finds what
it would find on a smaller card (SW-F394).

``cuda_card_holder.py <GPU uuid> <bytes to leave free>`` prints a JSON line once it holds the memory,
and another for each line it reads. It ends with its standard input, so also when the process that
started it is killed.

Windows can move the memory of an idle process out of the card when another one asks for more than is
free. That other process then has more than it was to have, which the free memory does not show, so the
readings have what Windows says this process has on the card.
"""

from __future__ import annotations

import ctypes
import json
import os
import queue
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.ci import wddm_process_memory as wddm  # noqa: E402

BLOCK = 1024**3
STEP = 2 * 1024**2  # what the driver allocates in
POLL_SECONDS = 0.05
#: How long Windows' counter may take to show the memory that was just taken.
SETTLE_SECONDS = 30


class Card:
    """The only card CUDA shows this process, with a context of its own."""

    def __init__(self) -> None:
        self.cuda = ctypes.WinDLL("nvcuda.dll", winmode=0x800)  # LOAD_LIBRARY_SEARCH_SYSTEM32
        device, context = ctypes.c_int(), ctypes.c_void_p()
        self.call("cuInit", ctypes.c_uint(0))
        self.call("cuDeviceGet", ctypes.byref(device), ctypes.c_int(0))
        self.call("cuCtxCreate_v2", ctypes.byref(context), ctypes.c_uint(0), device)

    def call(self, name: str, *args) -> None:
        status = getattr(self.cuda, name)(*args)
        if status:
            raise OSError(f"{name} returned CUDA error {status}")

    def memory(self) -> tuple[int, int]:
        """Its free and its total bytes."""
        free, total = ctypes.c_size_t(), ctypes.c_size_t()
        self.call("cuMemGetInfo_v2", ctypes.byref(free), ctypes.byref(total))
        return free.value, total.value

    def take(self, size: int) -> None:
        """Allocate and write `size` bytes: Windows need not back memory that was never used."""
        address = ctypes.c_uint64()
        self.call("cuMemAlloc_v2", ctypes.byref(address), ctypes.c_size_t(size))
        self.call("cuMemsetD8_v2", address, ctypes.c_ubyte(0), ctypes.c_size_t(size))
        self.call("cuCtxSynchronize")

    def leave_free(self, target: int) -> int:
        """Take memory until `target` bytes are free. Returns how much."""
        held = 0
        while size := max(0, min(self.memory()[0] - target, BLOCK)) // STEP * STEP:
            self.take(size)
            held += size
        return held


def main(uuid: str, target: int) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = uuid
    adapter = wddm._adapter(uuid)  # refuses when CUDA does not show that card
    card = Card()
    held = card.leave_free(target)
    lines: queue.Queue[str | None] = queue.Queue()

    def read() -> None:
        for line in sys.stdin:
            lines.put(line)
        lines.put(None)

    with wddm._query(adapter, os.getpid()) as on_card:
        def resident() -> int:
            return (on_card() or (0, 0))[1]

        settled = time.monotonic() + SETTLE_SECONDS
        while resident() < held and time.monotonic() < settled:
            time.sleep(POLL_SECONDS)
        threading.Thread(target=read, daemon=True).start()
        lowest_free = lowest_resident = sys.maxsize
        asked = True  # nobody asks for the first reading
        while True:
            free, total = card.memory()
            lowest_free, lowest_resident = min(lowest_free, free), min(lowest_resident, resident())
            if asked:
                print(json.dumps({
                    "total_bytes": total, "held_bytes": held, "free_bytes": free,
                    "lowest_free_bytes": lowest_free, "lowest_held_on_card_bytes": lowest_resident}), flush=True)
                lowest_free = lowest_resident = sys.maxsize
            try:
                if lines.get(timeout=POLL_SECONDS) is None:
                    return
                asked = True
            except queue.Empty:
                asked = False


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
