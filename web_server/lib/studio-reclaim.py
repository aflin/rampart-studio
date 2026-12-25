"""Rampart Studio: before a llama-server starts on a GPU that shares the CPU's memory (DGX Spark's
GB10), have the kernel reclaim page cache, so CUDA can create its context (lib/studio-llamaserver.js).
Creating the context fails when the kernel has little memory free, though page cache it could
reclaim fills the rest (reading model files leaves tens of GB of it), and it does not wait for that;
once it exists, CUDA's own allocations push the cache out.  Writing to fresh memory makes the kernel
reclaim cache, and freeing it leaves that much free (as the image engine's server.py does).

    python3r studio-reclaim.py [GiB]     (default 8; nothing done unless the GPU shares memory)"""
import mmap
import subprocess
import sys

want = float(sys.argv[1]) if len(sys.argv) > 1 else 8
try:
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader"],
                         capture_output=True, text=True, timeout=30).stdout
    meminfo = {k: int(v.split()[0]) * 1024 for k, v in (line.split(":", 1) for line in open("/proc/meminfo"))}
except (OSError, subprocess.SubprocessError, ValueError):
    sys.exit(0)
if "N/A" not in out:  # the GPU has memory of its own
    sys.exit(0)
free, available = meminfo.get("MemFree", 0), meminfo.get("MemAvailable", 0)
chunk = 64 * 2**20
size = int(min(want * 2**30 - free, available - free - 2 * 2**30)) // chunk * chunk
if size > 0:
    room = mmap.mmap(-1, size)
    for _ in range(size // chunk):
        room.write(b"\1" * chunk)
    room.close()
    print(f"had the kernel reclaim {size / 2**30:.1f} GB of page cache ({free / 2**30:.1f} GB was free) so CUDA can start")
