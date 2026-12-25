"""Weights kept in pinned CPU memory and copied to the GPU as they are needed, for GPUs that
cannot hold every model at once (int8.stream_blocks, TextEncoder).

A WeightStream manages "units" of identical layout (DiT blocks, text encoder layers).  The
copies run on their own CUDA stream into a few reusable GPU slots, ahead of the unit being
computed, so they overlap with the computation of the units before them.  The owner announces
each run's unit order with start(); forward hooks on the units then wait for their weights and
hand the slot back afterwards.  Results are bit-identical to keeping the weights on the GPU.
"""

import torch

GiB = 1 << 30
STREAM_SLOTS = 3  # GPU copies of streamed units: the one computing and two arriving


def spread(units, n):
    """n of units, spread evenly (streamed units between resident ones overlap best)."""
    return [units[int((k + 0.5) * len(units) / n)] for k in range(n)] if n > 0 else []


def align(n, to=256):
    return (n + to - 1) // to * to


def physical_ram():
    """the machine's memory in bytes (os.sysconf is not on Windows: GlobalMemoryStatusEx there)"""
    import os
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, ValueError, OSError):
        import ctypes

        class Status(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + \
                       [(n, ctypes.c_ulonglong) for n in ("total", "avail", "page_total", "page_avail",
                                                           "virt_total", "virt_avail", "ext_avail")]
        st = Status()
        st.length = ctypes.sizeof(Status)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
        return st.total


def gpu_free(device):
    """(free, total) GPU memory in bytes.  On Windows CUDA's own count misses other processes' memory
    (a chat model's), and the driver does not refuse too much: it spills the excess into system memory
    (sysmem fallback), and every image step then crawls.  There nvidia-smi's count, which has them,
    is used when it is lower."""
    import os
    free, total = torch.cuda.mem_get_info(device)
    if os.name == "nt":
        try:
            import subprocess
            uuid = str(torch.cuda.get_device_properties(device).uuid).lower()
            out = subprocess.run(["nvidia-smi", "--query-gpu=uuid,memory.free", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=20).stdout
            for line in out.splitlines():
                u, _, f = line.partition(",")
                if uuid and uuid in u.strip().lower() and f.strip().isdigit():
                    free = min(free, int(f) * 2**20)
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    return free, total


def tensor_bytes(module):
    return sum(t.nbytes for t in (*module.parameters(), *module.buffers()))


class WeightStream:
    """lazy: the GPU slots exist only between start() and finish(), for weights used now and then
    (Ming-Image's text side, once per prompt), so the image steps can use that memory between."""

    def __init__(self, units, device, slots=STREAM_SLOTS, lazy=False):
        self.copy_stream = torch.cuda.Stream(device)
        self.device, self.n_slots, self.lazy = device, slots, lazy
        tensors = lambda unit: [(owner, name, tensor.data) for owner in unit.modules()
                                for name, tensor in (*owner._parameters.items(), *owner._buffers.items())
                                if tensor is not None]
        # one pinned buffer for all of them: pin_memory() would round each tensor up to a power of two
        size = sum(align(t.nbytes) for unit in units for _, _, t in tensors(unit))
        self.host = torch.empty(size, dtype=torch.uint8)
        torch.cuda.check_error(torch.cuda.cudart().cudaHostRegister(self.host.data_ptr(), size, 0))
        self.cpu, offset = {}, 0
        for unit in units:
            refs = []
            for owner, name, tensor in tensors(unit):
                cpu = self.host[offset:offset + tensor.nbytes].view(tensor.dtype).view(tensor.shape)
                cpu.copy_(tensor)
                refs.append((owner, name, cpu))
                offset += align(tensor.nbytes)
            self.cpu[unit] = refs
            self._attach(unit, [torch.empty(0, dtype=cpu.dtype, device=device) for _, _, cpu in refs])
            unit.register_forward_pre_hook(lambda module, args: self.acquire(module))
            unit.register_forward_hook(lambda module, args, out: self.release(module))
        first = self.cpu[units[0]]
        for refs in self.cpu.values():
            if [t.shape for _, _, t in refs] != [t.shape for _, _, t in first]:
                raise ValueError("streamed units must have the same layout")
        self.slots = None if lazy else self._new_slots()
        self.idle = [torch.empty(0, dtype=cpu.dtype, device=device) for _, _, cpu in first]
        self.copied = [None] * slots  # event: the slot holds its unit's weights
        self.freed = [None] * slots  # event: the last unit in the slot is done with it
        self.order, self.next_run, self.next_copy = [], 0, 0

    def _new_slots(self):
        first = next(iter(self.cpu.values()))
        return [[torch.empty_like(cpu, device=self.device) for _, _, cpu in first] for _ in range(self.n_slots)]

    def finish(self):
        """A lazy stream's run is over: give its GPU memory back."""
        if self.lazy and self.slots is not None:
            torch.cuda.current_stream().wait_stream(self.copy_stream)
            self.slots, self.copied, self.freed = None, [None] * self.n_slots, [None] * self.n_slots

    def close(self):
        """Release the pinned CPU memory (before the model holding this stream is dropped)."""
        if self.host is not None:
            torch.cuda.synchronize()
            torch.cuda.check_error(torch.cuda.cudart().cudaHostUnregister(self.host.data_ptr()))
            self.host = self.cpu = self.slots = None

    @property
    def unit_bytes(self):
        return sum(t.nbytes for _, _, t in next(iter(self.cpu.values())))

    @property
    def gpu_bytes(self):
        return self.n_slots * self.unit_bytes

    @property
    def host_bytes(self):
        return len(self.cpu) * self.unit_bytes

    def _attach(self, unit, tensors):
        for (owner, name, _), tensor in zip(self.cpu[unit], tensors):
            if name in owner._parameters:
                owner._parameters[name].data = tensor
            else:
                owner._buffers[name] = tensor

    def start(self, order):
        """order: the units this run computes, in order (resident ones are skipped)."""
        self.order = [unit for unit in order if unit in self.cpu]
        self.next_run = self.next_copy = 0
        if self.slots is None:
            self.slots = self._new_slots()
        # the copies write the slots on their own stream: first, the work already queued on this one.
        # A lazy stream's slots are new memory from PyTorch's cache, which kernels still queued here
        # (the previous image's) may be using; written before they ran, the text encoder's first
        # layers got corrupted weights, and with them every prompt (unrelated images, steadily once
        # the cache's layout had settled)
        self.copy_stream.wait_stream(torch.cuda.current_stream())
        for _ in self.slots:
            self._copy_next()

    def _copy_next(self):
        if self.next_copy >= len(self.order):
            return
        i = self.next_copy % len(self.slots)
        with torch.cuda.stream(self.copy_stream):
            if self.freed[i] is not None:
                self.copy_stream.wait_event(self.freed[i])
            for slot, (_, _, cpu) in zip(self.slots[i], self.cpu[self.order[self.next_copy]]):
                slot.copy_(cpu, non_blocking=True)
            self.copied[i] = torch.cuda.Event()
            self.copied[i].record(self.copy_stream)
        self.next_copy += 1

    def acquire(self, unit):
        if self.next_run >= len(self.order) or self.order[self.next_run] is not unit:
            raise RuntimeError("streamed weights were used in a different order than announced")
        i = self.next_run % len(self.slots)
        torch.cuda.current_stream().wait_event(self.copied[i])
        self._attach(unit, self.slots[i])

    def release(self, unit):
        i = self.next_run % len(self.slots)
        self.freed[i] = torch.cuda.Event()
        self.freed[i].record(torch.cuda.current_stream())
        self._attach(unit, self.idle)
        self.next_run += 1
        self._copy_next()
