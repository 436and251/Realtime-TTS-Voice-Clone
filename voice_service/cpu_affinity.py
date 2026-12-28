"""Optional Windows affinity for the inference thread and its PyTorch OpenMP team."""

import ctypes as ct
from contextlib import ExitStack
import logging
from pathlib import Path
import platform
import struct
import sys
import threading

log = logging.getLogger(__name__)


def performance_mask(cores, allowed, count):
    classes = {efficiency for efficiency, _ in cores}
    if len(classes) < 2:
        return 0
    fastest = max(classes)
    mask = 0
    for efficiency, siblings in cores:
        if efficiency == fastest:
            available = siblings & allowed
            mask |= available & -available  # Lowest allowed logical CPU on this core.
    # Never silently change the thread count or oversubscribe fast cores.
    return mask if mask.bit_count() >= count else 0


class Windows:
    """Win64, single processor group, Intel OpenMP bundled with CPU PyTorch."""

    def __init__(self):
        if sys.platform != "win32" or ct.sizeof(ct.c_void_p) != 8 or platform.machine() != "AMD64":
            raise OSError("Requires x64 Windows")
        self.kernel = ct.WinDLL("kernel32", use_last_error=True)
        if self.kernel.GetActiveProcessorGroupCount() != 1:
            raise OSError("Multiple CPU groups")
        self.kernel.OpenThread.restype = ct.c_void_p
        self.kernel.SetThreadAffinityMask.restype = ct.c_size_t
        self.kernel.GetModuleHandleW.restype = ct.c_void_p

    def topology(self):
        size = ct.c_ulong()
        query = self.kernel.GetLogicalProcessorInformationEx
        query(0, None, ct.byref(size))  # RelationProcessorCore
        data = ct.create_string_buffer(size.value)
        if not query(0, data, ct.byref(size)):
            raise ct.WinError(ct.get_last_error())
        allowed, system = ct.c_size_t(), ct.c_size_t()
        if not self.kernel.GetProcessAffinityMask(
            ct.c_void_p(-1), ct.byref(allowed), ct.byref(system)
        ):
            raise ct.WinError(ct.get_last_error())
        return parse_cores(data.raw), allowed.value

    def threads(self, count):
        import torch

        # Reuse only the already loaded runtime. A separate OpenMP pool would
        # set masks on unrelated threads and leave the inference team unchanged.
        path = str(Path(torch.__file__).parent / "lib" / "libiomp5md.dll")
        handle = self.kernel.GetModuleHandleW(ct.c_wchar_p(path))
        if not handle:
            raise OSError("PyTorch Intel OpenMP runtime not loaded")
        runtime = ct.CDLL(path, handle=handle)
        if runtime.omp_get_max_threads() != count:
            raise OSError("OpenMP thread count mismatch")
        ids = []
        callback = ct.CFUNCTYPE(None, ct.POINTER(ct.c_int), ct.POINTER(ct.c_int))

        @callback
        def record(global_id, local_id):
            ids.append(threading.get_native_id())

        # Intel's fork entry invokes a synchronous zero-argument parallel region.
        fork = getattr(runtime, "__kmpc_fork_call")
        fork.argtypes = [ct.c_void_p, ct.c_int, callback]
        fork.restype = None
        fork(None, 0, record)
        if threading.get_native_id() not in ids:
            raise OSError("Missing inference thread")
        return ids

    def open_thread(self, tid):
        handle = self.kernel.OpenThread(0x20 | 0x40, False, tid)  # set/query information
        if not handle:
            raise ct.WinError(ct.get_last_error())
        return ct.c_void_p(handle)

    def set_mask(self, handle, mask):
        previous = self.kernel.SetThreadAffinityMask(handle, ct.c_size_t(mask))
        if not previous:
            raise ct.WinError(ct.get_last_error())
        return previous

    def current_mask(self, handle):
        group = ct.create_string_buffer(16)  # Win64 GROUP_AFFINITY
        if not self.kernel.GetThreadGroupAffinity(handle, group):
            raise ct.WinError(ct.get_last_error())
        return struct.unpack_from("<Q", group.raw)[0]

    def close(self, handle):
        self.kernel.CloseHandle(handle)


def parse_cores(data):
    cores = []
    pos = 0
    while pos < len(data):
        # SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX and PROCESSOR_RELATIONSHIP.
        kind, size, efficiency, groups, mask = struct.unpack_from(
            "<IIxB20xHQ", data, pos
        )
        if kind != 0 or groups != 1 or size < 48 or pos + size > len(data) or not mask:
            raise ValueError("Unsupported CPU topology record")
        cores.append((efficiency, mask))
        pos += size
    return cores


class Binding:
    def __init__(self, mask, stack):
        self.cpus = [i for i in range(mask.bit_length()) if mask & (1 << i)]
        self.stack = stack

    def close(self):
        self.stack.close()


def bind(win, count):
    cores, allowed = win.topology()
    mask = performance_mask(cores, allowed, count)
    if not mask:
        return None
    team = win.threads(count)
    if len(set(team)) != count or len(team) != count:
        return None
    with ExitStack() as stack:
        for tid in team:
            handle = win.open_thread(tid)
            stack.callback(win.close, handle)
            if win.current_mask(handle) & mask != mask:
                raise OSError("An existing thread restriction conflicts with performance cores")
            previous = win.set_mask(handle, mask)
            stack.callback(win.set_mask, handle, previous)
        return Binding(mask, stack.pop_all())


def activate(count):
    try:
        lease = bind(Windows(), count)
        if lease is not None:
            return lease
        log.warning("No suitable performance core set, keeping system scheduling")
    except (OSError, AttributeError, ValueError, struct.error):
        log.warning("Cannot select performance cores, keeping system scheduling", exc_info=True)
    return None
