import asyncio
import struct
import threading

import pytest

from voice_service import cpu_affinity as affinity


def test_choose_one_allowed_logical_cpu_per_fast_core():
    cores = [(9, 0b11), (9, 0b1100), (2, 0b10000), (0, 0b100000)]
    assert affinity.performance_mask(cores, 0b111110, 2) == 0b110
    assert affinity.performance_mask(cores, 0b111100, 2) == 0
    assert affinity.performance_mask(cores, 0b111111, 3) == 0
    assert affinity.performance_mask([(0, 1), (0, 2)], 3, 2) == 0


class Windows:
    def __init__(self):
        self.masks = {11: 31, 12: 31}
        self.cpus = [(1, 3), (1, 12), (0, 16)]
        self.closed = []

    def topology(self):
        return self.cpus, 31

    def threads(self, count):
        return [11, 12]

    def open_thread(self, tid):
        return tid

    def current_mask(self, handle):
        return self.masks[handle]

    def set_mask(self, handle, mask):
        old = self.masks[handle]
        self.masks[handle] = mask
        return old

    def close(self, handle):
        self.closed.append(handle)


def test_thread_masks_restored_on_cleanup():
    win = Windows()
    lease = affinity.bind(win, 2)
    assert lease.cpus == [0, 2]
    assert win.masks == {11: 5, 12: 5}
    lease.close()
    lease.close()
    assert win.masks == {11: 31, 12: 31}
    assert sorted(win.closed) == [11, 12]


def test_partial_binding_failure_rolls_back():
    win = Windows()
    original = win.set_mask

    def fail(tid, mask):
        if tid == 12:
            raise OSError("not allowed")
        return original(tid, mask)

    win.set_mask = fail
    with pytest.raises(OSError):
        affinity.bind(win, 2)
    assert win.masks == {11: 31, 12: 31}
    assert sorted(win.closed) == [11, 12]


def test_wrong_team_size_keeps_default_schedule():
    win = Windows()
    win.threads = lambda n: [11]
    assert affinity.bind(win, 2) is None
    assert not win.closed


def test_unavailable_runtime_falls_back(monkeypatch):
    def unsupported():
        raise OSError("unsupported")

    monkeypatch.setattr(affinity, "Windows", unsupported)
    assert affinity.activate(8) is None


def test_topology_records_and_corrupt_input():
    def core(efficiency, mask):
        return struct.pack("<IIxB20xHQ8x", 0, 48, efficiency, 1, mask)

    data = core(1, 3) + core(0, 4)
    assert affinity.parse_cores(data) == [(1, 3), (0, 4)]
    for invalid in (data[:-1], core(0, 0), bytes(48)):
        with pytest.raises(ValueError):
            affinity.parse_cores(invalid)


def test_never_broaden_an_existing_thread_restriction():
    win = Windows()
    win.masks[11] = 1
    win.set_mask = lambda *args: pytest.fail("A restricted thread must not be changed")
    with pytest.raises(OSError):
        affinity.bind(win, 2)
    assert win.closed == [11]


@pytest.mark.parametrize("cancel", [True, False])
def test_engine_releases_affinity_on_worker_even_during_startup(tmp_path, cancel):
    from voice_service.engine import running_engine
    from conftest import ToneBackend

    ready = threading.Event()
    resume = threading.Event()
    workers = []

    def factory():
        workers.append(threading.get_ident())
        ready.set()
        resume.wait(timeout=3)
        backend = ToneBackend()
        backend.close = lambda: workers.append(threading.get_ident())
        return backend

    async def serve():
        async with running_engine(factory, tmp_path, 1, 1):
            pass

    async def exercise():
        task = asyncio.create_task(serve())
        assert await asyncio.to_thread(ready.wait, 2)
        if cancel:
            task.cancel()
        resume.set()
        if cancel:
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            await task
        assert len(workers) == 2 and workers[0] == workers[1] != threading.get_ident()

    asyncio.run(exercise())
