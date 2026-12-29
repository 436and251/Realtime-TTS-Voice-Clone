"""Application history may retain a turn, but should not retain its producers."""

import asyncio
import gc
import weakref

import pytest

from test_desktop import devices
from test_voice_client import run, sockets, until
from voice_client import VoiceClient


class Observer:
    def __call__(self, turn, event):
        pass


@pytest.mark.parametrize("result", ["done", "cancel", "error"])
def test_saved_turn_releases_per_turn_callbacks_and_player(sockets, devices, result):
    async def exercise():
        observer = Observer()
        ref = weakref.ref(observer)
        async with VoiceClient() as client:
            speaker = weakref.ref(client._speaker)
            turn = await client.start(on_cancel=observer, on_state=observer)
            del observer
            await until(lambda: sockets)
            socket = sockets[0]
            socket.events.put_nowait('{"type":"start","sample_rate":16000}')
            if result == "done":
                socket.events.put_nowait('{"type":"done"}')
                await turn.finish()
            elif result == "cancel":
                await turn.interrupt()
            else:
                socket.events.put_nowait('{"type":"error","message":"busy"}')
                with pytest.raises(RuntimeError):
                    await turn.wait()
            await asyncio.sleep(0)
            gc.collect()
            assert ref() is None
        del client
        await asyncio.sleep(0)
        gc.collect()
        assert speaker() is None
        if result == "done":
            assert await turn.wait() is None
        await turn.close()

    run(exercise())


def test_closed_client_releases_last_session_and_default_callbacks(sockets, devices):
    async def exercise():
        observer = Observer()
        callback = weakref.ref(observer)
        client = VoiceClient(on_state=observer, on_cancel=observer)
        del observer
        turn = await client.start()
        ref = weakref.ref(turn)
        await until(lambda: sockets)
        await client.close()
        del turn
        await asyncio.sleep(0)
        gc.collect()
        assert ref() is None and callback() is None
        assert client.current is None

    run(exercise())
