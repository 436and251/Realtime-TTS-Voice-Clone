"""Transport failures must release inference capacity even without a client response."""
import asyncio

import pytest

from conftest import ToneBackend
from voice_service.api import create_app


def test_cancel_and_failed_pcm_send_do_not_reply_twice(tmp_path, caplog):
    async def exercise():
        app = create_app(ToneBackend, tmp_path)
        incoming = asyncio.Queue()
        incoming.put_nowait({"type": "websocket.connect"})
        for msg in ['{"type":"start"}', '{"type":"delta","text":"Hello!"}', '{"type":"flush"}']:
            incoming.put_nowait({"type": "websocket.receive", "text": msg})
        dropped = False

        async def send(frame):
            nonlocal dropped
            assert not dropped
            if "bytes" in frame:
                dropped = True
                incoming.put_nowait({"type": "websocket.receive", "text": '{"type":"cancel"}'})
                raise OSError("peer already closed")

        scope = dict(type="websocket", path="/v1/dialogue", headers=[(b"host", b"localhost")],
                     query_string=b"", scheme="ws")
        async with app.router.lifespan_context(app):
            await asyncio.wait_for(app(scope, incoming.get, send), 2)
            assert app.state.engine.pending == 0 and dropped
            assert not [r for r in caplog.records if r.levelname == "ERROR"]

    asyncio.run(exercise())


@pytest.mark.parametrize("queued", [True, False])
def test_http_disconnect_releases_admission(tmp_path, queued):
    async def exercise():
        backend = ToneBackend()
        app = create_app(lambda: backend, tmp_path)
        async with app.router.lifespan_context(app):
            engine = app.state.engine
            if queued:
                await engine.lock.acquire()
            events = asyncio.Queue()
            events.put_nowait({"type": "http.request", "body": b'{"input":"wait"}'})
            scope = dict(type="http", method="POST", path="/v1/audio/speech",
                         headers=[(b"host", b"localhost"), (b"content-type", b"application/json")],
                         query_string=b"", http_version="1.1", scheme="http")
            task = asyncio.create_task(app(scope, events.get, asyncio.Queue().put))
            try:
                async with asyncio.timeout(2):
                    while not engine.pending or (not queued and not backend.utterances):
                        await asyncio.sleep(0.001)
                events.put_nowait({"type": "http.disconnect"})
                await asyncio.wait({task}, timeout=0.5)
                assert engine.pending == 0
                assert backend.utterances == ([] if queued else [("wait", None)])
            finally:
                if queued:
                    engine.lock.release()
                backend.resume.set()
                await asyncio.wait_for(task, 2)
            if not queued:
                assert await asyncio.to_thread(backend.closed.wait, 1)

    asyncio.run(exercise())
