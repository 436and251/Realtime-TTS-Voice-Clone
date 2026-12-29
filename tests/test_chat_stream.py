"""Offline tests for streaming assistant text across the HTTP and voice boundaries."""

import asyncio
import json

import httpx
import pytest

from test_desktop import devices
from test_voice_client import sockets, run, until
from voice_client import VoiceClient


def chunk(**delta):
    payload = {"choices": [{"index": 0, "delta": delta}]}
    return ("data: " + json.dumps(payload, ensure_ascii=False) + "\r\n\r\n").encode()


class Body(httpx.AsyncByteStream):
    def __init__(self, *packets, stall=False):
        self.packets = packets
        self.stall = stall
        self.closed = False

    async def __aiter__(self):
        for data in self.packets:
            yield data
        if self.stall:
            await asyncio.Event().wait()

    async def aclose(self):
        self.closed = True


def client_for(body, status=200):
    def respond(request):
        return httpx.Response(status, stream=body, headers={"content-type": "text/event-stream"})

    return httpx.AsyncClient(transport=httpx.MockTransport(respond))


def test_only_visible_text_across_utf8_chunks_reasoning_and_tools():
    from chat_stream import ChatStream

    data = b"".join([
        b": ping\r\n\r\n", chunk(role="assistant", content=None),
        chunk(reasoning_content="hidden."), chunk(tool_calls=[{"function": {"arguments": "abc"}}]),
        chunk(content="<th"), chunk(content="ink>private"), chunk(content=".</thi"),
        chunk(content="nk>你"), chunk(content="好。"), chunk(content=" "), chunk(content="hi"),
        b'data: {"choices":[]}\n\ndata: [DONE]\n\n', chunk(content="late"),
    ])
    body = Body(*(bytes([byte]) for byte in data))

    async def exercise():
        async with client_for(body) as http:
            source = ChatStream(http, "small", "test")
            assert [text async for text in source] == ["你", "好。", " ", "hi"]
            assert source.ttft_ms is not None and body.closed

    run(exercise())


def test_cli_passes_first_visible_text_latency_and_closes_without_done(sockets, devices, capsys):
    from chat import speak_reply

    async def exercise():
        body = Body(chunk(reasoning="hidden"), chunk(content="你好。"), b"data: [DONE]\n\n", stall=True)
        async with client_for(body) as http, VoiceClient() as voice:
            task = asyncio.create_task(speak_reply(http, voice, "small", "hello", metrics=True))
            await until(lambda: sockets and any(m["type"] == "end" for m in sockets[0].sent))
            ws = sockets[0]
            assert ws.sent[1] == {"type": "delta", "text": "你好。"}
            ws.events.put_nowait('{"type":"start","sample_rate":16000}')
            ws.events.put_nowait('{"type":"done"}')
            report = await task
            assert body.closed
            assert report["ttft_ms"] >= 0
            output = capsys.readouterr()
            assert output.out.strip() == "你好。"
            assert json.loads(output.err)["ttft_ms"] == report["ttft_ms"]

    run(exercise())


def test_cli_stdout_ends_before_metrics_and_secrets_stay_in_http_header(sockets, devices, monkeypatch):
    import sys
    import chat

    writes = []
    requests = []
    original = httpx.AsyncClient

    def respond(request):
        requests.append(request)
        return httpx.Response(200, stream=Body(chunk(content="ok"), b"data: [DONE]\n\n"),
                              headers={"content-type": "text/event-stream"})

    def record(*args, **kwargs):
        writes.append((kwargs.get("file", sys.stdout), str(args[0]) if args else ""))

    async def exercise():
        monkeypatch.setattr(chat, "print", record, raising=False)
        monkeypatch.setattr(sys, "argv", ["chat.py", "--model", "small", "--metrics", "ask"])
        monkeypatch.setenv("VOICE_LLM_API_KEY", "private-key")
        monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: original(
            transport=httpx.MockTransport(respond), **kwargs))
        task = asyncio.create_task(chat.main())
        await until(lambda: sockets and len(sockets[0].sent) == 3)
        ws = sockets[0]
        ws.events.put_nowait('{"type":"start","sample_rate":16000}')
        ws.events.put_nowait('{"type":"done"}')
        await task
        assert requests[0].headers["authorization"] == "Bearer private-key"
        assert "private-key" not in str(ws.sent) + str(writes)
        assert writes[0] == (sys.stdout, "ok")
        assert writes[1] == (sys.stdout, "")
        assert writes[2][0] is sys.stderr

    run(exercise())


def test_partial_non_tag_characters_are_not_lost():
    from chat_stream import ChatStream

    async def exercise():
        async with client_for(Body(chunk(content="test <"), b"data: [DONE]\n\n")) as http:
            assert "".join([s async for s in ChatStream(http, "small", "input")]) == "test <"

    run(exercise())


def test_request_enables_stream_and_preserves_model_path_and_user_input():
    from chat_stream import ChatStream

    async def exercise():
        seen = []
        def respond(request):
            seen.append(request)
            return httpx.Response(200, stream=Body(
                b'data: {"choices":\ndata: [{"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\n'
            ), headers={"content-type": "text/event-stream; charset=utf-8"})
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
            source = ChatStream(http, "org/model", "你好", base_url="https://example.org/api/v1/", api_key="test")
            assert [text async for text in source] == ["ok"]
        request, = seen
        assert request.method == "POST" and str(request.url) == "https://example.org/api/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer test"
        payload = json.loads(request.content)
        assert payload["model"] == "org/model" and payload["stream"] is True
        assert payload["messages"][-1] == {"role": "user", "content": "你好"}

    run(exercise())


@pytest.mark.parametrize("status,data", [
    (401, b"secret"), (200, b"data: {bad json}\n\n"),
    (200, b'data: {"error":{"message":"secret"}}\n\n'),
    (200, chunk(content="partial")), (200, chunk(content=["secret"])),
    (200, b'data: {"choices":[{"delta":{"content":"secret"},"finish_reason":"length"}]}\n\n'),
])
def test_upstream_errors_are_redacted_and_never_reported_as_success(status, data):
    from chat_stream import ChatStream

    async def exercise():
        body = Body(data)
        async with client_for(body, status) as http:
            with pytest.raises(RuntimeError) as error:
                async for _ in ChatStream(http, "small", "secret", api_key="secret"):
                    pass
            assert "secret" not in str(error.value) and body.closed

    run(exercise())


@pytest.mark.parametrize("cause", ["replace", "interrupt", "reject"])
def test_voice_client_stops_http_stream_before_model_finishes(sockets, devices, cause):
    from chat_stream import ChatStream

    async def exercise():
        body = Body(chunk(content="first."), stall=True)
        async with client_for(body) as http, VoiceClient() as voice:
            task = asyncio.create_task(voice.play(ChatStream(http, "small", "hello")))
            await until(lambda: sockets and len(sockets[0].sent) == 2)
            ws = sockets[0]
            assert ws.sent[1] == {"type": "delta", "text": "first."}
            assert not body.closed
            if cause == "reject":
                ws.events.put_nowait('{"type":"start","sample_rate":16000}')
                ws.events.put_nowait('{"type":"segment","gate":"rejected"}')
                ws.events.put_nowait('{"type":"done"}')
                await task
            else:
                if cause == "replace":
                    await voice.replace()
                else:
                    await voice.interrupt()
                with pytest.raises(asyncio.CancelledError):
                    await task
            assert body.closed

    run(exercise())
