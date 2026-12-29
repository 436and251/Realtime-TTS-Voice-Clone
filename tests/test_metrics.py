"""Optional dialogue timing must preserve PCM, cancellation and client playback."""

import asyncio
import json

import pytest

import desktop
from test_desktop import Socket, devices, tokens
from test_dialogue import URL, segment


def start(ws):
    ws.send_json({"type": "start", "strategy": "realtime", "metrics": True})
    event = ws.receive_json()
    assert event["type"] == "start"
    return event["trace_id"]


def test_server_times_real_chunks_and_keeps_wire_audio_identical(service):
    client, _ = service
    with client.websocket_connect(URL) as ws:
        start(ws)
        ws.send_json({"type": "delta", "text": "你好。再见。"})
        ws.send_json({"type": "end"})
        segment(ws, 0)
        segment(ws, 1)
        done = ws.receive_json()
        assert done["type"] == "done"
        report = done["metrics"]
        assert report["device"] == "cpu" and report["steps"] == 6
        assert report["segments"] == 2
        assert 0 <= report["first_segment_ms"] <= report["first_inference_ms"]
        assert report["first_inference_ms"] <= report["first_generated_ms"] <= report["first_send_ms"]
        assert report["queue_ms"] >= 0
        assert report["generated_ms"] == 0.5
        assert report["rtf"] == pytest.approx(report["generation_ms"] / .5, abs=.003)
        assert "你好" not in json.dumps(report, ensure_ascii=False)


@pytest.mark.parametrize("terminal", ["end", "cancel"])
def test_no_text_no_invented_latency_or_rtf(service, terminal):
    client, _ = service
    with client.websocket_connect(URL) as ws:
        start(ws)
        ws.send_json({"type": "delta", "text": "  "})
        ws.send_json({"type": terminal})
        result = ws.receive_json()
        assert result["type"] == ("done" if terminal == "end" else "cancelled")
        report = result["metrics"]
        assert report["rtf"] is report["first_generated_ms"] is report["first_segment_ms"] is None
        assert report["segments"] == 0


def test_cancel_reports_worker_release_after_native_call(service, caplog):
    import logging

    caplog.set_level(logging.INFO, logger="uvicorn.error")
    client, backend = service
    with client.websocket_connect(URL) as ws:
        trace_id = start(ws)
        ws.send_json({"type": "delta", "text": "wait"})
        ws.send_json({"type": "flush"})
        assert ws.receive_json()["type"] == "segment"
        ws.receive_bytes()
        ws.send_json({"type": "cancel"})
        event = ws.receive_json()
        assert event["type"] == "cancelled"
        assert event["metrics"]["trace_id"] == trace_id
        backend.resume.set()
        assert backend.closed.wait(2)
    # A second job on the same worker waits behind cleanup.
    with client.websocket_connect(URL) as ws:
        start(ws)
        ws.send_json({"type": "delta", "text": "Hi."})
        ws.send_json({"type": "end"})
        segment(ws, 0)
        assert ws.receive_json()["type"] == "done"
    assert any(trace_id in line and "cancel_release_ms" in line for line in caplog.messages)


def test_worker_timing_excludes_wait_between_pulls(monkeypatch):
    from voice_service import metrics

    now = 1.0
    monkeypatch.setattr(metrics, "perf_counter", lambda: now)
    trace = metrics.GenerationMetrics(1000, "cuda:0", 6)
    trace.text()
    now += .1
    trace.segment()

    def source():
        nonlocal now
        now += .05
        yield bytes(100)
        now += .025
        yield bytes(50)

    chunks = trace.measure(source(), now)
    now += .02
    next(chunks)
    now += 5
    list(chunks)
    result = trace.report()
    assert result["generation_ms"] == 75
    assert result["rtf"] == .5
    assert result["queue_ms"] == 20
    assert result["first_generated_ms"] == 170


@pytest.mark.parametrize("value", [-1, float("inf"), float("nan")])
def test_invalid_upstream_timing_is_rejected_before_connect(value):
    with pytest.raises(ValueError, match="ttft_ms"):
        desktop.Speaker().play(tokens(), metrics=True, ttft_ms=value)


def test_invalid_metrics_switch_does_not_start_inference(service):
    client, backend = service
    with client.websocket_connect(URL) as ws:
        ws.send_json({"type": "start", "metrics": "false"})
        assert ws.receive_json()["type"] == "error"
    assert backend.utterances == []


def test_metrics_stay_local_and_reset_between_turns(devices, monkeypatch):
    async def exercise():
        sockets = [Socket(), Socket()]
        connections = iter(sockets)
        monkeypatch.setattr(desktop, "connect", lambda url: next(connections))
        async with desktop.Speaker() as speaker:
            for index, ws in enumerate(sockets):
                ws.events.put_nowait('{"type":"start","sample_rate":16000}')
                ws.events.put_nowait(bytes(320))
                ws.events.put_nowait('{"type":"done"}')
                opts = {} if index else {"metrics": True, "ttft_ms": 71.5}
                task = speaker.play(tokens(), **opts)
                while not task.done() and (not devices or not devices[0].started):
                    await asyncio.sleep(0)
                if not task.done():
                    devices[0].read(320)
                result = await task
                if not index:
                    assert result["ttft_ms"] == 71.5 and result["steps"] == 6
                    assert result["strategy"] == "auto" and result["first_signal_ms"] is None
                    assert "ttft_ms" not in ws.sent[0]
                else:
                    assert result is None
                    assert ws.sent[0] == {"type": "start"}
                    assert speaker.idle_player.metrics is None

    asyncio.run(asyncio.wait_for(exercise(), 2))


def test_cli_metrics_json_on_stderr_without_text(monkeypatch, devices, capsys):
    import sys
    from io import BytesIO
    from types import SimpleNamespace

    ws = Socket()
    monkeypatch.setattr(desktop, "connect", lambda url: ws)
    monkeypatch.setattr(sys, "argv", ["desktop.py", "--stdin", "--metrics"])
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(buffer=BytesIO(b"private")))
    ws.events.put_nowait('{"type":"start","sample_rate":16000,"trace_id":"abc"}')
    ws.events.put_nowait('{"type":"segment","index":0,"gate":"rejected"}')
    ws.events.put_nowait('{"type":"done"}')
    asyncio.run(desktop.console())
    err = capsys.readouterr().err
    assert "private" not in err
    report = json.loads(err)
    assert report["trace_id"] == "abc" and report["gate_rejected"]
    assert report["ttft_ms"] is None


def test_client_tracks_underrun_and_ignores_final_padding(devices, monkeypatch):
    async def exercise():
        ws = Socket()
        monkeypatch.setattr(desktop, "connect", lambda url: ws)
        ws.events.put_nowait('{"type":"start","sample_rate":16000}')
        ws.events.put_nowait('{"type":"segment","index":0}')
        ws.events.put_nowait(bytes(320))
        speaker = desktop.Speaker()
        task = speaker.play(tokens(), metrics=True)
        while not devices or not devices[0].started:
            await asyncio.sleep(0)
        device = devices[0]
        assert device.read(640) == bytes(640)
        device.read(320)
        ws.events.put_nowait(b"\x00\x80" + bytes(320))
        ws.events.put_nowait('{"type":"segment","index":1}')
        ws.events.put_nowait(b"\x00\x40")
        ws.events.put_nowait('{"type":"done","metrics":{"device":"cpu"}}')
        while not speaker.current.done() and not ws.events.empty():
            await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert device.read(640)[:2] == b"\x00\x80"
        report = await task
        assert ws.sent[0]["metrics"] is True
        assert report["server"] == {"device": "cpu"}
        assert report["outcome"] == "done"
        assert report["underruns"] == 1 and report["underrun_ms"] == 20
        assert report["played_ms"] == 20.125
        assert report["max_gap_ms"] == 10
        assert report["first_packet_ms"] <= report["first_playback_ms"] <= report["first_signal_ms"]
        assert report["peak_buffer_ms"] >= 10

    asyncio.run(asyncio.wait_for(exercise(), 2))


@pytest.mark.parametrize("interrupt", [True, False])
def test_partial_report_on_interrupt_or_failure(devices, monkeypatch, interrupt):
    async def exercise():
        ws = Socket()
        monkeypatch.setattr(desktop, "connect", lambda url: ws)
        ws.events.put_nowait('{"type":"start","sample_rate":16000}')
        ws.events.put_nowait(bytes(320))
        speaker = desktop.Speaker()
        reports = []
        task = speaker.play(tokens(), on_metrics=reports.append)
        while not devices and not task.done():
            await asyncio.sleep(0)
        if interrupt:
            speaker.interrupt()
        else:
            ws.events.put_nowait('{"type":"error","message":"failed"}')
        with pytest.raises(asyncio.CancelledError if interrupt else RuntimeError):
            await task
        report, = reports
        assert report["outcome"] == ("interrupted" if interrupt else "failed")
        assert report["first_signal_ms"] is None
        assert (report["interrupt_ms"] is not None) == interrupt
        assert report["server"] is None

    asyncio.run(asyncio.wait_for(exercise(), 2))
