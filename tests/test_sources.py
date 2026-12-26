import json

import pytest
import requests

from reference_audio.sources.bilibili import _api_playinfo, select_best_audio


class _FakeResponse:
    def __init__(self, chunks, *, status_code=200, headers=None, fail_after=None):
        self._chunks = chunks
        self.status_code = status_code
        self.headers = headers or {}
        self._fail_after = fail_after

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def raise_for_status(self):
        if self.status_code >= 400:
            import requests
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def iter_content(self, chunk_size):
        import requests
        for index, chunk in enumerate(self._chunks):
            if self._fail_after is not None and index == self._fail_after:
                raise requests.exceptions.ChunkedEncodingError("connection interrupted")
            yield chunk


class _FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def get(self, url, **kwargs):
        self.calls.append((url, kwargs))
        return self.responses.pop(0)


def _api_response(data=None, status=200):
    response = requests.Response()
    response.status_code = status
    response._content = json.dumps({"code": 0, "data": data}).encode()
    return response


def test_view_412_uses_pagelist_cid_and_part_for_dash():
    session = _FakeSession([
        _api_response(status=412),
        _api_response([{"cid": 12345, "part": "Radio"}, {"cid": 67890}]),
        _api_response({"dash": {"audio": [{"baseUrl": "https://cdn/audio"}]}}),
    ])
    bvid = "BV1hCNuzkEQi"
    payload, title = _api_playinfo(session, bvid)
    assert title == "Radio"
    assert select_best_audio(payload) == "https://cdn/audio"
    assert session.calls[1][0].endswith("/x/player/pagelist")
    assert session.calls[1][1]["params"] == {"bvid": bvid}
    url, options = session.calls[2]
    assert url.endswith("/x/player/playurl")
    assert options["params"] == {"bvid": bvid, "cid": 12345, "fnval": 16}


def test_pagelist_without_cid_stops_before_playurl():
    session = _FakeSession([_api_response(status=412), _api_response([])])
    with pytest.raises(RuntimeError, match="cid"):
        _api_playinfo(session, "BV1hCNuzkEQi")
    assert len(session.calls) == 2


def test_playurl_412_reuses_known_cid_once():
    session = _FakeSession([
        _api_response({"cid": 987, "title": "Title"}),
        _api_response(status=412),
        _api_response({"dash": {}}),
    ])
    _, title = _api_playinfo(session, "BV1hCNuzkEQi")
    assert title == "Title"
    assert session.calls[1][1]["params"]["fourk"] == 1
    assert session.calls[2][1]["params"] == {"bvid": "BV1hCNuzkEQi", "cid": 987, "fnval": 16}


def test_bilibili_audio_download_resumes_partial_file(tmp_path):
    from reference_audio.sources.resumable import download_resumable

    first = _FakeResponse(
        [b"abc", b"def"],
        headers={"Content-Length": "9"},
        fail_after=1,
    )
    second = _FakeResponse(
        [b"def", b"ghi"],
        status_code=206,
        headers={"Content-Length": "6", "Content-Range": "bytes 3-8/9"},
    )
    session = _FakeSession([first, second])
    target = tmp_path / "audio.m4a"

    result = download_resumable(
        session, "https://audio.example/file", "https://www.bilibili.com/", target,
        user_agent="ua", retry_delay=0,
    )

    assert result == target
    assert target.read_bytes() == b"abcdefghi"
    assert not target.with_suffix(target.suffix + ".part").exists()
    assert "Range" not in session.calls[0][1]["headers"]
    assert session.calls[1][1]["headers"]["Range"] == "bytes=3-"


def test_bilibili_audio_download_restarts_when_server_ignores_range(tmp_path):
    from reference_audio.sources.resumable import download_resumable

    first = _FakeResponse(
        [b"abc", b"def"],
        headers={"Content-Length": "6"},
        fail_after=1,
    )
    second = _FakeResponse(
        [b"ABC", b"DEF"],
        status_code=200,
        headers={"Content-Length": "6"},
    )
    session = _FakeSession([first, second])
    target = tmp_path / "audio.m4a"

    download_resumable(
        session, "https://audio.example/file", "https://www.bilibili.com/", target,
        user_agent="ua", retry_delay=0,
    )

    assert target.read_bytes() == b"ABCDEF"
    assert session.calls[1][1]["headers"]["Range"] == "bytes=3-"


def test_bilibili_audio_download_prints_progress(tmp_path, capsys):
    from reference_audio.sources.resumable import download_resumable

    response = _FakeResponse([b"abc", b"def"], headers={"Content-Length": "6"})
    session = _FakeSession([response])

    download_resumable(
        session, "https://audio.example/file", "https://www.bilibili.com/",
        tmp_path / "audio.m4a", user_agent="ua", retry_delay=0,
    )

    output = capsys.readouterr().out
    assert "[download]" in output
    assert "100.0%" in output


def test_select_best_audio_urls_includes_base_and_backups_without_duplicates():
    from reference_audio.sources.bilibili import select_best_audio_urls

    playinfo = {
        "data": {
            "dash": {
                "audio": [
                    {
                        "bandwidth": 192000,
                        "baseUrl": "https://cdn-a/audio",
                        "backupUrl": [
                            "https://cdn-b/audio",
                            "https://cdn-a/audio",
                            "https://cdn-c/audio",
                        ],
                    },
                    {"bandwidth": 128000, "baseUrl": "https://low/audio"},
                ]
            }
        }
    }

    assert select_best_audio_urls(playinfo) == [
        "https://cdn-a/audio",
        "https://cdn-b/audio",
        "https://cdn-c/audio",
    ]


def test_segmented_download_keeps_progress_and_switches_cdn(monkeypatch, tmp_path):
    from reference_audio.sources import download

    payload = b"abcdefghijkl"
    calls = []
    attempts = {("https://cdn-a/audio", "bytes=0-5"): 0}

    class Response(_FakeResponse):
        pass

    class RangeSession:
        headers = {}
        cookies = {}
        proxies = {}

        def close(self):
            pass

        def get(self, url, **kwargs):
            byte_range = kwargs["headers"]["Range"]
            calls.append((url, byte_range))
            start_end = byte_range.removeprefix("bytes=").split("-")
            start, end = map(int, start_end)
            body = payload[start:end + 1]
            key = (url, byte_range)
            if key == ("https://cdn-a/audio", "bytes=0-5") and attempts[key] == 0:
                attempts[key] += 1
                return Response([body[:3], body[3:]], status_code=206, fail_after=1)
            return Response([body], status_code=206)

    monkeypatch.setattr(
        download,
        "_probe_candidates",
        lambda *args, **kwargs: (["https://cdn-a/audio", "https://cdn-b/audio"], len(payload), True),
    )
    monkeypatch.setattr(download, "_new_session", lambda base: RangeSession())

    target = tmp_path / "audio.m4a"
    result = download.download_fast(
        _FakeSession([]),
        ["https://cdn-a/audio", "https://cdn-b/audio"],
        "https://www.bilibili.com/",
        target,
        user_agent="ua",
        segment_size=6,
        workers=1,
        max_stalls=1,
        retry_delay=0,
    )

    assert result == target
    assert target.read_bytes() == payload
    assert ("https://cdn-b/audio", "bytes=3-5") in calls


def test_segmented_download_does_not_consume_stall_budget_when_bytes_advance(monkeypatch, tmp_path):
    from reference_audio.sources import download

    payload = b"abcdefgh"
    responses = [
        _FakeResponse([b"ab", b"cd"], status_code=206, fail_after=1),
        _FakeResponse([b"cd", b"ef"], status_code=206, fail_after=1),
        _FakeResponse([b"efgh"], status_code=206),
    ]

    class RangeSession:
        headers = {}
        cookies = {}
        proxies = {}

        def close(self):
            pass

        def get(self, url, **kwargs):
            return responses.pop(0)

    monkeypatch.setattr(
        download,
        "_probe_candidates",
        lambda *args, **kwargs: (["https://cdn-a/audio"], len(payload), True),
    )
    monkeypatch.setattr(download, "_new_session", lambda base: RangeSession())

    target = tmp_path / "audio.m4a"
    download.download_fast(
        _FakeSession([]), ["https://cdn-a/audio"], "https://www.bilibili.com/", target,
        user_agent="ua", segment_size=len(payload), workers=1, max_stalls=1, retry_delay=0,
    )

    assert target.read_bytes() == payload
