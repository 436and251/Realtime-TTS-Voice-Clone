from reference_audio.sources.bilibili import (
    extract_bvid,
    extract_playinfo,
    select_best_audio,
)
from reference_audio.sources.router import is_bilibili_url


def test_bilibili_url_detection_accepts_video_and_short_links():
    assert is_bilibili_url("https://www.bilibili.com/video/BV1hCNuzkEQi/")
    assert is_bilibili_url("https://b23.tv/abc123")
    assert not is_bilibili_url("https://www.youtube.com/watch?v=abc")


def test_extract_bvid_from_standard_url():
    assert extract_bvid("https://www.bilibili.com/video/BV1hCNuzkEQi/") == "BV1hCNuzkEQi"


def test_extract_playinfo_reads_embedded_json():
    html = '''
    <html><script>
    window.__playinfo__={"code":0,"data":{"dash":{"audio":[{"bandwidth":64000,"baseUrl":"https://a/low"},{"bandwidth":192000,"base_url":"https://a/high"}]}}};
    </script></html>
    '''
    playinfo = extract_playinfo(html)
    assert playinfo["code"] == 0
    assert playinfo["data"]["dash"]["audio"][1]["bandwidth"] == 192000


def test_select_best_audio_prefers_highest_bandwidth_and_url_aliases():
    playinfo = {
        "data": {
            "dash": {
                "audio": [
                    {"bandwidth": 128000, "baseUrl": "https://a/128"},
                    {"bandwidth": 192000, "base_url": "https://a/192"},
                ]
            }
        }
    }
    assert select_best_audio(playinfo) == "https://a/192"


def test_extract_playinfo_allows_whitespace_around_assignment():
    html = '<script>window.__playinfo__ = {"code":0,"data":{"dash":{"audio":[]}}};</script>'
    assert extract_playinfo(html)["code"] == 0


def test_router_sends_bilibili_to_native_backend(monkeypatch, tmp_path):
    from reference_audio.models import AcquiredSource
    from reference_audio.sources import router

    expected = AcquiredSource("a.m4a", "title", "id", "source")
    monkeypatch.setattr(router, "acquire_bilibili", lambda url, temp: expected)
    monkeypatch.setattr(router, "acquire_ytdlp", lambda url, temp: (_ for _ in ()).throw(AssertionError()))
    assert router.acquire_source("https://www.bilibili.com/video/BV1hCNuzkEQi/", tmp_path) == expected


def test_router_sends_generic_url_to_ytdlp(monkeypatch, tmp_path):
    from reference_audio.models import AcquiredSource
    from reference_audio.sources import router

    expected = AcquiredSource("a.webm", "title", "id", "source")
    monkeypatch.setattr(router, "acquire_ytdlp", lambda url, temp: expected)
    assert router.acquire_source("https://www.youtube.com/watch?v=abc", tmp_path) == expected
