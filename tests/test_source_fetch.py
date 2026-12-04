import sys
import types
from pathlib import Path

import pytest

from scripts import source_fetch as sfm
from scripts import url_ingest


@pytest.mark.parametrize("msg,code", [
    ("ERROR: [youtube] x: Private video. Sign in if you've been granted access", "SOURCE_PRIVATE"),
    ("Video unavailable. This video has been removed by the uploader", "SOURCE_UNAVAILABLE"),
    ("Sign in to confirm your age", "SOURCE_AGE_RESTRICTED"),
    ("boom", "SOURCE_DOWNLOAD_FAILED"),
])
def test_classify(msg, code):
    assert sfm.classify_error(url_ingest.DownloadFailed(msg))[0] == code


@pytest.mark.parametrize("msg,code", [
    ("[rutube] x: Unable to download video JSON: HTTP Error 404: Not Found", "SOURCE_UNAVAILABLE"),
    ("[rutube] x: Unable to download video JSON: HTTP Error 403: Forbidden", "SOURCE_PRIVATE"),
    ("boom", "SOURCE_DOWNLOAD_FAILED"),
])
def test_classify_rutube(msg, code):
    code_got, text = sfm.classify_error(url_ingest.DownloadFailed(msg), "rutube")
    assert code_got == code
    if code != "SOURCE_DOWNLOAD_FAILED":
        assert "Rutube" in text and "YouTube" not in text


def test_youtube_403_still_requeue_code():
    assert sfm.classify_error(url_ingest.DownloadFailed("HTTP Error 403: Forbidden"), "youtube")[0] == "SOURCE_FORBIDDEN"


def _patch(monkeypatch, tmp_path, duration, uploaded):
    f = tmp_path / "dl" / "v.mp4"
    f.parent.mkdir()
    f.write_bytes(b"x" * 10)
    monkeypatch.setattr(url_ingest, "assert_safe_url", lambda u: None)
    monkeypatch.setattr(url_ingest, "probe", lambda *a, **k: {})
    monkeypatch.setattr(url_ingest, "download_video", lambda *a, **k: (str(f), ".mp4"))
    monkeypatch.setattr(sfm, "_duration", lambda p: duration)
    fake = types.ModuleType("scripts.prod_s3_storage")
    fake.upload_file = lambda p, k, content_type=None: uploaded.append((str(p), k))
    monkeypatch.setitem(sys.modules, "scripts.prod_s3_storage", fake)


def test_ok_uploads(monkeypatch, tmp_path):
    up = []
    _patch(monkeypatch, tmp_path, 60.0, up)
    work = tmp_path / "w"; work.mkdir()
    r = sfm.fetch_source({"url": "https://youtu.be/abc", "platform": "youtube", "max_source_sec": 600}, "virality", "in/k.mp4", work)
    assert up == [(str(work / "input.mp4"), "in/k.mp4")] and Path(r["path"]).exists()


def test_too_long_for_plan(monkeypatch, tmp_path):
    _patch(monkeypatch, tmp_path, 4000.0, [])
    work = tmp_path / "w"; work.mkdir()
    with pytest.raises(sfm.SourceFetchError) as e:
        sfm.fetch_source({"url": "https://youtu.be/abc", "platform": "youtube", "max_source_sec": 1800}, "virality", "k", work)
    assert e.value.code == "SOURCE_TOO_LONG" and "66 мин 40 с, максимум — 30 мин" in e.value.message


def test_unsupported(tmp_path):
    with pytest.raises(sfm.SourceFetchError) as e:
        sfm.fetch_source({"url": "ftp://x"}, "virality", "k", tmp_path)
    assert e.value.code == "SOURCE_UNSUPPORTED"


def test_trim_first_minutes_instead_of_refusal(monkeypatch, tmp_path):
    up, seen = [], {}
    _patch(monkeypatch, tmp_path, 3660.0, up)          # downloaded section came out 61 min (keyframe rounding)
    monkeypatch.setattr(url_ingest, "probe", lambda *a, **k: seen.setdefault("probe_cap", k["max_duration_sec"]) and {})
    orig = url_ingest.download_video
    monkeypatch.setattr(url_ingest, "download_video", lambda *a, **k: (seen.setdefault("trim", k.get("trim_sec")), orig(*a, **k))[1])
    durs = iter([3660.0, 3600.0])
    monkeypatch.setattr(sfm, "_duration", lambda p: next(durs))
    monkeypatch.setattr(url_ingest, "trim_file", lambda p, s: seen.setdefault("cut", s) and p)
    work = tmp_path / "w"; work.mkdir()
    sfm.fetch_source({"url": "https://youtu.be/abc", "platform": "youtube", "max_source_sec": 3600, "trim_first_sec": 3600}, "virality", "k", work)
    assert seen["trim"] == 3600 and seen["cut"] == 3600 and seen["probe_cap"] > 3600 and up


def test_trim_never_exceeds_cap(monkeypatch, tmp_path):
    seen = {}
    _patch(monkeypatch, tmp_path, 100.0, [])
    monkeypatch.setattr(url_ingest, "download_video", lambda *a, **k: (seen.setdefault("trim", k.get("trim_sec")), (str(tmp_path / "dl" / "v.mp4"), ".mp4"))[1])
    work = tmp_path / "w"; work.mkdir()
    sfm.fetch_source({"url": "https://youtu.be/abc", "platform": "youtube", "max_source_sec": 3600, "trim_first_sec": 99999}, "virality", "k", work)
    assert seen["trim"] == 3600


def test_youtube_bot_check_is_its_own_code():
    from scripts.source_fetch import classify_error
    exc = Exception("ERROR: [youtube] abc: Sign in to confirm you’re not a bot. This helps protect our community.")
    assert classify_error(exc)[0] == "SOURCE_BOT_CHECK"


def test_segment_start_end(monkeypatch, tmp_path):
    seen, up = {}, []
    _patch(monkeypatch, tmp_path, 600, up)
    monkeypatch.setattr(url_ingest, "probe", lambda *a, **k: {"duration": 10800})
    f = str(tmp_path / "dl" / "v.mp4")
    monkeypatch.setattr(url_ingest, "download_video",
                        lambda *a, **k: (seen.update(trim=k.get("trim_sec"), start=k.get("trim_start")), (f, ".mp4"))[1])
    w = tmp_path / "w"
    w.mkdir()
    sfm.fetch_source({"url": "https://youtu.be/abc", "platform": "youtube", "max_source_sec": 3600,
                      "trim_start_sec": 5400, "trim_end_sec": 6000}, "virality", "k", w)
    assert seen == {"trim": 600, "start": 5400} and up


def test_segment_start_after_end_of_video(monkeypatch, tmp_path):
    monkeypatch.setattr(url_ingest, "assert_safe_url", lambda u: None)
    monkeypatch.setattr(url_ingest, "probe", lambda *a, **k: {"duration": 1000})
    with pytest.raises(sfm.SourceFetchError) as e:
        sfm.fetch_source({"url": "https://youtu.be/abc", "platform": "youtube", "max_source_sec": 600,
                          "trim_start_sec": 2000, "trim_end_sec": 2500}, "virality", "k", tmp_path)
    assert e.value.code == "SOURCE_TRIM_RANGE"


@pytest.mark.parametrize("params,cap,want", [
    ({}, 600, (0, 0)),
    ({"trim_first_sec": 300}, 600, (0, 300)),
    ({"trim_first_sec": 9999}, 600, (0, 600)),
    ({"trim_start_sec": 100, "trim_end_sec": 400}, 600, (100, 300)),
    ({"trim_start_sec": 100, "trim_end_sec": 9000}, 600, (100, 600)),
    ({"trim_start_sec": 100}, 600, (100, 600)),
    ({"trim_start_sec": "x", "trim_end_sec": None}, 600, (0, 0)),
])
def test_trim_request(params, cap, want):
    assert url_ingest.trim_request(params, cap) == want


def test_long_sources_are_1080p_h264_short_keep_1440(monkeypatch):
    from scripts import url_ingest
    assert url_ingest.long_source_overrides(1199).get("max_height") is None
    assert url_ingest.long_source_overrides(1201)["max_height"] == 1080
    monkeypatch.setenv("SONYA_YTDLP_MAX_HEIGHT", "1440")
    assert url_ingest._ytdlp_format_opts(1080)["format"].startswith("bestvideo[vcodec^=avc1][height<=1080]")
    assert "1440" in url_ingest._ytdlp_format_opts(None)["format"]


def test_low_disk_fails_before_download(monkeypatch, tmp_path):
    import pytest
    from scripts import source_fetch
    monkeypatch.setattr(source_fetch.shutil, "disk_usage", lambda p: type("U", (), {"free": 2 << 30})())
    source_fetch._check_free_space(tmp_path, 600)                 # 600 s needs ~1.7 GB: ok
    with pytest.raises(source_fetch.SourceFetchError) as e:
        source_fetch._check_free_space(tmp_path, 4740)            # 79 min needs ~6.7 GB
    assert e.value.code == "SOURCE_NO_SPACE"


def test_throttled_relay_downloads_whole_video_then_cuts(monkeypatch, tmp_path):
    # Mac mini relay (SONYA_YT_TRIM_VIA_FULL_MAX_SEC): a segment via ffmpeg runs on one throttled connection
    up = []
    _patch(monkeypatch, tmp_path, 300, up)
    monkeypatch.setenv("SONYA_YT_TRIM_VIA_FULL_MAX_SEC", "5400")
    monkeypatch.setattr(url_ingest, "probe", lambda *a, **k: {"duration": 1800})
    f = str(tmp_path / "dl" / "v.mp4")
    seen = {}
    monkeypatch.setattr(url_ingest, "download_video",
                        lambda *a, **k: (seen.update(trim=k.get("trim_sec")), (f, ".mp4"))[1])
    monkeypatch.setattr(url_ingest, "trim_file", lambda p, sec, start=0: (seen.update(cut=(sec, start)), p)[1])
    from scripts.source_fetch import fetch_source
    fetch_source({"url": "https://youtu.be/abcdefghijk", "platform": "youtube", "max_source_sec": 600,
                  "trim_start_sec": 60, "trim_end_sec": 360}, "virality", "k", tmp_path / "w")
    assert seen["trim"] is None and seen["cut"] == (300, 60)
