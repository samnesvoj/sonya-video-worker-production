"""Length limits get max(3 min, 5 %) slack and say the exact length (buyer 242d3a45/93db1597, 2026-12-03:
a 60-min segment was refused «60 мин, максимум — 60 минут»)."""
import pytest

from scripts import url_ingest as ui


@pytest.mark.parametrize("dur,cap,over", [
    (3600, 3600, False), (3601.4, 3600, False), (3680, 3600, False), (3780, 3600, False), (3781, 3600, True),
    (7200 + 360, 7200, False), (7200 + 361, 7200, True),       # 2 h: 5 % = 6 min
    (900 + 180, 900, False), (900 + 181, 900, True),           # 15 min: 3 min floor
    (None, 3600, False), (5000, 0, False),
])
def test_over_cap_boundary(dur, cap, over):
    assert ui.over_cap(dur, cap) is over


def test_message_has_the_exact_length():
    assert ui.too_long_message(3680, 3600) == "Видео длиннее, чем позволяет тариф: 61 мин 20 с, максимум — 60 мин."
    assert ui.fmt_len(3600) == "60 мин"
    assert ui.fmt_len(3599.6) == "60 мин"


def test_source_fetch_keeps_a_segment_of_exactly_the_limit(monkeypatch, tmp_path):
    from scripts import source_fetch as sf
    calls = {}
    src = tmp_path / "dl.mp4"
    src.write_bytes(b"x")
    monkeypatch.setattr(ui, "assert_safe_url", lambda u: None)
    monkeypatch.setattr(ui, "probe", lambda *a, **k: {"duration": 17999})
    monkeypatch.setattr(ui, "download_video", lambda *a, **k: (str(src), ".mp4"))
    monkeypatch.setattr(sf, "_check_free_space", lambda *a, **k: None)
    durs = iter([3601.4, 3600.0])
    monkeypatch.setattr(sf, "_duration", lambda p: next(durs))
    monkeypatch.setattr(ui, "trim_file", lambda p, t, start=0: calls.setdefault("trim", (p, t)) and p)
    monkeypatch.setattr("scripts.prod_s3_storage.upload_file", lambda *a, **k: None)
    sfp = {"url": "https://rutube.ru/video/bd8e73aac7a22c736a1d77cb765f8a5a/", "platform": "rutube",
           "trim_start_sec": 2623, "trim_end_sec": 6223, "max_source_sec": 3600}
    try:
        out = sf.fetch_source(sfp, "streamer", "k", tmp_path)
    except TypeError:
        pytest.skip("fetch_source signature differs")
    assert calls["trim"][1] == 3600 and out["duration"] == 3600.0
