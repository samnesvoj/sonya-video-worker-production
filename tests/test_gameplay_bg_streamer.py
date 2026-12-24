"""«Геймплей-фон» in the STREAMER mode (2026-12-19): the stream picture (webcam strip + the whole game, or a 9:8 face
window when there is no game) in the top half 1080x960, the user's gameplay below, speech subtitles on the gameplay half,
the source line over the gameplay. Real render needs numpy + ffmpeg with libass (cv2 is stubbed: layout geometry only)."""
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
try:
    import cv2  # noqa: F401
except ImportError:                                  # the real analysis is replaced below; only the import must work
    sys.modules["cv2"] = types.ModuleType("cv2")

from scripts.shared import gameplay_bg as g                                            # noqa: E402
from scripts.shared.crop import stream_layout as sl                                    # noqa: E402

import shutil as _sh
FFMPEG = os.environ.get("SONYA_FFMPEG") or (_sh.which("ffmpeg") if _sh.which("ffmpeg") else "/opt/homebrew/opt/ffmpeg-full/bin/ffmpeg")
HAS_LIBASS = Path(FFMPEG).is_file() and "--enable-libass" in subprocess.run(
    [FFMPEG, "-hide_banner", "-buildconf"], capture_output=True, text=True).stdout
SPEC = {"url": "https://youtu.be/abc", "title": "Subway Surfers — бесконечный бег", "author": "Gameplay Hub",
        "platform": "x", "caption": True}


@pytest.fixture(autouse=True)
def _fresh():
    g._FAILED.clear()
    yield
    g._FAILED.clear()


# ── geometry of the top half ────────────────────────────────────────────────────────────────────────
def test_half_geometry_fills_960_and_keeps_game_aspect():
    geo = sl.full_game_geometry(1920, 1080, [1400, 30, 480, 270], 1640, [[1400, 30, 480, 270]], out_h=960)
    assert geo["game_h"] + geo["top_h"] == 960 and geo["game_h"] == 608 and geo["top_h"] == 352
    assert geo["cam_size"][1] <= geo["top_h"] and geo["cam_size"][0] <= 1080
    assert geo["cam_upscale"] <= sl.MAX_UPSCALE + 1e-6                       # the webcam is never stretched more than before
    assert geo["game"][2] / geo["game"][3] == pytest.approx(1920 / 1080, rel=0.01)


def test_half_geometry_trims_a_tall_game_instead_of_squeezing_it():
    geo = sl.full_game_geometry(1440, 1080, [1000, 20, 400, 220], 1200, [[1000, 20, 400, 220]], out_h=960)     # 4:3 game
    gw, gh = geo["game"][2], geo["game"][3]
    assert geo["game_h"] == 660 and gw / gh == pytest.approx(1080 / 660, rel=0.01)       # same aspect as the box on screen


def test_full_frame_geometry_is_unchanged():
    geo = sl.full_game_geometry(1920, 1080, [1400, 30, 480, 270], 1640, [[1400, 30, 480, 270]])
    assert geo["game_h"] == 608 and geo["top_h"] == 1312 and geo["game_h"] + geo["top_h"] == 1920


def test_backdrop_graph_never_asks_for_a_crop_wider_than_the_picture():
    from scripts.shared.crop.smart_crop_adapter import track_graph
    track = {"layout": "game", "cam": [1398, 28, 482, 272], "cam_size": [624, 352], "cam_pos": [228, 0],
             "game": [0, 0, 1920, 1080], "game_masks": [], "game_h": 608, "top_h": 352}
    vf = track_graph(track)
    assert "[fb]scale=1080:352:force_original_aspect_ratio=increase,crop=1080:352" in vf


# ── what the job carries ────────────────────────────────────────────────────────────────────────────
def test_streamer_crop_keeps_the_spec_for_the_batch_flow(tmp_path):
    from modes.streamer import runner
    p = {"clipType": "streamer", "source_sha256": "x" * 64, "settings": {"gameplay_bg": dict(SPEC, url="https://youtu.be/abc")}}
    crop = runner.streamer_crop(p, str(tmp_path / "in.mp4"), str(tmp_path))
    assert crop["gameplay_bg"]["url"] == "https://youtu.be/abc" and crop["gameplay_bg"]["platform"] == "YouTube"
    json.dumps(crop["gameplay_bg"])                                    # it is stored in the batch row: plain JSON
    bad = dict(p, settings={"gameplay_bg": {"url": "https://evil.com/x"}})
    assert "gameplay_bg" not in runner.streamer_crop(bad, str(tmp_path / "in.mp4"), str(tmp_path))


def test_streamer_without_the_field_is_unchanged(tmp_path):
    from modes.streamer import runner
    crop = runner.streamer_crop({"source_sha256": "x" * 64, "settings": {}}, str(tmp_path / "in.mp4"), str(tmp_path))
    assert "gameplay_bg" not in crop


def test_unavailable_background_gives_the_usual_clip_and_a_reason(tmp_path, monkeypatch):
    from modes.streamer import runner

    def boom(spec, d):
        raise g.GameplayBgError("download_failed", "x")
    monkeypatch.setattr(g, "_download", boom)
    seg = {}
    assert runner._gameplay_bg({"gameplay_bg": g.normalize(SPEC)}, str(tmp_path / "p" / "output" / "c.mp4"), seg) is None
    assert seg["gameplay_bg_status"] == "failed:download_failed"
    assert runner._gameplay_bg({}, str(tmp_path / "c.mp4"), {}) is None


# ── real renders ────────────────────────────────────────────────────────────────────────────────────
def _ff(*a):
    subprocess.run([FFMPEG, "-v", "error", "-y", *a], check=True)


def _probe(path):
    r = subprocess.run([str(Path(FFMPEG).with_name("ffprobe")), "-v", "error", "-show_entries",
                        "stream=codec_type,width,height:format=duration", "-of", "json", str(path)], capture_output=True, text=True)
    return json.loads(r.stdout)


@pytest.fixture
def stream(tmp_path):
    """1920x1080 «stream»: a busy game with a HUD line at the bottom + a webcam window top-right (a fake face)."""
    p = tmp_path / "stream.mp4"
    _ff("-f", "lavfi", "-i", "testsrc2=size=1920x1080:rate=30", "-f", "lavfi", "-i", "smptebars=size=480x270:rate=30",
        "-f", "lavfi", "-i", "sine=f=220:r=48000", "-filter_complex", "[1:v]pad=486:276:3:3:color=white[c];[0:v][c]overlay=1397:27[v]",
        "-map", "[v]", "-map", "2:a", "-t", "14", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(p))
    return p


def _patch_analysis(monkeypatch, game=True):
    import modes.virality.runner as vr
    if game:
        faces = [[1397 + 3 + 182, 27 + 3 + 82, 95, 117, 0.95]]
    else:
        faces = [[730, 330, 380, 470, 0.95]]
    an = {"meta": {"width": 1920, "height": 1080, "detector": "test"}, "cuts": [], "text": [],
          "samples": [{"t": i / 2, "faces": list(faces)} for i in range(24)]}
    monkeypatch.setattr(vr, "_clip_analysis", lambda crop, src, start, dur: (an, None, None))
    monkeypatch.setattr(sl, "analyze_layout", lambda *a, **k: {
        "webcam": {"rect": [1397, 27, 486, 276], "by": "test", "ok": True, "cover": None} if game else None, "chat": []})


def _run(tmp_path, monkeypatch, stream, bgfile, *, caption=True, game=True):
    from modes.streamer import runner
    monkeypatch.setenv("SONYA_FFMPEG", FFMPEG)
    monkeypatch.setattr(runner, "_source_info", lambda p: {"width": 1920, "height": 1080, "duration": 14.0})
    _patch_analysis(monkeypatch, game)
    words = [{"word": w, "start": 1.0 + i * 0.5, "end": 1.0 + i * 0.5 + 0.4}
             for i, w in enumerate("Смотри что получилось когда я попробовал сделать это сам и вот результат".split())]
    params = {"clipType": "streamer", "source_sha256": "x" * 64,
              "settings": {"subtitleStyle": "viral", "gameplay_bg": dict(SPEC, caption=caption)}}
    crop = runner.streamer_crop(params, str(stream), str(tmp_path / "work"))
    crop.update(jump_cuts=False, hook_title=False)
    hints = {"version": runner.STREAMER_VERSION, "crop": crop, "width": 1920, "height": 1080, "fps": 30.0, "has_audio": True}
    monkeypatch.setattr(g, "_download", lambda s, d: (str(bgfile), {"title": "T", "author": "A"}))
    out_dir = tmp_path / "proj" / "output"
    out_dir.mkdir(parents=True)
    seg = {"start_sec": 0.5, "duration_sec": 10.0, "words": words, "score": 1.0, "source": "t"}
    out = runner.compose_one(str(stream), str(out_dir / "stream_clip_01.mp4"), seg, crop_hints=hints)
    return out, seg, out_dir


@pytest.mark.skipif(not HAS_LIBASS, reason="needs ffmpeg with libass (ffmpeg-full)")
@pytest.mark.parametrize("caption", [True, False])
def test_real_render_game_layout_in_the_top_half(tmp_path, monkeypatch, stream, caption):
    bg = tmp_path / "bg.mp4"
    _ff("-f", "lavfi", "-i", "testsrc2=size=540x960:rate=30", "-t", "5", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(bg))   # loops
    out, seg, out_dir = _run(tmp_path, monkeypatch, stream, bg, caption=caption)
    pr = _probe(out)
    v = [s for s in pr["streams"] if s["codec_type"] == "video"][0]
    assert (v["width"], v["height"]) == (1080, 1920) and sum(s["codec_type"] == "audio" for s in pr["streams"]) == 1
    assert float(pr["format"]["duration"]) == pytest.approx(10.0, abs=0.3)
    assert seg["gameplay_bg_status"] == "ok" and seg["gameplay_bg_top"] == "game" and seg["layout_template"] == 1
    assert seg["gameplay_bg"]["caption"] is caption and seg["gameplay_bg"]["platform"] == "YouTube"
    assert seg["crop_text_zones"] == []
    assert not list(out_dir.glob("*.top.mp4"))


@pytest.mark.skipif(not HAS_LIBASS, reason="needs ffmpeg with libass (ffmpeg-full)")
def test_real_render_without_a_game_is_a_face_window(tmp_path, monkeypatch, stream):
    bg = tmp_path / "bg.mp4"
    _ff("-f", "lavfi", "-i", "testsrc2=size=540x960:rate=30", "-t", "12", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(bg))
    out, seg, out_dir = _run(tmp_path, monkeypatch, stream, bg, game=False)
    assert seg["gameplay_bg_status"] == "ok" and seg["gameplay_bg_top"] == "speaker"
    ass = next(out_dir.glob("*.ass")).read_text(encoding="utf-8")          # the captions sit right under the top window
    assert f"\\pos(540,{g.WINDOW_H + g.SUB_DROP - 22})" in ass
    v = [s for s in _probe(out)["streams"] if s["codec_type"] == "video"][0]
    assert (v["width"], v["height"]) == (1080, 1920)


@pytest.mark.skipif(not HAS_LIBASS, reason="needs ffmpeg with libass (ffmpeg-full)")
def test_broken_background_falls_back_to_the_usual_streamer_clip(tmp_path, monkeypatch, stream):
    bg = tmp_path / "broken.mp4"
    bg.write_bytes(b"\x00" * 100)
    out, seg, _ = _run(tmp_path, monkeypatch, stream, bg)
    assert Path(out).is_file() and seg["gameplay_bg_status"].startswith("failed:") and "gameplay_bg" not in seg
    v = [s for s in _probe(out)["streams"] if s["codec_type"] == "video"][0]
    assert (v["width"], v["height"]) == (1080, 1920)
