"""«Геймплей-фон» (scripts/shared/gameplay_bg.py + modes/virality/runner.py): validation, segment choice, caption ASS,
the 9:8 speaker window, fallback, and ONE real render (ffmpeg with libass + a generated «gameplay», no downloads)."""
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from scripts.shared import gameplay_bg as g

import shutil as _sh
FFMPEG = os.environ.get("SONYA_FFMPEG") or (_sh.which("ffmpeg") if _sh.which("ffmpeg") else "/opt/homebrew/opt/ffmpeg-full/bin/ffmpeg")
HAS_LIBASS = Path(FFMPEG).is_file() and "--enable-libass" in subprocess.run(
    [FFMPEG, "-hide_banner", "-buildconf"], capture_output=True, text=True).stdout


@pytest.fixture(autouse=True)
def _fresh_failed_cache():
    g._FAILED.clear()                 # a failed link is remembered for 10 min per process: tests reuse the same links
    yield
    g._FAILED.clear()


# ── validation ──────────────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("url,plat", [
    ("https://www.youtube.com/watch?v=abc", "YouTube"), ("https://youtu.be/abc", "YouTube"),
    ("https://m.youtube.com/shorts/abc", "YouTube"), ("https://rutube.ru/video/" + "a" * 32 + "/", "Rutube"),
    ("https://vk.com/video-1_2", "VK"), ("https://vkvideo.ru/video-1_2", "VK"),
    ("https://www.tiktok.com/@u/video/1", "TikTok"), ("https://vm.tiktok.com/abc/", "TikTok"),
])
def test_platform_allowed(url, plat):
    assert g.platform_of(url) == plat


@pytest.mark.parametrize("url", [
    "", None, "javascript:alert(1)", "file:///etc/passwd", "ftp://youtube.com/x", "http://localhost/x",
    "http://127.0.0.1/x", "http://169.254.169.254/latest", "https://evil.com/?u=youtube.com",
    "https://youtube.com.evil.com/x", "https://notyoutube.com/x", "https://user:pw@youtube.com/x",
    "https://youtube.com:8443/x", "https://evil.com/youtube.com", "//youtube.com/x", "https://tiktok.com@evil.com/",
])
def test_platform_rejected(url):
    assert g.platform_of(url) is None


def test_normalize_defaults_and_clean():
    s = g.normalize({"url": "https://youtu.be/abc", "title": "  Subway \x00Surfers\n‮ run ", "author": "A" * 500,
                     "platform": "evil"})
    assert s["caption"] is True and s["platform"] == "YouTube"          # platform comes from the link, not the client
    assert s["title"] == "Subway Surfers run" and len(s["author"]) == 80
    assert g.normalize({"url": "https://youtu.be/x", "caption": False})["caption"] is False
    assert g.normalize({"url": "https://youtu.be/x", "caption": "no"})["caption"] is True    # junk -> default on
    assert g.normalize({"url": "https://evil.com/x"}) is None and g.normalize("x") is None and g.normalize(None) is None
    assert g.normalize({"url": "https://youtu.be/" + "a" * 700}) is None


def test_spec_from_params_both_places():
    s = {"url": "https://youtu.be/abc"}
    assert g.spec_from_params({"settings": {"gameplay_bg": s}})["url"] == s["url"]
    assert g.spec_from_params({"gameplay_bg": s})["url"] == s["url"]
    assert g.spec_from_params({"settings": {}}) is None and g.spec_from_params(None) is None


# ── segment ─────────────────────────────────────────────────────────────────────────────────────────
def test_segment_deterministic_and_inside():
    a = g.segment_plan(600.0, 40.0, "u:12.5")
    assert a == g.segment_plan(600.0, 40.0, "u:12.5") and 0 <= a["ss"] <= 560 and a["loops"] == 0
    assert a != g.segment_plan(600.0, 40.0, "u:99.0")                      # another clip -> another part
    short = g.segment_plan(10.0, 40.0, "u:1")
    assert short["loops"] >= 4 and short["ss"] < 10                        # shorter than the clip: loops


# ── caption ─────────────────────────────────────────────────────────────────────────────────────────
def test_caption_text_variants():
    assert g.caption_text({"title": "Run", "author": "Bob", "platform": "YouTube"}) == "Фон: Run · Bob, YouTube"
    assert g.caption_text({"title": "Run", "platform": "VK"}) == "Фон: Run, VK"
    assert g.caption_text({"platform": "TikTok"}) == "Фон: TikTok" and g.caption_text({}) == "Фон"


def test_caption_ass_style_and_fit():
    spec = {"title": "Очень длинное название ролика " * 8, "author": "Автор", "platform": "YouTube"}
    ass = g.caption_ass(spec, 31.4)
    # owner 2026-12-19: white text ~60 % visible OVER the gameplay (ASS alpha 0x66), thin translucent rim + soft shadow
    assert f"Montserrat SemiBold,{g.CAPTION_SIZE},&H66FFFFFF,&H66FFFFFF,&HB0000000,&H90000000" in ass and ",0:00:31.40," in ass
    assert 0.5 <= (255 - g.CAPTION_ALPHA) / 255 <= 0.7                  # «прозрачность ~55–65 %»: the letters are 55–70 % visible
    style = [l for l in ass.splitlines() if l.startswith("Style: GbgCap")][0].split(",")
    assert style[-1] == "1" and int(style[-2]) == g.CAPTION_MARGIN_BOTTOM and int(style[-3]) == 70 and style[-5] == "2"     # bottom-centre, inside the safe zone
    line = [l for l in ass.splitlines() if l.startswith("Dialogue")][0]
    assert line.endswith("…  · Автор, YouTube".replace("  ", " ")) or line.endswith("… · Автор, YouTube")   # title cut, rest kept
    from scripts.shared.subtitle_styles import _text_width
    for sp in (spec, {"title": "x" * 300, "platform": "VK"}, {"title": "", "author": "A" * 80, "platform": "TikTok"},
               {"title": "Ш" * 200, "author": "Б" * 80, "platform": "Rutube"}):
        assert _text_width(g.fit_caption(sp), "Montserrat SemiBold", g.CAPTION_SIZE) <= g.CAPTION_MAX_W + 1, sp
    short = {"title": "Run", "author": "Bob", "platform": "VK"}
    assert g.fit_caption(short) == "Фон: Run · Bob, VK"                               # short captions are untouched


def test_caption_ass_cannot_inject():
    ass = g.caption_ass({"title": "{\\fs200}x}\nDialogue: 0", "platform": "VK"}, 5)
    assert sum(l.startswith("Dialogue") for l in ass.splitlines()) == 1 and "\\fs200" not in ass


# ── the speaker's half ──────────────────────────────────────────────────────────────────────────────
def _plain(W=1920, H=1080, x=600):
    cw, ch = 606, 1080
    return {"crop_w": cw, "crop_h": ch, "y": 0, "keyframes": [[0.0, x], [5.0, x + 200]], "crop_version": 1}


def test_top_track_landscape_is_9x8_same_path():
    t = g.top_track(_plain(), 1920, 1080)
    assert (t["crop_w"], t["crop_h"], t["out_h"]) == (1206, 1072, 960) and t["crop_w"] * 8 == t["crop_h"] * 9
    assert t["y"] == 4 and not t.get("gbg_wrap")      # 8 px of slack: centred
    # window centre = the original 9:16 window centre (face stays where the tracker put it)
    assert t["keyframes"][0][1] + 603 == pytest.approx(600 + 303, abs=2)
    assert all(0 <= x <= 1920 - 1206 and x % 2 == 0 for _, x in t["keyframes"])


def test_top_track_portrait_needs_face_else_wrap():
    tr = dict(_plain(), crop_w=1080, crop_h=1920)
    assert g.top_track(tr, 1080, 1920)["gbg_wrap"] is True                  # no face y: nothing is cut, whole picture
    t = g.top_track(tr, 1080, 1920, face_y=500.0)
    assert not t.get("gbg_wrap") and t["crop_h"] == 960 and 0 <= t["y"] <= 960
    assert t["y"] <= 500 - 0.3 * 960 + 2 and t["y"] + 960 >= 500 + 100        # face (y=500) is inside the window


@pytest.mark.parametrize("extra", [{"layout": "game"}, {"closeup": {"x": []}}, {"split": {"x": 1}},
                                   {"caption_blur": {"x": 1}}, {"tpl": 2}])
def test_top_track_exotic_layouts_wrap(extra):
    assert g.top_track(dict(_plain(), **extra), 1920, 1080)["gbg_wrap"] is True


def test_track_graph_heights():
    from scripts.shared.crop.smart_crop_adapter import track_graph
    assert "scale=1080:960" in track_graph(g.top_track(_plain(), 1920, 1080))
    assert "scale=1080:1920" in track_graph(_plain())                       # the usual layout is unchanged
    fit = track_graph(g.top_track(dict(_plain(), layout="fit", background="blur"), 1920, 1080))
    assert "1080:960" in fit and "1080:1920" not in fit                      # «fit» = the whole frame inside the half
    assert "1080:1920" in track_graph(dict(_plain(), layout="fit", background="blur"))
    wrap = track_graph(dict(_plain(), gbg_wrap=True))
    assert "overlay=(W-w)/2:0" in wrap and ":960" in wrap


def test_face_center_y():
    an = {"samples": [{"t": 1.0, "faces": [[10, 100, 50, 80]]}, {"t": 2.0, "faces": [[10, 120, 50, 80]]},
                      {"t": 99.0, "faces": [[0, 0, 1, 1]]}, {"t": 3.0, "faces": []}]}
    assert g.face_center_y(an, 0.0, 5.0) == 160.0 and g.face_center_y(an, 50.0, 1.0) is None
    assert g.face_center_y(None, 0, 1) is None


def test_section_plan_long_videos():
    assert g.section_plan(None, "u") is None and g.section_plan(600, "u") is None and g.section_plan(900, "u") is None
    a = g.section_plan(3600, "https://youtu.be/a")
    assert a == g.section_plan(3600, "https://youtu.be/a") and a[1] == g.SECTION_S and 60 <= a[0] <= 3600 - g.SECTION_S
    assert a != g.section_plan(3600, "https://youtu.be/b")
    s = g.section_plan(1000, "u")
    assert 0 <= s[0] <= 1000 - g.SECTION_S
    with pytest.raises(g.GameplayBgError) as e:
        g.section_plan(5 * 3600, "u")
    assert e.value.code == "too_long"


# ── fetching: cache, limits, fallback ───────────────────────────────────────────────────────────────
def _make_bg(path, secs=12, size="540x960"):
    subprocess.run([FFMPEG, "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=size={size}:rate=30", "-t", str(secs),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)], check=True)


def test_fetch_caches_by_url(tmp_path):
    calls = []

    def dl(spec, d):
        calls.append(spec["url"])
        p = tmp_path / "dl.mp4"
        _make_bg(p, 6)
        return str(p), {"title": "T", "author": "A"}
    spec = g.normalize({"url": "https://youtu.be/abc"})
    a = g.fetch(spec, tmp_path / "cache", FFMPEG, download=dl)
    b = g.fetch(spec, tmp_path / "cache", FFMPEG, download=dl)
    assert calls == ["https://youtu.be/abc"] and a["path"] == b["path"] and a["title"] == "T" and 5.5 < a["duration"] < 6.5


def test_fetch_rejects_too_long_and_garbage(tmp_path, monkeypatch):
    spec = g.normalize({"url": "https://youtu.be/abc"})
    monkeypatch.setattr(g, "MAX_DURATION_S", 2)
    p = tmp_path / "long.mp4"
    _make_bg(p, 8)
    with pytest.raises(g.GameplayBgError) as e:
        g.fetch(spec, tmp_path / "c1", FFMPEG, download=lambda s, d: (str(p), {}))
    assert e.value.code == "too_long"
    junk = tmp_path / "junk.mp4"
    junk.write_bytes(b"not a video")
    with pytest.raises(g.GameplayBgError) as e:
        g.fetch(spec, tmp_path / "c2", FFMPEG, download=lambda s, d: (str(junk), {}))
    assert e.value.code in ("unreadable", "no_video")


def test_prepare_never_raises_and_reports(tmp_path):
    def boom(spec, d):
        raise g.GameplayBgError("download_failed", "x")
    rep = {}
    assert g.prepare({"settings": {"gameplay_bg": {"url": "https://youtu.be/a"}}}, tmp_path, FFMPEG, rep, download=boom) is None
    assert rep["gameplay_bg_status"] == "failed:download_failed"
    rep = {}
    assert g.prepare({"settings": {"gameplay_bg": {"url": "http://127.0.0.1/x"}}}, tmp_path, FFMPEG, rep) is None
    assert rep["gameplay_bg_status"] == "failed:bad_url"
    rep = {}
    assert g.prepare({"settings": {}}, tmp_path, FFMPEG, rep) is None and rep == {}        # not asked: nothing reported

    def odd(spec, d):
        raise ValueError("weird")
    rep = {}
    g._FAILED.clear()
    assert g.prepare({"gameplay_bg": {"url": "https://youtu.be/a"}}, tmp_path, FFMPEG, rep, download=odd) is None
    assert rep["gameplay_bg_status"] == "failed:ValueError"


def test_download_blocks_private_hosts(tmp_path, monkeypatch):
    """SSRF: the real _download refuses before any request when the host resolves to a private address."""
    from scripts import url_ingest as ui
    monkeypatch.setattr(ui.socket, "getaddrinfo", lambda *a, **k: [(2, 1, 6, "", ("10.0.0.5", 0))])
    with pytest.raises(g.GameplayBgError) as e:
        g._download(g.normalize({"url": "https://www.youtube.com/watch?v=abc"}), tmp_path)
    assert e.value.code == "unsafe_url"


def test_runner_ignores_other_clip_types(tmp_path):
    from modes.virality import runner
    rep = {}
    p = {"clipType": "educational", "settings": {"gameplay_bg": {"url": "https://youtu.be/a"}}}
    assert runner._gameplay_bg(p, tmp_path / "out", rep) is None and rep == {}


# ── ONE real render ─────────────────────────────────────────────────────────────────────────────────
TALK = Path(os.environ.get("GBG_TALK", "/tmp/gbgt/talk.mp4"))
WORDS = "Смотри что получилось когда я попробовал сделать это сам и вот результат который меня удивил".split()


@pytest.mark.skipif(not HAS_LIBASS, reason="needs ffmpeg with libass (ffmpeg-full)")
@pytest.mark.parametrize("with_cuts", [False, True])
def test_real_render(tmp_path, monkeypatch, with_cuts):
    from modes.virality import runner
    monkeypatch.setenv("SONYA_FFMPEG", FFMPEG)
    src = tmp_path / "talk.mp4"
    if TALK.is_file():
        shutil.copy(TALK, src)
    else:                                            # no real footage here: a synthetic 16:9 «talking» source
        subprocess.run([FFMPEG, "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=1920x1080:rate=30", "-f", "lavfi",
                        "-i", "sine=f=220:r=48000", "-t", "24", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
                        str(src)], check=True)
    bgsrc = tmp_path / "bg.mp4"
    _make_bg(bgsrc, 9)                               # shorter than the clip: it must loop
    words = [{"word": w, "start": 1.0 + i * 0.55, "end": 1.0 + i * 0.55 + 0.45} for i, w in enumerate(WORDS * 3)]
    an = tmp_path / "an.json"
    an.write_text(json.dumps({"meta": {"width": 1920, "height": 1080, "detector": "test", "version": 1},
                              "samples": [{"t": t / 2, "faces": [[730 + (t % 5), 330, 380, 470]]} for t in range(60)]}))
    params = {"clipType": "viral", "settings": {"gameplay_bg": {"url": "https://youtu.be/abc", "title": "Subway Surfers — бесконечный бег",
                                                                "author": "Gameplay Hub", "platform": "x"}}}
    rep = {}
    out_dir = tmp_path / "proj" / "output"
    out_dir.mkdir(parents=True)
    cfg = g.prepare(params, out_dir.parent / "cache", FFMPEG, rep,
                    download=lambda s, d: (str(bgsrc), {"title": "t", "author": "a"}))
    assert cfg and not rep
    crop = {"analysis_path": str(an), "gameplay_bg": cfg,
            "subtitles": {"mode": "burn", "burn_supported": True, "style": "viral", "hook": False}}
    seg = {"start": 2.0, "duration": 20.0, "end": 22.0}
    if with_cuts:                                    # storytelling: jump cuts
        seg["pieces"] = [[2.0, 9.0], [13.0, 9.0]]
        seg["duration"] = 18.0
    paths = runner._compose_tracked(str(src), [seg], out_dir, crop, words)
    assert len(paths) == 1
    out = paths[0]
    pr = json.loads(subprocess.run([str(Path(FFMPEG).with_name("ffprobe")), "-v", "error", "-show_entries",
                                    "stream=codec_type,width,height:format=duration", "-of", "json", out],
                                   capture_output=True, text=True).stdout)
    v = [s for s in pr["streams"] if s["codec_type"] == "video"][0]
    assert (v["width"], v["height"]) == (1080, 1920) and sum(s["codec_type"] == "audio" for s in pr["streams"]) == 1
    assert float(pr["format"]["duration"]) == pytest.approx(seg["duration"], abs=0.3)
    assert seg["gameplay_bg_status"] == "ok" and seg["gameplay_bg_top"] == "9x8"
    gb = seg["gameplay_bg"]
    assert gb["url"] == "https://youtu.be/abc" and gb["platform"] == "YouTube" and gb["caption"] is True
    assert gb["title"].startswith("Subway") and isinstance(gb["start_s"], float)
    assert not list(out_dir.glob("*.top.mp4")) and not list((out_dir.parent / "gbg_tmp").glob("*.ass"))
    keep = os.environ.get("GBG_OUT")
    if keep:
        Path(keep).mkdir(parents=True, exist_ok=True)
        shutil.copy(out, Path(keep) / f"render_{'cuts' if with_cuts else 'plain'}.mp4")


@pytest.mark.skipif(not HAS_LIBASS, reason="needs ffmpeg with libass (ffmpeg-full)")
def test_compose_failure_falls_back_to_normal_clip(tmp_path, monkeypatch):
    """A broken background file: the clip is still made the usual way (1080x1920 speaker only), status says why."""
    from modes.virality import runner
    monkeypatch.setenv("SONYA_FFMPEG", FFMPEG)
    src = tmp_path / "talk.mp4"
    subprocess.run([FFMPEG, "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=1920x1080:rate=30", "-f", "lavfi",
                    "-i", "sine=f=220:r=48000", "-t", "12", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
                    str(src)], check=True)
    broken = tmp_path / "broken.mp4"
    broken.write_bytes(b"\x00" * 100)
    spec = g.normalize({"url": "https://youtu.be/abc"})
    cfg = {"spec": spec, "bg": {"path": str(broken), "duration": 30.0, "width": 540, "height": 960}}
    out_dir = tmp_path / "proj" / "output"
    out_dir.mkdir(parents=True)
    seg = {"start": 0.0, "duration": 8.0, "end": 8.0}
    paths = runner._compose_tracked(str(src), [seg], out_dir, {"gameplay_bg": cfg, "subtitles": {"mode": "off"}}, [])
    assert len(paths) == 1 and seg["gameplay_bg_status"] == "failed:ffmpeg" and "gameplay_bg" not in seg
    pr = json.loads(subprocess.run([str(Path(FFMPEG).with_name("ffprobe")), "-v", "error", "-select_streams", "v:0",
                                    "-show_entries", "stream=width,height", "-of", "json", paths[0]],
                                   capture_output=True, text=True).stdout)
    assert (pr["streams"][0]["width"], pr["streams"][0]["height"]) == (1080, 1920)


@pytest.mark.parametrize("spec_title,want", [("", "Фон: From Download · Loader, YouTube"), ("Picked", "Фон: Picked · Loader, YouTube")])
def test_pasted_link_caption_takes_the_name_the_download_found(tmp_path, monkeypatch, spec_title, want):
    from scripts.shared import gameplay_bg as gb
    seen = []
    monkeypatch.setattr(gb, "_probe", lambda *a: {"duration": 5.0, "width": 1080, "height": 960})
    monkeypatch.setattr(gb, "segment_plan", lambda *a: {"ss": 0.0, "loop": 0})
    monkeypatch.setattr(gb, "caption_ass", lambda spec, need: seen.append(gb.caption_text(spec)) or "")
    monkeypatch.setattr(gb, "build_cmd", lambda *a, **k: ["false"])
    spec = gb.normalize({"url": "https://youtu.be/abc", "title": spec_title})
    gb.apply(str(tmp_path / "top.mp4"), str(tmp_path / "out.mp4"),
             {"path": "bg.mp4", "duration": 60.0, "title": "From Download", "author": "Loader"}, spec,
             seed=1, ass=None, work_dir=tmp_path, ffmpeg="ffmpeg", report={})
    assert seen == [want]
