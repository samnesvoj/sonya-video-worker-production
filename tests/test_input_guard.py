"""Security 2026-11-28 (12a, worker side): local-path params dropped; only real local video containers are processed."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from scripts import gpu_worker
from scripts.shared import input_guard as ig

HAVE_FFMPEG = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))
needs_ffmpeg = pytest.mark.skipif(not HAVE_FFMPEG, reason="ffmpeg/ffprobe not installed")


@pytest.fixture(autouse=True)
def _probe_on(monkeypatch):
    monkeypatch.setenv("SONYA_INPUT_PROBE", "on")
    monkeypatch.delenv("SONYA_DEV_PARAMS", raising=False)


def _ff(*args):
    subprocess.run(["ffmpeg", "-v", "error", "-y", *args], check=True)


# ── params ───────────────────────────────────────────────────────────────

def test_path_keys_dropped_at_any_depth():
    params = {
        "work_dir": "/etc", "edu_ledger_path": "/root/x", "word_timestamps_path": "/w", "chat_path": "/c",
        "sonya_ad_asset": "/a.mp4", "subtitle_style": "gradient", "max_clips": 8, "settings": {"jumpCuts": True},
        "crop": {"layout": "game", "analysis_path": "/f.json", "clip_cache_dir": "/tmp/x"},
        "edu_overlays": {"cards": True, "work_dir": "/srv", "ledger_path": "/l"},
        "sonya_ad": {"enabled": True, "asset": "/root/.ssh/id_rsa", "at": 0.4},
        "midroll": {"key": "users/u1/midroll/abcdef123456.mp4", "every": 2},
        "source_fetch": {"url": "https://youtu.be/x", "max_source_sec": 1200},
        "streamer_phase": "compose", "streamer_segment": {"start_sec": 1}, "items": [{"cover_path": "/x"}],
    }
    clean, dropped = ig.sanitize_params(params, job_id="j")
    assert set(dropped) == {"work_dir", "edu_ledger_path", "word_timestamps_path", "chat_path", "sonya_ad_asset",
                            "crop.analysis_path", "crop.clip_cache_dir", "edu_overlays.work_dir",
                            "edu_overlays.ledger_path", "sonya_ad.asset", "items.[0].cover_path"}
    assert clean["crop"] == {"layout": "game"} and clean["edu_overlays"] == {"cards": True}
    assert clean["sonya_ad"] == {"enabled": True, "at": 0.4}
    # server-set and ordinary keys are untouched
    for k in ("subtitle_style", "max_clips", "settings", "midroll", "source_fetch", "streamer_phase", "streamer_segment"):
        assert clean[k] == params[k]
    assert params["crop"]["analysis_path"] == "/f.json"       # the job dict itself is not mutated


def test_dev_params_keeps_paths(monkeypatch):
    monkeypatch.setenv("SONYA_DEV_PARAMS", "1")
    clean, dropped = ig.sanitize_params({"work_dir": "/w", "a": 1})
    assert dropped == [] and clean == {"work_dir": "/w", "a": 1}


def test_non_dict_params():
    assert ig.sanitize_params(None) == ({}, [])
    assert ig.sanitize_params(["x"]) == ({}, [])


def test_process_job_hands_runner_clean_params(monkeypatch, tmp_path):
    monkeypatch.setenv("SONYA_INPUT_PROBE", "off")
    seen = {}
    monkeypatch.setattr(gpu_worker, "_update_status", lambda *a: None)
    monkeypatch.setattr(gpu_worker, "_do_heartbeat", lambda *a: None)
    monkeypatch.setattr(gpu_worker, "ensure_models_for_mode", lambda mode: True)
    monkeypatch.setattr(gpu_worker, "download_file", lambda k, p: Path(p).write_bytes(b"\0" * 16))
    monkeypatch.setattr(gpu_worker, "assert_mode_allowed", lambda m: None)
    monkeypatch.setattr(gpu_worker, "_do_fail_job", lambda *a: seen.setdefault("fail", a))
    monkeypatch.setattr(gpu_worker, "_do_complete_job", lambda *a, **k: seen.setdefault("done", True))

    def runner(input_video_path, output_dir, params, progress_callback=None):
        seen["params"] = params
        raise RuntimeError("stop here")
    monkeypatch.setattr(gpu_worker, "get_runner", lambda mode: runner)
    job = {"id": "j1", "mode": "educational", "user_id": "u1", "s3_input_key": "users/u1/jobs/j1/in.mp4",
           "params": {"work_dir": "/etc", "max_clips": 8, "crop": {"analysis_path": "/x"}}}
    gpu_worker.process_job(job, "w1")
    assert seen["params"]["max_clips"] == 8
    assert "work_dir" not in seen["params"] and "analysis_path" not in (seen["params"].get("crop") or {})


# ── media ────────────────────────────────────────────────────────────────

@needs_ffmpeg
def test_real_video_passes(tmp_path):
    v = tmp_path / "ok.mp4"
    _ff("-f", "lavfi", "-i", "testsrc=size=160x120:rate=10:duration=1", "-f", "lavfi", "-i", "sine=duration=1",
        "-shortest", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(v))
    info = ig.check_media(str(v))
    assert "mp4" in info["format"] and info["video_streams"] == 1
    mkv = tmp_path / "ok.mkv"
    _ff("-i", str(v), "-c", "copy", str(mkv))
    assert ig.check_media(str(mkv))["video_streams"] == 1
    ts = tmp_path / "ok.ts"
    _ff("-i", str(v), "-c", "copy", str(ts))
    assert ig.check_media(str(ts))["format"] == "mpegts"


@pytest.mark.parametrize("body", [
    b"#EXTM3U\n#EXTINF:1,ftyp\nhttp://169.254.169.254/latest/meta-data\n",
    b"\xef\xbb\xbf\n#EXTM3U\n#EXT-X-VERSION:3\nfile:///etc/passwd\n",
    b"ffconcat version 1.0\nfile '/etc/passwd'\n",
    b"file '/root/.ssh/id_rsa'\n",
    b"<?xml version='1.0'?><MPD></MPD>",
    b"just some text that is not a video at all, mp4 ftyp isom",
])
def test_text_payloads_refused_before_ffprobe(tmp_path, monkeypatch, body):
    f = tmp_path / "input.mp4"
    f.write_bytes(body)
    monkeypatch.setattr(ig, "ffprobe_info", lambda *a, **k: pytest.fail("ffprobe must not open text"))
    with pytest.raises(ig.MediaRejected) as e:
        ig.check_media(str(f))
    assert e.value.reason == "text_file" and e.value.code == "INPUT_NOT_VIDEO"


@needs_ffmpeg
def test_hls_refused_by_format_name_too(tmp_path, monkeypatch):
    # the text sniff off: ffprobe itself must say "hls" and be refused (no network: -protocol_whitelist file)
    v = tmp_path / "seg.ts"
    _ff("-f", "lavfi", "-i", "testsrc=size=64x48:rate=5:duration=1", "-c:v", "mpeg2video", str(v))
    pl = tmp_path / "input.m3u8"
    pl.write_text(f"#EXTM3U\n#EXT-X-TARGETDURATION:1\n#EXTINF:1,\n{v}\n#EXT-X-ENDLIST\n")
    monkeypatch.setattr(ig, "_looks_textual", lambda head: False)
    with pytest.raises(ig.MediaRejected) as e:
        ig.check_media(str(pl))
    assert e.value.reason in ("format_refused", "ffprobe_failed")


@needs_ffmpeg
def test_concat_refused_by_format_name_too(tmp_path, monkeypatch):
    v = tmp_path / "a.mp4"
    _ff("-f", "lavfi", "-i", "testsrc=size=64x48:rate=5:duration=1", "-pix_fmt", "yuv420p", str(v))
    lst = tmp_path / "input.mp4"
    lst.write_text(f"ffconcat version 1.0\nfile '{v}'\n")
    monkeypatch.setattr(ig, "_looks_textual", lambda head: False)
    with pytest.raises(ig.MediaRejected) as e:
        ig.check_media(str(lst))
    assert e.value.reason in ("format_refused", "ffprobe_failed")


@needs_ffmpeg
def test_image_and_audio_only_refused(tmp_path):
    png = tmp_path / "input.mp4"
    _ff("-f", "lavfi", "-i", "testsrc=size=64x48", "-frames:v", "1", "-f", "image2", "-c:v", "png", str(png))
    with pytest.raises(ig.MediaRejected) as e:
        ig.check_media(str(png))
    assert e.value.reason == "format_refused"
    m4a = tmp_path / "voice.mp4"
    _ff("-f", "lavfi", "-i", "sine=duration=1", "-c:a", "aac", str(m4a))
    with pytest.raises(ig.MediaRejected) as e:
        ig.check_media(str(m4a))
    assert e.value.reason == "no_video_stream"
    mp3 = tmp_path / "cover.mp3"         # audio + attached cover picture is still not a video
    _ff("-f", "lavfi", "-i", "sine=duration=1", "-f", "lavfi", "-i", "testsrc=size=64x48", "-frames:v", "1",
        "-map", "0", "-map", "1", "-c:a", "libmp3lame", "-c:v", "mjpeg", "-disposition:v", "attached_pic",
        "-f", "mp3", str(mp3))
    with pytest.raises(ig.MediaRejected) as e:
        ig.check_media(str(mp3))
    assert e.value.reason == "no_video_stream"


def test_garbage_and_empty_refused(tmp_path):
    g = tmp_path / "input.mp4"
    g.write_bytes(b"\x00\x01\x02\x03" * 256)
    if HAVE_FFMPEG:
        with pytest.raises(ig.MediaRejected):
            ig.check_media(str(g))
    e = tmp_path / "empty.mp4"
    e.write_bytes(b"")
    with pytest.raises(ig.MediaRejected) as ex:
        ig.check_media(str(e))
    assert ex.value.reason == "empty_file"


def test_switch_off(tmp_path, monkeypatch):
    monkeypatch.setenv("SONYA_INPUT_PROBE", "off")
    f = tmp_path / "input.mp4"
    f.write_bytes(b"#EXTM3U\nhttp://x\n")
    assert ig.check_media(str(f)) == {}


def test_process_job_refuses_playlist_without_retry(monkeypatch):
    calls = {"fail": [], "run": 0}
    monkeypatch.setattr(gpu_worker, "_update_status", lambda *a: None)
    monkeypatch.setattr(gpu_worker, "ensure_models_for_mode", lambda m: calls.__setitem__("models", 1) or True)
    monkeypatch.setattr(gpu_worker, "download_file",
                        lambda k, p: Path(p).write_bytes(b"#EXTM3U\n#EXTINF:1,ftyp\nhttp://10.0.0.1/a.ts\n"))
    monkeypatch.setattr(gpu_worker, "assert_mode_allowed", lambda m: None)
    monkeypatch.setattr(gpu_worker, "_do_fail_job", lambda *a: calls["fail"].append(a))
    monkeypatch.setattr(gpu_worker, "get_runner", lambda m: calls.__setitem__("run", 1))
    gpu_worker.process_job({"id": "j2", "mode": "virality", "user_id": "u1", "params": {},
                            "s3_input_key": "users/u1/jobs/j2/in.mp4"}, "w1")
    assert calls["fail"] and calls["fail"][0][1] == "INPUT_NOT_VIDEO" and calls["fail"][0][3] is False
    assert "models" not in calls and calls["run"] == 0
