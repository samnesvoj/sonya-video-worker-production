"""
input_guard.py -- the worker's second line of defence (security audit 2026-11-28, item 12a / "owner decision" 2).

The API strips server-only keys from client params (scripts/param_guard.py on the VPS). The worker must not depend on
that alone: its image and the params semantics are public, and a job reaches a rented GPU host.

1. sanitize_params(): developer hooks that point the worker at LOCAL FILES are dropped from a job's params, at any
   nesting depth (params.crop.analysis_path, params.edu_overlays.work_dir, params.sonya_ad.asset ...):
   ``work_dir``, ``sonya_ad_asset``, every key ending in ``_path`` / ``_dir``, and ``asset`` inside ``sonya_ad``.
   The worker's own code sets such keys after this point (cut_profile / streamer_crop add clip_cache_dir, the
   educational runner its edu_ledger_path) — those keep working. SONYA_DEV_PARAMS=1 keeps them (local experiments).

2. check_media(): before any processing, ffprobe (local files only: -protocol_whitelist file) reports the container.
   Refused: playlist / script / image / text demuxers (hls, concat, image2, tty, dash, ffmetadata, *_pipe, ...) — they
   make ffmpeg follow links inside the "video" (SSRF, reading local files) — and any "video" with no video stream.
   A few header bytes are checked before ffprobe even opens the file (#EXTM3U, ffconcat, other text).
   SONYA_INPUT_PROBE=off disables the check (rollback switch, env only).
"""
from __future__ import annotations

import json
import logging
import os
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# ── 1. params ────────────────────────────────────────────────────────────────

PATH_KEYS = frozenset({"work_dir", "sonya_ad_asset"})
PATH_SUFFIXES = ("_path", "_dir")
NESTED_PATH_KEYS = {"sonya_ad": frozenset({"asset"})}      # parent key -> child keys that are paths
_MAX_DEPTH = 6


def dev_params() -> bool:
    return str(os.environ.get("SONYA_DEV_PARAMS", "")).strip().lower() in ("1", "on", "true", "yes")


def _is_path_key(key: Any, parent: Optional[str]) -> bool:
    if not isinstance(key, str):
        return False
    k = key.strip().lower()
    if k in PATH_KEYS or k.endswith(PATH_SUFFIXES):
        return True
    return parent is not None and k in NESTED_PATH_KEYS.get(parent, ())


def _strip(obj: Any, parent: Optional[str], prefix: str, dropped: List[str], depth: int) -> Any:
    if depth > _MAX_DEPTH:
        return obj
    if isinstance(obj, dict):
        out: Dict[Any, Any] = {}
        for k, v in obj.items():
            name = f"{prefix}{k}"
            if _is_path_key(k, parent):
                dropped.append(name)
                continue
            out[k] = _strip(v, k if isinstance(k, str) else None, name + ".", dropped, depth + 1)
        return out
    if isinstance(obj, list):
        return [_strip(v, parent, f"{prefix}[{i}].", dropped, depth + 1) for i, v in enumerate(obj)]
    return obj


def sanitize_params(params: Any, job_id: Optional[str] = None) -> Tuple[Dict[str, Any], List[str]]:
    """-> (params without local-path keys, dropped key names). Non-dict -> ({}, [])."""
    if not isinstance(params, dict):
        return {}, []
    if dev_params():
        return params, []
    dropped: List[str] = []
    clean = _strip(params, None, "", dropped, 0)
    if dropped:
        logger.warning("[security] worker_params_dropped job_id=%s keys=%s", job_id, ",".join(dropped[:20]))
    return clean, dropped


# ── 2. media ─────────────────────────────────────────────────────────────────

REFUSE_FORMATS = frozenset({
    "hls", "applehttp", "dash", "concat", "ffconcat", "image2", "image2pipe", "tty", "ffmetadata", "lavfi",
    "sdp", "rtsp", "rtp", "data", "bin", "xbin", "adf", "idf", "ansi", "txt", "subviewer", "subviewer1", "srt",
    "ass", "webvtt", "microdvd", "mpl2", "mpsub", "jacosub", "pjs", "realtext", "sami", "stl", "vplayer",
    "lrc", "scc", "aqtitle", "imf", "mxg", "smjpeg", "fbdev", "x11grab", "avfoundation", "v4l2", "libcdio",
    "gif", "apng", "webp", "png", "jpeg", "jpegls", "bmp", "tiff", "svg", "psd", "pam", "pgm", "ppm", "pbm",
})
REFUSE_SUFFIXES = ("_pipe",)                    # png_pipe, jpeg_pipe, webp_pipe, svg_pipe ... = single images
_TEXT_MAGIC = (b"#EXTM3U", b"#EXT-X", b"ffconcat", b"<?xml", b"<MPD", b"<mpd", b"file ", b"[Script Info]",
               b"WEBVTT", b"#!", b"<!DOCTYPE", b"<html", b"<HTML")
PROBE_TIMEOUT_S = 60
USER_MESSAGE = "Файл не похож на видео. Загрузите ролик в формате mp4, mov, mkv или webm."


class MediaRejected(Exception):
    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.code = "INPUT_NOT_VIDEO"
        self.reason = reason
        self.detail = detail
        self.message = USER_MESSAGE


def probe_enabled() -> bool:
    return str(os.environ.get("SONYA_INPUT_PROBE", "on")).strip().lower() not in ("0", "off", "false", "no")


def _looks_textual(head: bytes) -> bool:
    s = head.lstrip(b"\xef\xbb\xbf").lstrip()            # BOM, blank lines
    if any(s.startswith(m) for m in _TEXT_MAGIC):
        return True
    if b"#EXTM3U" in head or b"#EXT-X-" in head:
        return True
    sample = head[:512]
    if not sample:
        return False
    printable = sum(1 for b in sample if 32 <= b < 127 or b in (9, 10, 13))
    return printable / len(sample) > 0.97 and b"\x00" not in sample       # real containers carry binary at once


def _format_refused(name: str) -> bool:
    return name in REFUSE_FORMATS or name.endswith(REFUSE_SUFFIXES)


def ffprobe_info(path: str, ffprobe: str = "ffprobe", timeout: float = PROBE_TIMEOUT_S) -> Dict[str, Any]:
    cmd = [ffprobe, "-v", "error", "-protocol_whitelist", "file", "-show_entries",
           "format=format_name:stream=codec_type,codec_name:stream_disposition=attached_pic",
           "-of", "json", "file:" + os.path.abspath(path)]
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if out.returncode != 0:
        raise MediaRejected("ffprobe_failed", (out.stderr or "").strip()[-200:])
    try:
        return json.loads(out.stdout or "{}")
    except ValueError as exc:
        raise MediaRejected("ffprobe_bad_json", str(exc)) from exc


def check_media(path: str, *, ffprobe: str = "ffprobe", require_video: bool = True,
                timeout: float = PROBE_TIMEOUT_S) -> Dict[str, Any]:
    """Raises MediaRejected if the file is not a plain local video container. -> {"format", "streams"} (or {} off)."""
    if not probe_enabled():
        return {}
    p = Path(path)
    try:
        with open(p, "rb") as fh:
            head = fh.read(4096)
    except OSError as exc:
        raise MediaRejected("unreadable", str(exc)) from exc
    if not head:
        raise MediaRejected("empty_file")
    if _looks_textual(head):
        raise MediaRejected("text_file", head[:24].decode("latin-1", "replace"))
    try:
        info = ffprobe_info(str(p), ffprobe=ffprobe, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise MediaRejected("ffprobe_timeout", f"{timeout}s") from exc
    except FileNotFoundError:                              # no ffprobe binary: every later step fails anyway
        logger.error("[security] ffprobe missing: media check skipped for %s", p.name)
        return {}
    fmt = str((info.get("format") or {}).get("format_name") or "").lower()
    names = [n.strip() for n in fmt.split(",") if n.strip()]
    if not names:
        raise MediaRejected("no_format")
    bad = [n for n in names if _format_refused(n)]
    if bad:
        raise MediaRejected("format_refused", ",".join(bad))
    streams = info.get("streams") or []
    video = [s for s in streams if s.get("codec_type") == "video"
             and not (s.get("disposition") or {}).get("attached_pic")]
    if require_video and not video:
        raise MediaRejected("no_video_stream", fmt)
    return {"format": fmt, "streams": len(streams), "video_streams": len(video)}
