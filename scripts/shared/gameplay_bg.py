"""«Геймплей-фон» (owner 2026-12-19): the talking clip on top, a «залипательное» gameplay video below (retention trick).

Frame 1080x1920: top 1080x960 = the speaker (9:8 crop of the source around the face — the face is never cut),
bottom 1080x960 = the user's gameplay (cover-crop of the middle), the clip's own speech is the only sound, the speech
subtitles sit on the seam, a small grey line «Фон: <название> · <автор>, <платформа>» sits at the bottom edge of the gameplay.

The user picks the gameplay in Discover; the site sends settings.gameplay_bg = {url, caption, title, author, platform}.
Only Вирал / Сторителлинг / Хуки (modes/virality) use it. ANY failure (bad link, download, ffmpeg) -> the clip is made the
usual way and the result says why: gameplay_bg_status = "failed:<code>"; the job never fails because of the background.

SAFETY: only http(s) links to youtube / rutube / vk / tiktok are accepted (host allow-list, no credentials / odd ports);
url_ingest.assert_safe_url (SSRF: private / loopback / metadata addresses) runs before any request; the download is bounded
(<= 1080p, <= MAX_DURATION_S, <= MAX_BYTES). Only the video track is used; the background's sound is never mapped.
Stdlib + yt-dlp via scripts/url_ingest (ffmpeg via subprocess)."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple
from urllib.parse import urlparse

logger = logging.getLogger(__name__)

W, H = 1080, 1920
HALF = 960                       # top and bottom are 1080 x 960
MAX_DURATION_S = int(os.environ.get("SONYA_GBG_MAX_DURATION_S", "900"))        # 15 min
MAX_BYTES = int(os.environ.get("SONYA_GBG_MAX_MB", "700")) * 1024 * 1024
MAX_HEIGHT = 1080
SECTION_S = 600                  # a longer video (typical: an hour of Subway Surfers) -> only this many seconds are fetched
MAX_SOURCE_S = int(os.environ.get("SONYA_GBG_MAX_SOURCE_S", str(4 * 3600)))     # …and only from videos up to 4 h
CAPTION_COLOR = "FFFFFF"         # white, drawn OVER the gameplay at CAPTION_ALPHA (owner 2026-12-19: «поверх, полупрозрачным»)
CAPTION_ALPHA = 0x66             # ASS alpha of the text: 0x00 opaque … 0xFF invisible; 0x66 = 60 % visible
CAPTION_OUTLINE_ALPHA = 0xB0     # thin dark rim (itself translucent): keeps white letters readable on a near-white gameplay
CAPTION_SHADOW_ALPHA = 0x90      # soft shadow behind the letters
CAPTION_SIZE = 32
CAPTION_MARGIN_BOTTOM = 150      # px from the frame bottom to the text baseline (inside the safe zone)
CAPTION_MAX_W = 940.0            # px of text (frame 1080, 70 px of air on each side)
STATUS_OK = "ok"

# host (exact or subdomain) -> platform title
_HOSTS: Dict[str, str] = {"youtube.com": "YouTube", "youtu.be": "YouTube", "rutube.ru": "Rutube", "vk.com": "VK",
                          "vkvideo.ru": "VK", "tiktok.com": "TikTok"}
_CTRL = re.compile(r"[\x00-\x1f\x7f​-‏‪-‮⁦-⁩]")


class GameplayBgError(Exception):
    """.code is the short reason that goes into gameplay_bg_status (failed:<code>)."""

    def __init__(self, code: str, detail: str = ""):
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code = code


# ── validation ──────────────────────────────────────────────────────────────────────────────────────────

def platform_of(url: str) -> Optional[str]:
    """«YouTube» | «Rutube» | «VK» | «TikTok» for an allowed https/http link, else None (credentials / odd port -> None)."""
    try:
        p = urlparse(str(url or "").strip())
        host = (p.hostname or "").lower().rstrip(".")
        port = p.port
    except ValueError:
        return None
    if p.scheme not in ("http", "https") or not host or p.username or p.password or port not in (None, 80, 443):
        return None
    for base, title in _HOSTS.items():
        if host == base or host.endswith("." + base):
            return title
    return None


def _clean(v: Any, n: int) -> str:
    return re.sub(r"\s+", " ", _CTRL.sub("", str(v or ""))).strip()[:n]


def normalize(spec: Any) -> Optional[Dict[str, Any]]:
    """settings.gameplay_bg -> {"url","caption","title","author","platform"} or None (no / invalid spec). The platform is
    always derived from the link, never taken from the client; caption defaults to True."""
    if not isinstance(spec, Mapping):
        return None
    url = str(spec.get("url") or "").strip()
    plat = platform_of(url) if len(url) <= 600 else None
    if not plat:
        return None
    cap = spec.get("caption", True)
    return {"url": url, "caption": cap if isinstance(cap, bool) else True,
            "title": _clean(spec.get("title"), 120), "author": _clean(spec.get("author"), 80), "platform": plat}


def spec_from_params(params: Optional[Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
    p = params or {}
    s = p.get("settings") if isinstance(p.get("settings"), dict) else {}
    return normalize(p.get("gameplay_bg") or s.get("gameplay_bg"))


# ── caption ─────────────────────────────────────────────────────────────────────────────────────────────

def caption_text(spec: Mapping[str, Any]) -> str:
    """«Фон: <название> · <автор>, <платформа>»; a missing title / author just drops out."""
    title, author, plat = spec.get("title") or "", spec.get("author") or "", spec.get("platform") or ""
    head = f"{title} · {author}" if title and author else (title or author)
    body = f"{head}, {plat}" if head and plat else (head or plat)
    return f"Фон: {body}" if body else "Фон"


def _width_fn(size: int = CAPTION_SIZE):
    try:
        from scripts.shared.subtitle_styles import _text_width
        return lambda t: _text_width(t, "Montserrat SemiBold", size)
    except Exception:                       # no PIL: a safe average-glyph estimate
        return lambda t: len(t) * size * 0.62


def fit_caption(spec: Mapping[str, Any], max_w: float = CAPTION_MAX_W, size: int = CAPTION_SIZE) -> str:
    """The one-line caption that fits in max_w px: the TITLE is shortened with «…» first (author and platform stay);
    only if even a short title does not fit does the author go. The text never leaves the frame."""
    width = _width_fn(size)
    full = caption_text(spec)
    if width(full) <= max_w:
        return full
    title = spec.get("title") or ""
    for keep_author in (True, False):
        rest = dict(spec, **({} if keep_author else {"author": ""}))
        if not title:
            continue
        t = title
        while len(t) > 6:
            t = t[:-1].rstrip()
            cand = caption_text(dict(rest, title=t + "…"))
            if width(cand) <= max_w:
                return cand
    # no usable title: author / platform alone, cut hard if it still does not fit
    out = caption_text(dict(spec, title=""))
    while len(out) > 4 and width(out) > max_w:
        out = out[:-2].rstrip() + "…"
    return out


def caption_ass(spec: Mapping[str, Any], duration: float) -> str:
    """ASS of the grey source line for the whole clip (bottom-centre of the frame, i.e. the bottom edge of the gameplay)."""
    text = fit_caption(spec).replace("\\", "").replace("{", "(").replace("}", ")").replace("\n", " ")
    end = max(0.1, float(duration))
    t = lambda s: f"{int(s // 3600)}:{int(s % 3600 // 60):02d}:{s % 60:05.2f}"                    # noqa: E731
    bgr = CAPTION_COLOR[4:6] + CAPTION_COLOR[2:4] + CAPTION_COLOR[0:2]
    return "\n".join([
        "[Script Info]", "ScriptType: v4.00+", f"PlayResX: {W}", f"PlayResY: {H}", "WrapStyle: 2",
        "ScaledBorderAndShadow: yes", "", "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, "
        "Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, "
        "MarginL, MarginR, MarginV, Encoding",
        # picked by eye on white / green / near-black gameplay (2026-12-19): text 60 %, thin 31 % rim, soft shadow
        f"Style: GbgCap,Montserrat SemiBold,{CAPTION_SIZE},&H{CAPTION_ALPHA:02X}{bgr},&H{CAPTION_ALPHA:02X}{bgr},"
        f"&H{CAPTION_OUTLINE_ALPHA:02X}000000,&H{CAPTION_SHADOW_ALPHA:02X}000000,0,0,0,0,100,100,0.3,0,1,1.6,1.4,2,70,70,{CAPTION_MARGIN_BOTTOM},1",
        "", "[Events]", "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
        f"Dialogue: 0,{t(0)},{t(end)},GbgCap,,0,0,0,,{{\\blur0.8}}{text}", ""])


# ── the background file (download once, cache by link) ─────────────────────────────────────────────────

def _cache_name(url: str) -> str:
    return "gbg_" + hashlib.sha1(url.encode("utf-8")).hexdigest()[:16]


def _probe(ffprobe: str, path: str) -> Dict[str, Any]:
    r = subprocess.run([ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream=width,height:format=duration", "-of", "json", path],
                       capture_output=True, text=True, timeout=60)
    j = json.loads(r.stdout or "{}")
    st = (j.get("streams") or [{}])[0]
    return {"width": int(st.get("width") or 0), "height": int(st.get("height") or 0),
            "duration": float((j.get("format") or {}).get("duration") or 0)}


def _ffprobe_of(ffmpeg: str) -> str:
    return str(Path(ffmpeg).with_name("ffprobe")) if os.sep in ffmpeg else "ffprobe"


def section_plan(duration: Any, url: str) -> Optional[Tuple[int, int]]:
    """None = take the whole video (<= MAX_DURATION_S); (start_s, length_s) = fetch only that part of a long one (fixed per link,
    skips the first minute: intros); raises too_long past MAX_SOURCE_S."""
    if not duration or float(duration) <= MAX_DURATION_S:
        return None
    d = float(duration)
    if d > MAX_SOURCE_S:
        raise GameplayBgError("too_long", f"{int(d)}s")
    import random
    lo, hi = min(60.0, d - SECTION_S), d - SECTION_S - 5
    return int(random.Random("gbg:" + url).uniform(max(0.0, lo), max(lo, hi))) // 5 * 5, SECTION_S


def _download(spec: Mapping[str, Any], dest_dir: Path) -> Tuple[str, Dict[str, Any]]:
    """The real network part (tests replace it). Returns (local file, {"title","author"} from the platform)."""
    from scripts import url_ingest as ui
    url = spec["url"]
    try:
        ui.assert_safe_url(url)                           # SSRF: before any request
    except ui.UrlIngestError as exc:
        raise GameplayBgError("unsafe_url", str(exc)[:120])
    if not ui.YT_DLP_AVAILABLE:
        raise GameplayBgError("downloader_missing")
    plat = {"YouTube": "youtube", "Rutube": "rutube", "VK": "vk", "TikTok": "tiktok"}[spec["platform"]]
    opts = {"quiet": True, "no_warnings": True, "skip_download": True, "noplaylist": True, "socket_timeout": 30,
            "http_headers": {"User-Agent": ui._UA}, **ui._youtube_opts(plat)}
    target = ui.canonical_url(url, plat)
    try:
        try:
            with ui.yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(target, download=False) or {}
        except Exception as exc0:                         # noqa: BLE001 - YouTube «confirm you're not a bot»: the same cookie retry as url_ingest.probe
            if not (plat == "youtube" and ui._is_bot_check(exc0) and ui.cookies_configured()):
                raise
            with ui._CookieCopy() as ck:
                with ui.yt_dlp.YoutubeDL({**opts, "cookiefile": ck}) as ydl:
                    info = ydl.extract_info(target, download=False) or {}
    except Exception as exc:                              # noqa: BLE001
        raise GameplayBgError("probe_failed", type(exc).__name__)
    if info.get("is_live") or info.get("live_status") in ("is_live", "is_upcoming"):
        raise GameplayBgError("live")
    dur = info.get("duration")
    section = section_plan(dur, url)
    size = info.get("filesize") or info.get("filesize_approx")
    if size and size > MAX_BYTES:
        raise GameplayBgError("too_big")
    try:
        path, _ext = ui._download_via_ytdlp(url, plat, tempfile.mkdtemp(prefix="sonya_gbg_"), None,
                                            max_bytes=MAX_BYTES, max_height=MAX_HEIGHT,
                                            **({"trim_sec": section[1], "trim_start": section[0]} if section else {}))
    except Exception as exc:                              # noqa: BLE001
        raise GameplayBgError("download_failed", type(exc).__name__)
    return path, {"title": _clean(info.get("title"), 120), "author": _clean(info.get("uploader") or info.get("channel"), 80)}


_FETCH_LOCK = threading.Lock()       # clips of one job render in parallel threads: the background is fetched once
_FAILED: Dict[str, Tuple[float, str]] = {}   # cache dir|link -> (when, code): a failed link is not retried by every clip of the job
FAILED_TTL_S = 600


def fetch(spec: Mapping[str, Any], cache_dir: Path, ffmpeg: str, *, download=None) -> Dict[str, Any]:
    key = f"{cache_dir}|{spec['url']}"                    # per project cache: another job (another try) starts clean
    with _FETCH_LOCK:
        bad = _FAILED.get(key)
        if bad and time.time() - bad[0] < FAILED_TTL_S:
            raise GameplayBgError(bad[1])
        try:
            return _fetch(spec, cache_dir, ffmpeg, download=download)
        except GameplayBgError as exc:
            _FAILED[key] = (time.time(), exc.code)
            raise


def _fetch(spec: Mapping[str, Any], cache_dir: Path, ffmpeg: str, *, download=None) -> Dict[str, Any]:
    """Local, checked background for ``spec``: {"path","duration","width","height","title","author"}. Cached by link in
    cache_dir (a second clip / job of the same project does not download again). Raises GameplayBgError(code)."""
    download = download or _download
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    base = cache_dir / _cache_name(spec["url"])
    mp4, meta_f = base.with_suffix(".mp4"), base.with_suffix(".json")
    ffprobe = _ffprobe_of(ffmpeg)
    if mp4.is_file() and meta_f.is_file():
        try:
            m = json.loads(meta_f.read_text(encoding="utf-8"))
            if m.get("duration", 0) > 0:
                return dict(m, path=str(mp4))
        except (OSError, ValueError):
            pass
    src, names = download(spec, cache_dir)
    try:
        pr = _probe(ffprobe, src)
    except Exception as exc:                              # noqa: BLE001
        raise GameplayBgError("unreadable", type(exc).__name__)
    if pr["width"] <= 0 or pr["height"] <= 0 or pr["duration"] < 3:
        raise GameplayBgError("no_video")
    if pr["duration"] > MAX_DURATION_S + 5:
        raise GameplayBgError("too_long", f"{int(pr['duration'])}s")
    _move(src, mp4)
    meta = {**pr, "title": names.get("title", ""), "author": names.get("author", "")}
    meta_f.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    return dict(meta, path=str(mp4))


def _move(a: str, b: Path) -> None:
    import shutil
    shutil.move(a, str(b))


# ── which part of the background plays ─────────────────────────────────────────────────────────────────

def segment_plan(bg_duration: float, need: float, seed: Any) -> Dict[str, float]:
    """Deterministic (same clip -> same part) random start; a background shorter than the clip loops from its start."""
    from scripts.shared import split_filler
    return split_filler.segment_plan(bg_duration, need, seed)


# ── the speaker's half: 9:8 crop instead of cutting a 9:16 crop in two ─────────────────────────────────

def _window_9x8(W_: int, H_: int) -> Tuple[int, int]:
    """Largest exact 9:8 window (9m x 8m, m even) inside the source."""
    m = min(W_ // 9, H_ // 8)
    m -= m % 2
    m = max(2, m)
    return 9 * m, 8 * m


def face_center_y(analysis: Optional[Mapping[str, Any]], start: float, dur: float) -> Optional[float]:
    """Median vertical centre (source px) of the first face in the clip's samples; None without faces."""
    ys = []
    for s in (analysis or {}).get("samples", []):
        if start - 0.5 <= s.get("t", -1e9) <= start + dur + 0.5 and s.get("faces"):
            b = s["faces"][0]
            ys.append(float(b[1]) + float(b[3]) / 2.0)
    if not ys:
        return None
    ys.sort()
    return ys[len(ys) // 2]


def top_track(track: Dict[str, Any], src_w: int, src_h: int, face_y: Optional[float] = None) -> Dict[str, Any]:
    """The crop track of the 1080x960 speaker half. A plain moving crop (the usual case) becomes a 9:8 window on the SAME
    horizontal path, so the face stays in frame and no zoom is added; vertically a landscape source has no slack (full
    height) and a portrait source is placed on the face. Anything the 9:8 window cannot follow safely (game / fit /
    closeup / split / caption-blur layouts, a portrait source without a found face) is rendered as the usual 9:16 picture
    and set, whole, on a blurred copy of itself («gbg_wrap») — slower to read, but nothing is ever cut."""
    if track.get("layout") == "fit":              # the user's own «fit» choice: the whole frame, scaled into the half
        return dict(track, out_h=HALF)
    plain = (track.get("layout") not in ("game", "fit") and not track.get("closeup") and not track.get("split")
             and not track.get("caption_blur") and not track.get("tpl") and track.get("keyframes")
             and track.get("crop_w") and track.get("crop_h"))
    if not plain:
        return dict(track, gbg_wrap=True)
    ww, wh = _window_9x8(int(src_w), int(src_h))
    slack = int(src_h) - wh
    if slack <= 2:
        y = 0
    elif face_y is not None:
        y = int(max(0, min(slack, face_y - 0.40 * wh))) // 2 * 2
    elif slack <= 0.06 * src_h:
        y = slack // 2 // 2 * 2
    else:
        return dict(track, gbg_wrap=True)
    cw, max_x = int(track["crop_w"]), int(src_w) - ww
    keys = [[t, int(max(0, min(max_x, round(x + cw / 2.0 - ww / 2.0)))) // 2 * 2] for t, x in track["keyframes"]]
    return dict(track, crop_w=ww, crop_h=wh, y=y, keyframes=keys, out_h=HALF, gbg_top=True)


# ── composing ───────────────────────────────────────────────────────────────────────────────────────────

def _ass_filter(path: str, fontsdir: str) -> str:
    def esc(s: str) -> str:
        s = s.replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")
        for ch in "\\'[],;":
            s = s.replace(ch, "\\" + ch)
        return s
    return f"ass=filename={esc(path)}:fontsdir={esc(fontsdir)}"


def build_cmd(ffmpeg: str, top_clip: str, bg: str, out: str, need: float, plan: Mapping[str, float],
              ass: Optional[str], cap_ass: Optional[str], fontsdir: str, enc: Optional[List[str]] = None,
              glass_mask: Optional[str] = None) -> List[str]:
    pre = ["-stream_loop", str(int(plan["loops"]))] if plan.get("loops") else []
    g = (f"[1:v]scale={W}:{HALF}:force_original_aspect_ratio=increase,crop={W}:{HALF},setsar=1,fps=30[b];"
         f"[0:v]setsar=1,fps=30[t];[t][b]vstack=inputs=2[v0]")
    tail = "[v0]"
    if glass_mask and ass:
        from scripts.shared.crop.smart_crop_adapter import _glass_graph
        g += ";[v0]" + _glass_graph("null", glass_mask) + "[v1]"
        tail = "[v1]"
    chain = [f for f in (_ass_filter(ass, fontsdir) if ass else None, _ass_filter(cap_ass, fontsdir) if cap_ass else None) if f]
    g += f";{tail}{','.join(chain) if chain else 'null'}[v]"
    return [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-i", top_clip, *pre, "-ss", str(plan["ss"]),
            "-i", bg, "-filter_complex", g, "-map", "[v]", "-map", "0:a?", "-t", f"{need:.3f}",   # the background's audio is never mapped
            *(enc or ["-c:v", "libx264", "-crf", "18", "-preset", "medium"]),
            "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", out]


def apply(top_clip: str, out: str, bg: Mapping[str, Any], spec: Mapping[str, Any], *, seed: Any, ass: Optional[str],
          work_dir: Path, ffmpeg: str, report: Dict[str, Any], enc: Optional[List[str]] = None) -> bool:
    """top_clip (1080x960, speech audio, no burned subtitles) + the background -> out (1080x1920). The speech subtitles
    (ass, written for the seam) and the grey source line are burned in the same pass. False (and report says why) on failure."""
    from scripts.shared.subtitle_styles import FONTS_DIR
    ffprobe = _ffprobe_of(ffmpeg)
    try:
        need = _probe(ffprobe, top_clip)["duration"]
        plan = segment_plan(float(bg["duration"]), need, seed)
    except Exception as exc:                              # noqa: BLE001
        report["gameplay_bg_status"] = f"failed:probe_{type(exc).__name__}"
        return False
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    cap = None
    if spec.get("caption", True):
        cap = str(work_dir / (Path(out).stem + "_gbgcap.ass"))
        named = dict(spec, title=spec.get("title") or bg.get("title") or "",       # a pasted link has no name: the
                     author=spec.get("author") or bg.get("author") or "")        # one the download found is used
        Path(cap).write_text(caption_ass(named, need), encoding="utf-8")
    glass = None
    if ass:
        gj = Path(ass).with_suffix(".glass.json")
        if gj.is_file():
            from scripts.shared.subtitle_styles import glass_mask_ass
            glass = Path(ass).with_suffix(".glassmask.ass")
            glass.write_text(glass_mask_ass(json.loads(gj.read_text(encoding="utf-8"))), encoding="utf-8")
    cwd = str(Path(ass).parent) if ass else None
    cmd = build_cmd(ffmpeg, top_clip, str(bg["path"]), out, need, plan, str(Path(ass).resolve()) if ass else None, cap,
                    str(FONTS_DIR), enc, glass.name if glass else None)
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, cwd=cwd, timeout=max(300, int(need * 12)))
    except subprocess.TimeoutExpired:
        report["gameplay_bg_status"] = "failed:timeout"
        return False
    finally:
        if cap:
            try:
                os.remove(cap)
            except OSError:
                pass
    if r.returncode != 0 or not Path(out).is_file():
        logger.warning("[gameplay_bg] compose failed: %s", r.stderr[-300:])
        report["gameplay_bg_status"] = "failed:ffmpeg"
        return False
    report["gameplay_bg_status"] = STATUS_OK
    report["gameplay_bg"] = {"url": spec["url"], "title": spec.get("title") or bg.get("title") or "",
                             "author": spec.get("author") or bg.get("author") or "", "platform": spec["platform"],
                             "start_s": plan["ss"], "caption": bool(spec.get("caption", True))}
    return True


def prepare(params: Mapping[str, Any], cache_dir: Path, ffmpeg: str, report: Dict[str, Any], *, download=None) -> Optional[Dict[str, Any]]:
    """Once per job: {"spec", "bg"} ready for the clips, or None (no gameplay_bg asked / it failed -> report says why).
    Never raises."""
    spec = spec_from_params(params)
    if spec is None:
        raw = (params.get("gameplay_bg") or (params.get("settings") or {}).get("gameplay_bg")) if isinstance(params, Mapping) else None
        if raw:
            report["gameplay_bg_status"] = "failed:bad_url"
        return None
    return prepare_spec(spec, cache_dir, ffmpeg, report, download=download)


def prepare_spec(spec: Mapping[str, Any], cache_dir: Path, ffmpeg: str, report: Dict[str, Any], *, download=None) -> Optional[Dict[str, Any]]:
    """The same for an already normalised spec (the streamer keeps it in its crop hints and prepares it per clip: the cache
    makes that free). Never raises."""
    spec = normalize(spec)
    if spec is None:
        report["gameplay_bg_status"] = "failed:bad_url"
        return None
    from scripts.shared.crop import smart_crop_adapter as sca
    if (sca.OUTPUT_WIDTH, sca.OUTPUT_HEIGHT) != (W, H):               # «2K» jobs: layout is 1080x1920 only
        report["gameplay_bg_status"] = "failed:output_size"
        return None
    try:
        bg = fetch(spec, cache_dir, ffmpeg, download=download)
    except GameplayBgError as exc:
        logger.warning("[gameplay_bg] background unavailable: %s", exc)
        report["gameplay_bg_status"] = f"failed:{exc.code}"
        return None
    except Exception as exc:                              # noqa: BLE001 - the clip must still be made
        logger.warning("[gameplay_bg] background error: %s", type(exc).__name__)
        report["gameplay_bg_status"] = f"failed:{type(exc).__name__}"[:40]
        return None
    return {"spec": spec, "bg": bg}
