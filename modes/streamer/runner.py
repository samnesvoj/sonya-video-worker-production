"""
modes/streamer/runner.py
========================
Streamer mode v2 (2026-11-10): highlights from a long stream VOD, rendered like SONYA Cut.

Why v2 (measured on real streams, see docs/STREAMER_V2.md):
  * v1 never found moments: the yuvelirochka analyzer/clipper it imported does not exist
    (`from modes.streamer.legacy.analyzer import analyze` raises ImportError), so every stream fell
    back to ONE clip of the first 30 s (`_fallback_segments` with lip sync off);
  * v1 looked bad: three lossy encodes (ffmpeg cut at CRF 18 → OpenCV `mp4v` frame writer with no
    bitrate → ffmpeg-python default CRF 23), a Haar face crop at the source's own size (608x1080 from
    1080p, never 1080x1920), no webcam / game layout at all.

v2 pipeline (analysis ONCE, render per clip):
  analyze()     ASR words (GigaAM) + per-second signals of the whole VOD (scripts/shared/stream_signals:
                voice loudness/pitch, speech rate, reaction words, game cuts/flashes, chat density when the VOD
                has chat) → moments from whole sentences, 25–60 s, hook first (scripts/shared/stream_moments)
                → optional Gemini editor (analysis only, ≤ 10 ₽) → word-exact boundaries (scripts/shared/boundaries).
  compose_one() per-clip YuNet analysis → game layout «веб-камера сверху, игра снизу» when a steady webcam
                face is found (optionally the webcam_detector box), else the Cut person/centre crop →
                burned subtitles → ONE ffmpeg pass from the original source (lanczos, 6 Mb/s NVENC / libx264).

Segment contract (canonical): {"start_sec", "duration_sec", "score", "source", ...extra}. Extra keys used by
compose_one(): "words" (the clip's ASR words, for subtitles), "hook", "keywords".
"""
from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(_ROOT))

STREAMER_VERSION = "streamer-v2"


def _flag(name: str, default: str = "true") -> bool:
    return os.environ.get(name, default).strip().lower() in ("1", "true", "yes", "on")


def streamer_crop(params: Dict[str, Any], input_video_path: str, work_dir: str) -> Dict[str, Any]:
    """Crop/render settings of the streamer recipe (Cut renderer with the game layout)."""
    from scripts.shared.cut_profile import SITE_STYLES, DEFAULT_STYLE, _sha256, ffmpeg_has_ass
    settings = params.get("settings") if isinstance(params.get("settings"), dict) else {}
    crop: Dict[str, Any] = {"mode": "tracked", "analysis": "per_clip", "layout": "game",
                            "source_sha256": params.get("source_sha256") or _sha256(input_video_path),
                            "clip_cache_dir": str(Path(work_dir) / "vision" / "clips"),
                            "webcam_detector": bool(params.get("webcam_detector",
                                                               _flag("STREAMER_WEBCAM_DETECTOR", "false")))}
    crop.update({k: v for k, v in (params.get("crop") or {}).items() if k in ("layout", "webcam_detector")})
    # owner 2026-11-10: dynamic clips — pauses > 0.7 s cut out, a hook title for the first ~3 s
    crop["jump_cuts"] = bool(params.get("jump_cuts", settings.get("jumpCuts", _flag("STREAMER_JUMP_CUTS", "true"))))
    crop["jump_gap"] = float(params.get("jump_gap", 0.7))
    crop["hook_title"] = bool(params.get("hook_title", settings.get("hookTitle", _flag("STREAMER_HOOK_TITLE", "true"))))
    ad = sonya_ad_settings(params, settings)
    if ad:
        crop["sonya_ad"] = ad
    from scripts.shared import split_filler
    filler = split_filler.normalize(params, settings)          # bottom_filler none|gameplay|asmr (+ filler_id, filler_top_h)
    if filler["mode"] != "none":
        crop["bottom_filler"] = filler
    from scripts.shared import gameplay_bg
    gbg_spec = gameplay_bg.spec_from_params(params)           # «Геймплей-фон» (2026-12-19): settings.gameplay_bg, validated
    if gbg_spec:
        crop["gameplay_bg"] = gbg_spec                        # travels with the crop hints (batch flow: analysis -> compose)
    # layout_template 1..5 (site choice; default 1 = webcam on top / game below), nick for template 5's caption
    from scripts.shared.crop.stream_templates import normalize_template
    crop["layout_template"] = normalize_template(params.get("layout_template", settings.get("streamer_layout", settings.get("layoutTemplate"))))
    nick = params.get("streamer_name") or settings.get("streamerName")
    if nick:
        crop["streamer_name"] = str(nick)[:60]
    from scripts.shared.cut_profile import site_subtitle_style
    style = site_subtitle_style(settings)
    # owner 2026-11-18: «пусть субтитры будут как наши жёлтые, но цвет фиолетово-розово-оранжевый» — the wizard's
    # default «viral» means the gradient here; minimal / basic stay as chosen. STREAMER_SUB_STYLE=viral = old yellow.
    if style == DEFAULT_STYLE:
        style = os.environ.get("STREAMER_SUB_STYLE", "gradient").strip().lower() or DEFAULT_STYLE
    if style not in ("none", "off"):
        preset, font = SITE_STYLES.get(style, SITE_STYLES[DEFAULT_STYLE])
        crop["subtitles"] = {"mode": "burn", "burn_supported": ffmpeg_has_ass(), "style": preset, "hook": False,
                             **({"font": font} if font else {})}
    return crop


SONYA_AD_ASSET = "sonya_ad_streamer.mp4"        # models dir: common/sonya_ad_streamer.mp4 (mode.yaml, optional)


def sonya_ad_settings(params: Dict[str, Any], settings: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """SONYA's own short ad inside each clip (owner 2026-11-10: «вставляй между делом рекламу SONYA», at ~40 %
    of the clip on a pause between phrases). On / off: params["sonya_ad"] > settings["sonyaAd"] (site toggle) >
    STREAMER_SONYA_AD (default off). Asset: params["sonya_ad_asset"] > STREAMER_SONYA_AD_ASSET > models dir.
    -> {"path", "at"} or None (off, or the file is missing: the clip is rendered without it, with a warning)."""
    on = params.get("sonya_ad", settings.get("sonyaAd"))
    if on is None:
        on = _flag("STREAMER_SONYA_AD", "false")
    if isinstance(on, dict):
        cfg, on = dict(on), on.get("enabled", True)
    else:
        cfg = {}
    if not on:
        return None
    path = cfg.get("asset") or params.get("sonya_ad_asset") or os.environ.get("STREAMER_SONYA_AD_ASSET")
    if not path:
        from scripts.shared.model_paths import model_file
        path = str(model_file("common", SONYA_AD_ASSET))
    try:
        at = min(0.6, max(0.25, float(cfg.get("at", params.get("sonya_ad_at", 0.4)))))
    except (TypeError, ValueError):
        at = 0.4
    from scripts.shared.jumpcut import AD_SLOTS, DEFAULT_AD_SLOT
    slot = str(cfg.get("slot") or params.get("ad_slot") or settings.get("adSlot")
               or os.environ.get("STREAMER_AD_SLOT") or DEFAULT_AD_SLOT).strip().lower()
    return {"path": str(path), "at": at, "slot": slot if slot in AD_SLOTS else DEFAULT_AD_SLOT}


def _loudness(path: str, pieces: List[Any], ff: str) -> Optional[float]:
    """Integrated loudness (LUFS) of the clip's audio pieces (ebur128), None when unknown."""
    import re
    import subprocess
    vals = []
    for a, d in pieces[:6]:
        r = subprocess.run([ff, "-hide_banner", "-nostdin", "-ss", f"{a:.3f}", "-t", f"{d:.3f}", "-i", path, "-vn",
                            "-af", "ebur128", "-f", "null", "-"], capture_output=True, text=True, timeout=120)
        m = re.findall(r"I:\s+(-?[0-9.]+) LUFS", r.stderr or "")
        if m and float(m[-1]) > -70:
            vals.append((float(m[-1]), d))
    if not vals:
        return None
    import math
    tot = sum(d for _, d in vals)
    return round(10 * math.log10(sum(10 ** (v / 10) * d for v, d in vals) / tot), 2)


def _source_info(path: str) -> Dict[str, Any]:
    import subprocess
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                          "stream=codec_type,width,height,avg_frame_rate:format=duration", "-of", "json", path],
                         capture_output=True, text=True)
    d = json.loads(out.stdout or "{}")
    sts = d.get("streams") or []
    st = next((x for x in sts if x.get("codec_type") == "video"), sts[0] if sts else {})
    try:
        n, _, dd = str(st.get("avg_frame_rate") or "30/1").partition("/")
        fps = float(n) / float(dd or 1)
    except (ValueError, ZeroDivisionError):
        fps = 30.0
    fps = 30.0 if not 10 <= fps <= 61 else (60.0 if fps > 45 else (30.0 if fps > 27 else fps))
    return {"width": int(st.get("width") or 0), "height": int(st.get("height") or 0),
            "duration": float((d.get("format") or {}).get("duration") or 0.0), "fps": fps,
            "has_audio": any(x.get("codec_type") == "audio" for x in sts)}


def _chat_path(params: Dict[str, Any], input_video_path: str) -> Optional[str]:
    """Chat replay of the VOD: params["chat_path"], else a yt-dlp ``<name>.live_chat.json`` next to the source."""
    p = params.get("chat_path")
    if p and os.path.isfile(p):
        return p
    from scripts.shared.stream_chat import wait_pending   # the worker may still be fetching it (stream_chat.start_background)
    wait_pending(input_video_path, float(os.environ.get("STREAMER_CHAT_WAIT_SEC", "180")))
    sib = Path(input_video_path).with_suffix(".live_chat.json")
    return str(sib) if sib.is_file() else None


def select_engine(params: Dict[str, Any]) -> str:
    """Moment engine: "viral" (stream-moments-v3, the Viral peak engine + stream rules) or "classic" (v2).
    params["moments_engine"] (A/B, re-runs) > env STREAMER_SELECT > default."""
    v = str(params.get("moments_engine") or os.environ.get("STREAMER_SELECT") or DEFAULT_ENGINE).strip().lower()
    return v if v in ("viral", "classic") else DEFAULT_ENGINE


DEFAULT_ENGINE = "viral"

# 2026-12-04 (first paying buyer 086bd757 got the stream's «мы запустились?» intro, fallback score −2.65): the last
# fallback tiers (relaxed phrase rules −2, energy peaks −3 with speech present) below this score are not delivered —
# fewer clips with an honest reason instead of filler; none left → the job fails WEAK_MOMENTS (quota refunded by
# the DB trigger 025). Energy clips of a stream WITHOUT speech (pure gameplay) are kept: there is nothing better.
WEAK_SCORE = float(os.environ.get("STREAMER_WEAK_SCORE", "-1.5"))
WEAK_CODE = "WEAK_MOMENTS"
WEAK_MESSAGE = ("В видео мало речи и событий — сильных моментов для клипов не нашлось. "
                "Обработка не списана, попробуйте видео подлиннее или с игрой/разговором.")
WEAK_NOTICE = "В видео мало речи и событий — клипов меньше обычного"


class WeakMoments(RuntimeError):
    """Only weak fallback moments in the video (gpu_worker → fail WEAK_MOMENTS, no retry, quota back)."""

    def __init__(self, detail: str = "") -> None:
        super().__init__(f"{WEAK_CODE}: {detail}" if detail else WEAK_CODE)
        self.code = WEAK_CODE
        self.message = WEAK_MESSAGE


def is_weak(seg: Dict[str, Any], threshold: Optional[float] = None) -> bool:
    """A last-tier fallback moment below the bar (see WEAK_SCORE)."""
    thr = WEAK_SCORE if threshold is None else threshold
    if int(seg.get("tier") or 0) < 2:
        return False
    if "(no speech)" in str(seg.get("selection_reason") or ""):
        return False
    return float(seg.get("score") or 0.0) < thr


def _drop_weak(segments: List[Dict[str, Any]], selection: Dict[str, Any], warnings: List[str]) -> List[Dict[str, Any]]:
    if not _flag("STREAMER_WEAK_GATE", "true"):
        return segments
    keep = [s for s in segments if not is_weak(s)]
    weak = [s for s in segments if is_weak(s)]
    if weak:
        selection["weak_dropped"] = [{"start": round(s["start_sec"], 2), "score": round(s["score"], 3),
                                      "reason": s.get("selection_reason")} for s in weak]
        selection["notice"] = WEAK_NOTICE
        warnings.append(f"weak_moments_dropped: {len(weak)} below {WEAK_SCORE} (kept {len(keep)})")
    return keep


def analyze(
    input_video_path: str,
    output_dir: str,
    params: Optional[Dict[str, Any]] = None,
    progress_callback=None,
) -> Dict[str, Any]:
    """One expensive pass: ASR + stream signals → ranked moment segments (the editor's pool order).
    Does not render. Returns {"segments", "crop_hints", "warnings", "selection", "webcam_boxes_found",
    "active_speaker_segs"} (the last two kept for the batch API's analysis.json shape)."""
    params = dict(params or {})
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    work = Path(params.get("work_dir") or (out.parent / "streamer_work"))
    crop = streamer_crop(params, input_video_path, str(work))

    from scripts.shared.enhancers.sonya_enhancer import enrich_video_for_mode
    enrichment = enrich_video_for_mode(input_video_path=input_video_path, output_dir=str(out), mode="streamer",
                                       params=dict(params, crop=crop), progress_callback=progress_callback)
    warnings: List[str] = list(enrichment.get("warnings") or [])
    words = enrichment.get("word_timestamps") or []
    if not words and any("word_timestamps" in str(w) or "asr" in str(w).lower() for w in warnings):
        raise RuntimeError("ASR_FAILED: no word timestamps - streamer moments need speech recognition ("
                           + "; ".join(warnings)[:300] + ")")        # an ASR outage → retry, not a silent cut
    if words:
        from scripts.shared.glossary import apply as apply_glossary
        words = apply_glossary(words, params.get("glossary"))
    else:   # owner 2026-11-18: no speech is not an error by itself — a loud game / music stream still gets clips
        warnings.append("asr_no_words: clips from the audio energy only")

    info = _source_info(input_video_path)
    n_sec = int(max([float(info["duration"] or 0)] + [float(w.get("end", 0)) for w in words])) + 1

    from scripts.shared import stream_signals as ss
    from scripts.shared.crop.smart_crop_adapter import ffmpeg_bin
    ff = ffmpeg_bin()
    sig: Dict[str, Any] = {}
    try:
        a = ss.audio_signals(input_video_path, ff, str(work / "signals" / "audio.json"))
        sig.update(loud=a["loud"], pitch=a["pitch"], db=a.get("db") or [])
    except Exception as exc:
        warnings.append(f"audio_signals_failed: {exc}")
    if progress_callback:
        progress_callback("analyzing", 0.80)
    sp = ss.speech_signals(words, n_sec)
    sig.update(rate=sp["rate"], react=sp["react"])
    if _flag("STREAMER_VISUAL_SIGNALS", "true") and params.get("visual_signals", True):
        try:
            hw = os.environ.get("STREAMER_HWACCEL") or None
            v = ss.visual_signals(input_video_path, ff, str(work / "signals" / "visual.json"), hwaccel=hw)
            sig.update(flash=v["flash"], cut=v["cut"])
        except Exception as exc:
            warnings.append(f"visual_signals_failed: {exc}")
    chat_meta: Dict[str, Any] = {"status": "no_chat"}
    cp = _chat_path(params, input_video_path)
    if cp:
        try:
            c = ss.chat_signals(ss.chat_times(cp), n_sec)
            chat_meta = {"status": "ok" if any(c["chat"]) else "too_few_messages", "messages": c["messages"]}
            if any(c["chat"]):
                sig["chat"] = c["chat"]
        except Exception as exc:
            chat_meta = {"status": f"error: {str(exc)[:120]}"}
    if progress_callback:
        progress_callback("analyzing", 0.88)

    from scripts.shared.stream_moments import MomentConfig, select_moments
    from scripts.shared.cut_profile import editor_available
    mc = dict(params.get("moments") or {})
    mc.setdefault("editor", bool(params.get("editor", editor_available())))
    mc.setdefault("context", str(params.get("stream_title") or params.get("title") or "")[:200])
    mc.setdefault("jump_gap", crop["jump_gap"])
    _set = params.get("settings") if isinstance(params.get("settings"), dict) else {}
    mc.setdefault("moment_types", params.get("moment_types") or _set.get("moment_types") or _set.get("momentTypes") or [])
    from scripts.shared.stream_types import normalize_types
    types = normalize_types(mc["moment_types"])
    mc["moment_types"] = [t for t in types if t != "comment"]      # «Завозный коммент» has its own selector below
    from scripts.shared.cut_profile import default_max_clips
    want = default_max_clips(params)               # 10 by default (CEO 2026-11-16)
    pool_n = int(params.get("pool_clips", max(want, 12)))
    from scripts.shared import more_clips as _more
    _excl = _more.exclude_ranges(params)
    if _excl:                    # «Ещё клипы» / catch-up: the delivered moments drop out later, ask for more candidates
        pool_n += min(len(_excl), 40)
    # owner 2026-11-19 (0c9c1be0 clip 3 ended on a sponsor read): ad / sponsor inserts are found first and never
    # become (part of) a clip — scripts/shared/stream_ads; Gemini only checks the local candidates
    ads: List[Tuple[float, float]] = []
    ads_meta: Dict[str, Any] = {"status": "off"}
    from scripts.shared import ads_guard
    if words and _flag("STREAMER_ADS", "true") and ads_guard.enabled():
        try:
            from scripts.shared import stream_ads
            ads, ads_meta = stream_ads.detect(words, editor=bool(mc["editor"]))
        except Exception as exc:
            warnings.append(f"ads_detect_failed: {str(exc)[:160]}")
    engine = select_engine(params)
    if engine == "viral":       # owner 2026-11-19: the Viral peak engine + stream rules (scripts/shared/stream_viral)
        from scripts.shared.stream_viral import select_moments as select_viral
        segs, selection = select_viral(words, n_sec, sig, pool_n, MomentConfig(**mc), hits=sp["hits"], ads=ads)
    else:
        segs, selection = select_moments(words, n_sec, sig, pool_n, MomentConfig(**mc), hits=sp["hits"], ads=ads)
    selection["engine"] = engine
    selection["ads"] = {k: v for k, v in ads_meta.items() if k != "local_regions"}
    selection["chat"] = chat_meta
    if not segs:
        if not words:
            raise RuntimeError("NO_CLIPS: no speech and no action in the video (ASR found no words, the sound is "
                               "flat) (" + "; ".join(warnings)[:200] + ")")
        raise RuntimeError(f"NO_CLIPS: no moment found even with the fallback rules ({len(words)} words)")
    if selection.get("fallback"):
        warnings.append("moments_fallback: " + ", ".join(selection["fallback"]))

    from scripts.shared.boundaries import BoundaryConfig, refine_segments
    bcfg = dict(params.get("boundaries") or {})
    bcfg.setdefault("max_duration", 62.0)
    # «≈ длина»: the same end rule as Вирал (a phrase edge within ±20 %, never mid-word); words of the clip are cut
    # AFTER this step, so the subtitles follow the final bounds. The 62 s cap above stays.
    from scripts.shared import clip_length as _cl
    for _k, _v in _cl.PRESETS[_cl.SHORT]["boundaries"].items():
        bcfg.setdefault(_k, _v)
    if words:
        refined = refine_segments(segs, words, BoundaryConfig(**bcfg))
    else:
        refined = [dict(s, boundary_status="no_words") for s in segs]
    if ads and words:                                 # boundaries may snap a few words: ads stay out after them too
        from scripts.shared import stream_ads
        kept = [s for s in refined if s.get("boundary_status") != "dropped_overlap"]
        cut, notes = stream_ads.cut_out(kept, ads, words, min_sec=15.0)
        if notes:
            selection["ads"]["clip_notes"] = notes
            if not cut and kept:                      # never lose every clip over an ad: keep the cleanest one
                cut = kept[:1]
        refined = cut
    segments = []
    for s in refined:
        if s.get("boundary_status") == "dropped_overlap":
            continue
        st, du = float(s["start"]), float(s["duration"])
        li = s.get("lead_in")
        clip_words = [w for w in words if (float(w.get("end", 0)) > st - 0.5 and float(w.get("start", 0)) < st + du + 0.5)
                      or (li and float(w.get("end", 0)) > li[0] - 0.3 and float(w.get("start", 0)) < li[1] + 0.3)]
        segments.append({"start_sec": st, "duration_sec": du, "score": float(s.get("score", 0.0)),
                         "source": s.get("source", "stream_moment"),
                         **{k: s[k] for k in ("candidate_id", "selection_reason", "hook", "keywords", "editor_score",
                                              "peak_t", "boundary_status", "tight_sec", "payoff_t", "punchline_t",
                                              "category", "moment_type", "lead_in", "music", "tier") if k in s},
                         "loud": [round(float(x), 2) for x in (sig.get("loud") or [])[int(st):int(st + du) + 2]],
                         "words": [{"word": w.get("word", w.get("text", "")), "start": w["start"], "end": w["end"]}
                                   for w in clip_words]})
    segments = _drop_weak(segments, selection, warnings)
    if words and (not types or "comment" in types) and _flag("STREAMER_COMMENT", "true") \
            and params.get("comment_moments", True):
        try:
            segments = _with_comments(segments, words, n_sec, sig, sp["hits"], ads, cp, types, want, mc, selection,
                                      video=input_video_path, work=work, ffmpeg=ff, duration=info["duration"],
                                      warnings=warnings)
        except Exception as exc:                      # the regular clips are never lost over the comment pass
            warnings.append(f"comment_moments_failed: {type(exc).__name__}: {str(exc)[:200]}")
            logger.exception("[streamer] comment moments failed")
    if not segments and selection.get("weak_dropped"):
        raise WeakMoments(f"{len(selection['weak_dropped'])} weak fallback moments, no strong one")
    crop_hints = {"version": STREAMER_VERSION, "crop": crop, "width": info["width"], "height": info["height"],
                  "fps": info.get("fps", 30.0), "has_audio": info.get("has_audio", True),
                  "survey": _layout_survey(input_video_path, info["duration"], work, warnings)}
    return {"segments": segments, "crop_hints": crop_hints, "warnings": warnings, "selection": selection,
            "webcam_boxes_found": 0, "active_speaker_segs": 0}


COMMENT_JUMP_GAP = 1.6       # «Завозный коммент»: only pauses longer than this are cut (the reaction stays whole)
AUTO_COMMENT_SCORE = 78.0     # «Авто»: a comment clip joins the others only when it is this sharp (final 0–100)


def _with_comments(segments: List[Dict[str, Any]], words, n_sec: int, sig: Dict[str, Any], hits, ads, chat_path,
                   types: List[str], want: int, mc: Dict[str, Any], selection: Dict[str, Any], *,
                   video: Optional[str] = None, work: Optional[Path] = None, ffmpeg: str = "ffmpeg",
                   duration: float = 0.0, warnings: Optional[List[str]] = None) -> List[Dict[str, Any]]:
    """«Завозный коммент» (owner 2026-11-19): moments where the streamer reads a viewer's comment aloud
    (scripts/shared/stream_comment) join the regular ones — all of them when the type is chosen, ≤ 2 strong ones
    in «Авто». The chat replay (if the VOD has one) gives the real nick / text of the card. v2 (owner 2026-11-20,
    «надо искать жесть»): only really sharp comments with a strong reaction — none → no comment clips at all."""
    from scripts.shared import stream_chat, stream_comment
    msgs = stream_chat.load(chat_path) if chat_path else []
    platform = "twitch"
    if chat_path:
        try:
            with open(chat_path, encoding="utf-8") as fh:
                platform = "twitch" if fh.read(1) == "{" else "youtube"
        except OSError:
            pass
    explicit = "comment" in types
    cam_rect = None
    if video and work is not None and _flag("STREAMER_COMMENT_CAM", "true"):
        rects = (_layout_survey(video, duration, work, warnings if warnings is not None else []) or {}).get("rects") or []
        cam_rect = rects[0]["rect"] if rects else None   # the webcam OBS shows most of the stream
    cs, meta = stream_comment.select(words, n_sec, sig, messages=msgs, hits=hits, ads=ads,
                                     max_clips=want if explicit else 2, editor=bool(mc.get("editor")),
                                     context=str(mc.get("context") or ""), video=video, cam_rect=cam_rect,
                                     ffmpeg=ffmpeg)
    if not explicit:
        cs = [c for c in cs if float(c.get("editor_score") or 0.0) >= AUTO_COMMENT_SCORE]
    selection["comment"] = {k: v for k, v in meta.items() if k != "params"}
    out = []
    for c in cs:
        st, du = float(c["start"]), float(c["duration"])
        p = c.get("payoff")
        cw = [w for w in words if (float(w.get("end", 0)) > st - 0.5 and float(w.get("start", 0)) < st + du + 0.5)
              or (p and float(w.get("end", 0)) > p["start"] - 0.3 and float(w.get("start", 0)) < p["end"] + 0.3)]
        com = dict(c["comment"], platform=platform if c["comment"].get("source") == "chat" else None)
        out.append({"start_sec": st, "duration_sec": du, "score": float(c["score"]), "source": c["source"],
                    **{k: c[k] for k in ("candidate_id", "selection_reason", "hook", "editor_score", "peak_t",
                                         "category", "moment_type", "payoff", "title") if k in c},
                    "comment": com, "boundary_status": "comment_read",
                    "loud": [round(float(x), 2) for x in (sig.get("loud") or [])[int(st):int(st + du) + 2]],
                    "words": [{"word": w.get("word", w.get("text", "")), "start": w["start"], "end": w["end"]}
                              for w in cw]})
    if not out:
        if explicit:
            selection["comment"]["note"] = "no comment read found: regular moments instead"
        return segments
    return stream_comment.merge(segments, out, types, max(len(segments) + len(out), want), auto_max=2)


def _layout_survey(video: str, duration: float, work: Path, warnings: List[str]) -> Dict[str, Any]:
    """Webcam rectangles over the whole VOD (stream_layout.survey), cached in the job's work dir."""
    from scripts.shared.crop import stream_layout as sl
    cache = work / "signals" / "layout_survey.json"
    try:
        d = json.loads(cache.read_text(encoding="utf-8"))
        if d.get("version") == sl.VERSION:
            return d
    except (OSError, ValueError):
        pass
    try:
        d = sl.survey(video, duration)
    except Exception as exc:                          # clips still find their own webcam
        warnings.append(f"layout_survey_failed: {str(exc)[:200]}")
        return {"rects": []}
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(d), encoding="utf-8")
    return d


def _webcam_box(video: str, start: float, dur: float, W: int, H: int) -> Optional[List[int]]:
    """Webcam overlay box [x, y, w, h] from webcam_detector.pt on ~1 frame / 2 s of the clip (median of the
    best box per frame), or None (model missing / nothing steady found)."""
    from scripts.shared.model_paths import model_file
    mp = os.environ.get("STREAMER_WEBCAM_MODEL") or str(model_file("common", "webcam_detector.pt"))
    if not os.path.isfile(mp):
        return None
    import cv2
    from scripts.shared.vision.webcam_detector import WebcamDetector
    det = WebcamDetector(mp)
    det._load()
    if not det._model:
        return None
    cap = cv2.VideoCapture(video)
    boxes = []
    t = start + 0.5
    while t < start + dur:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
        ok, frame = cap.read()
        if not ok:
            break
        r = det._model(frame, conf=0.4, verbose=False)[0]
        if r.boxes is not None and len(r.boxes):
            i = int(r.boxes.conf.argmax())
            x1, y1, x2, y2 = r.boxes.xyxy[i].tolist()
            if (x2 - x1) * (y2 - y1) < 0.35 * W * H:     # the whole frame is not a webcam overlay
                boxes.append((x1, y1, x2, y2))
        t += 2.0
    cap.release()
    if len(boxes) < 3:
        return None
    import numpy as np
    b = np.median(np.array(boxes), axis=0)
    spread = np.percentile(np.array(boxes), 90, axis=0) - np.percentile(np.array(boxes), 10, axis=0)
    if spread.max() > 0.06 * W:                         # a moving box is not an overlay
        return None
    x1, y1, x2, y2 = (int(v) for v in b)
    return [x1, y1, x2 - x1, y2 - y1]


def compose_one(
    input_video_path: str,
    output_path: str,
    segment: Dict[str, Any],
    crop_hints: Optional[Dict[str, Any]] = None,
    _no_gbg: bool = False,
) -> str:
    """Render ONE clip (no ASR, no whole-video analysis). Raises on failure. Updates ``segment`` in place
    with the crop / subtitle / render report (layout, webcam source, encoder, seconds)."""
    from modes.virality.runner import _clip_analysis
    from scripts.shared.crop.smart_crop_adapter import crop_track_v2, text_zones
    from scripts.shared.cut_profile import ensure_render_args
    from scripts.shared.subtitles import subtitles_for_clip
    from scripts.shared import gameplay_bg

    hints = crop_hints or {}
    if hints.get("version") != STREAMER_VERSION:      # a v1 batch row: still render it the v2 way
        hints = {"crop": {"mode": "tracked", "analysis": "per_clip", "layout": "game"}}
    crop = dict(hints.get("crop") or {})
    W, H = int(hints.get("width") or 0), int(hints.get("height") or 0)
    if not W or not H:
        info = _source_info(input_video_path)
        W, H = info["width"], info["height"]
    start, dur = float(segment["start_sec"]), float(segment["duration_sec"])
    try:
        ensure_render_args()
    except Exception as exc:                          # libx264 default of render_tracked still works
        logger.warning("[streamer] encoder probe failed: %s", exc)

    clip_an, cache, err = _clip_analysis(crop, input_video_path, start, dur)
    track = None
    from scripts.shared import split_filler
    filler = crop.get("bottom_filler") if (crop.get("bottom_filler") or {}).get("mode", "none") != "none" else None
    gbg = None if _no_gbg else _gameplay_bg(crop, output_path, segment)     # «Геймплей-фон»: {"spec","bg"} or None (usual clip)
    if gbg:
        filler = None                                 # the user's own gameplay wins over a library filler
        segment.pop("gameplay_bg_status", None)
    if filler:                                        # split-screen: the top is the streamer's face/webcam only, never the game
        crop["layout"], crop["layout_template"] = "person", 1
    if crop.get("layout") == "game":
        from scripts.shared.crop import stream_layout as sl
        face = sl.webcam_face(clip_an, W, H)
        det_box = None
        if crop.get("webcam_detector"):
            det_box = _webcam_box(input_video_path, start, dur, W, H)
            segment["webcam_detector_box"] = det_box
        try:
            known = [r["rect"] for r in (hints.get("survey") or {}).get("rects") or [] if r.get("seen", 0) >= 2]
            lay = sl.analyze_layout(input_video_path, start, dur, face, W, H, detector_box=det_box, known_rects=known)
        except Exception as exc:                      # never lose the clip over the layout look
            logger.warning("[streamer] layout analysis failed: %s", exc)
            lay = {"webcam": None, "chat": [], "error": str(exc)[:200]}
        job_cam = crop.get("job_cam")
        if lay.get("webcam") is None and job_cam:
            # 2026-11-19 («клипы в разных раскладках»): this clip shows no webcam border / face of its own, but the
            # other clips of the job agree where the webcam is — use that, so every clip gets the same layout
            lay["webcam"] = {"rect": [int(v) for v in job_cam], "by": "job", "ok": True, "cover": None}
        segment["layout_webcam"] = lay.get("webcam")
        segment["layout_chat"] = lay.get("chat")
        th = sl.talking_head(clip_an, lay.get("webcam"), W, H) if _flag("STREAMER_SCENE", "true") else None
        if th:
            # 2026-12-04 (buyer 086bd757): no game in the frame — the whole frame is the camera. The game layouts
            # would blow a face crop up and blur «the webcam» (= the face) over: one 9:16 window on the face instead
            segment.update(scene="talking_head", scene_detail=th)
        else:
            segment["scene"] = "game"
            track = sl.stream_game_track(clip_an, lay, dur, width=W, height=H,
                                         survey_rects=(hints.get("survey") or {}).get("rects") or [],
                                         **({"out_h": gameplay_bg.HALF} if gbg else {}))
    if track is None:
        track = crop_track_v2(clip_an, dur, width=W, height=H, fill=segment.get("scene") == "talking_head")
        track.setdefault("layout", "person")
    track.setdefault("webcam_source", None)
    from scripts.shared.crop.stream_templates import apply_template
    if gbg:
        # the stream picture lives in the TOP HALF (1080x960): the webcam strip + the whole game (template 1 geometry; the
        # corner / bubble / framed looks need the full frame). No game / no webcam: a 9:8 window on the face (virality's way)
        if track.get("layout") == "game":
            track["template"] = 1
        else:
            from scripts.shared.crop.smart_crop_adapter import ffmpeg_bin
            box = gameplay_bg.content_box(ffmpeg_bin(), input_video_path, start, dur, W, H)
            track = gameplay_bg.top_track(track, W, H, clip_an, start, dur, box)
        segment["gameplay_bg_top"] = "game" if track.get("layout") == "game" else track["gbg_top"]
    elif not filler:
        track = apply_template(track, crop.get("layout_template"), nick=crop.get("streamer_name"))
    segment["layout_template"] = track.get("template")
    if track.get("layout") == "game":
        _blur_guard(input_video_path, track, clip_an, start, dur, W, H, segment)
    if clip_an is None:
        track["fallback_reason"] = err.split(":", 1)[0] if err else "analysis_failed"
    zones = text_zones(clip_an, track) if _flag("STREAMER_GAME_TEXT", "true") or track.get("layout") != "game" else []
    if gbg:
        zones = []                                    # the speech subtitles sit on the gameplay half: the stream's own text stays free
    segment.update({"crop_version": track["crop_version"], "crop_layout": track.get("layout"),
                    "crop_status": track["crop_status"], "crop_fallback_reason": track.get("fallback_reason"),
                    "webcam_source": track.get("webcam_source"), "crop_cam": track.get("cam"),
                    "cam_src": track.get("cam_src"),
                    "crop_game": track.get("game"), "webcam_rect": track.get("webcam_rect"),
                    "cam_upscale": track.get("cam_upscale"), "game_masks": track.get("game_masks"),
                    "game_chat_overlap": track.get("game_overlap"),
                    "crop_cache": cache, "source_width": W, "source_height": H})
    # jump cuts: pauses > jump_gap s inside the clip are cut (a loud gap — a game event — stays)
    from scripts.shared import jumpcut as jc
    fps = float(hints.get("fps") or 30.0)
    words = segment.get("words") or []
    loud = [0.0] * int(start) + list(segment.get("loud") or [])
    gap = float(crop.get("jump_gap", 0.7))
    if isinstance(segment.get("comment"), dict):      # a reaction is often wordless (laughing, staring): gentler cuts
        gap = max(gap, COMMENT_JUMP_GAP)
    if crop.get("jump_cuts", True) and words:
        pieces = jc.pieces(words, start, start + dur, max_gap=gap, loud=loud or None, fps=fps)
    else:
        pieces = [(start, dur)]
    li = segment.get("lead_in")
    if li and track.get("layout") == "game" and float(li[1]) < start - 0.5:
        # guest lead-in («сейчас к нам зайдёт…») said earlier: it plays first, the waiting in between is cut
        a0, b0 = max(0.0, float(li[0]) - 0.1), float(li[1]) + 0.15
        lead = (jc.pieces(words, a0, b0, max_gap=float(crop.get("jump_gap", 0.7)), fps=fps)
                if crop.get("jump_cuts", True) and words else [(round(a0, 4), round(b0 - a0, 4))])
        pieces = lead + pieces
        segment["lead_in_sec"] = round(jc.total(lead), 3)
    com = segment.get("comment") if isinstance(segment.get("comment"), dict) else None
    glitch_at = None
    if com and segment.get("payoff"):
        # «Завозный коммент»: the read + reaction, a glitch cut, then the moment the comment is about (no jump cuts
        # inside it: a game moment has long wordless stretches that ARE the content)
        p0, p1 = float(segment["payoff"]["start"]), float(segment["payoff"]["end"])
        if p1 - p0 >= 2.0 and (p1 <= start or p0 >= start + dur):
            glitch_at = jc.total(pieces)
            pieces = pieces + [(round(p0, 4), round(p1 - p0, 4))]
            segment["payoff_sec"] = round(p1 - p0, 3)
    words_out = sorted(jc.remap_words(words, pieces), key=lambda w: w["start"])
    body = jc.total(pieces)
    segment.update(jump_cuts=len(pieces) - 1, body_sec=round(body, 3), cut_sec=round(dur - body, 3))
    insert = None
    ad = crop.get("sonya_ad") if not com else None     # no SONYA ad inside a comment clip (card / glitch timing)
    if ad:
        insert = _plan_ad(input_video_path, ad, words_out, pieces, segment)
    if insert:                                         # words after the ad move by its length
        words_out = [dict(w, start=w["start"] + (insert["dur"] if w["start"] >= insert["at"] else 0.0),
                          end=w["end"] + (insert["dur"] if w["start"] >= insert["at"] else 0.0)) for w in words_out]
    out_dur = body + (insert["dur"] if insert else 0.0)
    # text zones are clip-analysis time (source, relative to `start`); the subtitles live on the cut timeline
    zones = jc.remap_spans(zones, pieces, offset=start) if zones else []
    if insert and zones:
        sh = lambda z: insert["dur"] if z[0] >= insert["at"] else 0.0      # zones after the ad move by its length
        zones = [[z[0] + sh(z), z[1] + sh(z)] + list(z[2:]) for z in zones]
    segment["crop_text_zones"] = zones
    sub_path = None
    subs = crop.get("subtitles") or {}
    if subs.get("mode") == "burn":
        ass = Path(output_path).with_suffix(".ass")
        game = track.get("layout") == "game"
        centered = None
        if gbg:                                        # captions just under the seam, on the gameplay (never on the face / the game)
            centered = split_filler.seam_intervals(out_dur, gameplay_bg.HALF + STREAMER_SUB_DROP if game else
                                                   track["out_h"] + gameplay_bg.SUB_DROP)
        elif filler:                                   # captions on the seam between the face and the filler
            centered = split_filler.seam_intervals(out_dur, filler["top_h"])
        elif game:                                       # full-game layout: right above the game; old one: the seam
            centered = [[0.0, round(out_dur, 3), track["seam_y"]]] if track.get("seam_y") else [[0.0, round(out_dur, 3)]]
        if not game and not filler and not gbg:
            t2 = track if not crop.get("jump_cuts", True) else None
            centered = (((t2 or {}).get("split") or {}).get("intervals") or (t2 or {}).get("seam")) if t2 else None
        hook = (segment.get("hook") or None) if crop.get("hook_title", True) and not com else None
        sm = subtitles_for_clip(words_out, 0.0, out_dur, ass, centered=centered, avoid=zones,
                                preset=subs.get("style"), keywords=segment.get("keywords"), hook=hook,
                                font=subs.get("font"),
                                hook_top=70 if game else track["out_h"] + gameplay_bg.TITLE_DROP if gbg else None)
        burn = sm.get("subtitle_status") == "ok" and bool(subs.get("burn_supported"))
        segment["subtitle_status"] = sm.get("subtitle_status")
        segment["subtitle_burn"] = "burned" if burn else "none"
        segment["subtitle_hook"] = sm.get("subtitle_hook")
        sub_path = str(ass) if burn else None
    overlays, vfx = (_comment_overlays(segment, com, pieces, out_dur, glitch_at, track, output_path)
                     if com else ([], None))
    if gbg and overlays:                               # the comment card stays inside the top window, not below its edge
        low = int(track.get("out_h", gameplay_bg.HALF)) - segment["comment_card"]["h"] - 10
        overlays[0]["y"] = max(0, min(overlays[0]["y"], low))
    from scripts.shared.crop.smart_crop_adapter import render_pieces, ffmpeg_bin
    if gbg:
        tmp = str(Path(output_path).with_suffix(".top.mp4"))
        try:
            render_pieces(input_video_path, tmp, pieces, track, start, fps=fps,
                          has_audio=bool(hints.get("has_audio", True)), insert=insert, subtitle_path=None, report=segment,
                          overlays=overlays, vfx=vfx)
            ok = gameplay_bg.apply(tmp, output_path, gbg["bg"], gbg["spec"], seed=f"{gbg['spec']['url']}:{start}",
                                   ass=sub_path, work_dir=Path(output_path).parent.parent / "gbg_tmp", ffmpeg=ffmpeg_bin(),
                                   report=segment)
        except Exception as exc:                       # noqa: BLE001 - never lose the clip because of the background
            logger.warning("[streamer] gameplay background render failed: %s", str(exc)[:200])
            ok = False
            segment["gameplay_bg_status"] = "failed:render"
        Path(tmp).unlink(missing_ok=True)
        if ok:
            return output_path
        status = segment.get("gameplay_bg_status") or "failed:render"
        for ov in overlays:
            Path(ov["path"]).unlink(missing_ok=True)
        for k in ("gameplay_bg", "gameplay_bg_top", "subtitle_status", "subtitle_burn", "subtitle_hook"):
            segment.pop(k, None)
        out = compose_one(input_video_path, output_path, segment, crop_hints=crop_hints, _no_gbg=True)   # the usual clip
        segment["gameplay_bg_status"] = status
        return out
    if filler:
        tmp = str(Path(output_path).with_suffix(".top.mp4"))
        render_pieces(input_video_path, tmp, pieces, track, start, fps=fps,
                      has_audio=bool(hints.get("has_audio", True)), insert=insert, subtitle_path=None, report=segment,
                      overlays=overlays, vfx=vfx)
        ok = split_filler.apply(tmp, output_path, filler, seed=f"{input_video_path}:{start}", ass=sub_path, report=segment,
                                ffmpeg=ffmpeg_bin())
        if ok:
            os.remove(tmp)
        else:                                          # no usable filler: the plain top render is still a valid clip
            os.replace(tmp, output_path)
        return output_path
    render_pieces(input_video_path, output_path, pieces, track, start, fps=fps,
                  has_audio=bool(hints.get("has_audio", True)), insert=insert, subtitle_path=sub_path, report=segment,
                  overlays=overlays, vfx=vfx)
    for ov in overlays:
        Path(ov["path"]).unlink(missing_ok=True)
    return output_path


STREAMER_SUB_DROP = 215     # «Геймплей-фон»: the speech subtitles' seam = HALF + this: both lines sit on the gameplay half, never on the stream picture


def _gameplay_bg(crop: Dict[str, Any], output_path: str, segment: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """crop["gameplay_bg"] (the user's gameplay from Discover) -> {"spec", "bg"} for this clip, or None. Never raises: no
    background = the usual streamer clip and gameplay_bg_status = failed:<code> in the segment."""
    spec = crop.get("gameplay_bg")
    if not spec:
        return None
    from scripts.shared import gameplay_bg
    from scripts.shared.crop.smart_crop_adapter import ffmpeg_bin
    cfg = gameplay_bg.prepare_spec(spec, Path(output_path).parent.parent / "cache", ffmpeg_bin(), segment)
    if cfg is None and not segment.get("gameplay_bg_status"):
        segment["gameplay_bg_status"] = "failed:unavailable"
    return cfg


class BlurryLayout(RuntimeError):
    """The chosen game layout would come out blurred: compose_one's caller renders the next layout."""


def _blur_guard(video: str, track: Dict[str, Any], clip_an, start: float, dur: float, W: int, H: int,
                segment: Dict[str, Any]) -> None:
    """2026-12-04 (buyer 086bd757: a huge blurred face): a game layout is refused BEFORE rendering when
    (1) the blurred-over webcam / chat boxes cover > MAX_MASK_SHARE of the game on screen, or
    (2) its stills are much less sharp (Laplacian variance) than the plain 9:16 face crop of the same frames.
    Raises BlurryLayout → run() tries template 1, then the plain crop."""
    from scripts.shared.crop import stream_templates as st
    share = st.visible_mask_share(track)
    segment["mask_share"] = share
    if share > st.MAX_MASK_SHARE:
        raise BlurryLayout(f"BLURRY_LAYOUT: {share:.0%} of the game on screen is blurred over "
                           f"(template {track.get('template')})")
    if not _flag("STREAMER_SHARP_CHECK", "true") or (track.get("tpl") or {}).get("kind") not in st.SHARP_KINDS:
        return
    from scripts.shared.crop.smart_crop_adapter import crop_track_v2, ffmpeg_bin
    try:
        base = crop_track_v2(clip_an, dur, width=W, height=H, fill=True)
        sh = st.sharpness_ratio(video, [start + dur * f for f in (0.25, 0.5, 0.75)], track, base, ffmpeg=ffmpeg_bin())
    except Exception as exc:                          # the check never loses a clip by itself
        logger.warning("[streamer] sharpness check failed: %s", exc)
        segment["sharpness"] = {"error": str(exc)[:160]}
        return
    segment["sharpness"] = sh
    if sh and sh["ratio"] < st.SHARP_MIN_RATIO:
        raise BlurryLayout(f"BLURRY_LAYOUT: sharpness {sh['ratio']:.2f} of the plain crop "
                           f"(template {track.get('template')})")


def _comment_overlays(segment: Dict[str, Any], com: Dict[str, Any], pieces, out_dur: float,
                      glitch_at: Optional[float], track: Dict[str, Any], output_path: str
                      ) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    """«Завозный коммент»: the chat card while the comment is read (+1.2 s, ≥ 4 s on screen), the big two-line title
    for the first ~3.5 s (owner: «даётся жирным текстом и пропадает»), the glitch at the cut to the payoff."""
    from scripts.shared import comment_card as cc
    from scripts.shared import jumpcut as jc
    base = str(Path(output_path).with_suffix(""))
    card = cc.card_png(base + ".card.png", com.get("author") or cc_viewer(), com.get("text") or "", com.get("color"),
                       platform="youtube" if com.get("platform") == "youtube" else "twitch")
    title = None
    tt = segment.get("title") if isinstance(segment.get("title"), dict) else None
    if tt and tt.get("text"):
        title = cc.title_png(base + ".title.png", tt["text"], tt.get("accent") or [])
    ty, cy = cc.layout(track.get("seam_y"), title["h"] if title else 0, card["h"])
    t0 = jc.to_output(float(com.get("t0", 0.0)), pieces)
    t1 = jc.to_output(float(com.get("t1", 0.0)), pieces)
    t0 = 0.0 if t0 is None or t0 < 0.6 else t0 - 0.2
    end = (t1 if t1 is not None else t0 + 3.0) + 1.2
    end = max(end, t0 + 4.0)
    if glitch_at is not None:
        end = min(end, glitch_at - 0.15)
    end = min(end, out_dur)
    ovs = [{"path": card["path"], "x": (cc.W - card["w"]) // 2, "y": cy, "t0": round(t0, 3), "t1": round(end, 3),
            "fade_in": 0.12, "fade_out": 0.2}]
    if title:
        te = min(3.6, out_dur - 0.2, (glitch_at - 0.2) if glitch_at else 99.0)
        ovs.append({"path": title["path"], "x": (cc.W - title["w"]) // 2, "y": ty, "t0": 0.0, "t1": round(te, 3),
                    "fade_in": 0.0, "fade_out": 0.35})
    segment.update(comment_card={"t0": round(t0, 3), "t1": round(end, 3), "y": cy, "w": card["w"], "h": card["h"]},
                   comment_title={"y": ty, "t1": ovs[-1]["t1"]} if title else None,
                   comment_glitch_at=round(glitch_at, 3) if glitch_at is not None else None)
    return ovs, (cc.glitch_vf(glitch_at) if glitch_at is not None else None)


def cc_viewer() -> str:
    from scripts.shared.stream_comment import VIEWER
    return VIEWER


def _plan_ad(video: str, ad: Dict[str, Any], words_out: List[Dict[str, Any]], pieces, segment: Dict[str, Any]
             ) -> Optional[Dict[str, Any]]:
    """Where and how loud the SONYA ad goes; None (with segment["sonya_ad"] = reason) when it cannot be clean."""
    from scripts.shared import jumpcut as jc
    from scripts.shared.promo import media_info
    from scripts.shared.crop.smart_crop_adapter import ffmpeg_bin
    path = ad.get("path") or ""
    if not os.path.isfile(path):
        segment["sonya_ad"] = "asset_missing"
        logger.warning("[streamer] SONYA ad asset not found: %s", path)
        return None
    ff = ffmpeg_bin()
    probe = os.path.join(os.path.dirname(ff), "ffprobe") if os.path.dirname(ff) else "ffprobe"
    try:
        info = media_info(path, probe)
    except ValueError as exc:
        segment["sonya_ad"] = f"asset_bad: {exc}"
        return None
    def out_t(k):
        v = segment.get(k)
        return jc.to_output(float(v), pieces) if v is not None else None
    at, slot, how = jc.pick_slot(words_out, pieces, slot=str(ad.get("slot") or jc.DEFAULT_AD_SLOT),
                                 payoff=out_t("payoff_t"), punchline=out_t("punchline_t"), peak=out_t("peak_t"),
                                 at=float(ad.get("at", 0.4)))
    segment.update(ad_slot_requested=ad.get("slot"), ad_slot=slot, ad_slot_how=how)
    if at is None:
        segment["sonya_ad"] = "no_pause"
        return None
    clip_lufs = _loudness(video, list(pieces), ff)
    ad_lufs = _AD_LUFS.get(path)
    if ad_lufs is None:
        ad_lufs = _loudness(path, [(0.0, info["duration"])], ff)
        _AD_LUFS[path] = ad_lufs
    # the ad plays at the clip's own loudness (never louder than -14, never more than 6 dB quieter than itself)
    gain = 0.0
    if clip_lufs is not None and ad_lufs is not None:
        gain = max(-6.0, min(3.0, min(clip_lufs, -14.0) - ad_lufs))
    segment.update(sonya_ad="inserted", promo_insert_at=round(at, 3), promo_asset_sec=round(info["duration"], 3),
                   promo_integration="midroll", sonya_ad_gain_db=round(gain, 2), clip_lufs=clip_lufs, ad_lufs=ad_lufs)
    return {"path": path, "at": at, "dur": round(info["duration"], 3), "gain_db": gain, "has_audio": info["has_audio"]}


_AD_LUFS: Dict[str, Optional[float]] = {}


def _hints_with(hints: Dict[str, Any], **crop: Any) -> Dict[str, Any]:
    """crop_hints copy with crop fields overridden (render fallbacks)."""
    h = dict(hints or {})
    h["crop"] = dict(h.get("crop") or {}, **crop)
    return h


def _layout_sig(seg: Dict[str, Any]) -> Tuple[Any, Any]:
    """What the clip looks like: (crop layout, template) — e.g. ("game", 4), ("game", 1), ("person", None)."""
    if seg.get("gameplay_bg_status") == "ok" and seg.get("crop_layout") != "game":
        return "person", None      # «Геймплей-фон»: the whole frame / a speaker window are one look that follows the source
    return seg.get("crop_layout"), seg.get("layout_template")


def _iou(a: List[float], b: List[float]) -> float:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def consensus_cam(segs: List[Dict[str, Any]], n_clips: int, survey_rects=()) -> Optional[List[int]]:
    """Webcam rect [x, y, w, h] (source px) the game-layout clips of a job agree on, or None. A rect counts when
    ≥ 2 clips (or ≥ 30 % of the job's clips) found it, or the whole-stream survey saw it ≥ 2 times — one clip's
    lonely detection on a stream without a webcam is not forced onto the others."""
    rects = [[float(v) for v in (s.get("webcam_rect") or s.get("cam_src"))] for s in segs
             if s.get("crop_layout") == "game" and (s.get("webcam_rect") or s.get("cam_src"))]
    best, votes = None, 0
    for r in rects:
        n = sum(_iou(r, o) > 0.7 for o in rects)
        if n > votes:
            best, votes = r, n
    if best is None:
        return None
    surveyed = any(_iou(best, [float(v) for v in x["rect"]]) > 0.7 for x in survey_rects or ()
                   if x.get("seen", 0) >= 2)
    if votes >= 2 or votes >= 0.3 * n_clips or surveyed:
        return [int(round(v)) for v in best]
    return None


_SIDE_EXT = (".ass", ".glass.json", ".glassmask.ass")


def _unify_layouts(video: str, names: List[str], top: List[Dict[str, Any]], done: List[Optional[str]],
                   hints: Dict[str, Any], warnings: List[str], workers: int) -> None:
    """Owner 2026-11-19 «некоторые клипы в другом режиме»: every clip of a job comes out in ONE layout.
    Clips that came out differently (no webcam found in that clip → plain crop; a template render that failed →
    template 1) are rendered again with the webcam position the other clips agree on; when that still does not
    give one look, ALL clips are rendered again in the next common layout: chosen template → template 1 (game +
    webcam) → plain crop. A clip that cannot be rendered in the final common layout is dropped. In place."""
    # 2026-12-04: a clip with no game in the frame (talking head) keeps its own look — forcing the game layout onto it
    # is what produced the blurred face (086bd757); only the game clips are made uniform
    ok = [i for i, p in enumerate(done) if p and top[i].get("scene") != "talking_head"]
    if len({_layout_sig(top[i]) for i in ok}) <= 1:
        return
    from collections import Counter
    from concurrent.futures import ThreadPoolExecutor
    from scripts.shared.crop.stream_templates import normalize_template
    before = Counter(_layout_sig(top[i]) for i in ok)
    chosen = normalize_template((hints.get("crop") or {}).get("layout_template"))
    if any(top[i].get("gameplay_bg_status") == "ok" for i in ok):
        chosen = 1                                     # «Геймплей-фон» clips are always template-1 geometry (top half)
    survey = (hints.get("survey") or {}).get("rects") or []
    cam = consensus_cam([top[i] for i in ok], len(ok), survey)
    levels = []
    if cam is not None:
        tpls = Counter(top[i].get("layout_template") for i in ok if top[i].get("crop_layout") == "game")
        t = chosen if chosen in tpls or not tpls else tpls.most_common(1)[0][0]
        levels.append((("game", t), _hints_with(hints, layout="game", layout_template=t, job_cam=cam)))
        if t != 1:
            levels.append((("game", 1), _hints_with(hints, layout="game", layout_template=1, job_cam=cam)))
    levels.append((("person", None), _hints_with(hints, layout="person", layout_template=1)))

    def again(i: int, want, h) -> bool:
        tmp = str(Path(names[i]).with_suffix(".u.mp4"))
        seg = dict(top[i])
        try:
            compose_one(video, tmp, seg, crop_hints=h)
        except Exception as exc:
            logger.warning("[streamer] Clip %d: no %s layout: %s", i + 1, want, exc)
            seg = None
        if seg is None or _layout_sig(seg) != want:
            for ext in (".mp4",) + _SIDE_EXT:
                q = Path(tmp).with_suffix(ext) if ext != ".mp4" else Path(tmp)
                if q.exists():
                    q.unlink()
            return False
        os.replace(tmp, names[i])
        for ext in _SIDE_EXT:
            q = Path(tmp).with_suffix(ext)
            if q.exists():
                os.replace(q, Path(names[i]).with_suffix(ext))
        seg.pop("render_fallback", None)
        top[i].clear()
        top[i].update(seg, layout_unified=True)
        return True

    for want, h in levels:
        redo = [i for i in ok if _layout_sig(top[i]) != want]
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            res = list(pool.map(lambda i: again(i, want, h), redo))
        if all(res):
            warnings.append(f"layout_unified: {dict((f'{a}/{b}', n) for (a, b), n in before.items())} → "
                            f"{want[0]}/{want[1]} ({len(redo)} re-rendered, webcam {cam})")
            return
    for i in ok:                                       # the plain crop failed too: never deliver a mixed set
        if _layout_sig(top[i]) != ("person", None):
            warnings.append(f"clip_{i + 1}_dropped: not renderable in the job's common layout")
            Path(names[i]).unlink(missing_ok=True)
            done[i] = None


def _exclude_ranges(params: Dict[str, Any]) -> List[Tuple[float, float]]:
    """params["exclude_ranges"] = [[start, end], ...] seconds of the source (a free catch-up job for a user whose
    earlier job delivered only some clips, 2026-11-19; «Ещё клипы» 2026-12-01): moments overlapping them by more
    than 30 % are skipped (scripts/shared/more_clips.py)."""
    from scripts.shared.more_clips import exclude_ranges
    return exclude_ranges(params)


def run(
    input_video_path: str,
    output_dir: str,
    params: Optional[Dict[str, Any]] = None,
    progress_callback=None,
) -> Dict[str, Any]:
    """Production entry point: analyze() once, render the top params["max_clips"] (default 10) moments,
    two at a time (one analyses on the CPU while the other encodes)."""
    params = dict(params or {})
    result = analyze(input_video_path, output_dir, params, progress_callback)
    segments, hints = result["segments"], result["crop_hints"]
    warnings = list(result["warnings"])
    from scripts.shared.cut_profile import default_max_clips
    max_clips = default_max_clips(params)
    skip = _exclude_ranges(params)                    # catch-up job: moments the user already got are not repeated
    from scripts.shared import more_clips as _more
    if skip:
        n_all = len(segments)
        segments, dropped = _more.filter_new(segments, skip)
        result["selection"]["more"] = _more.report(params, candidates=n_all, dropped=dropped,
                                                   picked=min(len(segments), max_clips))
        if not segments and _more.is_more(params) and params.get("parent_job_id"):
            raise _more.NoNewMoments(f"{n_all} moments, all already delivered")
    top = segments[:max_clips]                        # already in the editor's / local rank order
    out_dir = Path(output_dir)
    names = [str(out_dir / f"stream_clip_{i + 1:02d}.mp4") for i in range(len(top))]

    def one(i: int) -> Optional[str]:
        # owner 2026-11-18 («всегда выдавать клипы»): a clip that fails in the chosen template is rendered again
        # in template 1, then with the plain person / centre crop — never lost over the layout
        tries = [hints, _hints_with(hints, layout_template=1), _hints_with(hints, layout="person", layout_template=1)]
        for k, h in enumerate(tries):
            seg = dict(top[i])
            try:
                out = compose_one(input_video_path, names[i], seg, crop_hints=h)
                top[i].clear()
                top[i].update(seg, **({"render_fallback": k} if k else {}))
                return out
            except Exception as exc:
                logger.warning("[streamer] Clip %d failed (try %d): %s", i + 1, k + 1, exc)
                warnings.append(f"clip_{i + 1}_failed{'' if k == 0 else f'_try{k + 1}'}: {str(exc)[:300]}")
        return None

    from concurrent.futures import ThreadPoolExecutor
    from scripts.shared.clip_parallel import clip_workers      # 2 before 2026-11-16; more on an idle server
    workers = clip_workers(len(top))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        done = list(pool.map(one, range(len(top))))
    _unify_layouts(input_video_path, names, top, done, hints, warnings, workers)
    from scripts.shared.ad_banner import kind_of as _ad_banner
    from scripts.shared.midroll import config as _midroll
    keep_ass = _ad_banner(params) is not None or _midroll(params) is not None   # ad banner / mid-roll read it, then delete it
    for n in names:                                   # subtitles are burned in: no side files in the upload
        for ext in ((".glass.json", ".glassmask.ass") if keep_ass else (".ass", ".glass.json", ".glassmask.ass")):
            p = Path(n).with_suffix(ext)
            if p.exists():
                p.unlink()
    from scripts.shared.mode_output import write_selected_segments
    report = [{k: v for k, v in s.items() if k not in ("words", "loud")} for s in top]
    write_selected_segments(output_dir, "streamer", report, done)
    if progress_callback:
        progress_callback("done", 1.0)
    return {"clips": [p for p in done if p], "mode": "streamer", "version": STREAMER_VERSION, "beta": True,
            "selection": {k: v for k, v in result["selection"].items() if k != "params"},
            "webcam_boxes_found": 0, "active_speaker_segs": 0, "warnings": warnings}
