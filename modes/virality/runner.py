"""
modes/virality/runner.py
========================
Virality mode = the Mac mini (SONYA Desktop Cut) recipe only: mandatory ASR → whole stories /
question + answer (cut_selection.select_story_clips) → word-exact boundaries → per-clip tracked crop with
burned subtitles (_compose_tracked). The old path (hook_mode_v1 + visual boosts, Gemini selection,
gemini_composer letterbox) was removed 2026-11-08 on the owner's request; full copy: git tag
old-worker-way, archive/legacy_virality/README.md.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(_ROOT))


def run(
    input_video_path: str,
    output_dir: str,
    params: Optional[Dict[str, Any]] = None,
    progress_callback=None,
) -> Dict[str, Any]:
    if params is None:
        params = {}

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # production jobs carry no Cut settings → the Mac mini reference recipe (scripts/shared/cut_profile.py);
    # its caches live next to output/, never inside it (everything in output/ is uploaded)
    from scripts.shared.cut_profile import apply_profile
    params = apply_profile("virality", params, input_video_path, str(output_dir.parent / "cut_work"))

    from scripts.shared.enhancers.sonya_enhancer import enrich_video_for_mode
    enrichment = enrich_video_for_mode(
        input_video_path=input_video_path,
        output_dir=str(output_dir),
        mode="virality",
        params=params,
        progress_callback=progress_callback,
    )

    if str(params.get("clipType") or "").lower() == "trailer":
        return _trailer(input_video_path, enrichment, params, output_dir)

    clips, selection = _select_and_compose(
        input_video_path=input_video_path,
        enrichment=enrichment,
        params=params,
        output_dir=output_dir,
    )

    if params.get("cut_profile"):
        selection = dict(selection or {}, cut_profile=params["cut_profile"])
    return {
        "clips": clips,
        "mode": "virality",
        "warnings": enrichment.get("warnings", []),
        "selection": selection,
    }


def _trailer(input_video_path: str, enrichment: Dict[str, Any], params: Dict[str, Any], output_dir: Path) -> Dict[str, Any]:
    """Trailer (site card «Трейлер», clipType trailer; admins only until the owner approves — the API decides who may
    create it): one storyline of the film told by its hero → ~60–100 s trailer + up to 2 shorts
    (scripts/shared/trailer). SONYA_TRAILER=off on the worker refuses these jobs with a clear error."""
    from scripts.shared.trailer import pipeline
    if not pipeline.enabled():
        raise RuntimeError("TRAILER_DISABLED: trailer jobs are switched off on this worker (SONYA_TRAILER=off)")
    words = enrichment.get("word_timestamps") or []
    if not words:
        raise RuntimeError("ASR_FAILED: no word timestamps - the trailer needs the speech of the film")
    from scripts.shared.profiling import stage
    # the trailer's writer never reads an ad insert, and no shot is taken from one
    from scripts.shared import ads_guard
    ads, _ = ads_guard.find(words, editor=True)
    if ads:
        clean_words = [w for w in words if not ads_guard.touches(float(w["start"]), float(w["end"]), ads, 0.05)]
        words = clean_words or words
    with stage("trailer"):
        res = pipeline.run(input_video_path, words, str(output_dir), str(output_dir.parent / "trailer_work"), params, ads=ads)
    meta = res["meta"]
    return {"clips": res["clips"], "mode": "virality", "warnings": enrichment.get("warnings", []),
            "selection": {"selection": "trailer", "count": len(res["clips"]), "version": meta["version"],
                          "llm": {"cost_rub_est": meta["llm"]["rub"]}, "title": meta["title"],
                          "voice": meta["voice"], "timings": meta["timings"]}}


def _select_and_compose(
    input_video_path: str,
    enrichment: Dict[str, Any],
    params: Dict[str, Any],
    output_dir: Path,
) -> "tuple[List[str], Dict[str, Any]]":
    """ASR words → story clips (Desktop cut-local-rank-v3) → exact boundaries → tracked render.
    No words or no story candidates = the job fails (Desktop: no clips → error), never a guessed 0–30 s."""
    max_clips = params.get("max_clips", 3)
    if params.get("selection") != "story" or (params.get("crop") or {}).get("mode") != "tracked" \
            or params.get("llm") == "on":
        raise ValueError("virality runs only the Mac mini recipe (selection=story, crop.mode=tracked, "
                         "no llm=on); see scripts/shared/cut_profile.py")
    words = enrichment.get("word_timestamps") or []
    if not words:
        # Mac mini recipe: ASR is mandatory (Desktop _ensure_asr)
        raise RuntimeError("ASR_FAILED: no word timestamps - Cut does not run without speech recognition ("
                           + "; ".join(str(w) for w in enrichment.get("warnings", []))[:300] + ")")
    # owner-confirmed name fixes (Вавилон→Эвелон near «стример»…) before selection and subtitles
    from scripts.shared.glossary import apply as apply_glossary
    words = apply_glossary(words, params.get("glossary"))
    enrichment["word_timestamps"] = words

    # opt-in (A/B tests, owner 2026-11-15): re-render EXACTLY the moments of an earlier job — its final render
    # bounds, hook and keywords (selected_segments.json) — no new selection, no new boundaries
    fixed = params.get("fixed_segments")
    if fixed:
        selected = []
        for s in fixed[:max_clips]:
            st, en = float(s["start"]), float(s["end"])
            selected.append({"start": round(st, 3), "duration": round(en - st, 3), "end": round(en, 3),
                             "boundary_status": "fixed", "source": "fixed_segments",
                             **{k: s[k] for k in ("hook", "keywords", "editor_score", "selection_reason") if k in s}})
        sel = {"selection": "fixed_segments", "count": len(selected)}
        # the moments stay exactly as asked (no ads_guard.clean); only a NEW hook teaser, which may come from anywhere
        # in the video, must not be an ad
        from scripts.shared import hooks
        if hooks.enabled(params):
            from scripts.shared import ads_guard
            enrichment["ad_ranges"], _ = ads_guard.find(words, editor=bool((params.get("story") or {}).get("editor")))
        return _compose(input_video_path, enrichment, selected, output_dir, params, sel), sel

    # Desktop: whole stories / question + answer, 20–90 s (cut-local-rank-v3)
    from scripts.shared.cut_selection import StoryConfig, select_story_clips
    from scripts.shared import more_clips
    story = dict(params.get("story") or {})
    more = more_clips.is_more(params)
    if more:              # «Ещё клипы»: moments already delivered (this video's earlier jobs) are not repeated
        story["exclude"] = [list(r) for r in more_clips.exclude_ranges(params)]
        story["fresh_only"] = True
    if story.get("strategy") in ("viral", "hooks", "story"):
        # loudness per second (one ffmpeg pass, cached in the project): emotional peaks for ranking
        try:
            from scripts.shared.audio_features import loudness_per_second, zscores
            from scripts.shared.crop.smart_crop_adapter import ffmpeg_bin
            cache = (params.get("crop") or {}).get("clip_cache_dir")
            cache = str(Path(cache).parent / "audio_energy.json") if cache else None
            from scripts.shared.profiling import stage
            with stage("audio_energy"):
                story["energy"] = zscores(loudness_per_second(input_video_path, ffmpeg_bin(), cache))
        except Exception as exc:             # ranking still works on words alone; say so
            logger.warning("[virality] audio energy unavailable: %s", exc)
    # ad / sponsor inserts of the source never become (part of) a clip - scripts/shared/ads_guard
    from scripts.shared import ads_guard
    from scripts.shared.profiling import stage
    with stage("ads"):
        ads, ads_meta = ads_guard.find(words, editor=bool(story.get("editor")))
    if ads:
        story["ads"] = [list(r) for r in ads]
    if story.get("strategy") == "story" and not params.get("promo"):
        from scripts.shared import story_mode
        if story_mode.enabled():
            from scripts.shared.profiling import stage
            with stage("story_select"):
                return _story_super(input_video_path, enrichment, params, output_dir, words, story, max_clips,
                                    ads=ads, ads_meta=ads_meta)
    if params.get("promo"):          # advertiser conditions shape WHICH moments are picked
        story["promo"] = params["promo"]
    from scripts.shared.profiling import stage
    # «Длина клипов» (≈ N с): a selection attempt with the numbers of the requested length; a video that cannot give
    # it steps down (≈3 мин → ≈2 мин … → Авто), the clips always come (scripts/shared/clip_length.py)
    from scripts.shared import clip_length as _cl
    length_chain = _cl.chain(params)
    length_used = _cl.SHORT
    with stage("select"):
        for length_try in length_chain:
            length_used = length_try
            top, selection = _select_for_length(words, input_video_path, enrichment, params, max_clips, length_try,
                                                story=story)
            if top:
                break
        if not top and ads and not more:          # nothing outside the ads: never fail over the detector
            story.pop("ads", None)
            length_used = _cl.SHORT
            top, selection = _select_for_length(words, input_video_path, enrichment, params, max_clips, length_used,
                                                story=story)
    if length_chain[0] != _cl.SHORT:
        selection = dict(selection or {}, clip_length=length_chain[0], clip_length_used=length_used)
        if length_used != length_chain[0]:
            selection["clip_length_fallback"] = True
    if more:
        selection["more"] = more_clips.report(params, candidates=int(selection.get("candidates") or 0),
                                              dropped=None, picked=len(top))
    if not top:
        if more:
            raise more_clips.NoNewMoments(f"{len(words)} words, {len(story.get('exclude') or [])} clips excluded")
        raise RuntimeError("NO_CLIPS: no complete story / question+answer found in the speech "
                           f"({len(words)} words)")

    # ── Exact boundaries on real ASR words (does not change WHICH moments) ──
    from scripts.shared.boundaries import BoundaryConfig, refine_segments
    with stage("boundaries"):
        selected = refine_segments(top[:max_clips], words,
                                   BoundaryConfig(**_cl.overlay("boundaries", params.get("boundaries"), length_used)))
    selected = ads_guard.clean(selected, ads, words, keep_one=not more, meta=ads_meta)
    if ads:
        enrichment["ad_ranges"] = ads
    selection = dict(selection or {}, ads=ads_meta)
    return _compose(input_video_path, enrichment, selected, output_dir, params, selection), selection


def _select_for_length(words, input_video_path, enrichment, params, max_clips, length, story=None):
    """One selection attempt with the numbers of `length` (scripts/shared/clip_length.py): the story selector when
    `story` is given (the production recipe), else the candidate selector. Returns (segments, selection meta)."""
    from scripts.shared import clip_length as _cl
    if story is not None:
        from scripts.shared.cut_selection import StoryConfig, select_story_clips
        return select_story_clips(words, max_clips, StoryConfig(**_cl.overlay("story", story, length)))
    from scripts.shared.cut_selection import CandidateConfig, select_clips
    return select_clips(words, max_clips, llm_opt_in=params.get("llm") == "on",
                        cfg=CandidateConfig(**_cl.overlay("candidates", params.get("candidates"), length)))


def _story_super(input_video_path: str, enrichment: Dict[str, Any], params: Dict[str, Any], output_dir: Path,
                 words: List[Dict[str, Any]], story: Dict[str, Any], max_clips: int, ads=None, ads_meta=None):
    """Storytelling (scripts/shared/story_mode.py): Gemini finds finished stories on the transcript, every clip is a
    jump-cut story with the hook line as a teaser in front and a hook title on top; no Gemini = the local picks."""
    from scripts.shared import story_mode as sm
    from scripts.shared import ads_guard
    from scripts.shared import clip_length as _cl
    from scripts.shared import more_clips
    excl = more_clips.exclude_ranges(params) if more_clips.is_more(params) else []
    fps = _source_fps(input_video_path)
    # «Длина клипов»: the length changes only the story window (min / max seconds of a story); a video that cannot
    # give it falls back to «Авто» once (one more Gemini pass at most), the clips always come
    length_chain = [_cl.requested(params)] + ([_cl.SHORT] if _cl.requested(params) != _cl.SHORT else [])
    length_used = length_chain[0]
    for length_try in length_chain:
        length_used = length_try
        win = _cl.overlay("story", None, length_try)
        kw = {"min_sec": float(win["min_duration"]), "max_sec": float(win["max_duration"])} if win else {}
        cfg = sm.StoryModeConfig(fps=fps, **kw)
        segs, selection = sm.select_stories(words, max_clips, cfg, energy=story.get("energy"),
                                            use_llm=bool(story.get("editor")), exclude=excl, ads=ads)
        if segs:
            break
    if not segs and ads and not excl:             # nothing outside the ads: never fail over the detector
        segs, selection = sm.select_stories(words, max_clips, cfg, energy=story.get("energy"), use_llm=False)
    segs = ads_guard.clean(segs, ads, words, keep_one=not excl, meta=ads_meta)
    if ads:
        enrichment["ad_ranges"] = ads
    selection = dict(selection or {}, ads=ads_meta or {"status": "off"})
    if length_chain[0] != _cl.SHORT:
        selection = dict(selection or {}, clip_length=length_chain[0], clip_length_used=length_used)
        if length_used != length_chain[0]:
            selection["clip_length_fallback"] = True
    if excl:
        selection["more"] = more_clips.report(params, candidates=int(selection.get("stories_valid") or 0),
                                              dropped=int(selection.get("more_dropped") or 0), picked=len(segs))
        if not segs:
            raise more_clips.NoNewMoments(f"{len(words)} words, {len(excl)} clips excluded")
    if not segs:
        raise RuntimeError("NO_CLIPS: no complete story found in the speech "
                           f"({len(words)} words, {selection.get('selection_status')})")
    selection["selection"] = "story_super"
    for s in segs:
        s["fps"] = cfg.fps
    return _compose(input_video_path, enrichment, segs, output_dir, params, selection), selection


def _source_fps(path: str) -> float:
    """The source frame rate (jump-cut pieces sit on its frame grid; the teaser joins without a re-encode)."""
    import subprocess
    try:
        out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                              "stream=avg_frame_rate", "-of", "csv=p=0", path], capture_output=True, text=True,
                             timeout=30).stdout.strip()
        n, _, d = out.partition("/")
        fps = float(n) / float(d or 1)
        return round(fps, 3) if 10.0 <= fps <= 120.0 else 30.0
    except (ValueError, ZeroDivisionError, OSError, subprocess.SubprocessError):
        return 30.0


def _attach_teasers(input_video_path: str, enrichment: Dict[str, Any], selected: List[Dict[str, Any]],
                    params: Dict[str, Any], selection: Optional[Dict[str, Any]]) -> None:
    """Hooks mode: a 1.5-3 s hook per clip (scripts/shared/hooks.py). Faces come from the same cached per-clip crop
    analysis the render uses (no second detector pass). Never fails the job: no hook = the plain virality clip."""
    from scripts.shared import hooks
    from scripts.shared.clip_parallel import clip_workers
    from scripts.shared.crop.smart_crop_adapter import ffmpeg_bin
    crop = params["crop"]
    story = params.get("story") or {}
    spent = float(((selection or {}).get("llm") or {}).get("cost_rub_est") or 0.0)
    chat = None
    if story.get("editor"):
        from scripts.shared import llm_provider
        chat = llm_provider.chat_json

    def faces(st: float, du: float):
        if crop.get("analysis") != "per_clip" or crop.get("layout") in ("fit", "blur"):
            return None
        data, _, _ = _clip_analysis(crop, input_video_path, st, du)
        return data
    try:
        dur = float(_source_duration(input_video_path))
        cache = crop.get("clip_cache_dir")
        meta = hooks.attach_teasers(input_video_path, selected, enrichment.get("word_timestamps") or [],
                                    duration=dur, faces_fn=faces, chat=chat, editor=bool(chat), spent_rub=spent,
                                    cache_dir=str(Path(cache).parent) if cache else None, ffmpeg=ffmpeg_bin(),
                                    workers=clip_workers(len(selected)))
    except Exception as exc:                  # noqa: BLE001 - hooks never kill the job
        logger.warning("[virality] hooks failed: %s - clips without a hook", exc)
        meta = {"version": hooks.HOOKS_VERSION, "status": "error", "error": f"{type(exc).__name__}: {str(exc)[:200]}"}
    if selection is not None:
        selection["hooks"] = meta


def _source_duration(path: str) -> float:
    import subprocess
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                         capture_output=True, text=True)
    try:
        return float(out.stdout.strip())
    except ValueError:
        return 0.0


def _load_face_analysis(crop: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The face analysis, or None (→ centered fallback) if it is missing,
    unreadable or malformed — a bad cache file must never fail the run."""
    path = crop.get("analysis_path")
    if not path:
        return None
    import json
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        meta = data.get("meta") or {}
        if not isinstance(data.get("samples"), list) or not meta.get("width") or not meta.get("height"):
            raise ValueError("malformed face analysis")
        return data
    except (OSError, ValueError, AttributeError) as exc:
        logger.warning("[virality] face analysis unusable (%s) — centered crop", exc)
        crop["analysis_status"] = "unreadable"
        return None


def _source_dims(path: str) -> "tuple[int, int]":
    import json
    import subprocess
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height", "-of", "json", path], capture_output=True, text=True)
    st = (json.loads(out.stdout or "{}").get("streams") or [{}])[0]
    return int(st.get("width") or 0), int(st.get("height") or 0)


def _compose(input_video_path: str, enrichment: Dict[str, Any], selected: List[Dict[str, Any]],
             output_dir: Path, params: Dict[str, Any], selection: Optional[Dict[str, Any]] = None) -> List[str]:
    crop = params["crop"]
    from scripts.shared import hooks
    if hooks.enabled(params):
        crop = dict(crop, teaser=True)
        from scripts.shared.profiling import stage
        with stage("hooks_pick"):
            _attach_teasers(input_video_path, enrichment, selected, params, selection)
        from scripts.shared import ads_guard
        ads_guard.drop_teasers(selected, enrichment.get("ad_ranges"))   # a hook may come from anywhere in the video
    elif any(s.get("teaser") for s in selected):
        crop = dict(crop, teaser=True)              # storytelling: the story's own hook line (story_mode)
    from scripts.shared import split_filler
    _f = split_filler.normalize(params, params.get("settings") if isinstance(params.get("settings"), dict) else None)
    if _f["mode"] != "none":
        crop = dict(crop, bottom_filler=_f)
    if params.get("promo"):
        crop = dict(crop, promo=params["promo"])     # overlay drawn with the subtitles
    gbg_report: Dict[str, Any] = {}
    gbg = _gameplay_bg(params, output_dir, gbg_report)        # «Геймплей-фон»: None = the usual layout
    if gbg:
        crop = dict(crop, gameplay_bg=gbg)
    elif gbg_report:                                          # asked, but not available: say why on every clip
        for seg in selected:
            seg.update(gbg_report)
    return _compose_tracked(input_video_path, selected, output_dir, crop,
                            enrichment.get("word_timestamps") or [])


def _gameplay_bg(params: Dict[str, Any], output_dir: Path, report: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """settings.gameplay_bg (the user's gameplay from Discover) -> {"spec", "bg"} once per job, or None. Never raises:
    a failed background = the usual clip + gameplay_bg_status=failed:<code> (scripts/shared/gameplay_bg.py)."""
    from scripts.shared import gameplay_bg
    from scripts.shared.crop.smart_crop_adapter import ffmpeg_bin
    if str(params.get("clipType") or "").lower() not in ("", "viral", "storytelling", "hooks"):
        return None
    cfg = gameplay_bg.prepare(params, output_dir.parent / "cache", ffmpeg_bin(), report)
    if cfg and (params.get("crop") or {}).get("layout") == "game":
        report["gameplay_bg_status"] = "failed:layout_game"
        return None
    return cfg


def _clip_analysis(crop: Dict[str, Any], video: str, start: float, dur: float):
    """Per-clip cuts + faces (scripts/shared/crop/clip_analysis), cached per
    (source sha256, interval, version). -> (analysis | None, cache, error)."""
    import json
    import os
    from scripts.shared.crop import clip_analysis as ca
    st = ca.model_ok()
    if not st["ok"]:
        return None, None, "detector_unavailable: " + st["reason"]
    cache_dir, sha = crop.get("clip_cache_dir"), crop.get("source_sha256")
    path = None
    if cache_dir and sha:
        path = os.path.join(cache_dir, f"{sha[:16]}-{start:.3f}-{dur:.3f}-{ca.CLIP_ANALYSIS_VERSION}.json")
        try:
            with open(path, encoding="utf-8") as fh:
                data = json.load(fh)
            m = data.get("meta") or {}
            if m.get("version") == ca.CLIP_ANALYSIS_VERSION and isinstance(data.get("samples"), list) \
                    and abs(float(m.get("start", -1)) - start) < 1e-3 and m.get("width") and m.get("height"):
                return data, "hit", None
        except (OSError, ValueError, AttributeError, TypeError):
            pass
    try:
        data = ca.analyze_clip(video, start, dur)
    except Exception as exc:                      # a broken analysis never fails the run: centred crop
        logger.warning("[virality] clip analysis failed (%s) — centered crop", exc)
        return None, None, f"analysis_failed: {str(exc)[:200]}"
    if path:
        os.makedirs(cache_dir, exist_ok=True)
        tmp = f"{path}.{os.getpid()}.partial"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(data, fh)
        os.replace(tmp, path)
    return data, "miss", None


def _insert_integration(clip: str, promo: Dict[str, Any], words: List[Dict[str, Any]],
                        start: float, dur: float) -> Dict[str, Any]:
    """The advertiser's own video into a rendered clip, at a pause near the middle; the half-screen
    variant falls back to a midroll when the clip is too short for it to play out (offer rule:
    «интеграция должна успеть полностью воспроизвестись»)."""
    import os
    from scripts.shared.promo import PromoSpec, check_asset, insert_asset_cmd, media_info, pick_insert_time
    from scripts.shared.crop.smart_crop_adapter import _env_encoder_args, ffmpeg_bin
    from scripts.shared.subtitle_styles import FONTS, FONTS_DIR
    spec = PromoSpec.from_dict(promo)
    ff = ffmpeg_bin()
    probe = os.path.join(os.path.dirname(ff), "ffprobe") if os.path.dirname(ff) else "ffprobe"
    root = promo.get("asset_root") or os.path.dirname(os.path.dirname(clip))
    info = check_asset(spec.asset, root, probe)
    clip_info = media_info(clip, probe)
    mode = spec.integration
    t = pick_insert_time(words, start, dur, need_after=info["duration"] if mode == "half" else 0.0)
    if mode == "half" and t + info["duration"] > clip_info["duration"] - 0.2:
        mode = "midroll"            # too short for the half-screen one to play out
        t = pick_insert_time(words, start, dur)
    font = str(FONTS_DIR / FONTS["dela"][1])
    tmp = clip + ".promo.mp4"
    cmd = insert_asset_cmd(clip, info["path"], tmp, mode, t, info["duration"], clip_info["duration"],
                           clip_info["has_audio"], spec.marking(), font, ffmpeg=ff,
                           encoder_args=_env_encoder_args() or None)
    from scripts.shared import nvenc_guard            # GeForce NVENC session cap -> CPU, never an error
    r = nvenc_guard.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"integration failed: {r.stderr[-400:]}")
    os.replace(tmp, clip)
    return {"promo_integration": mode, "promo_insert_at": t, "promo_asset_sec": round(info["duration"], 3),
            "promo_asset_audio": info["has_audio"]}


def _compose_tracked(input_video_path: str, selected: List[Dict[str, Any]], output_dir: Path,
                     crop: Dict[str, Any], words: Optional[List[Dict[str, Any]]] = None) -> List[str]:
    """9:16 along a crop track computed from ONE face analysis of the source
    (scripts/shared/crop/cropper.analyze_faces, done by the caller). No
    detector runs here; missing analysis/subject → centered window with an
    explicit crop_status / fallback_reason."""
    from scripts.shared.crop.smart_crop_adapter import (crop_track, crop_track_v2, fit_track, game_track,
                                                         render_tracked, text_zones)
    from scripts.shared.mode_output import write_selected_segments

    from scripts.shared.subtitles import subtitles_for_clip
    from scripts.shared.cut_profile import FILL_LAYOUT

    from scripts.shared import split_filler, gameplay_bg
    from scripts.shared.crop.smart_crop_adapter import ffmpeg_bin
    import os
    gbg = crop.get("gameplay_bg")                      # {"spec", "bg"}: «Геймплей-фон» (wins over bottom_filler)
    filler = crop.get("bottom_filler")
    fit = crop.get("layout") in ("fit", "blur")
    per_clip = crop.get("analysis") == "per_clip" and not fit
    analysis = None if per_clip else _load_face_analysis(crop)
    meta = (analysis or {}).get("meta") or {}
    W, H = (meta.get("width"), meta.get("height")) if analysis else _source_dims(input_video_path)
    subs = crop.get("subtitles") or {}
    from scripts.shared.profiling import stage

    def piece(seg: Dict[str, Any], out: str, start: float, dur: float) -> str:
        """With «Геймплей-фон»: the gameplay layout; if it cannot be rendered, the SAME clip the usual way (status in seg)."""
        if gbg:
            try:
                return _piece(seg, out, start, dur, {"mode": "gameplay_bg", "top_h": gameplay_bg.HALF})
            except Exception as exc:                      # noqa: BLE001 - never lose the clip because of the background
                logger.warning("[virality] gameplay background failed for %s: %s", Path(out).name, str(exc)[:200])
                st = str(seg.get("gameplay_bg_status") or "")
                seg["gameplay_bg_status"] = st if st.startswith("failed:") else "failed:render"
                for k in ("gameplay_bg", "gameplay_bg_top", "subtitle_path", "subtitle_status", "subtitle_burn"):
                    seg.pop(k, None)
                try:
                    Path(out).with_suffix(".top.mp4").unlink()        # the half-made top of the failed try
                except OSError:
                    pass
        return _piece(seg, out, start, dur, filler)

    def _piece(seg: Dict[str, Any], out: str, start: float, dur: float, filler: Optional[Dict[str, Any]]) -> str:
        """Analysis → track → subtitles → render of one interval into ``out`` (a clip, or a clip's hook); the crop /
        subtitle / encoder report goes into ``seg``. Raises when the render fails. ``seg["pieces"]`` (storytelling):
        only those source pieces play, back to back (jump cuts; render_pieces). ``seg["title_top"]``: a title on top
        for the first ~3 s."""
        from scripts.shared import jumpcut as jc
        cuts = [(float(a), float(d)) for a, d in seg.get("pieces") or []]
        zones: List[List[float]] = []
        cache = crop.get("cache")
        clip_an = None
        if fit:
            track = fit_track(W, H, dur, "blur" if crop.get("layout") == "blur" else "black")
        elif per_clip:
            with stage("clip:analysis"):
                clip_an, cache, err = _clip_analysis(crop, input_video_path, start, dur)
            fill = crop.get("layout") == FILL_LAYOUT
            speaker_fn = identity_fn = None
            if fill and clip_an is not None:      # who talks: audio-visual speaker model on this clip (optional)
                from scripts.shared.crop import active_speaker

                def speaker_fn(boxes, a, b, _s=start):
                    return active_speaker.score_tracks(input_video_path, _s, a, b, boxes)

                def identity_fn(ref, cands, _s=start):
                    from scripts.shared.crop import face_id
                    return face_id.similarities(input_video_path, _s, ref, cands)
            with stage("clip:track"):
                track = (game_track(clip_an, dur, width=W, height=H) if crop.get("layout") == "game" else None) \
                    or crop_track_v2(clip_an, dur, width=W, height=H, fill=fill, speaker_fn=speaker_fn,
                                     identity_fn=identity_fn)
            if speaker_fn is not None:
                seg["crop_speaker_model"] = active_speaker.status()
            if clip_an is None:
                track["fallback_reason"] = err.split(":", 1)[0] if err else "analysis_failed"
                seg["crop_detector_error"] = err
            seg.update({"crop_cuts": track.get("cuts", []),
                        "crop_shots": [{k: sh.get(k) for k in ("start", "end", "target", "faces", "speaker_switch",
                                                                   "speaker_cue")}
                                       for sh in track.get("shots", [])]})
            zones = text_zones(clip_an, track)
            seg["crop_text_zones"] = zones
        else:
            track = crop_track(analysis, start, dur, width=W, height=H)
        if not fit and not per_clip and analysis is None and crop.get("analysis_status"):
            st = crop["analysis_status"]
            track["fallback_reason"] = "detector_unavailable" if st == "unavailable" else f"analysis_{st}"
            if crop.get("analysis_error"):
                seg["crop_detector_error"] = crop["analysis_error"]
        seg.update({"crop_version": track["crop_version"], "crop_status": track["crop_status"],
                    "crop_fallback_reason": track["fallback_reason"], "crop_detector": track["detector"],
                    "crop_cache": cache, "source_width": W, "source_height": H,
                    "output_aspect": "9:16", "crop_keyframes": track["keyframes"]})
        hook_top = None
        if filler and filler.get("mode") == "gameplay_bg":      # the top window's height follows the source
            box = gameplay_bg.content_box(ffmpeg_bin(), input_video_path, start, dur, W, H)
            track = gameplay_bg.top_track(track, W, H, clip_an if per_clip else analysis, start, dur, box)
            zones = []                                          # text zones of the 9:16 frame mean nothing here
            seg["gameplay_bg_top"] = track["gbg_top"]
            filler = dict(filler, top_h=track["out_h"] + gameplay_bg.SUB_DROP)   # where the speech subtitles sit
            hook_top = track["out_h"] + gameplay_bg.TITLE_DROP
        sub_path = None
        title = seg.get("title_top") or (seg.get("hook") if subs.get("hook", False) else None)
        if cuts:                                   # subtitles live on the cut timeline
            inside = [w for w in words or [] if float(w["end"]) > start and float(w["start"]) < start + dur]
            sub_words, sub_start = jc.remap_words(inside, cuts), 0.0
            out_dur = jc.total(cuts)
        else:
            sub_words, sub_start, out_dur = words, start, dur
        if subs.get("mode") == "burn":
            sm = subtitles_for_clip(sub_words, sub_start, out_dur, Path(out).with_suffix(".ass"),
                                    centered=(split_filler.seam_intervals(out_dur, filler["top_h"]) if filler else
                                              None if cuts else
                                              (track.get("split") or {}).get("intervals") or track.get("seam")),
                                    avoid=zones,
                                    preset=subs.get("style"), keywords=seg.get("keywords"),
                                    hook=title or None, hook_top=hook_top,
                                    font=subs.get("font"), promo=crop.get("promo"))
            burn = sm.get("subtitle_status") in ("ok", "promo_only") and bool(subs.get("burn_supported"))
            sm["subtitle_burn"] = ("burned" if burn else
                                   "ffmpeg_without_libass" if sm.get("subtitle_status") == "ok" else "none")
            if sm.get("subtitle_path"):
                sm["subtitle_path"] = Path(sm["subtitle_path"]).name
            seg.update(sm)
            sub_path = str(Path(out).with_suffix(".ass")) if burn else None
        # even loudness (-14 LUFS, one linear gain per clip); the hook piece arrives with its clip's gain in seg
        if "audio_gain_db" not in seg:
            from scripts.shared.loudness import clip_gain
            with stage("clip:gain"):
                seg["audio_gain_db"] = clip_gain(ffmpeg_bin(), input_video_path, start, dur)
        gain = seg["audio_gain_db"]
        with stage("clip:render"):
            return _render_piece(seg, out, start, dur, cuts, track, sub_path, gain, filler)

    def _stack(top: str, out: str, filler, seg, sub_path, start: float) -> bool:
        """The finished top half (+ speech subtitles) over the bottom half: «Геймплей-фон» or the library filler."""
        if filler.get("mode") == "gameplay_bg":
            ok = gameplay_bg.apply(top, out, gbg["bg"], gbg["spec"], seed=f"{gbg['spec']['url']}:{start}",
                                   ass=sub_path, work_dir=output_dir.parent / "gbg_tmp", ffmpeg=ffmpeg_bin(), report=seg)
            if not ok:
                raise RuntimeError("gameplay_bg compose failed: " + str(seg.get("gameplay_bg_status")))
            return True
        return split_filler.apply(top, out, filler, seed=f"{input_video_path}:{start}", ass=sub_path, report=seg,
                                  ffmpeg=ffmpeg_bin())

    def _render_piece(seg, out, start, dur, cuts, track, sub_path, gain, filler) -> str:
        if cuts:
            from scripts.shared.crop.smart_crop_adapter import render_pieces
            fps = float(seg.get("fps") or 30.0)
            target = str(Path(out).with_suffix(".top.mp4")) if filler else out
            render_pieces(input_video_path, target, cuts, track, start, fps=fps, subtitle_path=None if filler else sub_path,
                          report=seg, audio_gain_db=gain)
            if filler:
                if _stack(target, out, filler, seg, sub_path, start):
                    os.remove(target)
                else:
                    os.replace(target, out)
            return out
        if filler:
            tmp = str(Path(out).with_suffix(".top.mp4"))
            render_tracked(input_video_path, tmp, start, dur, track, subtitle_path=None, report=seg, audio_gain_db=gain,
                           freeze_edges=True)
            if _stack(tmp, out, filler, seg, sub_path, start):
                os.remove(tmp)
            else:
                os.replace(tmp, out)
        else:
            render_tracked(input_video_path, out, start, dur, track, subtitle_path=sub_path, report=seg, audio_gain_db=gain,
                           freeze_edges=True)
        return out

    def one(i: int, seg: Dict[str, Any]) -> Optional[str]:
        """One clip (runs in a worker thread): render, advertiser insert, then the hook in front (hooks mode)."""
        out = str(output_dir / f"viral_clip_{i+1:02d}.mp4")
        if seg.get("boundary_status") == "dropped_overlap":
            return None
        start, dur = float(seg.get("start", 0)), float(seg.get("duration", 30.0))
        if seg.get("story") and seg.get("title") and not (crop.get("teaser") and seg.get("teaser")):
            seg["title_top"] = seg["title"]          # storytelling: the hook title on top of the clip's first seconds
        try:
            piece(seg, out, start, dur)
            if crop.get("promo") and crop["promo"].get("integration"):
                seg.update(_insert_integration(out, crop["promo"], words or [], start, dur))
        except Exception as exc:
            logger.warning("[virality] Clip %d failed: %s", i + 1, exc)
            return None
        if crop.get("teaser") and isinstance(seg.get("teaser"), dict):
            _prepend_teaser(i, seg, out)
        return out

    def _prepend_teaser(i: int, seg: Dict[str, Any], out: str) -> None:
        """The hook piece (same crop + subtitles) → flash + whoosh → joined in front of the clip. Any failure leaves
        the plain clip (seg["teaser_status"] says why)."""
        from scripts.shared import hooks
        tz = seg["teaser"]
        tmpd = output_dir.parent / "hooks_tmp"          # never inside output/ (everything there is uploaded)
        tmpd.mkdir(exist_ok=True)
        stem = f"viral_clip_{i+1:02d}_hook"
        raw, fin, joined = (str(tmpd / f"{stem}.mp4"), str(tmpd / f"{stem}_fx.mp4"), str(tmpd / f"{stem}_joined.mp4"))
        rep: Dict[str, Any] = {"audio_gain_db": seg.get("audio_gain_db"),     # same loudness step as its clip
                               **({"fps": seg["fps"]} if seg.get("fps") else {}),
                               **({"title_top": seg["title"]} if seg.get("story") and seg.get("title") else {})}
        try:
            piece(rep, raw, float(tz["start"]), float(tz["duration"]))
            with stage("clip:hook_join"):
                hooks.finish_teaser(raw, fin, hooks.HookConfig(), ffmpeg_bin(), match=out)
                offset = float((hooks._probe(fin).get("format") or {}).get("duration") or tz["duration"])
                how = hooks.join(fin, out, joined, ffmpeg_bin())
            os.replace(joined, out)
            if seg.get("subtitle_path"):
                hooks.merge_ass(str(tmpd / f"{stem}.ass"), str(output_dir / seg["subtitle_path"]), offset)
            tz.update(render_join=how, offset_sec=round(offset, 3), crop_status=rep.get("crop_status"),
                      render_encoder=rep.get("render_encoder"), subtitle_status=rep.get("subtitle_status"))
            seg.update(teaser_status="ok", output_offset_sec=round(offset, 3))
        except Exception as exc:                 # noqa: BLE001 - the clip itself is fine: deliver it without a hook
            logger.warning("[virality] Clip %d hook failed: %s - clip without a hook", i + 1, exc)
            seg.update(teaser_status="render_failed", teaser_error=f"{type(exc).__name__}: {str(exc)[:200]}")
        finally:
            for p in tmpd.glob(stem + "*"):
                try:
                    p.unlink()
                except OSError:
                    pass

    # Two clips at a time: one analyses (CPU) while the other renders (hardware encoder).
    import os
    from concurrent.futures import ThreadPoolExecutor
    from scripts.shared.clip_parallel import clip_workers      # 2 before 2026-11-16; more on an idle server
    workers = clip_workers(len(selected))
    with stage("compose"), ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(lambda a: one(*a), enumerate(selected)))
    import shutil
    shutil.rmtree(output_dir.parent / "hooks_tmp", ignore_errors=True)
    shutil.rmtree(output_dir.parent / "gbg_tmp", ignore_errors=True)
    output_paths: List[str] = [r for r in results if r]
    names = [str(output_dir / f"viral_clip_{i+1:02d}.mp4") for i in range(len(selected))]
    write_selected_segments(str(output_dir), "virality", selected,
                            [n if n in output_paths else None for n in names])
    return output_paths
