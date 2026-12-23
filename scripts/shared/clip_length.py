"""
clip_length.py - «Длина клипов» (owner 2026-12-19, request from the team: clips longer than 1 minute).

params.clip_length (or params.settings.clip_length) = "short" | "mixed" | "long"
  short  - as before (selection windows unchanged: candidates 15-60 s, stories 20-90 s, boundaries <= 90 s)
  mixed  - short AND long clips compete: up to 150 s; a clip ends only on a finished phrase, so 1:20 or 2:00 appear
           when the thought needs that much, otherwise the usual short one wins
  long   - only long clips: 60-180 s, again ending on a finished phrase
  t30 / t60 / t90 / t120 / t180 - «≈ 30 с» … «≈ 3 мин» (2026-12-23): a TARGET. The end goes to a sentence / phrase edge
           (a pause in speech) inside ±25 % of it; no pause there -> nearest word edge. Never mid-word, last phrase whole.
  All lengths (also the automatic ones) use the same end rule (±20 % around the length the selector chose).
  Streamer / Educational have their own selectors: snap_segments() puts the same end rule on their segments.

Only the numbers of the selectors / boundary refiner change, never the way timestamps are found (ASR words).
If a source cannot give a clip of the requested length (too short, no long finished thoughts) the runner steps
down long -> mixed -> short and says so in selection meta (clip_length_used / clip_length_fallback).
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional

SHORT, MIXED, LONG = "short", "mixed", "long"
# «≈ N с» (2026-12-23): fixed targets. The number is a goal: the end moves to a phrase edge within ±25 %.
TARGETS: Dict[str, float] = {"t30": 30.0, "t60": 60.0, "t90": 90.0, "t120": 120.0, "t180": 180.0}
AUTO = (SHORT, MIXED, LONG)
ALL = AUTO + tuple(TARGETS)
TOL_FIXED, TOL_AUTO = 0.25, 0.20
PRE_ROLL = 0.25     # 0.15 s air + 0.10 s spare; GigaAM starts are already moved back 150 ms by the ASR step

# per selector overrides; "short" = {} so existing behaviour is byte-for-byte the same
PRESETS: Dict[str, Dict[str, Dict[str, float]]] = {
    SHORT: {"story": {}, "candidates": {}, "boundaries": {}},
    MIXED: {
        "story": {"min_duration": 20.0, "max_duration": 150.0, "sweet_min": 25.0, "sweet_max": 110.0},
        "candidates": {"min_duration": 15.0, "max_duration": 150.0, "target_duration": 55.0},
        "boundaries": {"max_duration": 155.0},
    },
    LONG: {
        "story": {"min_duration": 60.0, "max_duration": 180.0, "sweet_min": 75.0, "sweet_max": 130.0},
        "candidates": {"min_duration": 60.0, "max_duration": 180.0, "target_duration": 95.0},
        "boundaries": {"max_duration": 185.0, "min_duration": 30.0},
    },
}
for _k in AUTO:       # every length (also the automatic ones) ends on a phrase edge inside ±20 %
    PRESETS[_k]["boundaries"] = dict(PRESETS[_k]["boundaries"], snap_tol=TOL_AUTO, pre_roll=PRE_ROLL)


def _fixed(t: float) -> Dict[str, Dict[str, float]]:
    lo, hi = round(t * 0.7, 1), round(t * 1.25, 1)
    return {
        "story": {"min_duration": lo, "max_duration": hi, "sweet_min": round(t * 0.85, 1), "sweet_max": round(t * 1.15, 1)},
        "candidates": {"min_duration": lo, "max_duration": hi, "target_duration": t},
        "boundaries": {"target_duration": t, "target_tol": TOL_FIXED, "min_duration": round(t * 0.7, 1),
                       "max_duration": round(t * 1.25 + 1.0, 1), "pre_roll": PRE_ROLL},
    }


for _k, _t in TARGETS.items():
    PRESETS[_k] = _fixed(_t)
FALLBACK_ORDER = {LONG: [LONG, MIXED, SHORT], MIXED: [MIXED, SHORT], SHORT: [SHORT]}
for _k, _t in TARGETS.items():      # a fixed length that the video cannot give steps down, never fails
    FALLBACK_ORDER[_k] = [_k] + ([MIXED] if _t >= 90 else []) + [SHORT]


def requested(params: Optional[Mapping[str, Any]]) -> str:
    p = params or {}
    s = p.get("settings") if isinstance(p.get("settings"), Mapping) else {}
    v = str(p.get("clip_length") or s.get("clip_length") or SHORT).strip().lower()
    return v if v in ALL else SHORT


def label(length: str) -> str:
    """Owner-facing caption: always with «≈»."""
    t = TARGETS.get(length)
    if t is None:
        return "≈ авто"
    return f"≈ {int(t)} с" if t < 90 else f"≈ {t / 60:g} мин".replace(".", ",")


def snap_segments(segments, words, params: Optional[Mapping[str, Any]] = None, length: Optional[str] = None):
    """For modes with their own selectors (Стример, Образовательный): same end rule as the virality runner.
    segments: [{start, duration, ...}] -> same list with the end moved to a phrase edge (±target_tol) and the start
    on a word edge. Segments that cannot be snapped (no words / dropped) stay exactly as they were."""
    from scripts.shared.boundaries import BoundaryConfig, refine_segments
    length = length or requested(params)
    if not words or not segments:
        return list(segments)
    if length not in PRESETS:
        length = SHORT
    cfg = dict(PRESETS[length].get("boundaries", {}))
    cfg.setdefault("snap_tol", TOL_AUTO)
    cfg.setdefault("pre_roll", PRE_ROLL)
    cfg.update(dict((params or {}).get("boundaries") or {}))
    longest = max(float(s.get("duration", 0.0)) for s in segments)
    cfg["max_duration"] = max(float(cfg.get("max_duration", 90.0)), longest * 1.3 + 1.0)
    cfg["min_duration"] = min(float(cfg.get("min_duration", 5.0)), 5.0) if length in AUTO else cfg.get("min_duration", 5.0)
    out = refine_segments(segments, words, BoundaryConfig(**cfg))
    return [new if new.get("boundary_status") == "snapped" else dict(old) for old, new in zip(segments, out)]


def chain(params: Optional[Mapping[str, Any]]) -> List[str]:
    return list(FALLBACK_ORDER[requested(params)])


def overlay(kind: str, base: Optional[Mapping[str, Any]], length: str) -> Dict[str, Any]:
    """base dict from params (story / candidates / boundaries) + the preset; an explicit value in params wins."""
    out = dict(PRESETS[length].get(kind, {}))
    out.update(dict(base or {}))
    return out
