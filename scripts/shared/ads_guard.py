"""
ads_guard.py
============
No ad / sponsor inserts in clips, for every cutting mode (owner 2026-12-23: «Соня нарезает рекламу, а не надо»).
The detector is scripts/shared/stream_ads (local rules + one Gemini check, analysis only); the Streamer uses its
own «stream» profile directly, every other mode goes through here with the «general» profile.

    ranges, meta = find(words, editor=...)        # before selection: the selectors skip these seconds
    segments = clean(segments, ranges, words)     # after the exact bounds: the safety net (stream_ads.cut_out)

SONYA_ADS_GUARD=off switches all of it off (the Streamer too). Nothing here ever raises.
"""
from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import stream_ads

logger = logging.getLogger(__name__)

TOUCH = 0.5        # s of an ad inside a clip that counts (render padding next to an insert does not)
EDGE = 0.3         # stream_ads.cut_out keeps this margin itself; taken back so the neighbour words survive
Ranges = Sequence[Tuple[float, float]]


def enabled(env: Optional[Dict[str, str]] = None) -> bool:
    env = os.environ if env is None else env
    return str(env.get("SONYA_ADS_GUARD", "on")).strip().lower() not in ("0", "off", "false", "no")


def find(words: Sequence[Dict[str, Any]], *, editor: bool = False, chat=None) -> Tuple[List[Tuple[float, float]], Dict[str, Any]]:
    """-> (ad ranges in source seconds, meta). Off / no words / a broken detector = no ranges."""
    if not enabled():
        return [], {"status": "off"}
    if not words:
        return [], {"status": "no_words"}
    try:
        ranges, meta = stream_ads.detect(words, editor=editor, chat=chat, profile="general")
    except Exception as exc:  # noqa: BLE001 - the detector never costs the job
        logger.warning("[ads] detect failed: %s", exc)
        return [], {"status": "error", "error": f"{type(exc).__name__}: {str(exc)[:200]}"}
    meta.pop("local_regions", None)
    if ranges:
        logger.info("[ads] %d ad insert(s): %s", len(ranges), ", ".join(f"{a:.0f}-{b:.0f}" for a, b in ranges))
    return ranges, meta


def touches(start: float, end: float, ranges: Optional[Ranges], tol: float = TOUCH) -> bool:
    return any(min(end, b) - max(start, a) > min(tol, 0.5 * (b - a)) for a, b in ranges or ())


def _spans(seg: Dict[str, Any]) -> List[Tuple[float, float]]:
    """The source intervals a segment plays: its jump-cut pieces [(start, dur)], else start + duration."""
    if seg.get("pieces"):
        return [(float(a), float(a) + float(d)) for a, d in seg["pieces"]]
    st = float(seg.get("start", 0.0))
    return [(st, st + float(seg.get("duration", 0.0)))]


def _ad_share(seg: Dict[str, Any], ranges: Ranges) -> float:
    spans = _spans(seg)
    hit = sum(max(0.0, min(e, b) - max(s, a)) for s, e in spans for a, b in ranges)
    return hit / max(1e-6, sum(e - s for s, e in spans))


def drop_teasers(segments: List[Dict[str, Any]], ranges: Optional[Ranges]) -> None:
    """A hook piece taken from an ad is removed (the clip itself stays)."""
    for s in segments:
        t = s.get("teaser")
        if ranges and isinstance(t, dict) and touches(float(t["start"]), float(t["end"]), ranges):
            s.pop("teaser")
            s["teaser_status"] = "ad_skipped"


def clean(segments: List[Dict[str, Any]], ranges: Optional[Ranges], words: Sequence[Dict[str, Any]], *,
          min_sec: float = 15.0, keep_one: bool = True,
          meta: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """No segment plays an ad: trimmed to a finished phrase beside it, else dropped (jump-cut segments are dropped
    whole). keep_one: if nothing would be left, the clip with the least ad stays - a job never ends empty because of
    the detector. Returns the segments in their order; meta gets "clip_notes"."""
    if not ranges or not segments:
        return segments
    try:
        inner = [(a + EDGE, b - EDGE) for a, b in ranges if b - a > 2 * EDGE]
        out: List[Dict[str, Any]] = []
        notes: List[str] = []
        for seg in segments:
            if seg.get("boundary_status") == "dropped_overlap" or \
                    not any(touches(a, b, ranges) for a, b in _spans(seg)):
                out.append(seg)
            elif seg.get("pieces"):
                notes.append(f"ad_drop {float(seg['start']):.0f} (jump-cut clip)")
            else:
                got, why = stream_ads.cut_out([seg], inner, words, min_sec=min_sec)
                out += got
                notes += why
        if keep_one and not any(s.get("boundary_status") != "dropped_overlap" for s in out):
            best = min((s for s in segments if s.get("boundary_status") != "dropped_overlap"),
                       key=lambda s: _ad_share(s, ranges), default=None)
            if best is not None:
                out = [dict(best, ad_check="kept_only_clip")]
                notes.append("every clip touched an ad: the cleanest one is kept")
        drop_teasers(out, ranges)
    except Exception as exc:  # noqa: BLE001
        logger.warning("[ads] clean failed: %s - clips left as selected", exc)
        if meta is not None:
            meta["clean_error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
        return segments
    if notes and meta is not None:
        meta["clip_notes"] = notes
    return out
