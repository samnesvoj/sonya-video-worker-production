"""
scripts/shared/more_clips.py -- «Ещё клипы» (owner 2026-12-01): NEW clips from the same video, never the moments the
user already got.

The API (POST /api/generation/jobs/{id}/more) creates a child job with the SAME mode and settings and the
server-only params below (scripts/param_guard.py on the VPS strips them from any client request):

    parent_job_id     the job the user pressed «Ещё клипы» under
    more_root_job_id  the first job of that video (all «more» jobs of one video share it)
    more_index        N of «Ещё клипы #N»
    exclude_ranges    [[start, end], ...] seconds of the source: every clip of the root job and of its earlier
                      «more» jobs
    asr_words_s3_key  the root job's recognised speech (worker-v2 ASR cache, scripts/shared/asr_cache.py)

Rules (all clip modes: virality / hooks / storytelling, educational, streamer):
  * a candidate moment overlapping an excluded clip by more than OVERLAP_MAX (30 %) is dropped; the overlap is
    measured against the SHORTER of the two, so a long candidate that swallows an old clip is dropped too;
  * the next candidates by quality are taken instead; nothing weak is padded in («всегда минимум 8» does not apply):
    fewer than FEW_MIN good new moments -> the job delivers what it has + FEW_MESSAGE;
  * zero new moments -> the job fails with NO_NEW_MOMENTS (the unit, if any, comes back like any failure).
"""
from __future__ import annotations

import logging
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

OVERLAP_MAX = 0.30
FEW_MIN = 3
MAX_RANGES = 400                       # a video has at most a few hundred clips; more = a broken request
FEW_MESSAGE = "Новых сильных моментов мало — попробуйте другой режим"
NONE_CODE = "NO_NEW_MOMENTS"
NONE_MESSAGE = "Новых сильных моментов в этом видео не нашлось — попробуйте другой режим"

Range = Tuple[float, float]


def exclude_ranges(params: Optional[Dict[str, Any]]) -> List[Range]:
    """params["exclude_ranges"] -> [(start, end), ...] (bad entries skipped, merged, sorted)."""
    raw = (params or {}).get("exclude_ranges") or []
    out: List[Range] = []
    if not isinstance(raw, (list, tuple)):
        return out
    for r in list(raw)[:MAX_RANGES]:
        try:
            a, b = float(r[0]), float(r[1])
        except (TypeError, ValueError, IndexError, KeyError):
            continue
        if b > a >= 0 and b - a < 24 * 3600:
            out.append((a, b))
    return sorted(out)


def is_more(params: Optional[Dict[str, Any]]) -> bool:
    """A «more» job: the API set parent_job_id (and usually exclude_ranges)."""
    p = params or {}
    return bool(p.get("parent_job_id")) or bool(exclude_ranges(p))


def overlap_frac(start: float, end: float, ranges: Sequence[Range]) -> float:
    """Largest share of overlap with any excluded range, relative to the shorter of the two intervals."""
    best = 0.0
    a0, b0 = float(start), float(end)
    if b0 <= a0:
        return 0.0
    for a, b in ranges:
        inter = min(b0, b) - max(a0, a)
        if inter <= 0:
            continue
        best = max(best, inter / max(1e-6, min(b0 - a0, b - a)))
    return best


def excluded(start: float, end: float, ranges: Sequence[Range], limit: float = OVERLAP_MAX) -> bool:
    return bool(ranges) and overlap_frac(start, end, ranges) > limit


def seg_bounds(seg: Dict[str, Any]) -> Range:
    """(start, end) of any mode's segment dict: start/end, start/duration, start_sec/duration_sec."""
    st = float(seg.get("start_sec", seg.get("start", 0.0)))
    if seg.get("end") is not None:
        en = float(seg["end"])
    else:
        en = st + float(seg.get("duration_sec", seg.get("duration", 0.0)))
    return st, en


def filter_new(items: Iterable[Any], ranges: Sequence[Range],
               bounds: Callable[[Any], Range] = seg_bounds) -> Tuple[List[Any], int]:
    """-> (items that are new, how many were dropped as already delivered). Order kept."""
    keep, dropped = [], 0
    for it in items:
        st, en = bounds(it)
        if ranges and excluded(st, en, ranges):
            dropped += 1
            continue
        keep.append(it)
    return keep, dropped


def few_notice(n_clips: int, params: Optional[Dict[str, Any]]) -> Optional[str]:
    """The honest line for a «more» job that found fewer than FEW_MIN good new moments (else None)."""
    if is_more(params) and n_clips < FEW_MIN:
        return FEW_MESSAGE
    return None


class NoNewMoments(RuntimeError):
    """Every good moment of the video has already been delivered (gpu_worker maps it to NO_NEW_MOMENTS)."""

    def __init__(self, detail: str = "") -> None:
        super().__init__(f"{NONE_CODE}: {detail}" if detail else NONE_CODE)
        self.code = NONE_CODE
        self.message = NONE_MESSAGE


def report(params: Optional[Dict[str, Any]], *, candidates: int, dropped: Optional[int], picked: int) -> Dict[str, Any]:
    """A small block for selected_segments / logs: what «more» did."""
    p = params or {}
    out = {"parent_job_id": p.get("parent_job_id"), "more_index": p.get("more_index"),
           "excluded_ranges": len(exclude_ranges(p)), "candidates": candidates, "dropped_as_old": dropped,
           "picked": picked}
    note = few_notice(picked, p)
    if note:
        out["notice"] = note
    logger.info("[more] parent=%s #%s: %d candidates, %s already delivered, %d new picked%s",
                out["parent_job_id"], out["more_index"], candidates, "?" if dropped is None else dropped, picked,
                f" ({note})" if note else "")
    return out
