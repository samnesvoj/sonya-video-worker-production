"""
scripts/shared/asr_cache.py -- the job's recognised speech, kept for «Ещё клипы» (2026-12-01).

A clip job transcribes the whole source (GigaAM / Whisper, minutes on a long video). The words are written next to
the job (S3 users/<uid>/jobs/<job>/<mode>/debug/asr_words.json, never a user-visible file) and reported to the API
as generation_jobs.word_timestamps_s3_key. A «more» job of the same video gets that key as the server-only
params.asr_words_s3_key: the worker downloads it and the enhancer skips ASR (same source, same language).

Per process, like llm_usage: begin() at the start of a job, remember() after a fresh ASR, finish() at the end.
Never fails a job: any problem = ASR runs as usual / nothing is reported.
Off switch (worker env): SONYA_ASR_REUSE=off -> neither loads nor stores.
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

FILENAME = "asr_words.json"
_STATE: Dict[str, Any] = {}


def enabled() -> bool:
    return str(os.environ.get("SONYA_ASR_REUSE", "on")).strip().lower() not in ("0", "off", "false", "no")


def begin(job_id: str, user_id: str, mode: str, tmp_dir: Any) -> None:
    _STATE.clear()
    _STATE.update(job_id=str(job_id), user_id=str(user_id), mode=str(mode), tmp=str(tmp_dir), reused=None,
                  fresh=None)


def key_allowed(key: Any, user_id: str) -> bool:
    """Only the job owner's own job folders (the API sets it; this is the worker's second line)."""
    if not isinstance(key, str) or not key or ".." in key or len(key) > 400:
        return False
    return key.startswith(f"users/{user_id}/jobs/") and key.endswith(".json")


def load_for_job(params: Dict[str, Any], download) -> Optional[str]:
    """params.asr_words_s3_key -> local path of the words file (or None). download(key, dest_path) = S3 GET."""
    key = (params or {}).get("asr_words_s3_key")
    if not key or not enabled() or not _STATE:
        return None
    if not key_allowed(key, _STATE.get("user_id", "")):
        logger.warning("[asr_cache] job_id=%s: words key outside the owner's folder ignored", _STATE.get("job_id"))
        return None
    dest = Path(_STATE["tmp"]) / ("reused_" + FILENAME)
    try:
        download(key, dest)
        data = json.loads(dest.read_text(encoding="utf-8"))
        words = data.get("words") if isinstance(data, dict) else None
        if not isinstance(words, list) or not words:
            raise ValueError("no words in the cached file")
    except Exception as exc:  # noqa: BLE001 - ASR simply runs again
        logger.warning("[asr_cache] job_id=%s: cached words unusable (%s) - ASR runs again",
                       _STATE.get("job_id"), str(exc)[:160])
        return None
    _STATE["reused"] = key
    logger.info("[asr_cache] job_id=%s: speech reused from %s (%d words) - ASR skipped",
                _STATE.get("job_id"), key, len(words))
    return str(dest)


def remember(transcript_words: List[Dict[str, Any]], language: Optional[str] = None,
             backend: Optional[str] = None) -> None:
    """After a fresh ASR: the raw words go to a local file (uploaded by finish())."""
    if not enabled() or not _STATE or not transcript_words:
        return
    try:
        p = Path(_STATE["tmp"]) / FILENAME
        p.write_text(json.dumps({"schema": 1, "language": language, "backend": backend,
                                 "words": transcript_words}, ensure_ascii=False,
                                default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")
        _STATE["fresh"] = str(p)
    except Exception as exc:  # noqa: BLE001
        logger.warning("[asr_cache] could not keep the words: %s", str(exc)[:160])


def finish(upload, build_key) -> Optional[str]:
    """-> the S3 key of this job's words (fresh upload or the reused one) for word_timestamps_s3_key, or None.
    upload(local_path, key, content_type=...) ; build_key(user_id, job_id, mode, filename)."""
    if not _STATE or not enabled():
        return None
    if _STATE.get("fresh"):
        key = build_key(_STATE["user_id"], _STATE["job_id"], _STATE["mode"], FILENAME)
        try:
            upload(Path(_STATE["fresh"]), key, content_type="application/json")
            return key
        except Exception as exc:  # noqa: BLE001
            logger.warning("[asr_cache] job_id=%s: words upload failed: %s", _STATE.get("job_id"), str(exc)[:160])
            return None
    return _STATE.get("reused")


def reset() -> None:
    _STATE.clear()
