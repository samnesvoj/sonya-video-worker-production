"""
more_clips_routes.py -- «Ещё клипы» (owner 2026-12-01): NEW clips from the same video, never the moments already made.

  GET  /api/generation/jobs/{job_id}/more   -> {"available", "reason", "free", "units", "next_index", "root_job_id"}
  POST /api/generation/jobs/{job_id}/more   -> 202 {"job_id", "status", "mode", "parent_job_id", "more_root_job_id",
                                                     "more_index", "billing": "free"|"paid", "units"}
  POST /api/telegram/bot/more               -> the same for @sonya_group_ai (bridge secret + linked Telegram user)

Only the owner of a COMPLETED clip job (virality / hooks / storytelling, educational, streamer). The child job:
  * same mode and the same user settings (params copied, billing/server keys dropped);
  * the same source: s3_input_key of the root job (no new YouTube download); a link job whose S3 copy is missing
    falls back to its source_fetch (downloaded again by the worker);
  * the root job's recognised speech: params.asr_words_s3_key = generation_jobs.word_timestamps_s3_key (the worker
    reports it since release «more clips»; older jobs simply run ASR again);
  * params.exclude_ranges = every delivered clip (selected_segments.json) of the root job and of all its earlier
    «more» jobs, so nothing is repeated (worker: scripts/shared/more_clips.py, > 30 % overlap = old);
  * server-only keys (scripts/param_guard.py): parent_job_id, more_root_job_id, more_index, exclude_ranges,
    asr_words_s3_key, more_billing.
Price: the first «Ещё клипы» of a root job is free (SONYA_MORE_CLIPS_FREE=1 = how many free per root), every next
one takes SONYA_MORE_CLIPS_COST (1) processing of the user's plan, through the same atomic debit as any job
(prod_job_store.create_job_with_quota); a failed/cancelled child gives the unit back (migration 025 trigger) and does
not use up the free one. Off switch: SONYA_MORE_CLIPS=off (404 on every endpoint here).
"""
from __future__ import annotations

import json
import logging
import os
import uuid
from typing import Any, Dict, List, Optional, Tuple

from fastapi import APIRouter, Depends, Header, HTTPException, Request, status
from starlette.concurrency import run_in_threadpool

from scripts.rate_limiter import RateLimiter
from scripts.security import get_current_user, new_trace_id, safe_error, verify_browser_origin

logger = logging.getLogger(__name__)
router = APIRouter()

_read_limiter = RateLimiter(key_prefix="more_read", limit=240, window_seconds=60, key_by="session")
_create_limiter = RateLimiter(key_prefix="more_create", limit=12, window_seconds=600, key_by="session")

MORE_MODES = ("virality", "educational", "streamer")      # hooks / storytelling = virality clipTypes
SERVER_KEYS = ("parent_job_id", "more_root_job_id", "more_index", "exclude_ranges", "asr_words_s3_key",
               "more_billing", "more_frontend")
# never copied from the parent: billing marks, server handoffs, worker-local hooks
DROP_KEYS = frozenset(SERVER_KEYS) | {"billing", "billing_units", "quota_refunded", "ad_banner", "source_fetch",
                                      "streamer_phase", "streamer_batch_id", "streamer_segment", "streamer_crop_hints",
                                      "work_dir", "edu_ledger_path", "word_timestamps_path", "chat_path",
                                      "sonya_ad_asset", "fixed_segments", "bypass_quota"}
MAX_RANGES = 400
SEGMENTS_FILE = "selected_segments.json"
FEW_MIN = 3
FEW_MESSAGE = "Новых сильных моментов мало — попробуйте другой режим"


def enabled() -> bool:
    return str(os.environ.get("SONYA_MORE_CLIPS", "on")).strip().lower() not in ("0", "off", "false", "no")


def free_per_root() -> int:
    try:
        return max(0, int(os.environ.get("SONYA_MORE_CLIPS_FREE", "1")))
    except ValueError:
        return 1


def cost_units() -> int:
    try:
        return max(1, int(os.environ.get("SONYA_MORE_CLIPS_COST", "1")))
    except ValueError:
        return 1


def _params(job: Dict[str, Any]) -> Dict[str, Any]:
    p = job.get("params")
    if isinstance(p, str):
        try:
            p = json.loads(p)
        except ValueError:
            p = {}
    return p if isinstance(p, dict) else {}


def unavailable_reason(job: Dict[str, Any]) -> Optional[str]:
    """None = «Ещё клипы» possible for this job; else a short code."""
    p = _params(job)
    if str(job.get("status") or "").lower() != "completed":
        return "job_not_done"
    if job.get("mode") not in MORE_MODES:
        return "mode_not_supported"
    if str(p.get("clipType") or "").lower() == "trailer" or p.get("streamer_phase") or p.get("fixed_segments"):
        return "mode_not_supported"
    if not job.get("s3_input_key"):
        return "source_gone"
    return None


REASON_TEXT = {
    "job_not_done": "Ещё клипы можно сделать, когда нарезка готова.",
    "mode_not_supported": "Для этого режима «Ещё клипы» нет.",
    "source_gone": "Исходное видео больше не хранится — загрузите его заново.",
    "no_history": "Для этой старой нарезки нельзя узнать, какие моменты уже были, — загрузите видео заново.",
    "disabled": "«Ещё клипы» временно недоступны.",
    "storage_busy": "Хранилище сейчас отвечает медленно — нажмите «Ещё клипы» ещё раз через пару минут. Ничего не списано.",
}


class StorageBusy(Exception):
    """The list of delivered clips could not be read: never start a «more» job that might repeat them."""


_FAST = {}


def _fast_s3():
    """S3 client for the few small reads here: short timeouts, few retries (the default client can hang for minutes
    when the provider throttles -- 2026-12-01 SlowDown); same credentials as scripts/prod_s3_storage."""
    if "c" not in _FAST:
        import boto3
        from botocore.config import Config
        _FAST["c"] = boto3.client(
            "s3", endpoint_url=os.environ.get("S3_ENDPOINT_URL", "").strip() or None,
            aws_access_key_id=os.environ.get("S3_ACCESS_KEY_ID"), aws_secret_access_key=os.environ.get("S3_SECRET_ACCESS_KEY"),
            region_name=os.environ.get("S3_REGION", "ru-1"),
            config=Config(connect_timeout=5, read_timeout=20, retries={"max_attempts": 4, "mode": "standard"}))
    return _FAST["c"]


# ── the family of one video: the root job + its «more» children ────────────────────────────────────────────────────

def root_of(job: Dict[str, Any]) -> str:
    p = _params(job)
    return str(p.get("more_root_job_id") or job.get("id"))


def family(user_id: str, root_id: str) -> List[Dict[str, Any]]:
    from scripts.prod_job_store import _get_conn
    conn = _get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT id, user_id, mode, status, params, s3_input_key, word_timestamps_s3_key, clip_count, "
                        "created_at FROM generation_jobs WHERE user_id = %s AND (id = %s OR "
                        "params->>'more_root_job_id' = %s) ORDER BY created_at", (str(user_id), root_id, root_id))
            return [dict(r) for r in cur.fetchall()]
    finally:
        conn.close()


def _children(fam: List[Dict[str, Any]], root_id: str) -> List[Dict[str, Any]]:
    return [j for j in fam if str(j["id"]) != root_id]


def _live(j: Dict[str, Any]) -> bool:
    return str(j.get("status") or "").lower() not in ("failed", "cancelled")


def price_of(fam: List[Dict[str, Any]], root_id: str) -> Dict[str, Any]:
    kids = [j for j in _children(fam, root_id) if _live(j)]
    free = len(kids) < free_per_root()
    return {"free": free, "units": 0 if free else cost_units(), "next_index": len(kids) + 1}


def summaries(user_id: str) -> Dict[str, Dict[str, int]]:
    """{root_id: {"live": n}} for every root of this user (one query; GET /api/generation/jobs adds the price)."""
    from scripts.prod_job_store import _get_conn
    conn = _get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT params->>'more_root_job_id' AS root, COUNT(*) FILTER (WHERE status NOT IN "
                        "('failed', 'cancelled')) AS live FROM generation_jobs WHERE user_id = %s AND "
                        "params ? 'more_root_job_id' GROUP BY 1", (str(user_id),))
            return {str(r["root"]): {"live": int(r["live"] or 0)} for r in cur.fetchall()}
    finally:
        conn.close()


def annotate(jobs: List[Dict[str, Any]], user_id: str) -> List[Dict[str, Any]]:
    """GET /api/generation/jobs: each job gets "more": {available, free, units, next_index, root_job_id, index}
    (index = N of «Ещё клипы #N» for a child, None for a root). Never raises (a list must load)."""
    if not enabled():
        return jobs
    try:
        sums = summaries(user_id)
    except Exception as exc:  # noqa: BLE001
        logger.warning("[more] summaries_failed user_id=%s: %s", user_id, type(exc).__name__)
        return jobs
    out = []
    for j in jobs:
        p = _params(j)
        root = str(p.get("more_root_job_id") or j.get("id"))
        live = sums.get(root, {}).get("live", 0)
        free = live < free_per_root()
        info = {"available": unavailable_reason(j) is None, "root_job_id": root, "free": free,
                "units": 0 if free else cost_units(), "next_index": live + 1,
                "index": p.get("more_index"), "parent_job_id": p.get("parent_job_id")}
        if p.get("more_index") and str(j.get("status")) == "completed" and int(j.get("clip_count") or 0) < FEW_MIN:
            info["notice"] = FEW_MESSAGE
        out.append({**j, "more": info})
    return out


def _segments_of(job_id: str) -> List[Tuple[float, float]]:
    """Delivered clips of one job: selected_segments.json (worker, scripts/shared/mode_output.py) -> [(start, end)]."""
    from scripts.prod_job_store import list_job_files
    from scripts.prod_s3_storage import _bucket
    files = list_job_files(job_id)
    key = next((str(f["s3_key"]) for f in files if str(f.get("s3_key") or "").endswith("/" + SEGMENTS_FILE)), None)
    if not key:
        return []
    # only what the user really got: a clip rendered but never uploaded (S3 error) is not «already made»
    delivered = {str(f["s3_key"]).rsplit("/", 1)[-1] for f in files if f.get("file_type") == "output"}
    obj = _fast_s3().get_object(Bucket=_bucket(), Key=key)
    if int(obj.get("ContentLength") or 0) > 2_000_000:
        return []
    data = json.loads(obj["Body"].read().decode("utf-8"))
    out = []
    for s in data.get("segments") or []:
        if not s.get("file"):                           # a clip that failed to render was not delivered
            continue
        if delivered and str(s["file"]).rsplit("/", 1)[-1] not in delivered:
            continue
        try:
            a, b = float(s["start"]), float(s["end"])
        except (KeyError, TypeError, ValueError):
            continue
        if b > a:
            out.append((round(a, 3), round(b, 3)))
    return out


def delivered_ranges(fam: List[Dict[str, Any]]) -> List[List[float]]:
    rngs: List[Tuple[float, float]] = []
    for j in fam:
        if str(j.get("status")) == "completed":
            try:
                rngs += _segments_of(str(j["id"]))
            except Exception as exc:  # noqa: BLE001 - unknown history = could repeat clips: stop (fail closed)
                logger.warning("[more] segments_unreadable job_id=%s: %s", j.get("id"), type(exc).__name__)
                raise StorageBusy(str(j.get("id"))) from exc
            for r in _params(j).get("exclude_ranges") or []:     # what the earlier finished children excluded
                try:
                    a, b = float(r[0]), float(r[1])
                    if b > a:
                        rngs.append((a, b))
                except (TypeError, ValueError, IndexError):
                    continue
    uniq = sorted(set(rngs))[:MAX_RANGES]
    return [[a, b] for a, b in uniq]


def child_params(parent: Dict[str, Any]) -> Dict[str, Any]:
    p = _params(parent)
    return {k: v for k, v in p.items() if k not in DROP_KEYS}


def _source(root: Dict[str, Any], params: Dict[str, Any]) -> Optional[str]:
    """Reuse the root's S3 source; a link job whose S3 copy is missing -> its source_fetch again. None = gone."""
    from scripts.prod_s3_storage import _bucket
    key = root.get("s3_input_key")
    try:
        if key:
            try:
                _fast_s3().head_object(Bucket=_bucket(), Key=key)
                return key
            except Exception as exc:  # noqa: BLE001
                code = str(getattr(exc, "response", {}).get("Error", {}).get("Code", ""))
                if code not in ("404", "NoSuchKey", "NotFound"):
                    raise
    except Exception as exc:  # noqa: BLE001
        logger.warning("[more] source_check_failed job_id=%s: %s", root.get("id"), type(exc).__name__)
        return key                                   # S3 hiccup: the worker reports a real error if it is gone
    sf = _params(root).get("source_fetch")
    if isinstance(sf, dict) and sf.get("url"):
        params["source_fetch"] = {k: v for k, v in sf.items() if not str(k).startswith("prefetched")}
        return key
    return None


def _advisory(cur, root_id: str) -> None:
    cur.execute("SELECT pg_advisory_lock(hashtext(%s))", ("more:" + root_id,))


def _unlock(cur, root_id: str) -> None:
    cur.execute("SELECT pg_advisory_unlock(hashtext(%s))", ("more:" + root_id,))


def _http(code: str, status_code: int, trace_id: str) -> HTTPException:
    return HTTPException(status_code=status_code, detail={"error": code, "code": code,
                                                          "message": REASON_TEXT.get(code, code), "trace_id": trace_id})


def create_more(user: Dict[str, Any], job_id: str, trace_id: str, idempotency_key: Optional[str] = None,
                frontend: Optional[str] = None) -> Dict[str, Any]:
    """The whole «Ещё клипы» decision; raises HTTPException with a plain-Russian message."""
    from scripts import prod_generation_api as api
    from scripts.prod_job_store import _get_conn, create_job_with_quota
    if not enabled():
        raise _http("disabled", 404, trace_id)
    user_id = str(user["id"])
    job = api.get_job(job_id)
    if not job or str(job.get("user_id")) != user_id:
        raise HTTPException(status_code=404, detail={"error": "not_found", "trace_id": trace_id})
    why = unavailable_reason(job)
    if why:
        raise _http(why, 409 if why == "job_not_done" else 400 if why == "mode_not_supported" else 410, trace_id)
    root_id = root_of(job)
    root = job if root_id == str(job["id"]) else api.get_job(root_id)
    if not root or str(root.get("user_id")) != user_id:
        raise HTTPException(status_code=404, detail={"error": "not_found", "trace_id": trace_id})
    mode = str(job["mode"])
    params = child_params(job)
    params["clipType"] = _params(job).get("clipType") or params.get("clipType")
    if params.get("clipType") is None:
        params.pop("clipType", None)
    if frontend:
        params["more_frontend"] = frontend

    lock = _get_conn()
    lock.autocommit = True
    try:
        with lock.cursor() as lc:
            _advisory(lc, root_id)                   # one «more» decision per video at a time (free one stays one)
            try:
                if idempotency_key:                  # a replayed click: the job it already made, no new debit
                    c2 = _get_conn()
                    try:
                        with c2.cursor() as cur:
                            cur.execute("SELECT * FROM generation_jobs WHERE user_id = %s AND idempotency_key = %s",
                                        (user_id, idempotency_key))
                            old = cur.fetchone()
                    finally:
                        c2.close()
                    if old:
                        return _response(dict(old), replay=True)
                fam = family(user_id, root_id)
                try:
                    ranges = delivered_ranges(fam)
                except StorageBusy:
                    raise _http("storage_busy", 503, trace_id)
                if not ranges:
                    raise _http("no_history", 409, trace_id)
                price = price_of(fam, root_id)
                src = _source(root, params)
                if not src:
                    raise _http("source_gone", 410, trace_id)
                words = next((j.get("word_timestamps_s3_key") for j in [root] + _children(fam, root_id)
                              if j.get("word_timestamps_s3_key") and j.get("s3_input_key") == src
                              and str(j.get("status")) == "completed"), None)
                params.update(parent_job_id=str(job["id"]), more_root_job_id=root_id, more_index=price["next_index"],
                              exclude_ranges=ranges, more_billing="free" if price["free"] else "paid")
                if words:
                    params["asr_words_s3_key"] = words
                priority, plan = api._resolve_priority(user)
                new_id = str(uuid.uuid4())
                if price["free"]:
                    params["billing"] = "more_free"           # the refund trigger gives nothing back for it
                    result = create_job_with_quota(
                        job_id=new_id, user_id=user_id, mode=mode, params=params, s3_input_key=src,
                        idempotency_key=idempotency_key, idempotency_fingerprint=None, queue_priority=priority,
                        bypass_quota=True, subscription_id=None, pack_mode=None, units=1)
                else:
                    from scripts.quota_guard import check_user_quota
                    check_user_quota(user_id)
                    ent = api._resolve_entitlement(user, mode, trace_id, params)    # 402 with the plan's message
                    if ent.kind == "pack":
                        raise _http("mode_not_supported", 400, trace_id)
                    priority, plan = api._priority_for(ent, priority, plan)
                    result = create_job_with_quota(
                        job_id=new_id, user_id=user_id, mode=mode, params=params, s3_input_key=src,
                        idempotency_key=idempotency_key, idempotency_fingerprint=None, queue_priority=priority,
                        bypass_quota=ent.kind == "legacy_pro", subscription_id=ent.subscription_id, pack_mode=None,
                        units=cost_units())
                    if result["outcome"] in ("quota_exceeded", "plan_limit_reached"):
                        raise HTTPException(status_code=status.HTTP_402_PAYMENT_REQUIRED,
                                            detail=api._plan_limit_reached_detail(ent, trace_id))
                if result["outcome"] == "existing":
                    return _response(result["job"], replay=True)
                created = result["job"]
            finally:
                _unlock(lc, root_id)
    finally:
        lock.close()
    try:
        c = _get_conn()
        try:
            with c:
                with c.cursor() as cur:
                    cur.execute("UPDATE generation_jobs SET priority=%s, plan=%s WHERE id=%s",
                                (priority, plan, str(created["id"])))
        finally:
            c.close()
    except Exception as exc:  # noqa: BLE001 - same best-effort as the upload path
        logger.warning("[more] priority_col_update_skipped job_id=%s: %s", created.get("id"), type(exc).__name__)
    try:
        from scripts.security_audit import EVT_JOB_CREATED, audit
        audit(EVT_JOB_CREATED, user_id=user_id, job_id=str(created["id"]), trace_id=trace_id,
              details={"mode": mode, "more_of": str(job["id"]), "root": root_id, "more_index": price["next_index"],
                       "billing": params["more_billing"], "excluded": len(ranges), "asr_reuse": bool(words)})
    except Exception:  # noqa: BLE001
        pass
    logger.info("[more] job_created job_id=%s parent=%s root=%s #%s billing=%s excluded=%d asr_reuse=%s",
                created["id"], job["id"], root_id, price["next_index"], params["more_billing"], len(ranges),
                bool(words))
    return _response(created)


def _response(row: Dict[str, Any], replay: bool = False) -> Dict[str, Any]:
    p = _params(row)
    return {"job_id": str(row["id"]), "status": str(row.get("status")), "mode": str(row.get("mode")),
            "parent_job_id": p.get("parent_job_id"), "more_root_job_id": p.get("more_root_job_id"),
            "more_index": p.get("more_index"), "billing": p.get("more_billing"),
            "units": 0 if p.get("more_billing") == "free" else int(p.get("billing_units") or cost_units()),
            "created_at": str(row.get("created_at")) if row.get("created_at") else None, "replayed": replay}


def preview(user: Dict[str, Any], job_id: str, trace_id: str) -> Dict[str, Any]:
    from scripts import prod_generation_api as api
    if not enabled():
        return {"available": False, "reason": "disabled", "message": REASON_TEXT["disabled"]}
    job = api.get_job(job_id)
    if not job or str(job.get("user_id")) != str(user["id"]):
        raise HTTPException(status_code=404, detail={"error": "not_found", "trace_id": trace_id})
    why = unavailable_reason(job)
    root_id = root_of(job)
    price = price_of(family(str(user["id"]), root_id), root_id)
    return {"available": why is None, "reason": why, "message": REASON_TEXT.get(why) if why else None,
            "root_job_id": root_id, **price}


# ── site + Mini App ─────────────────────────────────────────────────────────────────────────────────────────────────

@router.get("/api/generation/jobs/{job_id}/more")
async def more_preview(job_id: str, user: dict = Depends(get_current_user), _rl: None = Depends(_read_limiter)):
    trace_id = new_trace_id()
    try:
        return await run_in_threadpool(preview, user, job_id[:64], trace_id)
    except HTTPException:
        raise
    except Exception as exc:
        logger.warning("[more] preview_failed job_id=%s: %s", job_id[:64], type(exc).__name__)
        raise safe_error("db_error", 500, trace_id)


@router.post("/api/generation/jobs/{job_id}/more", status_code=status.HTTP_202_ACCEPTED)
async def more_create(job_id: str, request: Request,
                      idempotency_key_header: Optional[str] = Header(None, alias="Idempotency-Key"),
                      user: dict = Depends(get_current_user), _origin: None = Depends(verify_browser_origin),
                      _rl: None = Depends(_create_limiter)):
    from scripts import prod_generation_api as api
    trace_id = new_trace_id()
    key = api._validate_idempotency_key(idempotency_key_header, trace_id)
    try:
        # DB + S3 (selected_segments.json, source check) are blocking calls: never on the event loop
        return await run_in_threadpool(create_more, user, job_id[:64], trace_id, idempotency_key=key, frontend="site")
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("[more] create_failed job_id=%s trace_id=%s: %s", job_id[:64], trace_id, type(exc).__name__)
        raise safe_error("db_error", 500, trace_id)


# ── @sonya_group_ai (bot bridge) ────────────────────────────────────────────────────────────────────────────────────

@router.post("/api/telegram/bot/more", status_code=status.HTTP_202_ACCEPTED)
async def bot_more(request: Request):
    from scripts import bot_bridge_routes as bb
    bb._check_secret(request)
    body = await bb._json(request)
    user = bb._user_or_401(bb._tg_id(body.get("telegram_user_id")))
    trace_id = new_trace_id()
    raw_key = str(body.get("key") or "")[:80]
    key = ("tg-more-" + "".join(ch for ch in raw_key if ch.isalnum() or ch in "-_")[:60]) if raw_key else None
    if body.get("preview"):
        return await run_in_threadpool(preview, user, str(body.get("job_id") or "")[:64], trace_id)
    try:
        return await run_in_threadpool(create_more, user, str(body.get("job_id") or "")[:64], trace_id, idempotency_key=key,
                                       frontend="bot")
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("[more] bot_create_failed trace_id=%s: %s", trace_id, type(exc).__name__)
        raise safe_error("db_error", 500, trace_id)
