"""
gpu_worker.py
=============
Full-featured GPU worker for SONYA generation pipeline.

Usage:
    python scripts/gpu_worker.py --once --job-id JOB_ID
    python scripts/gpu_worker.py --poll
    python scripts/gpu_worker.py --poll --worker-id my-gpu-node-1

Backend modes (WORKER_BACKEND_MODE env var):
    db   — default; direct PostgreSQL via prod_job_store (requires DATABASE_URL)
    api  — HTTP-only; all job operations go through BACKEND_API_URL worker endpoints
            (requires BACKEND_API_URL + WORKER_SECRET; DATABASE_URL NOT required)
            Used when the GPU instance cannot reach the private PostgreSQL server
            (e.g. vast.ai external GPU provider).

Flow (both modes):
    1. claim_job (specific or next pending)
    2. update status → claimed → downloading
    3. download input from S3
    4. ensure_models_for_mode (model_downloader)
    5. run mode via mode_registry
    6. upload all output files to S3
    7. register each file via backend
    8. complete_job (or fail_job on error)
    9. cleanup temp dir
"""
from __future__ import annotations

import os as _os

if _os.environ.get("SONYA_CPU_AFFINITY") and hasattr(_os, "sched_setaffinity"):
    # big multi-worker servers (scripts/ops/gpu_plan.cpu_windows): this worker's CPU window, set BEFORE any import starts
    # a thread pool; ffmpeg / OpenCV / torch inherit it and size their pools by it. A bad value leaves the default.
    try:
        _cpus = set()
        for _part in _os.environ["SONYA_CPU_AFFINITY"].split(","):
            _a, _, _b = _part.partition("-")
            _cpus.update(range(int(_a), int(_b or _a) + 1))
        _os.sched_setaffinity(0, _cpus & _os.sched_getaffinity(0) or _os.sched_getaffinity(0))
    except (OSError, ValueError):
        pass

import argparse
import contextlib
import json
import logging
import os
import platform
import re
import shutil
import signal
import socket
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger(__name__)

_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT))

# ── Backend mode ───────────────────────────────────────────────────────────────

_WORKER_MODE = os.environ.get("WORKER_BACKEND_MODE", "db").lower()

# Job status string constants — identical to prod_job_store values.
# Defined here so API mode works without importing prod_job_store.
JOB_STATUS_QUEUED            = "queued"
JOB_STATUS_CLAIMED           = "claimed"
JOB_STATUS_COMPLETED         = "completed"
JOB_STATUS_FAILED            = "failed"
JOB_STATUS_DOWNLOADING       = "downloading"
JOB_STATUS_MODEL_DOWNLOADING = "model_downloading"
JOB_STATUS_MODE_RUNNING      = "mode_running"
JOB_STATUS_UPLOADING_RESULT  = "uploading_result"

if _WORKER_MODE == "db":
    from scripts.prod_job_store import (
        add_job_file                    as _db_add_file,
        claim_next_pending_job          as _db_claim_next,
        claim_specific_job              as _db_claim_specific,
        complete_job                    as _db_complete,
        fail_job                        as _db_fail,
        get_job                         as _db_get_job,
        requeue_stale_jobs              as _db_requeue_stale,
        submit_streamer_analysis_result as _db_submit_streamer_segments,
        touch_job_heartbeat             as _db_heartbeat,
        update_job_status               as _db_update_status,
    )

from scripts.mode_policy import DISABLED_CODE, ModeDisabledError, assert_mode_allowed, claimable_modes
from scripts.mode_registry import get_runner
from scripts.model_downloader import download_models_for_mode
from scripts.prod_s3_storage import (
    build_debug_key,
    build_output_key,
    download_file,
    upload_file,
)
from scripts.security import new_trace_id
from scripts.shared import input_guard

POLL_INTERVAL  = int(os.environ.get("WORKER_POLL_INTERVAL", "10"))
STALE_INTERVAL = int(os.environ.get("WORKER_STALE_REQUEUE_INTERVAL", "300"))

# Heartbeat cadence during a long mode run (see _do_heartbeat / _HeartbeatPulse
# below) — comfortably under WORKER_STALE_REQUEUE_INTERVAL's default
# stale_minutes=30 check, so a heartbeat is always fresh when checked.
HEARTBEAT_INTERVAL_SEC = int(os.environ.get("WORKER_HEARTBEAT_INTERVAL_SEC", "120"))

_PREVIEW_MODES = ("virality", "hooks", "educational", "streamer", "beep")


def _preview_nvenc() -> bool:
    try:
        from scripts.shared.cut_profile import encoder_family
        return encoder_family() == "nvenc"
    except Exception:  # noqa: BLE001
        return False


def _make_preview_assets(clip: Path) -> None:
    """Best effort: <stem>_preview.mp4 (720p, <=2.5 Mb/s, +faststart) and <stem>_poster.jpg.
    The full-quality clip stays the download file. Never fails the job."""
    import subprocess
    try:
        prev = clip.with_name(clip.stem + "_preview.mp4")

        def cmd(venc):
            return ["ffmpeg", "-y", "-loglevel", "error", "-i", str(clip), "-vf", "scale=-2:720", *venc,
                    "-maxrate", "2500k", "-bufsize", "5000k", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "96k",
                    "-movflags", "+faststart", str(prev)]
        done = False
        # 2026-11-17: on the card's encoder when it works (a 3-min BEEP preview took 29 s on the CPU); else as before
        if _preview_nvenc():
            r = subprocess.run(cmd(["-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", "27", "-b:v", "0"]),
                               capture_output=True, timeout=300)
            done = r.returncode == 0
        if not done:
            subprocess.run(cmd(["-c:v", "libx264", "-preset", "veryfast", "-crf", "27"]), check=True, timeout=300)
        from scripts.shared.midroll import POSTER_AT     # a pre-roll moves the poster past the ad
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", str(POSTER_AT.get(str(clip), 0.5)), "-i", str(clip), "-frames:v", "1",
                        "-vf", "scale=-2:720", "-q:v", "4", str(clip.with_name(clip.stem + "_poster.jpg"))],
                       check=True, timeout=60)
    except Exception as exc:
        logger.warning("[worker] preview_assets_failed %s: %s", clip.name, type(exc).__name__)


_CONTENT_TYPES = {
    ".mp4": "video/mp4",
    ".mov": "video/quicktime",
    ".json": "application/json",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".srt": "text/plain",
    ".vtt": "text/vtt",
    ".ass": "text/x-ssa",
}
NO_CLIPS_MESSAGE = "Не получилось сделать ни одного клипа нормального качества — обработка не списана."


def _is_clip_file(f: Path) -> bool:
    """A deliverable clip / image (not a preview, poster, JSON or subtitle side file)."""
    ext = f.suffix.lower()
    if _FILE_TYPES.get(ext, "output") != "output" or ext not in (".mp4", ".mov", ".png", ".jpg"):
        return False
    return not (f.stem.endswith("_preview") or f.stem.endswith("_poster"))


_FILE_TYPES = {
    ".mp4": "output",
    ".mov": "output",
    ".png": "output",       # sonya_gen (images)
    ".jpg": "output",
    ".json": "enrichment_json",
    ".srt": "subtitle",
    ".vtt": "subtitle",
    ".ass": "subtitle",     # burned-in subtitle source of a clip: never counted as a clip
}


# -- Graceful shutdown (SIGTERM from docker stop / Vast destroy) ---------------
_STOP = threading.Event()
# Set when YouTube answered "confirm you're not a bot" to this host's IP: stop claiming, the job goes to another server.
_HOST_BLOCKED = threading.Event()
_ACTIVE_JOB: Dict[str, Optional[str]] = {"id": None}


def _on_sigterm(signum, _frame) -> None:
    """Stop claiming; requeue the in-flight job (retry=True); unwind so finally-blocks wipe temp data."""
    _STOP.set()
    job_id = _ACTIVE_JOB.get("id")
    logger.warning("[worker] signal=%s received active_job=%s", signum, job_id)
    if job_id:
        _ACTIVE_JOB["id"] = None
        os.environ["WORKER_API_DURABLE_SEC"] = "5"   # docker stop grants ~10 s: never block the shutdown on retries
        _fail(job_id, "WORKER_SHUTDOWN", "worker terminated while job was running", retry=True)
    raise SystemExit(143)


_YT_DIRECT: Dict[str, float] = {"blocked_at": 0.0}


def _yt_direct_blocked(sf: Dict[str, Any]) -> bool:
    """After a bot check this host goes straight to the relay for an hour (the direct try costs a few seconds only,
    but YouTube counts every refused request against the IP)."""
    plat = str(sf.get("platform") or "")
    if plat and plat != "youtube":
        return False
    if "youtu" not in str(sf.get("url") or "") and plat != "youtube":
        return False
    if os.environ.get("SONYA_YT_DIRECT", "on") == "off":
        return True
    return time.time() - _YT_DIRECT["blocked_at"] < 3600


# a YouTube link that failed directly with one of these goes to the relays too (not only on "not a bot")
_YT_RELAY_ALSO = ("SOURCE_DOWNLOAD_FAILED", "SOURCE_FORBIDDEN")


def _is_youtube(sf: Dict[str, Any]) -> bool:
    return str(sf.get("platform") or "") == "youtube" or "youtu" in str(sf.get("url") or "")


def _fetch_via_relay(job_id: str, sf: Dict[str, Any], mode: str, s3_input: str, tmp_dir: Path) -> Dict[str, Any]:
    """-> the same dict as fetch_source(); SourceFetchError for user-facing reasons, SOURCE_BOT_CHECK if no relay could."""
    from scripts import yt_relay
    from scripts.source_fetch import SourceFetchError
    try:
        got = yt_relay.fetch_via_relay(job_id, sf, mode, s3_input, tmp_dir, tick=lambda _s: _do_heartbeat(job_id))
    except yt_relay.RelayUnavailable as exc:
        logger.error("[worker] relay unavailable job_id=%s: %s", job_id, exc)
        raise SourceFetchError("SOURCE_BOT_CHECK", "YouTube временно не отдаёт видео нашим серверам. Задание повторится "
                               "автоматически; если не получится — загрузите файл.") from exc
    got.setdefault("bytes", Path(got["path"]).stat().st_size)
    return got


_FIRST_JOB = {"claimed": False, "processing": False}
_SRC_COPY: Dict[str, Any] = {}       # this process's background S3 copy of a fetched source (one job per process)


def _timeline(name: str, **kw) -> None:
    try:
        from scripts.ops import timeline
        timeline.mark(name, **kw)
        if name == "first_job_processing":
            timeline.upload_async()
    except Exception:  # noqa: BLE001 - metrics never affect jobs
        pass


def _prewarm(modes) -> None:
    """Pay the one-off import / CUDA-context cost BEFORE the first user job (production path only). Never fatal."""
    t0 = time.monotonic()
    try:
        import cv2  # noqa: F401
        import numpy  # noqa: F401
        for m in modes:
            try:
                get_runner(m)
            except Exception as exc:  # noqa: BLE001
                logger.warning("[worker] prewarm: mode %s not importable (%s)", m, type(exc).__name__)
        try:
            import torch
            if torch.cuda.is_available():
                torch.zeros(1, device="cuda")
        except Exception:  # noqa: BLE001
            pass
    except Exception as exc:  # noqa: BLE001
        logger.warning("[worker] prewarm skipped: %s", type(exc).__name__)
    _timeline("prewarm_done", seconds=round(time.monotonic() - t0, 2))


@contextlib.contextmanager
def _maybe_cprofile(job_id: str):
    """SONYA_PROFILE=1 (Vast tests only): cProfile of the mode run (main thread) -> S3 worker-v2/profile/<job>/."""
    from scripts.shared import profiling
    if not profiling.enabled_full():
        yield
        return
    import cProfile
    prof = cProfile.Profile()
    prof.enable()
    try:
        yield
    finally:
        prof.disable()
        try:
            import io
            import pstats
            buf = io.StringIO()
            pstats.Stats(prof, stream=buf).sort_stats("cumulative").print_stats(120)
            _PROFILE_TEXT["cprofile"] = buf.getvalue()
        except Exception:  # noqa: BLE001
            pass


_PROFILE_TEXT: Dict[str, str] = {}


def _log_timings(job_id: str, mode: str) -> None:
    """One [timing] line per finished job (always); full stages + cProfile to S3 with SONYA_PROFILE=1. Never fatal."""
    try:
        from scripts.shared import profiling
        summ = profiling.summary()
        logger.info("[timing] job_id=%s mode=%s %s", job_id, mode, json.dumps(summ, separators=(",", ":")))
        if profiling.enabled_full():
            import tempfile as _tf
            d = Path(_tf.mkdtemp(prefix="sonya_prof_"))
            (d / "timings.json").write_text(json.dumps({"summary": summ, "events": profiling.events()}, indent=1))
            (d / "cprofile.txt").write_text(_PROFILE_TEXT.pop("cprofile", ""))
            for f in d.iterdir():
                upload_file(f, f"worker-v2/profile/{job_id}/{f.name}", content_type="text/plain")
            shutil.rmtree(d, ignore_errors=True)
    except Exception as exc:  # noqa: BLE001
        logger.warning("[timing] skipped: %s", type(exc).__name__)


def _worker_id() -> str:
    return os.environ.get("WORKER_ID") or f"{socket.gethostname()}-{os.getpid()}"


# ── API-mode backend client ────────────────────────────────────────────────────

# Capabilities sent on every claim (API: scripts/prod_generation_api.py worker_claim). "more_clips" = exclude_ranges +
# asr_words_s3_key are honoured (scripts/shared/more_clips.py, asr_cache.py), since 2026-12-01.
WORKER_FEATURES = ("more_clips",)


class _BackendAPIClient:
    """
    HTTP client for SONYA worker endpoints.
    Used when WORKER_BACKEND_MODE=api (no direct DB access).
    All requests are authenticated with Bearer WORKER_SECRET.
    """

    def __init__(self) -> None:
        self._base = os.environ.get("BACKEND_API_URL", "").rstrip("/")
        self._secret = os.environ.get("WORKER_SECRET", "")
        if not self._base:
            raise RuntimeError(
                "WORKER_BACKEND_MODE=api requires BACKEND_API_URL to be set"
            )
        if not self._secret:
            raise RuntimeError(
                "WORKER_BACKEND_MODE=api requires WORKER_SECRET to be set"
            )

    @property
    def _headers(self) -> Dict[str, str]:
        return {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._secret}",
        }

    _local = threading.local()

    def _session(self):
        """One keep-alive HTTPS connection per thread (poll loop / heartbeat): a fresh TCP+TLS handshake to the API every
        5 s per worker process was where the Vast -> Moscow path dropped SYNs (poll_error ConnectTimeout, 2026-11-15)."""
        import requests  # type: ignore
        s = getattr(self._local, "session", None)
        if s is None:
            s = self._local.session = requests.Session()
        return s

    def _post(self, path: str, body: Dict[str, Any], timeout: int = 15) -> Dict[str, Any]:
        import requests  # type: ignore
        url = f"{self._base}{path}"
        connect = float(os.environ.get("WORKER_API_CONNECT_TIMEOUT_SEC", "6"))
        try:
            resp = self._session().post(url, json=body, headers=self._headers, timeout=(connect, timeout))
        except (requests.ConnectionError, requests.Timeout) as exc:
            # a dropped keep-alive connection / a lost SYN: one fresh connection right away (all worker calls are
            # idempotent or harmless to repeat: claim of a job that was not returned is requeued by the stale check)
            if isinstance(exc, requests.ReadTimeout):
                raise
            self._local.session = None
            resp = self._session().post(url, json=body, headers=self._headers, timeout=(connect, timeout))
        if not resp.ok:
            raise RuntimeError(
                f"API {path} returned HTTP {resp.status_code}: {resp.text[:200]}"
            )
        return resp.json()

    def _post_durable(self, path: str, body: Dict[str, Any], timeout: int = 15) -> Dict[str, Any]:
        """_post for the calls whose loss loses the user's result (files / complete / fail): a backend or
        network blip (connection error, timeout, HTTP 5xx/408/429) is retried with backoff for up to
        WORKER_API_DURABLE_SEC (default 900 s) instead of dropping the finished job. The backend handlers
        are idempotent (files: ON CONFLICT (s3_key) DO NOTHING; complete: plain UPDATE). Other 4xx raise
        at once: retrying a rejected request cannot help."""
        budget = float(os.environ.get("WORKER_API_DURABLE_SEC", "900"))
        deadline = time.monotonic() + budget
        delay = 2.0
        while True:
            try:
                return self._post(path, body, timeout=timeout)
            except RuntimeError as exc:          # HTTP status from the backend
                m = re.search(r"HTTP (\d{3})", str(exc))
                code = int(m.group(1)) if m else 0
                if not (code >= 500 or code in (408, 429)):
                    raise
                err: Exception = exc
            except Exception as exc:             # connection reset / TLS EOF / timeout / DNS
                err = exc
            if time.monotonic() + delay > deadline:
                raise err
            logger.warning("[api] %s unreachable (%s) - retry in %.0f s", path.rsplit("/", 1)[-1],
                           str(err)[:160], delay)
            time.sleep(delay)
            delay = min(delay * 2, 30.0)

    def claim_job(
        self,
        job_id: Optional[str],
        worker_id: str,
        modes: Optional[List[str]] = None,
    ) -> Optional[Dict[str, Any]]:
        body: Dict[str, Any] = {"worker_id": worker_id}
        if job_id:
            body["job_id"] = job_id
        if modes:
            body["modes"] = modes
        # what this release can do: the API gives «Ещё клипы» jobs (params.exclude_ranges) only to workers that say
        # so -- a server that came up on an older release (release pointer unreadable) would repeat the clips
        body["features"] = list(WORKER_FEATURES)
        data = self._post("/api/worker/claim", body)
        return data.get("job")

    def update_status(self, job_id: str, status: str) -> None:
        try:
            self._post(f"/api/worker/jobs/{job_id}/status", {"status": status})
        except Exception as exc:
            logger.warning("[api] update_status failed job_id=%s status=%s: %s", job_id, status, exc)

    def heartbeat(self, job_id: str) -> None:
        try:
            self._post(f"/api/worker/jobs/{job_id}/heartbeat", {})
        except Exception as exc:
            # Never fatal — a missed heartbeat just means this job relies
            # on the pre-heartbeat claimed_at fallback for one more cycle.
            logger.warning("[api] heartbeat failed job_id=%s: %s", job_id, exc)

    def complete_job(
        self,
        job_id: str,
        s3_output_key: str,
        clip_count: int,
        processing_ms: int,
        enrichment_keys: Optional[List[str]] = None,
        word_timestamps_s3_key: Optional[str] = None,
    ) -> None:
        body = {
            "s3_output_key": s3_output_key,
            "clip_count": clip_count,
            "processing_ms": processing_ms,
            "enrichment_keys": enrichment_keys or [],
        }
        if word_timestamps_s3_key:      # «Ещё клипы» reuse this job's ASR (an older API ignores the field)
            body["word_timestamps_s3_key"] = word_timestamps_s3_key
        self._post_durable(f"/api/worker/jobs/{job_id}/complete", body)

    def fail_job(
        self,
        job_id: str,
        error_code: str,
        error_message: str,
        retry: bool,
    ) -> None:
        try:
            self._post_durable(
                f"/api/worker/jobs/{job_id}/fail",
                {
                    "error_code": error_code,
                    "error_message": error_message,
                    "retry": retry,
                },
            )
        except Exception as exc:
            logger.error("[api] fail_job endpoint failed job_id=%s: %s", job_id, exc)

    def add_file(
        self,
        job_id: str,
        user_id: str,
        file_type: str,
        s3_key: str,
        filename: str,
        content_type: str,
        size_bytes: int,
    ) -> None:
        try:
            self._post_durable(
                f"/api/worker/jobs/{job_id}/files",
                {
                    "file_type": file_type,
                    "s3_key": s3_key,
                    "filename": filename,
                    "content_type": content_type,
                    "size_bytes": size_bytes,
                },
            )
        except Exception as exc:
            logger.warning("[api] add_file failed job_id=%s file=%s: %s", job_id, filename, exc)

    def submit_streamer_segments(self, batch_id: str, analysis_result: Dict[str, Any]) -> None:
        """
        Worker-side counterpart of prod_job_store.submit_streamer_analysis_
        result() for API-mode workers (no direct DB access) — see
        scripts/streamer_routes.py's POST /api/worker/streamer/batches/
        {batch_id}/analysis-result, which calls that same store function
        server-side on receipt of this request. Not wrapped in try/except
        here (unlike heartbeat/add_file/fail_job above) — a failure here
        must propagate so the caller (process_job's analyze-phase branch)
        fails and retries the job, rather than silently completing an
        analysis job whose segments were never persisted.
        """
        self._post(
            f"/api/worker/streamer/batches/{batch_id}/analysis-result",
            {
                "segments": analysis_result.get("segments", []),
                "crop_hints": analysis_result.get("crop_hints") or {},
                "warnings": analysis_result.get("warnings") or [],
                "webcam_boxes_found": analysis_result.get("webcam_boxes_found"),
                "active_speaker_segs": analysis_result.get("active_speaker_segs"),
            },
            timeout=30,
        )


# Instantiate the API client lazily (only when mode=api)
_api_client: Optional[_BackendAPIClient] = None


def _get_api_client() -> _BackendAPIClient:
    global _api_client
    if _api_client is None:
        _api_client = _BackendAPIClient()
    return _api_client


# ── Backend-dispatching helpers ────────────────────────────────────────────────

def _update_status(job_id: str, status: str) -> None:
    if _WORKER_MODE == "api":
        _get_api_client().update_status(job_id, status)
    else:
        _db_update_status(job_id, status)


def _do_heartbeat(job_id: str) -> None:
    try:
        if _WORKER_MODE == "api":
            _get_api_client().heartbeat(job_id)
        else:
            _db_heartbeat(job_id)
    except Exception as exc:
        # Never fatal — see _HeartbeatPulse, which swallows this the same
        # way so a transient DB hiccup can't ever take down the actual
        # mode run it's just trying to keep alive.
        logger.warning("[worker] heartbeat_failed job_id=%s: %s", job_id, exc)


def _do_complete_job(
    job_id: str,
    s3_output_key: str,
    clip_count: int,
    processing_ms: int,
    enrichment_keys: Optional[List[str]],
    word_timestamps_s3_key: Optional[str] = None,
) -> None:
    if _WORKER_MODE == "api":
        _get_api_client().complete_job(
            job_id, s3_output_key, clip_count, processing_ms, enrichment_keys,
            word_timestamps_s3_key=word_timestamps_s3_key,
        )
    else:
        _db_complete(
            job_id=job_id,
            s3_output_key=s3_output_key,
            clip_count=clip_count,
            processing_ms=processing_ms,
            enrichment_keys=enrichment_keys,
        )


def _do_fail_job(job_id: str, error_code: str, error_message: str, retry: bool) -> None:
    if _WORKER_MODE == "api":
        _get_api_client().fail_job(job_id, error_code, error_message, retry)
    else:
        _db_fail(job_id=job_id, error_code=error_code, error_message=error_message, retry=retry)


def _do_add_file(
    job_id: str,
    user_id: str,
    file_type: str,
    s3_key: str,
    filename: str,
    content_type: str,
    size_bytes: int,
) -> None:
    if _WORKER_MODE == "api":
        _get_api_client().add_file(
            job_id, user_id, file_type, s3_key, filename, content_type, size_bytes
        )
    else:
        _db_add_file(
            job_id=job_id, user_id=user_id,
            file_type=file_type, s3_key=s3_key,
            filename=filename, content_type=content_type,
            size_bytes=size_bytes,
        )


def _do_submit_streamer_segments(batch_id: str, analysis_result: Dict[str, Any]) -> None:
    """
    Deliberately NOT swallowed in try/except (unlike heartbeat/add_file/
    fail_job) — see _BackendAPIClient.submit_streamer_segments's own
    docstring for why a failure here must propagate to the caller.
    """
    if _WORKER_MODE == "api":
        _get_api_client().submit_streamer_segments(batch_id, analysis_result)
    else:
        _db_submit_streamer_segments(batch_id, analysis_result)


# ── Model download ─────────────────────────────────────────────────────────────

def ensure_models_for_mode(mode: str) -> bool:
    """Download required models from S3 before running mode."""
    mode_yaml = _ROOT / "modes" / mode / "mode.yaml"
    if not mode_yaml.exists():
        logger.warning("[worker] no mode.yaml for mode=%s — skipping model download", mode)
        return True
    return download_models_for_mode(mode_yaml)


# ── Heartbeat ──────────────────────────────────────────────────────────────────

def _progress_args(step: Any, pct: Any) -> "tuple[str, float]":
    """Runners call progress_callback(stage, fraction) (virality, enhancer) or (fraction, text) (BEEP):
    accept both, like the Desktop mode child (sonya_desktop/modes/child.py). Never raises."""
    if isinstance(step, (int, float)) and not isinstance(step, bool) and not isinstance(pct, (int, float)):
        step, pct = pct, step
    try:
        frac = float(pct) if pct is not None else 0.0
    except (TypeError, ValueError):
        frac = 0.0
    return (str(step) if step is not None else "running"), frac


class _HeartbeatPulse:
    """
    Background thread that calls _do_heartbeat(job_id) every
    HEARTBEAT_INTERVAL_SEC seconds until stop()ped. No separate daemon/
    process — this is one thread inside the same worker process already
    running the job, started right before a long mode run and always
    stopped in a finally so it can never outlive process_job().

    Uses threading.Event.wait() as the sleep, not a recursive
    threading.Timer chain — a single wait() call is interruptible by
    stop() immediately (no waiting out the last partial interval), and
    there's no risk of overlapping timers if start()/stop() were ever
    called twice.
    """

    def __init__(self, job_id: str, interval_sec: int = HEARTBEAT_INTERVAL_SEC) -> None:
        self._job_id = job_id
        self._interval = interval_sec
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def _run(self) -> None:
        # First beat only after one interval — process_job() has already
        # just set a fresh status (which bumps updated_at) right before
        # starting this, so there's no liveness gap to cover immediately.
        while not self._stop_event.wait(self._interval):
            try:
                _do_heartbeat(self._job_id)
            except Exception:
                # _do_heartbeat() already swallows its own exceptions —
                # this is defense in depth so nothing unexpected can ever
                # kill the pulse thread and silently stop all future
                # beats for the rest of a multi-hour job.
                logger.exception("[worker] heartbeat_pulse_iteration_failed job_id=%s", self._job_id)

    def start(self) -> None:
        if self._thread is not None:
            return  # already running — start() is idempotent, not additive
        self._thread = threading.Thread(
            target=self._run, name=f"heartbeat-{self._job_id}", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        if self._thread is None:
            return
        self._stop_event.set()
        self._thread.join(timeout=5)
        self._thread = None


# ── Core job processing ────────────────────────────────────────────────────────

def _finish_streamer_analyze_job(
    job_id: str,
    user_id: str,
    params: dict,
    analyze_result: Dict[str, Any],
    output_dir: Path,
    t_start: float,
) -> None:
    """
    Completion path for a streamer_phase="analyze" job — replaces steps
    4-6 of process_job() (generic output-file collection) because a JSON
    segments manifest classifies as file_type="enrichment_json"
    (_FILE_TYPES above), never "output", so the generic loop's own
    s3_output_key selection would never find one and always fail this job
    with ALL_UPLOADS_FAILED. The real result of this job — the segments
    themselves — is persisted to streamer_segments via
    _do_submit_streamer_segments(), not via any uploaded file; the JSON
    manifest uploaded below exists only so this generation_jobs row still
    has a normal, inspectable completed artifact like every other job.
    """
    batch_id = params.get("streamer_batch_id")
    if not batch_id:
        _fail(job_id, "STREAMER_BATCH_ID_MISSING",
              "analyze-phase job has no streamer_batch_id in params", retry=False)
        return

    try:
        _do_submit_streamer_segments(batch_id, analyze_result)
    except Exception as exc:
        logger.exception(
            "[worker] streamer_segments_submit_failed job_id=%s batch_id=%s: %s",
            job_id, batch_id, exc,
        )
        _fail(job_id, "STREAMER_SEGMENTS_SUBMIT_FAILED", str(exc)[:500], retry=True)
        return

    _update_status(job_id, JOB_STATUS_UPLOADING_RESULT)
    manifest_path = output_dir / "analysis.json"
    manifest_path.write_text(json.dumps(analyze_result, ensure_ascii=False), encoding="utf-8")
    s3_key = build_output_key(user_id=user_id, job_id=job_id, mode="streamer", filename="analysis.json")
    try:
        upload_file(manifest_path, s3_key, content_type="application/json")
    except Exception as exc:
        logger.error("[worker] analysis_manifest_upload_failed job_id=%s: %s", job_id, exc)
        _fail(job_id, "ANALYSIS_MANIFEST_UPLOAD_FAILED", str(exc)[:500], retry=True)
        return

    processing_ms = int((time.monotonic() - t_start) * 1000)
    segments = analyze_result.get("segments") or []
    _do_complete_job(
        job_id=job_id, s3_output_key=s3_key, clip_count=len(segments),
        processing_ms=processing_ms, enrichment_keys=[],
    )
    logger.info(
        "[worker] streamer_analyze_done job_id=%s batch_id=%s segments=%d ms=%d",
        job_id, batch_id, len(segments), processing_ms,
    )


def _fail(job_id: str, error_code: str, error_message: str, retry: bool) -> None:
    logger.error(
        "[worker] job_failed job_id=%s code=%s retry=%s msg=%s",
        job_id, error_code, retry, error_message[:200],
    )
    try:
        _do_fail_job(job_id, error_code, error_message, retry)
    except Exception as exc:
        logger.error("[worker] fail_job_backend_error job_id=%s: %s", job_id, exc)


# -- Disk hygiene (2026-11-15: a 55-min 1440p YouTube source filled the 30 GB disk -> NVENC "No space left" -> hours of CPU) --
_TMP_STATE: Dict[str, Optional[str]] = {}


def _job_tmp_enter(tmp_dir: Path) -> None:
    """Every temp file of this job (tempfile.* in the modes, ffmpeg/yt-dlp children via $TMPDIR) goes INSIDE the job
    folder, so the rmtree at the end removes all of it - nothing piles up between jobs at concurrency 2."""
    t = tmp_dir / "t"
    t.mkdir(exist_ok=True)
    _TMP_STATE.update(tempdir=tempfile.tempdir, env=os.environ.get("TMPDIR"))
    tempfile.tempdir = str(t)
    os.environ["TMPDIR"] = str(t)


def _job_tmp_exit() -> None:
    if not _TMP_STATE:
        return
    tempfile.tempdir = _TMP_STATE.get("tempdir")
    if _TMP_STATE.get("env") is None:
        os.environ.pop("TMPDIR", None)
    else:
        os.environ["TMPDIR"] = _TMP_STATE["env"]
    _TMP_STATE.clear()


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def sweep_stale_tmp(root: Optional[str] = None, max_age_untagged_h: float = 12.0) -> int:
    """Remove job folders of worker processes that are gone (crash / OOM kill mid-job): sonya_<job>_p<pid>_* whose pid is
    dead; untagged sonya_* folders (older releases) only when older than max_age_untagged_h. The other worker of the
    server keeps its live folder. -> number removed."""
    base = Path(root or _TMP_STATE.get("env") or os.environ.get("TMPDIR") or tempfile.gettempdir())
    n = 0
    now = time.time()
    try:
        entries = list(base.glob("sonya_*"))
    except OSError:
        return 0
    for d in entries:
        m = re.search(r"_p(\d+)_", d.name)
        try:
            if m:
                if int(m.group(1)) == os.getpid() or _pid_alive(int(m.group(1))):
                    continue
            elif now - d.stat().st_mtime < max_age_untagged_h * 3600:
                continue
            shutil.rmtree(d, ignore_errors=True) if d.is_dir() else d.unlink()
            n += 1
        except OSError:
            continue
    if n:
        logger.info("[worker] removed %d stale temp folder(s) from %s", n, base)
    return n


def _free_bytes(path: Optional[str] = None) -> int:
    p = path or _TMP_STATE.get("env") or os.environ.get("TMPDIR") or tempfile.gettempdir()
    try:
        return shutil.disk_usage(p).free
    except OSError:
        return 1 << 62


_LOW_DISK_LOGGED = {"t": 0.0}


def _disk_ok_to_claim() -> bool:
    """Claim only with SONYA_MIN_FREE_GB_TO_CLAIM (default 6) free: a long source + its normalize copy + clips."""
    need = float(os.environ.get("SONYA_MIN_FREE_GB_TO_CLAIM", "6")) * (1 << 30)
    if _free_bytes() >= need:
        return True
    sweep_stale_tmp()
    free = _free_bytes()
    if free >= need:
        return True
    if time.monotonic() - _LOW_DISK_LOGGED["t"] > 300:
        _LOW_DISK_LOGGED["t"] = time.monotonic()
        logger.warning("[worker] low disk: %.1f GB free < %.1f GB - not claiming new jobs until it frees up",
                       free / (1 << 30), need / (1 << 30))
    return False


def _input_space_short(s3_key: str, work_dir: Path) -> bool:
    """True when the uploaded source will not fit: size x 2.5 (source + normalized copy + audio/clips) + 1 GB.
    Unknown size (HEAD failed) -> False (the download itself reports a real error)."""
    try:
        from scripts.prod_s3_storage import _bucket, _client
        size = int(_client().head_object(Bucket=_bucket(), Key=s3_key)["ContentLength"])
    except Exception:
        return False
    need = int(size * 2.5) + (1 << 30)
    free = _free_bytes(str(work_dir))
    if free < need:
        logger.error("[worker] low disk for input: free %d MB < need %d MB (source %d MB)", free >> 20, need >> 20, size >> 20)
        return True
    return False


def process_job(job: dict, worker_id: str) -> None:
    job_id  = job["id"]
    mode    = job["mode"]
    user_id = job["user_id"]
    # security 2026-11-28 (12a, second line): local-path dev hooks never come from a job (SONYA_DEV_PARAMS=1 keeps them)
    params, _ = input_guard.sanitize_params(job.get("params") or {}, job_id=job_id)
    s3_input = job["s3_input_key"]
    trace_id = new_trace_id()

    logger.info(
        "[worker] starting job_id=%s mode=%s worker=%s backend=%s trace=%s",
        job_id, mode, worker_id, _WORKER_MODE, trace_id,
    )
    # Mode policy first: a disabled mode (Trailer) never downloads input or models.
    try:
        assert_mode_allowed(mode)
    except ModeDisabledError as exc:
        logger.warning("[worker] job_id=%s refused: %s", job_id, exc)
        _fail(job_id, DISABLED_CODE, str(exc), retry=False)
        return

    # «Качество нарезки» (2026-11-20): output size + encoder cap of this process for this job (standard = as before)
    _quality = "standard"
    try:
        from scripts.shared import quality as _q
        _quality = _q.apply(mode, params)
    except Exception:  # noqa: BLE001 - a broken quality switch must never cost the job: standard
        logger.warning("[worker] quality setup failed job_id=%s: standard", job_id, exc_info=True)

    t_start = time.monotonic()
    from scripts.shared import profiling as _prof      # per-stage wall clock of this job ([timing] line at job_done)
    _prof.begin()
    sweep_stale_tmp()
    tmp_dir = Path(tempfile.mkdtemp(prefix=f"sonya_{job_id}_p{os.getpid()}_"))
    _job_tmp_enter(tmp_dir)
    _ACTIVE_JOB["id"] = job_id
    try:                                       # Gemini tokens of this job -> S3 -> the accountant (llm_usage.py)
        from scripts.shared import llm_usage
        llm_usage.begin(job_id, mode, tmp_dir)
    except Exception:  # noqa: BLE001
        pass
    from scripts.shared import asr_cache     # «Ещё клипы»: this job's ASR is kept / a parent's ASR is reused
    asr_cache.begin(job_id, user_id, mode, tmp_dir)
    if not _FIRST_JOB["claimed"]:
        _FIRST_JOB["claimed"] = True
        _timeline("first_job_claimed", mode=mode)

    try:
        # ── 1. Download input ─────────────────────────────────────────────────
        _update_status(job_id, JOB_STATUS_DOWNLOADING)
        input_ext  = Path(s3_input).suffix or ".mp4"
        input_path = tmp_dir / f"input{input_ext}"
        sf = params.get("source_fetch")
        if mode == "sonya_gen":
            input_path = tmp_dir / "no_input"      # text -> image: there is no input video
            input_path.touch()
        elif isinstance(sf, dict) and sf.get("url"):
            _t_fetch = time.monotonic()
            # The VPS could not fetch this link (YouTube etc.): download here, upload to s3_input_key, continue as usual.
            from scripts.source_fetch import SourceFetchError, fetch_source
            try:
                try:
                    if sf.get("prefetched"):
                        # 2026-11-19 YouTube patience (scripts/yt_wait.py): a relay already put the file into s3_input
                        # while the job waited in 'source_wait' -> read it like an uploaded file
                        dest = tmp_dir / "input.mp4"
                        download_file(s3_input, dest)
                        got = {"path": dest, "duration": sf.get("prefetched_duration"), "bytes": dest.stat().st_size,
                               "relay": sf.get("prefetched_relay")}
                        logger.info("[worker] prefetched source job_id=%s relay=%s", job_id, sf.get("prefetched_relay"))
                    elif _yt_direct_blocked(sf):
                        raise SourceFetchError("SOURCE_BOT_CHECK", "direct path skipped: this host was refused recently")
                    else:
                        got = fetch_source(dict(sf, quality=_quality), mode, s3_input, tmp_dir,
                                           background_upload=os.environ.get("SONYA_SOURCE_UPLOAD_BG", "1") != "0")
                except SourceFetchError as exc0:
                    if sf.get("prefetched") or os.environ.get("SONYA_YT_RELAY", "on") == "off" or not (
                            exc0.code == "SOURCE_BOT_CHECK" or (_is_youtube(sf) and exc0.code in _YT_RELAY_ALSO)):
                        raise
                    # 2026-11-17: YouTube refuses Vast IPs ("not a bot"). The job stays here; a relay (bot server,
                    # then the owner's Mac mini) downloads it into s3_input and we read it from there.
                    _YT_DIRECT["blocked_at"] = time.time()
                    logger.warning("[worker] youtube_bot_check job_id=%s: fetching via relay", job_id)
                    got = _fetch_via_relay(job_id, sf, mode, s3_input, tmp_dir)
                _SRC_COPY["got"] = got
                input_path = got["path"]
                if mode == "streamer":                 # «Завозный коммент»: the VOD's chat replay, next to the source
                    try:
                        from scripts.shared.stream_chat import start_background
                        start_background(str(sf.get("url") or ""), str(sf.get("platform") or ""), str(input_path), sf)
                    except Exception:                  # noqa: BLE001 - a chat is a bonus
                        logger.warning("[worker] chat fetch did not start job_id=%s", job_id, exc_info=True)
                _prof.add("download", time.monotonic() - _t_fetch, start=_t_fetch)
            except SourceFetchError as exc:
                if exc.code == "SOURCE_BOT_CHECK" or (_is_youtube(sf) and exc.code in _YT_RELAY_ALSO
                                                     and not sf.get("prefetched")):
                    if os.environ.get("SONYA_YT_WAIT", "on") != "off":
                        # 2026-11-19: every path refused -> the job is parked in 'source_wait' (no GPU held); the VPS
                        # waiter (scripts/yt_wait.py) retries through the relays for up to 2 h. The user sees «Скачиваем
                        # видео…», never «YouTube не отдал». An API without 'source_wait' simply requeues (retry=True).
                        logger.error("[worker] youtube: no path could fetch job_id=%s (%s): parked for the waiter",
                                     job_id, exc.code)
                        _fail(job_id, "SOURCE_YT_WAIT", "Скачиваем видео… это может занять дольше обычного", retry=True)
                        return
                    # every path refused: requeue (retry_count bounds it); the host keeps claiming other jobs
                    logger.error("[worker] youtube_bot_check and no relay could fetch job_id=%s: requeue", job_id)
                    _fail(job_id, exc.code, exc.message, retry=True)
                    return
                _fail(job_id, exc.code, exc.message, retry=exc.code in ("SOURCE_FORBIDDEN",))
                return
            except Exception as exc:
                logger.exception("[worker] source_fetch crashed job_id=%s", job_id)
                _fail(job_id, "SOURCE_DOWNLOAD_FAILED", "Не удалось скачать видео по ссылке. Попробуйте позже.", retry=True)
                return
        if mode != "sonya_gen" and not (isinstance(sf, dict) and sf.get("url")):
            short = _input_space_short(s3_input, tmp_dir)
            if short:
                _fail(job_id, "WORKER_NO_SPACE", "На сервере сейчас не хватает места для этого видео. "
                      "Задание передано другому серверу.", retry=True)
                return
        try:
            if mode != "sonya_gen" and not (isinstance(sf, dict) and sf.get("url")):
                with _prof.stage("download"):
                    download_file(s3_input, input_path)
            logger.info(
                "[worker] input downloaded: %s (%d bytes)",
                input_path, input_path.stat().st_size,
            )
        except Exception as exc:
            _fail(job_id, "INPUT_DOWNLOAD_FAILED", str(exc), retry=True)
            return

        # ── 1b. Is it a plain video? (no hls/concat/image/text demuxers, at least one video stream) ──
        if mode != "sonya_gen":
            try:
                _media = input_guard.check_media(str(input_path))
                if _media:
                    logger.info("[worker] input media job_id=%s format=%s video_streams=%s",
                                job_id, _media.get("format"), _media.get("video_streams"))
            except input_guard.MediaRejected as exc:
                logger.error("[security] input_rejected job_id=%s reason=%s detail=%s",
                             job_id, exc.reason, exc.detail[:120])
                _fail(job_id, exc.code, exc.message, retry=False)
                return

        # ── 2. Ensure models ──────────────────────────────────────────────────
        _update_status(job_id, JOB_STATUS_MODEL_DOWNLOADING)
        try:
            with _prof.stage("models"):
                ensure_models_for_mode(mode)
        except RuntimeError as exc:
            _fail(job_id, "MODEL_DOWNLOAD_FAILED", str(exc), retry=False)
            return
        except Exception as exc:
            logger.warning(
                "[worker] model_download warning job_id=%s: %s — continuing", job_id, exc
            )

        # ── 2b. «Ещё клипы»: the parent's recognised speech instead of a new ASR (server key, owner's folder only) ─
        if params.get("asr_words_s3_key") and mode != "sonya_gen":
            _words_path = asr_cache.load_for_job(params, download_file)
            if _words_path:
                params = dict(params, word_timestamps_path=_words_path)

        # ── 3. Run mode ───────────────────────────────────────────────────────
        _update_status(job_id, JOB_STATUS_MODE_RUNNING)
        if not _FIRST_JOB["processing"]:
            _FIRST_JOB["processing"] = True
            _timeline("first_job_processing")
        output_dir = tmp_dir / "output"
        output_dir.mkdir()

        _STEP_STATUS = {
            "analyzing":  "analyzing",
            "yolo":       "yolo",
            "scripting":  "scripting",
            "tts":        "tts",
            "subtitles":  "subtitles",
            "assembling": "assembling",
        }

        def _progress(step=None, pct=None, *_a, **_kw) -> None:
            step, pct = _progress_args(step, pct)
            logger.info(
                "[worker] job_id=%s step=%s progress=%.0f%%", job_id, step, pct * 100
            )
            mapped = _STEP_STATUS.get(step.lower(), JOB_STATUS_MODE_RUNNING)
            try:
                _update_status(job_id, mapped)
            except Exception:
                pass

        # streamer batch flow (see docs/SONYA_AUDIT.md batch-flow brief):
        # a "streamer" job's params carry an explicit streamer_phase
        # discriminator when it's part of a two-phase batch (analyze once,
        # compose per selected segment) instead of the old single-shot
        # run() path. Absent (None) for every other job — including a
        # plain streamer job with no batch behind it, e.g. run via the
        # legacy /api/generation/jobs path — which keeps the exact
        # pre-existing behavior below.
        streamer_phase = params.get("streamer_phase") if mode == "streamer" else None

        # Heartbeat only around the actual mode run — the one phase that
        # can legitimately run long (e.g. streamer's multi-hour enrichment)
        # without a status transition in between. Started right before,
        # always stopped in finally so it can never survive this call,
        # success or failure.
        heartbeat = _HeartbeatPulse(job_id)
        heartbeat.start()
        try:
            if streamer_phase == "analyze":
                from modes.streamer.runner import analyze as _streamer_analyze
                analyze_result = _streamer_analyze(
                    input_video_path=str(input_path),
                    output_dir=str(output_dir),
                    params=params,
                    progress_callback=_progress,
                )
            elif streamer_phase == "compose":
                # compose_one() writes exactly one clip; falls through to
                # the exact same generic output-collection/upload/complete
                # path below as every other mode's result — no special
                # handling needed past this point for a compose job.
                from modes.streamer.runner import compose_one as _streamer_compose_one
                out_path = str(output_dir / "clip.mp4")
                segment = dict(params.get("streamer_segment") or {})
                _streamer_compose_one(
                    input_video_path=str(input_path),
                    output_path=out_path,
                    segment=segment,
                    crop_hints=params.get("streamer_crop_hints"),
                )
                if segment.get("gameplay_bg_status"):    # «Геймплей-фон»: the API reads the «Фон: …» source from this file
                    from scripts.shared.mode_output import write_selected_segments
                    write_selected_segments(str(output_dir), "streamer",
                                            [{k: v for k, v in segment.items() if k not in ("words", "loud")}], [out_path])
                result = {"clips": [out_path], "mode": "streamer", "warnings": []}
            elif mode == "sonya_gen":
                runner = get_runner(mode)
                result = runner(input_video_path="", output_dir=str(output_dir), params=params, progress_callback=_progress)
            else:
                # Desktop ingest: VFR / rotated / non-H.264 sources are normalized before the mode
                # (scripts/shared/source_normalize.py; virality + beep only)
                from scripts.shared.source_normalize import normalize_source
                with _prof.stage("normalize"):
                    norm = normalize_source(str(input_path), str(output_dir.parent / "ingest"), mode)
                if norm["normalized"]:
                    logger.info("[worker] job_id=%s source normalized: %s", job_id, ",".join(norm["reasons"]))
                runner = get_runner(mode)
                with _prof.stage("mode_total"), _maybe_cprofile(job_id):
                    result = runner(
                        input_video_path=norm["path"],
                        output_dir=str(output_dir),
                        params=params,
                        progress_callback=_progress,
                    )
        except Exception as exc:
            from scripts.shared.source_normalize import NormalizeError
            from scripts.shared.more_clips import NoNewMoments
            if isinstance(exc, NoNewMoments):        # «Ещё клипы»: every good moment was already delivered
                logger.warning("[worker] no_new_moments job_id=%s: %s", job_id, exc)
                _fail(job_id, exc.code, exc.message, retry=False)
                return
            if getattr(exc, "code", None) == "WEAK_MOMENTS":   # streamer: only weak filler moments (2026-12-04)
                logger.warning("[worker] weak_moments job_id=%s: %s", job_id, exc)
                _fail(job_id, exc.code, exc.message, retry=False)
                return
            if isinstance(exc, NormalizeError):       # speedfix: a clear message, not hours of CPU libx264
                logger.error("[worker] normalize_failed job_id=%s: %s", job_id, exc)
                _fail(job_id, exc.code, exc.message, retry=False)
                return
            logger.exception(
                "[worker] runner_failed job_id=%s mode=%s: %s", job_id, mode, exc
            )
            _fail(job_id, "RUNNER_FAILED", str(exc)[:500], retry=False)
            return
        finally:
            heartbeat.stop()

        if streamer_phase == "analyze":
            _finish_streamer_analyze_job(job_id, user_id, params, analyze_result, output_dir, t_start)
            return

        # ── 4. Collect output files ───────────────────────────────────────────
        output_files = [f for f in output_dir.rglob("*") if f.is_file()]
        if not output_files:
            _fail(job_id, "NO_OUTPUT_FILES", "Runner produced no output files", retry=False)
            return
        if not any(_is_clip_file(f) for f in output_files):
            # 2026-12-04: every clip failed to render, only selected_segments.json is left — that used to end as
            # ALL_UPLOADS_FAILED with a retry (another GPU run of the same failure). A clear failure instead: the
            # DB trigger 025 gives the processing back
            _fail(job_id, "NO_CLIPS", NO_CLIPS_MESSAGE, retry=False)
            return

        # ── 4a. SONYA mini ad banner under the subtitles (per user: params.ad_banner, set by the API) ─
        from scripts.shared import ad_banner, midroll
        _mid = midroll.config(params) if mode in midroll.MODES else None
        _drop_ass = mode in ("streamer", "educational")
        if ad_banner.kind_of(params) and mode in ad_banner.MODES:
            _update_status(job_id, "assembling")
            with _prof.stage("ad_banner"):
                # the mid-roll (below) still needs the clip's ASS for its word times
                ad_banner.apply_to_outputs(str(output_dir), mode, params, drop_ass=_drop_ass and not _mid)
            output_files = [f for f in output_dir.rglob("*") if f.is_file()]

        # ── 4a2. «Мидролл»: the user's own ad inside the clips (params.midroll, from the site's presets) ─
        if _mid:
            _update_status(job_id, "assembling")
            with _prof.stage("midroll"):
                try:
                    _mr = midroll.apply_to_outputs(str(output_dir), mode, params, work_dir=str(output_dir.parent))
                    if isinstance(result, dict):
                        result.setdefault("warnings", []).extend(midroll.warnings(_mr))
                except Exception as exc:                     # never lose the clips over the ad
                    logger.error("[worker] midroll_failed job_id=%s: %s", job_id, str(exc)[:200])
                finally:
                    if _drop_ass:
                        for _a in output_dir.rglob("*.ass"):
                            _a.unlink(missing_ok=True)
            output_files = [f for f in output_dir.rglob("*") if f.is_file()]

        def _upload_one(f: Path):
            ext = f.suffix.lower()
            ct  = _CONTENT_TYPES.get(ext, "application/octet-stream")
            ft  = _FILE_TYPES.get(ext, "output")
            if f.stem.endswith("_preview") and ext == ".mp4":
                ft = "preview"          # never counted as a clip
            elif f.stem.endswith("_poster") and ext == ".jpg":
                ft = "thumbnail"
            s3k = build_output_key(
                user_id=user_id, job_id=job_id, mode=mode, filename=f.name
            )
            try:
                upload_file(f, s3k, content_type=ct)
                logger.info("[worker] uploaded %s → %s", f.name, s3k)
            except Exception as exc:
                logger.error("[worker] upload_failed file=%s: %s", f.name, exc)
                return None
            return f, ft, s3k, ct

        # 2026-11-17: the clips themselves start going to S3 while their previews are being made (S3 PUTs and the
        # CPU preview encodes overlap); previews / posters follow as soon as they exist. Records stay in order below.
        from concurrent.futures import ThreadPoolExecutor
        _t_up = time.monotonic()
        _pool = ThreadPoolExecutor(max_workers=max(1, int(os.environ.get("SONYA_UPLOAD_WORKERS", "6"))))
        _futs = {f: _pool.submit(_upload_one, f) for f in sorted(output_files)}

        # ── 4b. Light preview copy (720p ~2.5 Mb/s, faststart) + poster per clip ─
        if mode in _PREVIEW_MODES:
            # 2026-11-17: in parallel (they were made one after another, ~5-8 s each on the CPU); same files
            from concurrent.futures import ThreadPoolExecutor as _TPE
            _clips = [c for c in sorted(output_dir.rglob("*.mp4")) if not c.stem.endswith("_preview")]
            with _prof.stage("previews"), \
                    _TPE(max_workers=max(1, min(len(_clips) or 1, int(os.environ.get("SONYA_PREVIEW_WORKERS", "4"))))) as _pp:
                list(_pp.map(_make_preview_assets, _clips))
            output_files = [f for f in output_dir.rglob("*") if f.is_file()]

        # ── 5. Upload outputs to S3 ───────────────────────────────────────────
        _update_status(job_id, JOB_STATUS_UPLOADING_RESULT)
        s3_output_key = None
        enrichment_keys = result.get("enrichment_keys", []) if isinstance(result, dict) else []
        clip_count = 0

        # Load test 2026-11-16: 8 clips + previews + posters one after another took ~30 s; S3 PUTs in parallel, the
        # API records (add_file) stay in the original order (the first output = s3_output_key, as before)
        output_files = sorted(output_files)
        try:
            for f in output_files:
                if f not in _futs:
                    _futs[f] = _pool.submit(_upload_one, f)
            uploaded = [_futs[f].result() for f in output_files]
        finally:
            _pool.shutdown(wait=True)
        _prof.add("upload", time.monotonic() - _t_up, start=_t_up)      # wall time incl. the overlap with previews
        for item in uploaded:
            if item is None:
                continue
            f, ft, s3k, ct = item
            _do_add_file(
                job_id=job_id, user_id=user_id,
                file_type=ft, s3_key=s3k,
                filename=f.name, content_type=ct,
                size_bytes=f.stat().st_size,
            )

            if ft == "output":
                clip_count += 1
                if s3_output_key is None:
                    s3_output_key = s3k

        if s3_output_key is None:
            _fail(job_id, "ALL_UPLOADS_FAILED", "No output files could be uploaded", retry=True)
            return

        # ── 6. Complete job ───────────────────────────────────────────────────
        from scripts.source_fetch import upload_done
        err = upload_done(_SRC_COPY.get("got"))
        if err:      # the clips are fine; only the record copy of the source is missing
            logger.warning("[worker] job_id=%s background S3 copy of the source failed: %s", job_id, err)
        processing_ms = int((time.monotonic() - t_start) * 1000)
        try:
            _words_key = asr_cache.finish(upload_file, build_debug_key)
        except Exception:  # noqa: BLE001 - never lose a finished job over the ASR copy
            _words_key = None
        _do_complete_job(
            job_id=job_id,
            s3_output_key=s3_output_key,
            clip_count=clip_count,
            processing_ms=processing_ms,
            enrichment_keys=enrichment_keys,
            word_timestamps_s3_key=_words_key,
        )
        logger.info(
            "[worker] job_done job_id=%s clips=%d ms=%d backend=%s trace=%s",
            job_id, clip_count, processing_ms, _WORKER_MODE, trace_id,
        )
        _log_timings(job_id, mode)

    finally:
        try:                                   # never delete the source while its S3 copy is still reading it
            from scripts.source_fetch import upload_done
            upload_done(_SRC_COPY.pop("got", None))
        except Exception:  # noqa: BLE001
            pass
        try:
            from scripts.shared import llm_usage
            llm_usage.flush()
        except Exception:  # noqa: BLE001
            pass
        _ACTIVE_JOB["id"] = None
        asr_cache.reset()
        _job_tmp_exit()
        shutil.rmtree(tmp_dir, ignore_errors=True)
        logger.debug("[worker] cleaned up tmp_dir=%s", tmp_dir)


# ── Run modes ──────────────────────────────────────────────────────────────────

def run_once(job_id: str, worker_id: str) -> None:
    """Claim a specific job by ID and process it, then exit."""
    if _WORKER_MODE == "api":
        job = _get_api_client().claim_job(job_id=job_id, worker_id=worker_id)
        if not job:
            raise SystemExit(
                f"[worker] API claim returned no job for job_id={job_id} — "
                "job may already be claimed, completed, or not exist"
            )
    else:
        job = _db_claim_specific(job_id, worker_id=worker_id)
        if not job:
            job = _db_get_job(job_id)
            if not job:
                raise SystemExit(f"Job {job_id} not found")
            if job.get("status") == JOB_STATUS_CLAIMED and job.get("worker_id") == worker_id:
                logger.info("[worker] re-processing already claimed job_id=%s", job_id)
            else:
                raise SystemExit(
                    f"Job {job_id} is in status={job.get('status')} — cannot claim"
                )

    process_job(job, worker_id)


def run_poll(worker_id: str, modes: Optional[List[str]] = None) -> None:
    """Poll for jobs continuously until SIGTERM / KeyboardInterrupt."""
    logger.info(
        "[worker] poll mode started worker_id=%s backend=%s interval=%ds",
        worker_id, _WORKER_MODE, POLL_INTERVAL,
    )
    last_stale_check = 0.0

    # Always send an explicit allow-list: an empty filter would mean "any mode".
    allowed = claimable_modes()
    modes = [m for m in (modes or allowed) if m in allowed]
    if not modes:
        raise SystemExit("[worker] no runnable modes after applying mode policy")

    if os.environ.get("SONYA_REQUIRE_READY", "") == "1" and os.environ.get("SONYA_PREWARM", "1") == "1":
        _prewarm(modes)

    # Readiness gate: never claim a real job before bootstrap+readiness wrote the ready file.
    ready_file = os.environ.get("SONYA_READY_FILE", "")
    if os.environ.get("SONYA_REQUIRE_READY", "") == "1" and not (ready_file and Path(ready_file).is_file()):
        raise SystemExit("[worker] refusing to claim jobs: readiness file missing")

    while not _STOP.is_set():
        # Stale-job requeue — only in DB mode (API server handles this itself)
        if _WORKER_MODE == "db":
            now = time.monotonic()
            if now - last_stale_check > STALE_INTERVAL:
                try:
                    requeued = _db_requeue_stale()
                    if requeued:
                        logger.info("[worker] requeued %d stale jobs", requeued)
                except Exception as exc:
                    logger.warning("[worker] requeue_stale_jobs failed: %s", exc)
                last_stale_check = now

        if _HOST_BLOCKED.is_set():           # YouTube blocks this IP: the dispatcher replaces the instance
            _STOP.wait(POLL_INTERVAL)
            continue

        if not _disk_ok_to_claim():         # another job on this server holds the disk: let other servers take new work
            _STOP.wait(max(POLL_INTERVAL, 15))
            continue

        # Claim next job
        try:
            if _WORKER_MODE == "api":
                job = _get_api_client().claim_job(job_id=None, worker_id=worker_id, modes=modes)
            else:
                job = _db_claim_next(worker_id=worker_id, modes=modes)

            if job:
                process_job(job, worker_id)
            else:
                _STOP.wait(POLL_INTERVAL)

        except Exception as exc:
            if type(exc).__name__ in ("ConnectTimeout", "ConnectionError", "ReadTimeout", "SSLError"):
                logger.warning("[worker] poll_error (network to API, retry in %ss): %s", POLL_INTERVAL, type(exc).__name__)
            else:
                logger.error("[worker] poll_error: %s", exc)
            _STOP.wait(POLL_INTERVAL)


# ── Entry point ────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="SONYA GPU Worker")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--once", action="store_true", help="Process a single job and exit")
    group.add_argument("--poll", action="store_true", help="Poll for jobs continuously")
    parser.add_argument("--job-id",    help="Job ID (required with --once)")
    parser.add_argument("--worker-id", help="Worker identifier (default: hostname-pid)")
    parser.add_argument(
        "--modes", nargs="+",
        help="Whitelist of modes to process (--poll only)",
    )
    args = parser.parse_args()

    signal.signal(signal.SIGTERM, _on_sigterm)
    wid = args.worker_id or _worker_id()
    logger.info(
        "[worker] starting worker_id=%s backend_mode=%s python=%s host=%s",
        wid, _WORKER_MODE, sys.version.split()[0], platform.node(),
    )

    if args.once:
        if not args.job_id:
            parser.error("--once requires --job-id")
        run_once(args.job_id, worker_id=wid)
    else:
        run_poll(worker_id=wid, modes=args.modes)


if __name__ == "__main__":
    main()
