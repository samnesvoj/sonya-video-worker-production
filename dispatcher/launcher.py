"""Offer selection and the create-instance payload (central side). Secrets are assembled here, from the dispatcher's
own environment, and exist only in the create call for that one instance - never in a Template, image, log or Git."""
from __future__ import annotations

import re
from decimal import Decimal
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

from dispatcher.config import FleetConfig

SECRET_PASSTHROUGH = ("BACKEND_API_URL", "WORKER_SECRET", "S3_ENDPOINT_URL", "S3_ACCESS_KEY_ID", "S3_SECRET_ACCESS_KEY",
                      "S3_BUCKET_NAME", "S3_BUCKET", "S3_REGION", "MODELS_S3_BUCKET", "MODELS_S3_PREFIX",
                      # optional: the Cut LLM editor (Gemini via Timeweb, OpenRouter fallback); without them the
                      # worker keeps the local ranking (scripts/shared/cut_profile.py)
                      "TIMEWEB_GEMINI_API_KEY", "TIMEWEB_GEMINI_BASE_URL", "TIMEWEB_GEMINI_MODEL",
                      "SONYA_LLM_TIMEWEB_ENABLED", "OPENROUTER_API_KEY", "SONYA_LLM_OPENROUTER_MODEL",
                      # load tests only (not secrets): resource sampler, clips rendered in parallel inside one job
                      "SONYA_RES_SAMPLER", "SONYA_CLIP_WORKERS", "SONYA_REQUIRE_NVENC", "SONYA_PROFILE",
                      # multi-GPU sizing overrides (not secrets; scripts/ops/gpu_plan.py, MULTIGPU_NOTES.md)
                      "SONYA_NVENC_MAX_SESSIONS", "SONYA_VRAM_PER_JOB_MB", "SONYA_RAM_PER_JOB_MB", "SONYA_CPU_THREADS_PER_JOB",
                      "SONYA_JOBS_PER_GPU_MAX",
                      # owner 2026-11-16: every source at <=1080p H.264 (no normalize; 1080 beats the worker's 1440 default),
                      # and where the worker puts the Gemini token counts for the accountant (scripts/shared/llm_usage.py)
                      "SONYA_YTDLP_MAX_HEIGHT", "SONYA_LONG_SOURCE_SEC", "SONYA_LLM_USAGE_PREFIX",
                      # 2026-11-17: a host whose NVENC does not encode publishes it and takes no job (dispatcher replaces it)
                      "SONYA_NVENC_MISSING",
                      # 2026-12-23: =off switches the ad guard of every cutting mode off (scripts/shared/ads_guard.py)
                      "SONYA_ADS_GUARD")
SHA_RE = re.compile(r"^[0-9a-f]{40}$")
DIGEST_RE = re.compile(r"@sha256:[0-9a-f]{64}$")


class LaunchError(RuntimeError):
    pass


def validate_release(cfg: FleetConfig) -> None:
    if not SHA_RE.match(cfg.release_sha):
        raise LaunchError("SONYA_RELEASE_SHA must be a full 40-hex commit SHA (never a branch)")
    if not DIGEST_RE.search(cfg.image):
        raise LaunchError("SONYA_WORKER_IMAGE must be pinned by @sha256 digest (never a mutable tag)")


def search_query(cfg: FleetConfig) -> dict:
    return {"verified": {"eq": True}, "rentable": {"eq": True}, "rented": {"eq": False}, "num_gpus": {"eq": 1},
            "gpu_name": {"in": list(cfg.default_gpus + cfg.fallback_gpus)},
            "gpu_ram": {"gte": cfg.min_vram_gb * 1000 - 500}, "disk_space": {"gte": cfg.disk_gb},
            "cpu_cores_effective": {"gte": cfg.min_cpu_cores}, "cpu_ram": {"gte": max(cfg.min_cpu_ram_gb, 4 * cfg.jobs_per_instance + 4) * 1000},   # ~3.5 GB RAM per parallel video
            "reliability2": {"gte": cfg.min_reliability}, "inet_down": {"gte": cfg.min_inet_down_mbps},
            "cuda_max_good": {"gte": 12.6}, "dph_total": {"lte": float(cfg.max_dph)}, "type": "on-demand",
            "order": [["dph_total", "asc"]], "limit": 200,
            # load tests only: the pinned host may have several cards (2x A40 test 2026-11-09); production stays 1 card
            **({"num_gpus": {"gte": 1}, "machine_id": {"eq": cfg.pin_machine_id}} if cfg.pin_machine_id else {})}


# ── server choice (owner 2026-11-08: «процессор под стать Mac mini, норм видеокарта, недорого и сразу с хорошим интернетом»;
#    decision: «бери RTX 3060 (12 ГБ) с процессором Ryzen 7 5800X») ────────────────────────────────────────────────────
# The Cut recipe is CPU-heavy (face tracking, ffmpeg filters, subtitles); the GPU does ASR + NVENC. So a modern fast CPU
# matters as much as the GPU. Vast's cpu_ghz is sometimes the base clock (5950X shows 3.4), so the CPU is judged by its
# FAMILY (all of these boost >= 4.0 GHz) + effective cores, not by cpu_ghz alone.
MODERN_CPU = re.compile(
    r"Ryzen\s+[3579]\s+[5789]\d{3}"          # Ryzen 5000 / 7000 / 8000 / 9000 desktop (5800X, 5700X3D, 5950X, 7950X3D ...)
    r"|Threadripper\s+(?:PRO\s+)?[579]\d{3}"  # Threadripper 5000 / 7000 / 9000
    r"|1[2-5]th Gen Core"                      # Intel 12th-15th gen (Vast: "12th Gen Core™ i7-12700")
    r"|Core™?\s+i[3579]-1[2-4]\d{3}"           # same, other spelling ("Core™ i7-14700")
    r"|Core™?\s+Ultra", re.I)
EUROPE = {"AL", "AD", "AT", "BA", "BE", "BG", "BY", "CH", "CY", "CZ", "DE", "DK", "EE", "ES", "FI", "FR", "GB", "UK", "GR", "HR", "HU",
          "IE", "IS", "IT", "LI", "LT", "LU", "LV", "MC", "MD", "ME", "MK", "MT", "NL", "NO", "PL", "PT", "RO", "RS", "SE", "SI", "SK",
          "UA", "XK"}
# Measured job time (s, claim -> done) for kishlak_15m virality in Europe, load test 2026-11-09 (SPEED_REPORT.md):
# A4000 + i7-14700 (ES) 103-108, 4060 Ti + 5950X (DE) 109; run 4 RTX 3090 (CPU encode) 179. 3060 assumed like the A4000.
# Only the RATIO matters: score = estimated job time x hourly price ("время обработки × цена").
JOB_SECONDS = {"RTX 3060": 110.0, "RTX A4000": 105.0, "RTX 4060 Ti": 109.0, "RTX 3090": 179.0}


def cpu_modern(o: Mapping[str, Any]) -> bool:
    return bool(MODERN_CPU.search(str(o.get("cpu_name") or "")))


def in_europe(o: Mapping[str, Any]) -> bool:
    geo = str(o.get("geolocation") or "")
    return geo.rsplit(",", 1)[-1].strip().upper() in EUROPE


def hourly_cost(o: Mapping[str, Any], cfg: FleetConfig) -> Decimal:
    """GPU + our disk per hour (stopped/running storage is billed too), not the headline dph_total."""
    return Decimal(str(o.get("dph_base", o.get("dph_total", 99)))) + Decimal(str(o.get("storage_cost", 0))) * cfg.disk_gb / Decimal(720)


def offer_class(o: Mapping[str, Any], cfg: FleetConfig) -> Optional[int]:
    """0 = default class (RTX 3060 + modern CPU), 1 = fallback GPU + modern CPU, 2 = either GPU on an old CPU (last
    resort, SONYA_ALLOW_OLD_CPU; 2026-11-13 night: every offer <= $0.18 was a Xeon E5 -> no server at all for a real
    job), None = not acceptable. Class 2 is never the warm server (warm_eligible needs 0/1)."""
    if float(o.get("cpu_cores_effective") or 0) < cfg.min_cpu_cores:
        return None
    gpu = 0 if o.get("gpu_name") in cfg.default_gpus else 1 if o.get("gpu_name") in cfg.fallback_gpus else None
    if gpu is None:
        return None
    if cpu_modern(o):
        return gpu
    return 2 if getattr(cfg, "allow_old_cpu", False) else None


def warm_eligible(o: Mapping[str, Any], cfg: FleetConfig) -> bool:
    """May this host be the warm (paused) server: default class IN EUROPE and cheap storage (pause cost = disk x storage).
    Europe is required: the same RTX 3060 in Vietnam took 260 s per video vs ~105 s in Europe (S3 is in Russia)."""
    cls = offer_class(o, cfg)
    # load test 2026-11-16: every European offer was class 2 (Ryzen 3000 / Xeon E5 / EPYC slices) for days, so NO warm
    # existed and every first job waited a cold start (real users: 8.6 min in the queue on average). SONYA_WARM_OLD_CPU:
    # such a host may be the warm too when it gives us >= warm_min_cpu_cores (ranking still prefers class 0/1).
    old_ok = cls == 2 and cfg.warm_old_cpu and float(o.get("cpu_cores_effective") or 0) >= cfg.warm_min_cpu_cores
    return (cls == 0 or (cls == 1 and cfg.warm_fallback) or old_ok) and in_europe(o) \
        and Decimal(str(o.get("storage_cost") or 0)) <= cfg.max_storage_gb_month


RANK_JOBS_PER_CREATE = 4   # 2026-11-18: a create serves ~4 videos on average (prod 11-14..17: 3-5) - weighs pull vs hourly price


def inet_down_usd_tb(o: Mapping[str, Any]) -> Decimal:
    return Decimal(str(o.get("internet_down_cost_per_tb") or o.get("inet_down_tb") or 0))


def create_traffic_usd(o: Mapping[str, Any], cfg: FleetConfig, cached: bool = False) -> Decimal:
    """Download traffic of ONE create on this host: image + models (cfg.create_download_gb) at its price per TB.
    2026-11-17: hosts charged $2.7..$40 per TB; traffic was 2/3 of the Vast bill (26 creates)."""
    gb = Decimal(cfg.create_download_gb) * (Decimal("0.3") if cached else 1)
    return gb * inet_down_usd_tb(o) / Decimal(1000)


def offer_rank(o: Mapping[str, Any], cfg: FleetConfig, known_machines: Iterable[int] = (), proven: Iterable[int] = ()) -> Tuple:
    est = JOB_SECONDS.get(str(o.get("gpu_name")), JOB_SECONDS["RTX 3090"])
    known = o.get("machine_id") in set(known_machines)
    score = Decimal(str(est)) * hourly_cost(o, cfg)
    if getattr(cfg, "rank_traffic", False):   # USD per create: N videos of GPU time + the image pull at this host's traffic price
        score = score / Decimal(3600) * RANK_JOBS_PER_CREATE + create_traffic_usd(o, cfg, cached=known)
    # Europe FIRST (load test 2026-11-09): our S3 + API are in Russia; from Vietnam every upload/status call cost seconds
    # (260 s per video, 2.5x Europe) and the image pull took 289 s vs 117 s in Germany. Then (SONYA_PROVEN_FIRST) a host
    # where our worker already did a job (NVENC works), then the class, then the cache.
    return (not in_europe(o),
            bool(getattr(cfg, "proven_first", False)) and o.get("machine_id") not in set(proven),
            offer_class(o, cfg),
            not known,   # booted there before -> the image layers are likely cached
            score,
            -float(o.get("inet_down") or 0))


def rank_offers(offers: List[dict], cfg: FleetConfig, banned_machines: set, known_machines: Iterable[int] = (),
                *, warm: bool = False, exclude: Iterable[int] = (), proven: Iterable[int] = (),
                bad_hosts: Iterable[int] = ()) -> List[dict]:
    """Every acceptable offer, best first: Europe, default class, cached image, time x price, faster internet.
    warm=True: only hosts that may hold the paused warm server (default class, storage <= max_storage_gb_month)."""
    skip = set(exclude)
    proven_set, bad_set = set(proven), set(bad_hosts) - {None}
    if cfg.pin_machine_id:      # load tests only: one named host (any GPU/CPU class), still under the price cap
        pinned = [o for o in offers if o.get("machine_id") == cfg.pin_machine_id and o.get("id") not in skip
                  and Decimal(str(o.get("dph_total", 99))) <= cfg.max_dph]
        return sorted(pinned, key=lambda o: Decimal(str(o.get("dph_total", 99))))
    ok = [o for o in offers if offer_class(o, cfg) is not None and o.get("machine_id") not in banned_machines
          and o.get("id") not in skip and o.get("machine_id") not in skip
          and Decimal(str(o.get("dph_total", 99))) <= cfg.max_dph
          and float(o.get("inet_down") or 0) >= cfg.min_inet_down_mbps
          and float(o.get("reliability2", o.get("reliability", 1)) or 0) >= cfg.min_reliability
          and (not warm or warm_eligible(o, cfg))
          and (not cfg.max_inet_down_usd_tb or inet_down_usd_tb(o) <= cfg.max_inet_down_usd_tb)
          and (o.get("host_id") not in bad_set or o.get("machine_id") in proven_set)]
    known = set(known_machines)
    return sorted(ok, key=lambda o: offer_rank(o, cfg, known, proven_set))     # stable: ties keep Vast's order, like min() did


def pick_offer(offers: List[dict], cfg: FleetConfig, banned_machines: set, known_machines: Iterable[int] = (),
               *, warm: bool = False, exclude: Iterable[int] = ()) -> Optional[dict]:
    """Best acceptable offer (the first of rank_offers)."""
    ranked = rank_offers(offers, cfg, banned_machines, known_machines, warm=warm, exclude=exclude)
    return ranked[0] if ranked else None


# ── POWER class: several data-center cards on one offer, for a rush (off by default; FleetConfig.power_*) ─────────────────
def num_gpus(o: Mapping[str, Any]) -> int:
    try:
        return max(1, int(o.get("num_gpus") or 1))
    except (TypeError, ValueError):
        return 1


def total_vram_mb(o: Mapping[str, Any]) -> int:
    """All cards together. Vast: gpu_ram is PER card (MB), gpu_total_ram (when present) is the sum."""
    if o.get("gpu_total_ram"):
        return int(float(o["gpu_total_ram"]))
    return int(float(o.get("gpu_ram") or 0)) * num_gpus(o)


def offer_slots(o: Mapping[str, Any], cfg: FleetConfig, *, power: bool = False, environ: Mapping[str, str] | None = None) -> int:
    """Parallel videos the fleet counts for this server. Default / fallback class: jobs_per_instance (unchanged, 2).
    Power: SONYA_POWER_JOBS_PER_INSTANCE, else the SAME formula the worker applies to its real hardware
    (scripts/ops/gpu_plan.capacity: VRAM of each card, CPU threads, RAM - ~1.5 GB VRAM / ~3.5 GB RAM / ~4 threads per video).
    environ: the dispatcher env - the per-video budget overrides (SONYA_VRAM_PER_JOB_MB ...) it passes to the worker too."""
    if not power:
        # 2 videos need ~2 x 4-6 threads (ASR, libass render, ffmpeg); a smaller slice gets one video, not two slow ones
        if cfg.jobs_per_instance > 1 and float(o.get("cpu_cores_effective") or 0) < getattr(cfg, "slot2_min_cpu_cores", 0):
            return 1
        return cfg.jobs_per_instance
    from scripts.ops.gpu_plan import Budget, capacity   # stdlib-only module; one formula for worker and fleet
    n = num_gpus(o)
    per_card = total_vram_mb(o) // n
    hw = capacity([per_card] * n, float(o.get("cpu_cores_effective") or 0), int(float(o.get("cpu_ram") or 0)),
                  Budget.from_env(dict(environ or {})))["total"]
    # SONYA_POWER_JOBS_PER_INSTANCE is a CEILING, never more than the offer's hardware: load test 2026-11-16 counted a
    # 2x RTX A6000 host with 30.7 threads as 32 slots (the value tuned for a 123-core 2x A40); its worker ran 7, so 2 of
    # 9 jobs waited in the queue while the fleet saw "enough capacity" and created nothing.
    return min(cfg.power_jobs_per_instance, hw) if cfg.power_jobs_per_instance else hw


def power_search_query(cfg: FleetConfig) -> dict:
    q = search_query(cfg)
    q.update({"num_gpus": {"gte": cfg.power_min_gpus, "lte": cfg.power_max_gpus}, "gpu_name": {"in": list(cfg.power_gpus)},
              "cpu_cores_effective": {"gte": cfg.power_min_cpu_cores},
              "cpu_ram": {"gte": cfg.power_min_cpu_ram_gb * 1000}, "dph_total": {"lte": float(cfg.power_max_dph)}})
    return q


def power_ok(o: Mapping[str, Any], cfg: FleetConfig) -> bool:
    """Acceptable as a POWER server. The CPU is judged by our effective cores (data-center hosts run EPYC / Xeon, which the
    desktop MODERN_CPU rule does not list); per-video speed comes from many cores + NVENC on every card."""
    return (o.get("gpu_name") in cfg.power_gpus and cfg.power_min_gpus <= num_gpus(o) <= cfg.power_max_gpus
            and total_vram_mb(o) >= cfg.power_min_total_vram_gb * 1000 - 500 * num_gpus(o)
            and float(o.get("cpu_cores_effective") or 0) >= cfg.power_min_cpu_cores
            and float(o.get("cpu_ram") or 0) >= cfg.power_min_cpu_ram_gb * 1000
            and Decimal(str(o.get("dph_total", 99))) <= cfg.power_max_dph
            and float(o.get("inet_down") or 0) >= cfg.min_inet_down_mbps
            and float(o.get("reliability2", o.get("reliability", 1)) or 0) >= cfg.min_reliability)


def rank_power_offers(offers: List[dict], cfg: FleetConfig, banned_machines: set, known_machines: Iterable[int] = (),
                      *, exclude: Iterable[int] = (), environ: Mapping[str, str] | None = None,
                      reserve: bool = False) -> List[dict]:
    """Every acceptable power offer, best first: Europe (S3 + API are in Russia), then a host that has our image cached,
    then the price of ONE video slot per hour (hourly cost / parallel videos), then faster internet.
    reserve=True: only hosts whose pause (stopped disk) costs <= power_reserve_max_storage_rub per month."""
    skip, known = set(exclude), set(known_machines)
    ok = [o for o in offers if power_ok(o, cfg) and o.get("machine_id") not in banned_machines
          and o.get("id") not in skip and o.get("machine_id") not in skip and (not reserve or reserve_ok(o, cfg))]

    def rank(o):
        return (not in_europe(o), o.get("machine_id") not in known,
                hourly_cost(o, cfg) / max(1, offer_slots(o, cfg, power=True, environ=environ)), -float(o.get("inet_down") or 0))
    return sorted(ok, key=rank)


def pick_power_offer(offers: List[dict], cfg: FleetConfig, banned_machines: set, known_machines: Iterable[int] = (),
                     *, exclude: Iterable[int] = (), environ: Mapping[str, str] | None = None) -> Optional[dict]:
    """Best power offer (the first of rank_power_offers)."""
    ranked = rank_power_offers(offers, cfg, banned_machines, known_machines, exclude=exclude, environ=environ)
    return ranked[0] if ranked else None


def pause_rub_month(o: Mapping[str, Any], cfg: FleetConfig) -> Decimal:
    """What this host bills per month for our STOPPED disk (disk_gb x storage price per GB-month), in RUB."""
    return Decimal(str(o.get("storage_cost") or 0)) * cfg.disk_gb * cfg.usd_rub


def reserve_ok(o: Mapping[str, Any], cfg: FleetConfig) -> bool:
    """May this power host be the paused POWER reserve: its pause costs <= power_reserve_max_storage_rub per month."""
    return power_ok(o, cfg) and pause_rub_month(o, cfg) <= cfg.power_reserve_max_storage_rub


def offer_brief(o: Mapping[str, Any], known_machines: Iterable[int] = ()) -> Dict[str, Any]:
    """Short, secret-free description of an offer for the spares list (fleet_events / status)."""
    geo = str(o.get("geolocation") or "")
    return {"offer": o.get("id"), "machine": o.get("machine_id"), "gpu": o.get("gpu_name"), "num_gpus": num_gpus(o),
            "dph": str(o.get("dph_total")), "storage": str(o.get("storage_cost")), "geo": geo.rsplit(",", 1)[-1].strip(),
            "cpu": str(o.get("cpu_name") or "")[:40], "cached": o.get("machine_id") in set(known_machines)}


def create_payload(cfg: FleetConfig, label: str, github_token: str, environ: Mapping[str, str], *,
                   power_slots: int = 0, slots: int = 0) -> Dict[str, Any]:
    """power_slots > 0: a POWER server - the worker sizes itself ("auto": its real cards, CPU threads, RAM; a broken card is
    left out) but never runs more than the fleet counted for it."""
    validate_release(cfg)
    # github_token == "": public repo, the instance fetches the pinned SHA anonymously and gets NO GitHub credential
    env = {"SONYA_RELEASE_SHA": cfg.release_sha, "SONYA_RELEASE_REPO": cfg.release_repo,
           "WORKER_ID": label, "WORKER_BACKEND_MODE": "api", "ENABLED_MODES": ",".join(cfg.pool_modes),
           "SONYA_REQUIRE_MODEL_LOCK": "1", "SONYA_MIN_VRAM_MB": str(cfg.min_vram_gb * 1000 - 4000),
           "SONYA_WORKER_CONCURRENCY": "auto" if power_slots else str(slots or cfg.jobs_per_instance),
           # NVENC: the NVIDIA runtime mounts libnvidia-encode only with the "video" capability; without it the worker
           # fell back to libx264 on Vast (run 4: "render encoder: cpu @ 6M", 179 s vs 108 s on the Mac mini)
           "NVIDIA_DRIVER_CAPABILITIES": "compute,utility,video"}
    if getattr(cfg, "release_pointer", False):   # 2026-11-18: the worker takes the current release itself on every start
        env["SONYA_RELEASE_POINTER"] = "on"
        env["SONYA_BASE_IMAGE_REF"] = cfg.image          # the pointer's release must need this very image
    missing = [k for k in ("BACKEND_API_URL", "WORKER_SECRET", "S3_ENDPOINT_URL", "S3_ACCESS_KEY_ID", "S3_SECRET_ACCESS_KEY", "S3_REGION", "MODELS_S3_BUCKET")
               if not environ.get(k)]
    if missing or not (environ.get("S3_BUCKET_NAME") or environ.get("S3_BUCKET")):
        raise LaunchError(f"dispatcher is missing worker env: {', '.join(missing) or 'S3_BUCKET_NAME'}")
    if power_slots:
        env["SONYA_WORKER_CONCURRENCY_MAX"] = str(power_slots)
    if github_token:
        env["GITHUB_RELEASE_TOKEN"] = github_token
    env.update({k: environ[k] for k in SECRET_PASSTHROUGH if environ.get(k)})
    return {"client_id": "me", "image": cfg.image, "env": env, "disk": cfg.disk_gb, "label": label, "runtype": "args"}


def redacted(payload: Mapping[str, Any]) -> Dict[str, Any]:
    """Safe-to-log form: env VALUES are never included."""
    out = {k: v for k, v in payload.items() if k != "env"}
    out["env_keys"] = sorted(payload.get("env", {}))
    return out
