"""«Ещё клипы» API (scripts/more_clips_routes.py): owner only, completed only, free first, server keys, same source."""
import json

import pytest
from fastapi import HTTPException

from scripts import more_clips_routes as mc
from scripts import param_guard

U = "11111111-2222-3333-4444-555555555555"
OTHER = "99999999-2222-3333-4444-555555555555"
SRC = f"users/{U}/jobs/root/virality/input/original.mp4"
WORDS = f"users/{U}/jobs/root/virality/debug/asr_words.json"


def _job(jid="root", status="completed", mode="virality", params=None, user=U, **kw):
    return {"id": jid, "user_id": user, "mode": mode, "status": status, "s3_input_key": SRC,
            "params": params if params is not None else {"clipType": "viral", "settings": {"quality": "standard"},
                                                         "billing": "free", "ad_banner": "mini", "max_clips": 8},
            "word_timestamps_s3_key": kw.get("words", WORDS), "clip_count": kw.get("clips", 8), "created_at": "t"}


class _Cur:
    def __init__(self, log):
        self.log = log

    def execute(self, sql, args=None):
        self.log.append((sql, args))

    def fetchone(self):
        return None

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class _Conn:
    def __init__(self, log):
        self.log = log
        self.autocommit = False

    def cursor(self):
        return _Cur(self.log)

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


@pytest.fixture()
def world(monkeypatch):
    from scripts import prod_generation_api as api
    from scripts import prod_job_store, prod_s3_storage
    jobs = {"root": _job()}
    sql, created = [], []
    segs = {"root": [(10.0, 40.0), (100.0, 130.0)]}
    monkeypatch.setattr(api, "get_job", lambda jid: jobs.get(jid))
    monkeypatch.setattr(mc, "family", lambda uid, root: [j for j in jobs.values() if j["user_id"] == uid and (
        j["id"] == root or mc._params(j).get("more_root_job_id") == root)])
    monkeypatch.setattr(mc, "_segments_of", lambda jid: segs.get(jid, []))
    monkeypatch.setattr(prod_job_store, "_get_conn", lambda: _Conn(sql))
    monkeypatch.setattr(prod_s3_storage, "object_exists", lambda key: key == SRC)
    monkeypatch.setattr(prod_s3_storage, "_bucket", lambda: "b")

    class _S3:
        def head_object(self, Bucket, Key):
            if Key != SRC:
                err = Exception("404")
                err.response = {"Error": {"Code": "404"}}
                raise err
            return {}
    monkeypatch.setattr(mc, "_fast_s3", lambda: _S3())

    def create(**kw):
        created.append(kw)
        row = {"id": kw["job_id"], "user_id": kw["user_id"], "mode": kw["mode"], "status": "queued",
               "params": kw["params"], "s3_input_key": kw["s3_input_key"], "created_at": "now",
               "word_timestamps_s3_key": None, "clip_count": None}
        jobs[kw["job_id"]] = row
        return {"outcome": "created", "job": row}
    monkeypatch.setattr(prod_job_store, "create_job_with_quota", create)
    monkeypatch.setattr("scripts.quota_guard.check_user_quota", lambda uid: None)
    return {"jobs": jobs, "sql": sql, "created": created, "segs": segs, "api": api}


USER = {"id": U, "plan_type": "free", "free_video_limit": 1, "free_video_used": 1}


def test_first_more_is_free_and_carries_server_keys(world):
    out = mc.create_more(USER, "root", "t1")
    kw = world["created"][-1]
    p = kw["params"]
    assert out["billing"] == "free" and out["units"] == 0 and out["more_index"] == 1
    assert kw["bypass_quota"] is True and kw["subscription_id"] is None
    assert kw["s3_input_key"] == SRC and kw["mode"] == "virality"
    assert p["parent_job_id"] == "root" and p["more_root_job_id"] == "root"
    assert p["exclude_ranges"] == [[10.0, 40.0], [100.0, 130.0]] and p["asr_words_s3_key"] == WORDS
    assert p["billing"] == "more_free" and "ad_banner" not in p and p["clipType"] == "viral" and p["max_clips"] == 8
    assert any("pg_advisory_lock" in s for s, _ in world["sql"]) and any("pg_advisory_unlock" in s for s, _ in world["sql"])


def test_second_more_costs_one_processing_and_excludes_the_first_more(world, monkeypatch):
    from scripts import entitlements
    first = mc.create_more(USER, "root", "t1")
    world["jobs"][first["job_id"]]["status"] = "completed"
    world["segs"][first["job_id"]] = [(200.0, 230.0)]
    ent = entitlements.Entitlement(kind="subscription", plan_mode="virality", plan_id="pro", subscription_id="sub-1")
    monkeypatch.setattr(world["api"], "_resolve_entitlement", lambda *a, **k: ent)
    out = mc.create_more(USER, first["job_id"], "t2")       # pressed under the first «more»
    kw = world["created"][-1]
    assert out["billing"] == "paid" and out["more_index"] == 2 and kw["units"] == 1
    assert kw["subscription_id"] == "sub-1" and kw["bypass_quota"] is False
    assert kw["params"]["more_root_job_id"] == "root" and kw["params"]["parent_job_id"] == first["job_id"]
    assert [200.0, 230.0] in kw["params"]["exclude_ranges"] and [10.0, 40.0] in kw["params"]["exclude_ranges"]
    assert "billing" not in kw["params"]                     # the debit itself marks a paid job


def test_failed_more_does_not_use_up_the_free_one(world):
    first = mc.create_more(USER, "root", "t1")
    world["jobs"][first["job_id"]]["status"] = "failed"
    again = mc.create_more(USER, "root", "t2")
    assert again["billing"] == "free" and again["more_index"] == 1


def test_no_plan_left_is_402(world, monkeypatch):
    mc.create_more(USER, "root", "t1")

    def denied(*a, **k):
        raise HTTPException(status_code=402, detail={"code": "PLAN_LIMIT_REACHED"})
    monkeypatch.setattr(world["api"], "_resolve_entitlement", denied)
    with pytest.raises(HTTPException) as e:
        mc.create_more(USER, "root", "t2")
    assert e.value.status_code == 402


def test_only_owner_only_completed_only_clip_modes(world):
    with pytest.raises(HTTPException) as e:
        mc.create_more({"id": OTHER}, "root", "t")
    assert e.value.status_code == 404
    world["jobs"]["run"] = _job("run", status="running")
    with pytest.raises(HTTPException) as e:
        mc.create_more(USER, "run", "t")
    assert e.value.status_code == 409
    world["jobs"]["beep"] = _job("beep", mode="beep")
    with pytest.raises(HTTPException) as e:
        mc.create_more(USER, "beep", "t")
    assert e.value.status_code == 400
    world["jobs"]["tr"] = _job("tr", params={"clipType": "trailer"})
    with pytest.raises(HTTPException) as e:
        mc.create_more(USER, "tr", "t")
    assert e.value.status_code == 400


def test_no_history_and_gone_source(world, monkeypatch):
    world["segs"]["root"] = []
    with pytest.raises(HTTPException) as e:
        mc.create_more(USER, "root", "t")
    assert e.value.status_code == 409 and e.value.detail["code"] == "no_history"
    world["segs"]["root"] = [(1.0, 20.0)]
    from scripts import prod_s3_storage
    class _Gone:
        def head_object(self, Bucket, Key):
            err = Exception("404")
            err.response = {"Error": {"Code": "404"}}
            raise err
    monkeypatch.setattr(mc, "_fast_s3", lambda: _Gone())
    with pytest.raises(HTTPException) as e:
        mc.create_more(USER, "root", "t")
    assert e.value.status_code == 410
    world["jobs"]["root"]["params"]["source_fetch"] = {"url": "https://youtu.be/x", "prefetched": True,
                                                       "prefetched_relay": "mac", "max_source_sec": 600}
    mc.create_more(USER, "root", "t")
    sf = world["created"][-1]["params"]["source_fetch"]
    assert sf == {"url": "https://youtu.be/x", "max_source_sec": 600}       # downloaded again by the worker


def test_words_reused_only_for_the_same_source(world):
    world["jobs"]["root"]["word_timestamps_s3_key"] = None
    mc.create_more(USER, "root", "t")
    assert "asr_words_s3_key" not in world["created"][-1]["params"]


def test_param_guard_strips_more_keys_from_clients():
    dirty = {"exclude_ranges": [[0, 1]], "parent_job_id": "x", "more_root_job_id": "x", "more_index": 9,
             "asr_words_s3_key": "users/a/jobs/b/x.json", "more_billing": "free", "clipType": "viral"}
    assert param_guard.strip_internal(dirty) == {"clipType": "viral"}


def test_annotate_marks_price_and_few_notice(monkeypatch):
    monkeypatch.setattr(mc, "summaries", lambda uid: {"root": {"live": 1}})
    jobs = [_job("root"), _job("c1", params={"more_root_job_id": "root", "parent_job_id": "root", "more_index": 1},
                               clips=2), _job("other")]
    out = {j["id"]: j["more"] for j in mc.annotate(jobs, U)}
    assert out["root"]["free"] is False and out["root"]["units"] == 1 and out["root"]["next_index"] == 2
    assert out["c1"]["index"] == 1 and out["c1"]["notice"] == mc.FEW_MESSAGE
    assert out["other"]["free"] is True and out["other"]["units"] == 0 and "notice" not in out["other"]
    monkeypatch.setenv("SONYA_MORE_CLIPS_FREE", "0")
    assert mc.annotate([_job("other")], U)[0]["more"]["free"] is False
    monkeypatch.setenv("SONYA_MORE_CLIPS", "off")
    assert "more" not in mc.annotate([_job("other")], U)[0]


def test_http_endpoints(world, monkeypatch):
    from fastapi.testclient import TestClient
    from scripts.prod_generation_api import app
    from scripts.security import get_current_user, verify_browser_origin
    app.dependency_overrides[get_current_user] = lambda: USER
    app.dependency_overrides[verify_browser_origin] = lambda: None
    try:
        with TestClient(app, base_url="https://testserver") as c:
            r = c.get("/api/generation/jobs/root/more")
            assert r.status_code == 200 and r.json()["free"] is True and r.json()["available"] is True
            r = c.post("/api/generation/jobs/root/more", headers={"Idempotency-Key": "more-root-1"})
            assert r.status_code == 202, r.text
            assert r.json()["billing"] == "free" and world["created"][-1]["idempotency_key"] == "more-root-1"
            monkeypatch.setenv("SONYA_MORE_CLIPS", "off")
            assert c.post("/api/generation/jobs/root/more").status_code == 404
    finally:
        app.dependency_overrides.clear()


def test_worker_complete_stores_only_own_words_key(monkeypatch):
    from scripts import prod_generation_api as api
    from scripts import prod_job_store
    log = []
    monkeypatch.setattr(prod_job_store, "_get_conn", lambda: _Conn(log))
    api._store_words_key({"id": "j", "user_id": U}, f"users/{U}/jobs/j/virality/debug/asr_words.json")
    api._store_words_key({"id": "j", "user_id": U}, f"users/{OTHER}/jobs/j/virality/debug/asr_words.json")
    api._store_words_key({"id": "j", "user_id": U}, f"users/{U}/jobs/../x.json")
    api._store_words_key({"id": "j", "user_id": U}, None)
    assert len([s for s, _ in log if "word_timestamps_s3_key" in s]) == 1


def test_segments_only_delivered_clips(monkeypatch):
    """2026-12-01 live: 10 rendered, 5 uploaded (S3 SlowDown) -> only the 5 delivered are «already made»."""
    import io
    import json as _json
    from scripts import prod_job_store, prod_s3_storage
    segs = {"segments": [{"start": 10 * i, "end": 10 * i + 8, "file": "viral_clip_%02d.mp4" % i} for i in range(1, 5)]
            + [{"start": 90, "end": 99, "file": None}]}
    files = [{"s3_key": "users/u/jobs/j/virality/selected_segments.json", "file_type": "enrichment_json"},
             {"s3_key": "users/u/jobs/j/virality/viral_clip_02.mp4", "file_type": "output"},
             {"s3_key": "users/u/jobs/j/virality/viral_clip_03.mp4", "file_type": "output"},
             {"s3_key": "users/u/jobs/j/virality/viral_clip_04_preview.mp4", "file_type": "preview"}]
    body = _json.dumps(segs).encode()

    class C:
        def get_object(self, Bucket, Key):
            return {"ContentLength": len(body), "Body": io.BytesIO(body)}
    monkeypatch.setattr(prod_job_store, "list_job_files", lambda jid: files)
    monkeypatch.setattr(mc, "_fast_s3", lambda: C())
    monkeypatch.setattr(prod_s3_storage, "_bucket", lambda: "b")
    assert mc._segments_of("j") == [(20.0, 28.0), (30.0, 38.0)]
    files[:] = files[:1]                       # no output rows known -> every rendered clip counts
    assert len(mc._segments_of("j")) == 4


def test_failed_child_ranges_are_not_inherited(monkeypatch):
    monkeypatch.setattr(mc, "_segments_of", lambda jid: [(10.0, 20.0)] if jid == "root" else [])
    fam = [{"id": "root", "status": "completed", "params": {}},
           {"id": "k1", "status": "failed", "params": {"exclude_ranges": [[30, 40], [50, 60]]}},
           {"id": "k2", "status": "completed", "params": {"exclude_ranges": [[70, 80]]}}]
    assert mc.delivered_ranges(fam) == [[10.0, 20.0], [70.0, 80.0]]


def test_unreadable_history_refuses_instead_of_repeating(world, monkeypatch):
    """2026-12-01 live: S3 SlowDown hid «Ещё клипы #1» -> #2 would repeat it. Now: 503, nothing created / debited."""
    def boom(jid):
        raise RuntimeError("SlowDown")
    monkeypatch.setattr(mc, "_segments_of", boom)
    with pytest.raises(HTTPException) as e:
        mc.create_more(USER, "root", "t")
    assert e.value.status_code == 503 and e.value.detail["code"] == "storage_busy"
    assert not world["created"]


def test_claim_gives_more_jobs_only_to_workers_with_the_feature(monkeypatch):
    from fastapi.testclient import TestClient
    from scripts import prod_generation_api as api
    seen = []
    monkeypatch.setattr(api, "claim_next_pending_job", lambda worker_id, modes=None, skip_more=False: seen.append(skip_more))
    app = api.app
    app.dependency_overrides[api.verify_worker_secret] = lambda: None
    try:
        c = TestClient(app)
        assert c.post("/api/worker/claim", json={"worker_id": "w", "modes": ["virality"]}).json() == {"job": None}
        c.post("/api/worker/claim", json={"worker_id": "w", "modes": ["virality"], "features": ["more_clips"]})
    finally:
        app.dependency_overrides.clear()
    assert seen == [True, False]          # with the feature: the old call (no skip_more)


def test_claim_sql_filters_more_jobs(monkeypatch):
    from scripts import prod_job_store as st
    sql = []

    class Cur:
        def execute(self, q, a=None):
            sql.append((q, a))

        def fetchone(self):
            return None

        def __enter__(self):
            return self

        def __exit__(self, *e):
            return False

    class Conn(Cur):
        def cursor(self):
            return Cur()

        def close(self):
            pass
    monkeypatch.setattr(st, "_get_conn", lambda: Conn())
    monkeypatch.setattr(st, "dedicated_enabled", lambda: False)
    st.claim_next_pending_job("w", ["virality"], skip_more=True)
    st.claim_next_pending_job("w", ["virality"])
    assert "more_root_job_id" in sql[0][0] and "more_root_job_id" not in sql[1][0]
    monkeypatch.setattr(st, "dedicated_enabled", lambda: True)
    st.claim_next_pending_job("w", ["virality"], skip_more=True)
    assert sql[-1][1]["skip_more"] is True and "more_root_job_id" in sql[-1][0]
