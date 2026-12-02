"""«Ещё клипы» (2026-12-01): new clips from the same video, never the moments already delivered."""
import json
from pathlib import Path

import pytest

from scripts.shared import asr_cache, more_clips
from scripts.shared.cut_selection import StoryConfig, select_story_clips
from tests.test_cut_story_v3 import ANSWER, words_from


# ── the overlap rule ──────────────────────────────────────────────────────────────────────────────────────────────

def test_ranges_are_parsed_defensively():
    p = {"exclude_ranges": [[10, 20], ["30", "45.5"], [5, 5], [7, 3], "x", [None, 1], [1], {"a": 1}, [-5, 2]]}
    assert more_clips.exclude_ranges(p) == [(10.0, 20.0), (30.0, 45.5)]
    assert more_clips.exclude_ranges({"exclude_ranges": "10-20"}) == []
    assert more_clips.exclude_ranges(None) == []
    assert len(more_clips.exclude_ranges({"exclude_ranges": [[i, i + 1] for i in range(1000)]})) == more_clips.MAX_RANGES


def test_more_than_30_percent_overlap_is_old_less_is_new():
    old = [(100.0, 140.0)]
    assert not more_clips.excluded(130.0, 170.0, old)       # 10 s of a 40 s clip = 25 %
    assert more_clips.excluded(126.0, 166.0, old)           # 14 s = 35 %
    assert more_clips.excluded(90.0, 190.0, old)            # swallows the old clip whole (vs the shorter one)
    assert more_clips.excluded(110.0, 120.0, old)           # inside it
    assert not more_clips.excluded(140.0, 180.0, old)       # touching is not overlapping
    assert not more_clips.excluded(0.0, 50.0, [])


def test_filter_keeps_order_and_counts_dropped():
    segs = [{"start": 0, "duration": 30}, {"start_sec": 100, "duration_sec": 30}, {"start": 200, "end": 230}]
    keep, dropped = more_clips.filter_new(segs, [(95.0, 135.0)])
    assert keep == [segs[0], segs[2]] and dropped == 1


def test_few_notice_only_for_more_jobs():
    more = {"parent_job_id": "p", "exclude_ranges": [[1, 2]]}
    assert more_clips.few_notice(2, more) == more_clips.FEW_MESSAGE
    assert more_clips.few_notice(3, more) is None
    assert more_clips.few_notice(1, {}) is None
    assert "попробуйте другой режим" in more_clips.FEW_MESSAGE


# ── virality / hooks / storytelling selection ───────────────────────────────────────────────────────────────────────

def _three_stories():
    qa = ["Скажи честно как ты оказался в Америке?"] + [s + "." for s in ANSWER.split(". ") if s.strip()]
    return (words_from(qa, t0=200.0, rate=0.5) + words_from(qa, t0=400.0, rate=0.5)
            + words_from(qa, t0=600.0, rate=0.5) + words_from(["Конец."], t0=900.0))


def test_story_selection_gives_the_next_moments_and_then_nothing():
    raw = _three_stories()
    first, _ = select_story_clips(raw, 1)
    a = first[0]["start"]
    excl = [[a, a + first[0]["duration"]]]
    again, _ = select_story_clips(raw, 3, StoryConfig(exclude=excl, fresh_only=True))
    assert again and all(not more_clips.excluded(s["start"], s["start"] + s["duration"], [tuple(excl[0])])
                         for s in again)
    every = [[s["start"], s["start"] + s["duration"]] for s in select_story_clips(raw, 10)[0]]
    none, meta = select_story_clips(raw, 3, StoryConfig(exclude=every, fresh_only=True))
    assert none == [] or all(not more_clips.excluded(s["start"], s["start"] + s["duration"],
                                                     [tuple(e) for e in every]) for s in none)


def test_fresh_only_skips_the_short_fill():
    raw = _three_stories()
    every = [[s["start"], s["start"] + s["duration"]] for s in select_story_clips(raw, 10)[0]]
    _, plain = select_story_clips(raw, 8, StoryConfig(exclude=every))
    _, fresh = select_story_clips(raw, 8, StoryConfig(exclude=every, fresh_only=True))
    assert "short_fill" not in fresh
    assert "short_fill" in plain or plain.get("selection_status") != "ok"


def test_virality_runner_raises_no_new_moments(monkeypatch, tmp_path):
    from modes.virality import runner
    raw = _three_stories()
    every = [[s["start"], s["start"] + s["duration"]] for s in select_story_clips(raw, 10)[0]]
    span = [[0.0, 2000.0]]
    params = {"selection": "story", "crop": {"mode": "tracked"}, "max_clips": 3, "story": {"strategy": "qa"},
              "parent_job_id": "p1", "exclude_ranges": span}
    monkeypatch.setattr(runner, "_compose", lambda *a, **k: ["x.mp4"])
    with pytest.raises(more_clips.NoNewMoments):
        runner._select_and_compose("in.mp4", {"word_timestamps": raw}, dict(params), tmp_path)
    params["exclude_ranges"] = every[:1]
    clips, sel = runner._select_and_compose("in.mp4", {"word_timestamps": raw}, dict(params), tmp_path)
    assert clips == ["x.mp4"] and sel["more"]["parent_job_id"] == "p1"


def test_storytelling_local_path_respects_exclude():
    from scripts.shared import story_mode as sm
    qa = ["Скажи честно как ты оказался в Америке?"] + [s + "." for s in (ANSWER * 3).split(". ") if s.strip()]
    raw = (words_from(qa, t0=200.0, rate=0.5) + words_from(qa, t0=400.0, rate=0.5)
           + words_from(qa, t0=600.0, rate=0.5) + words_from(["Конец."], t0=900.0))
    segs, _ = sm.select_stories(raw, 3, use_llm=False)
    assert segs
    excl = [(float(s["start"]), float(s["end"])) for s in segs]
    again, meta = sm.select_stories(raw, 3, use_llm=False, exclude=excl)
    assert all(not more_clips.excluded(float(s["start"]), float(s["end"]), excl) for s in again)


def test_storytelling_llm_path_drops_old_and_split_partners():
    from scripts.shared import story_mode as sm
    a = {"start": 10.0, "end": 50.0, "editor_score": 90, "story": {"series": "split-1"}}
    b = {"start": 60.0, "end": 100.0, "editor_score": 90, "story": {"series": "split-1"}}
    c = {"start": 200.0, "end": 240.0, "editor_score": 90, "story": {"series": ""}}
    kept, dropped = more_clips.filter_new([a, b, c], [(10.0, 50.0)])
    assert dropped == 1 and a not in kept


# ── educational ─────────────────────────────────────────────────────────────────────────────────────────────────────

def test_educational_selection_respects_exclude():
    from modes.educational import selection as sl
    sents = ["Сегодня мы разберём как работает память компьютера и почему она важна."] * 4 + \
            ["Итак главный вывод простой память нужна чтобы хранить данные."]
    raw = words_from(sents * 6, t0=40.0, rate=0.45)
    segs, _ = sl.select_lesson_clips(raw, sl.EduConfig(max_clips=3))
    assert segs
    excl = [(float(s["start"]), float(s["start"]) + float(s["duration"])) for s in segs]
    again, meta = sl.select_lesson_clips(raw, sl.EduConfig(max_clips=3, exclude=excl, fresh_only=True))
    assert meta.get("more_dropped", 0) >= 1
    assert all(not more_clips.excluded(s["start"], s["start"] + s["duration"], excl) for s in again)


# ── streamer ────────────────────────────────────────────────────────────────────────────────────────────────────────

def _fake_streamer(monkeypatch, segments):
    from modes.streamer import runner
    monkeypatch.setattr(runner, "analyze", lambda *a, **k: {"segments": [dict(s) for s in segments],
                                                            "crop_hints": {}, "warnings": [], "selection": {}})
    made = []

    def compose(src, out, seg, crop_hints=None):
        made.append(seg["start_sec"])
        Path(out).write_bytes(b"x")
        return out
    monkeypatch.setattr(runner, "compose_one", compose)
    monkeypatch.setattr(runner, "_unify_layouts", lambda *a, **k: None)
    return runner, made


def test_streamer_skips_delivered_moments(monkeypatch, tmp_path):
    segs = [{"start_sec": float(t), "duration_sec": 30.0} for t in (0, 100, 200, 300)]
    runner, made = _fake_streamer(monkeypatch, segs)
    res = runner.run("in.mp4", str(tmp_path), {"max_clips": 3, "parent_job_id": "p", "exclude_ranges": [[95, 135]]})
    assert made and 100.0 not in made and len(res["clips"]) == 3
    assert res["selection"]["more"]["dropped_as_old"] == 1


def test_streamer_all_delivered_is_no_new_moments(monkeypatch, tmp_path):
    runner, _ = _fake_streamer(monkeypatch, [{"start_sec": 0.0, "duration_sec": 30.0}])
    with pytest.raises(more_clips.NoNewMoments):
        runner.run("in.mp4", str(tmp_path), {"parent_job_id": "p", "exclude_ranges": [[0, 30]]})


# ── ASR reuse ───────────────────────────────────────────────────────────────────────────────────────────────────────

def test_asr_cache_roundtrip(tmp_path, monkeypatch):
    monkeypatch.delenv("SONYA_ASR_REUSE", raising=False)
    asr_cache.begin("job1", "u1", "virality", tmp_path)
    asr_cache.remember([{"word": "Привет", "start": 0.0, "end": 0.4}], "ru", "gigaam")
    sent = {}
    key = asr_cache.finish(lambda p, k, content_type=None: sent.update({k: Path(p).read_text()}),
                           lambda u, j, m, f: f"users/{u}/jobs/{j}/{m}/debug/{f}")
    assert key == "users/u1/jobs/job1/virality/debug/asr_words.json"
    assert json.loads(sent[key])["words"][0]["word"] == "Привет"

    child = tmp_path / "child"
    child.mkdir()
    asr_cache.begin("job2", "u1", "virality", child)

    def download(k, dest):
        Path(dest).write_text(sent[k], encoding="utf-8")
    path = asr_cache.load_for_job({"asr_words_s3_key": key}, download)
    assert path and json.loads(Path(path).read_text())["language"] == "ru"
    assert asr_cache.finish(lambda *a, **k: None, lambda *a: "x") == key        # the child reports the same words
    asr_cache.reset()


def test_asr_cache_refuses_foreign_keys_and_survives_errors(tmp_path, monkeypatch):
    asr_cache.begin("job2", "u1", "virality", tmp_path)
    assert asr_cache.load_for_job({"asr_words_s3_key": "users/u2/jobs/x/virality/debug/asr_words.json"},
                                  lambda *a: None) is None
    assert asr_cache.load_for_job({"asr_words_s3_key": "users/u1/jobs/../../etc/asr.json"}, lambda *a: None) is None
    assert not asr_cache.key_allowed("worker-v2/models/x.json", "u1")

    def broken(k, dest):
        raise OSError("s3 down")
    assert asr_cache.load_for_job({"asr_words_s3_key": "users/u1/jobs/a/virality/debug/asr_words.json"}, broken) is None
    monkeypatch.setenv("SONYA_ASR_REUSE", "off")
    asr_cache.remember([{"word": "a", "start": 0, "end": 1}])
    assert asr_cache.finish(lambda *a, **k: None, lambda *a: "k") is None
    asr_cache.reset()


def test_enhancer_uses_the_cached_words_and_language(tmp_path, monkeypatch):
    from scripts.shared.enhancers import sonya_enhancer as se
    f = tmp_path / "w.json"
    f.write_text(json.dumps({"language": "en", "words": [{"word": "Hi", "start": 0, "end": 1}]}))

    def no_asr(*a, **k):
        raise AssertionError("ASR must not run")
    monkeypatch.setattr("scripts.shared.asr.transcribe", no_asr)
    res = se.enrich_video_for_mode(input_video_path=str(tmp_path / "in.mp4"), output_dir=str(tmp_path), mode="virality",
                                   params={"word_timestamps_path": str(f), "crop": {"mode": "tracked"}})
    assert res["word_timestamps"][0]["word"] == "Hi" and res["asr_language"] == "en"


def test_worker_reports_the_words_key_only_when_present(monkeypatch):
    from scripts import gpu_worker
    sent = []
    client = gpu_worker._BackendAPIClient.__new__(gpu_worker._BackendAPIClient)
    monkeypatch.setattr(client, "_post_durable", lambda path, body: sent.append((path, body)), raising=False)
    client.complete_job("j", "k", 3, 10, [])
    client.complete_job("j", "k", 3, 10, [], word_timestamps_s3_key="users/u/jobs/j/virality/debug/asr_words.json")
    assert "word_timestamps_s3_key" not in sent[0][1]
    assert sent[1][1]["word_timestamps_s3_key"].endswith("asr_words.json")


def test_claim_announces_more_clips_feature(monkeypatch):
    """The API gives «Ещё клипы» jobs only to workers that announce it (an older release would repeat clips)."""
    from scripts import gpu_worker as gw
    sent = {}
    c = gw._BackendAPIClient.__new__(gw._BackendAPIClient)
    monkeypatch.setattr(c, "_post", lambda path, body: sent.update(path=path, body=body) or {"job": None}, raising=False)
    assert c.claim_job(None, "w1", ["virality"]) is None
    assert sent["path"] == "/api/worker/claim" and "more_clips" in sent["body"]["features"]
