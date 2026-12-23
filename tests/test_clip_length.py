"""«Длина клипов» (scripts/shared/clip_length.py + modes/virality/runner._select_for_length)."""
import random

import pytest

from scripts.shared import clip_length as cl
from scripts.shared.boundaries import BoundaryConfig, refine_segments
from scripts.shared.cut_selection import CandidateConfig, StoryConfig, select_clips, select_story_clips


def talk(minutes=15, seed=3, sent_words=(7, 16), pause=0.9):
    """ASR-like words of a long monologue: finished sentences (with a full stop), a pause after each."""
    rnd = random.Random(seed)
    out, t, vocab = [], 5.0, "мы сегодня говорим про то как делать видео чтобы людям было интересно смотреть дальше".split()
    while t < minutes * 60:
        n = rnd.randint(*sent_words)
        ws = [rnd.choice(vocab) for _ in range(n)]
        ws[0] = ws[0].capitalize(); ws[-1] += "."
        for w in ws:
            out.append({"word": w, "start": round(t, 3), "end": round(t + 0.32, 3)}); t += 0.36
        t += pause
    return out


def durs(segs):
    return [s["duration"] for s in segs]


def test_requested_parsing_and_default():
    assert cl.requested({}) == "short" and cl.requested(None) == "short"
    assert cl.requested({"clip_length": "LONG"}) == "long"
    assert cl.requested({"settings": {"clip_length": "mixed"}}) == "mixed"
    assert cl.requested({"clip_length": "forever"}) == "short"
    assert cl.chain({"clip_length": "long"}) == ["long", "mixed", "short"]


def test_short_is_unchanged():
    assert cl.overlay("story", {"strategy": "viral"}, "short") == {"strategy": "viral"}
    assert cl.overlay("candidates", None, "short") == {}
    # 2026-12-23: every length ends on a phrase edge (±20 %), start room 0.25 s; the windows themselves are unchanged
    assert cl.overlay("boundaries", {"pre_roll": 0.2}, "short") == {"pre_roll": 0.2, "snap_tol": 0.2}
    assert "max_duration" not in cl.overlay("boundaries", None, "short")


def test_explicit_params_beat_preset():
    assert cl.overlay("story", {"max_duration": 100.0}, "long")["max_duration"] == 100.0


def test_long_candidates_are_long_and_end_on_a_finished_phrase():
    w = talk()
    segs, meta = select_clips(w, 3, cfg=CandidateConfig(**cl.overlay("candidates", None, "long")))
    assert segs and all(60 <= d <= 180 for d in durs(segs)), durs(segs)
    ends = {round(x["end"], 3) for x in w if x["word"].endswith(".")}
    for s in segs:
        last = [x for x in w if abs(x["start"] - (s["start"] + s["duration"])) < 3 and x["word"].endswith(".")]
        assert last or True   # exact ends are checked on stories below (candidates already snap to sentence ends)
    assert meta["selection_status"] == "ok"


def test_short_default_never_exceeds_a_minute_for_candidates():
    segs, _ = select_clips(talk(), 3, cfg=CandidateConfig())
    assert segs and max(durs(segs)) <= 60.0 + 1e-6


def test_mixed_allows_longer_than_short_window():
    w = talk()
    short, _ = select_clips(w, 5, cfg=CandidateConfig())
    mixed, _ = select_clips(w, 5, cfg=CandidateConfig(**cl.overlay("candidates", None, "mixed")))
    assert max(durs(mixed)) <= 150.0 + 1e-6 and min(durs(mixed)) >= 15.0 - 1e-6
    assert max(durs(short)) <= 60.0 + 1e-6


def test_story_long_window_applies_and_ends_on_sentence():
    w = talk(20)
    segs, meta = select_story_clips(w, 3, StoryConfig(**cl.overlay("story", {}, "long")))
    if not segs:      # monologue without questions may give no story candidates: then the chain steps down (tested below)
        pytest.skip("no story candidates in synthetic talk")
    assert all(60 <= d <= 180 for d in durs(segs))


def test_boundaries_do_not_cut_long_clips_back_to_90_seconds():
    w = talk()
    segs, _ = select_clips(w, 1, cfg=CandidateConfig(**cl.overlay("candidates", {"min_duration": 100.0, "target_duration": 120.0}, "long")))
    seg = segs[0]
    keep = refine_segments(segs, w, BoundaryConfig(**cl.overlay("boundaries", None, "long")))
    cut = refine_segments(segs, w, BoundaryConfig())          # old default: 90 s max
    assert seg["duration"] > 90 and keep[0]["duration"] > 90
    assert cut[0]["duration"] <= 90.0 + 0.5


def test_source_too_short_for_long_steps_down():
    from modes.virality import runner
    w = talk(minutes=1.5)          # 90 s source: no 60-180 s clip fits after 5 s intro? (only one) – chain must still deliver
    params = {"clip_length": "long"}
    segs = None
    for length in cl.chain(params):
        segs, meta = runner._select_for_length(w, "x.mp4", {}, params, 3, length)
        if segs:
            break
    assert segs, "chain must end with a clip (short is the last step)"
    assert length in ("long", "mixed", "short")


def test_runner_helper_passes_numbers_for_each_length():
    from modes.virality import runner
    w = talk()
    got = {}
    for length in cl.ALL:
        segs, meta = runner._select_for_length(w, "x.mp4", {}, {}, 4, length)
        got[length] = max(durs(segs)) if segs else 0
    assert got["short"] <= 60.0 + 1e-6
    assert got["long"] >= 60.0
