"""«≈ N с»: the length is a target; the end is a phrase edge, words are never cut (2026-12-23).
Synthetic word timings only (no ASR, no ffmpeg)."""
import random

import pytest

from scripts.shared import clip_length as cl
from scripts.shared.boundaries import BoundaryConfig, normalize_words, refine_segments, cuts_inside_word, group_sentences


def talk(minutes=6, seed=1, pauses=True, sent=(6, 18), word=0.30, gap=0.06):
    """Words with a pause (0.35-1.1 s) after each sentence and a short one (0.4 s) in the middle of some."""
    rnd = random.Random(seed)
    out, t = [], 4.0
    vocab = "мы сегодня говорим про то как делать видео чтобы людям было интересно смотреть дальше и не скучать".split()
    while t < minutes * 60:
        n = rnd.randint(*sent)
        for k in range(n):
            w = rnd.choice(vocab)
            if k == 0:
                w = w.capitalize()
            if k == n - 1:
                w += rnd.choice([".", ".", "?", "!"])
            elif pauses and k == n // 2:
                w += ","
            d = word * rnd.uniform(0.7, 1.3)
            out.append({"word": w, "start": round(t, 3), "end": round(t + d, 3)})
            t += d + gap
            if pauses and k == n // 2 and rnd.random() < .5:
                t += 0.4
        t += rnd.uniform(0.35, 1.1) if pauses else 0.0
    return out


def run(words, start, dur, length):
    cfg = BoundaryConfig(**cl.overlay("boundaries", None, length))
    return refine_segments([{"start": start, "duration": dur}], words, cfg)[0]


def last_word(words, seg):
    end = seg["start"] + seg["duration"]
    cand = [w for w in words if w["end"] <= end + 1e-6]
    return cand[-1]


def edges_ok(words, seg):
    ws, _ = normalize_words(words)
    return not cuts_inside_word(seg["start"], seg["start"] + seg["duration"], ws)


@pytest.mark.parametrize("length", ["t30", "t60", "t90", "t120", "t180"])
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_fixed_target_in_tolerance_and_whole_words(length, seed):
    w = talk(minutes=9, seed=seed)
    t = cl.TARGETS[length]
    for start in (20.0, 61.3, 140.0, 222.2):
        seg = run(w, start, t * random.Random(int(start)).uniform(.7, 1.3), length)
        assert t * 0.75 - 0.5 <= seg["duration"] <= t * 1.25 + 0.5, (length, seg["duration"])
        assert edges_ok(w, seg), "a word is cut at an edge"


@pytest.mark.parametrize("length", ["t30", "t60", "t90"])
def test_last_phrase_is_whole_when_the_window_has_a_pause(length):
    w = talk(minutes=9, seed=5)
    t = cl.TARGETS[length]
    for start in (15.0, 80.0, 170.0, 300.0):
        seg = run(w, start, t, length)
        lw = last_word(w, seg)
        i = w.index(lw)
        gap_after = w[i + 1]["start"] - lw["end"]
        assert lw["word"][-1] in ".?!" or gap_after >= 0.3, (lw, gap_after)   # sentence or pause edge, not mid-phrase


def test_prefers_sentence_end_over_a_closer_plain_word():
    # start 10 s, target 30 s -> ideal end 40 s. Sentence ends at 10+66*.4+.3 = 36.7 s (pause after), plain words go on every 0.4 s
    w = [{"word": f"сл{i}", "start": 10 + i * 0.4, "end": 10 + i * 0.4 + 0.3} for i in range(120)]
    w[66]["word"] += "."
    for x in w[67:]:                                   # 0.8 s pause after the sentence, speech goes on
        x["start"] += 0.8; x["end"] += 0.8
    seg = run(w, 10.0, 30.0, "t30")
    assert last_word(w, seg)["word"].endswith("."), last_word(w, seg)
    assert abs(seg["duration"] - 30.0) <= 7.5 + 0.5


def test_no_pause_in_window_takes_nearest_word_edge_not_a_time_cut():
    # a speech without any pause or punctuation: all gaps 0.02 s
    w = [{"word": f"слово{i}", "start": round(i * 0.5, 3), "end": round(i * 0.5 + 0.48, 3)} for i in range(400)]
    seg = run(w, 0.0, 30.0, "t30")
    assert edges_ok(w, seg)
    assert abs(seg["duration"] - 30.0) <= 0.4 + 0.5 + 0.3      # nearest word edge to the target (plus rolls)
    assert seg["boundary_reasons"].count("end_on_word_edge_no_pause_in_window") == 1


def test_dangling_conjunction_is_not_chosen_when_a_real_edge_exists():
    w = [{"word": f"сл{i}", "start": i * 0.4, "end": i * 0.4 + 0.3} for i in range(120)]
    w[72]["word"] = "и"            # the word nearest to 30 s is a hanging «и»
    w[78]["word"] += "."
    seg = run(w, 0.0, 30.0, "t30")
    assert last_word(w, seg)["word"] != "и"


def test_start_is_on_a_word_edge_with_room_and_not_in_the_previous_word():
    w = talk(minutes=5, seed=9)
    for st in (30.0, 77.7, 130.05):
        seg = run(w, st, 30.0, "t30")
        prev = [x for x in w if x["end"] <= seg["start"] + 1e-6]
        nxt = [x for x in w if x["start"] >= seg["start"] - 1e-6]
        assert not any(x["start"] < seg["start"] < x["end"] for x in w)
        assert nxt[0]["start"] - seg["start"] <= cl.PRE_ROLL + 1e-6
        assert prev == [] or prev[-1]["end"] <= seg["start"] + 1e-6


def test_gigaam_late_starts_are_covered_by_the_start_room():
    """GigaAM word starts are ~160 ms late; the ASR step moves them back 150 ms. If a word still starts 150 ms later
    than it really sounds, the start room (0.25 s) keeps its first sound inside the clip."""
    w = [{"word": f"сл{i}", "start": 5 + i * 0.5 + 0.15, "end": 5 + i * 0.5 + 0.45} for i in range(80)]
    seg = run(w, 5.65, 20.0, "t30")        # first selected word really starts at 5.5 (reported 5.65)
    assert seg["start"] <= 5.5 + 1e-6


def test_end_of_speech_before_the_window_ends_with_the_last_word():
    w = talk(minutes=0.6, seed=2)            # ~36 s of speech
    seg = run(w, 5.0, 25.0, "t60")
    assert seg["start"] + seg["duration"] >= w[-1]["end"] - 1e-6       # takes the rest, ends on the last word
    assert edges_ok(w, seg)


@pytest.mark.parametrize("length", ["short", "mixed", "long"])
def test_auto_lengths_also_end_on_a_phrase_edge_within_20_percent(length):
    w = talk(minutes=9, seed=4)
    for start in (20.0, 100.0, 250.0):
        base = refine_segments([{"start": start, "duration": 40.0}], w, BoundaryConfig(pre_roll=cl.PRE_ROLL))[0]
        seg = run(w, start, 40.0, length)
        assert edges_ok(w, seg)
        lw = last_word(w, seg); i = w.index(lw)
        assert lw["word"][-1] in ".?!" or w[i + 1]["start"] - lw["end"] >= 0.3
        assert abs(seg["duration"] - base["duration"]) <= base["duration"] * 0.2 + 0.7


def test_snap_segments_for_streamer_and_educational_keeps_shape_and_cuts_no_word():
    w = talk(minutes=6, seed=7)
    segs = [{"start": 20.0, "duration": 33.0, "score": 2.0, "source": "x"}, {"start": 120.0, "duration": 61.0, "score": 1.0}]
    for params in ({}, {"clip_length": "t60"}):
        out = cl.snap_segments(segs, w, params)
        assert len(out) == 2 and out[0]["score"] == 2.0 and out[0]["source"] == "x"
        for o in out:
            assert edges_ok(w, o)
            lw = last_word(w, o); i = w.index(lw)
            assert lw["word"][-1] in ".?!" or w[i + 1]["start"] - lw["end"] >= 0.3
    assert 45 <= cl.snap_segments(segs, w, {"clip_length": "t60"})[0]["duration"] <= 75.5


def test_snap_segments_without_words_changes_nothing():
    segs = [{"start": 3.0, "duration": 30.0}]
    assert cl.snap_segments(segs, [], {}) == segs


def test_labels_always_have_the_approx_sign():
    assert cl.label("t30") == "≈ 30 с" and cl.label("t60") == "≈ 60 с"
    assert cl.label("t120") == "≈ 2 мин" and cl.label("t180") == "≈ 3 мин"
    assert all(cl.label(k).startswith("≈") for k in cl.ALL)


def test_fixed_chain_steps_down_and_unknown_is_short():
    assert cl.chain({"clip_length": "t30"}) == ["t30", "short"]
    assert cl.chain({"clip_length": "t120"}) == ["t120", "mixed", "short"]
    assert cl.requested({"clip_length": "t45"}) == "short"


@pytest.mark.parametrize("length", ["t30", "t60", "t90"])
def test_runner_selection_then_fit_on_a_long_monologue(length):
    from modes.virality import runner
    w = talk(minutes=12, seed=11)
    segs, _ = runner._select_for_length(w, "x.mp4", {}, {}, 4, length)
    assert segs, "selector must find clips for a fixed length on a 12 min talk"
    out = refine_segments(segs, w, BoundaryConfig(**cl.overlay("boundaries", None, length)))
    t = cl.TARGETS[length]
    for o in out:
        if o["boundary_status"] != "snapped":
            continue
        assert edges_ok(w, o)
        assert t * 0.7 <= o["duration"] <= t * 1.25 + 1.5, (length, o["duration"])
