"""Buyer 086bd757 (2026-12-04): a «just chatting» stream start got the game+webcam template — a huge blurred face.
Scene detection (talking head), blur guards, weak-moment gate, zero-clip failure."""
from pathlib import Path

import pytest

from modes.streamer import runner
from scripts.shared.crop import stream_layout as sl
from scripts.shared.crop import stream_templates as st

W, H = 1920, 1080


def _an(face, n=20, score=0.92, jitter=0):
    return {"samples": [{"t": i, "faces": [[face[0] + (jitter if i % 2 else -jitter), face[1], face[2], face[3], score]]}
                        for i in range(n)]}


def test_full_screen_camera_is_a_talking_head():
    th = sl.talking_head(_an([970, 362, 335, 415]), None, W, H)          # the buyer's frame: 17 % face, centre
    assert th and th["why"] == "no_webcam_rect"


def test_small_facecam_on_a_game_is_not():
    assert sl.talking_head(_an([270, 113, 49, 60]), {"rect": [0, 0, 484, 274]}, W, H) is None
    assert sl.talking_head(_an([1700, 800, 120, 150]), None, W, H) is None      # 6 % face, corner, no border


def test_big_closeup_webcam_over_a_game_keeps_the_game():
    assert sl.talking_head(_an([150, 80, 220, 260]), {"rect": [0, 0, 640, 420]}, W, H) is None


def test_painted_faces_and_jumping_faces_are_not_a_camera():
    assert sl.talking_head(_an([900, 300, 400, 450], score=0.7), None, W, H) is None    # game art poster
    assert sl.talking_head(_an([900, 300, 300, 400], jitter=400), None, W, H) is None    # cut-scene faces


def test_face_outside_the_job_webcam_rect_is_a_talking_head():
    th = sl.talking_head(_an([970, 362, 335, 415]), {"rect": [0, 0, 484, 274], "by": "job"}, W, H)
    assert th and th["why"] == "face_outside_webcam_rect"


def test_rect_that_is_the_whole_frame_is_a_talking_head():
    th = sl.talking_head(_an([970, 362, 335, 415]), {"rect": [0, 0, 1920, 1080]}, W, H)
    assert th and th["why"] == "webcam_rect_is_frame"


def test_mask_share_of_template_4_in_the_buyer_case():
    # what 4134230 rendered for 086bd757: game = the whole frame, «webcam» mask = the face window in the middle
    track = {"layout": "game", "game": [0, 0, 1920, 1080], "game_masks": [[852, 360, 568, 494]],
             "tpl": {"kind": "corner"}}
    assert st.visible_mask_share(track) > st.MAX_MASK_SHARE
    t1 = dict(track, tpl=None)
    assert st.visible_mask_share(t1) > 0.1


def test_mask_share_of_a_corner_webcam_is_small():
    track = {"layout": "game", "game": [0, 0, 1920, 1080], "game_masks": [[0, 0, 488, 278]], "tpl": {"kind": "corner"}}
    assert st.visible_mask_share(track) == 0.0
    assert st.visible_mask_share(dict(track, tpl=None)) < st.MAX_MASK_SHARE


def test_cam_never_upscaled_more_than_1_5():
    crop, size = sl.cam_fit([0, 0, 300, 170], 150, 900)
    assert size[0] / crop[2] <= 1.5 + 1e-6


@pytest.mark.parametrize("seg,weak", [
    ({"tier": 2, "score": -2.653, "selection_reason": "fallback: relaxed phrase rules"}, True),
    ({"tier": 2, "score": -0.9, "selection_reason": "fallback: relaxed phrase rules"}, False),
    ({"tier": 3, "score": -3.0, "selection_reason": "fallback: energy peak at 40s, phrase-snapped"}, True),
    ({"tier": 3, "score": -3.0, "selection_reason": "fallback: energy peak at 40s (no speech)"}, False),
    ({"tier": 1, "score": -4.0, "selection_reason": "fallback: below the strong bar"}, False),
    ({"tier": 0, "score": 0.2}, False),
])
def test_weak_gate(seg, weak):
    assert runner.is_weak(seg) is weak


def test_drop_weak_keeps_the_strong_and_says_why():
    sel, warn = {}, []
    segs = [{"start_sec": 10.0, "score": 1.2, "tier": 0},
            {"start_sec": 41.3, "score": -2.65, "tier": 2, "selection_reason": "fallback: relaxed phrase rules"}]
    out = runner._drop_weak(segs, sel, warn)
    assert [s["start_sec"] for s in out] == [10.0]
    assert sel["notice"] == runner.WEAK_NOTICE and len(sel["weak_dropped"]) == 1
    assert warn and warn[0].startswith("weak_moments_dropped")


def test_weak_moments_error_carries_code_and_message():
    e = runner.WeakMoments("1 weak")
    assert e.code == "WEAK_MOMENTS" and "не списана" in e.message


def test_worker_clip_file_detection():
    from scripts import gpu_worker as gw
    assert gw._is_clip_file(Path("stream_clip_01.mp4"))
    assert not gw._is_clip_file(Path("stream_clip_01_preview.mp4"))
    assert not gw._is_clip_file(Path("stream_clip_01_poster.jpg"))
    assert not gw._is_clip_file(Path("selected_segments.json"))
    assert gw._is_clip_file(Path("image_01.png"))


def test_cutscene_face_with_a_facecam_in_the_corner_is_the_game():
    an = {"samples": [{"t": i, "faces": [[850, 200, 460, 630, 0.91], [225, 114, 40, 49, 0.71]]} for i in range(20)]}
    assert sl.talking_head(an, None, W, H) is None
    assert sl.talking_head(an, {"rect": [0, 0, 484, 274], "by": "job"}, W, H) is None
