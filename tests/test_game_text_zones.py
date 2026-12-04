"""2026-12-04: full-screen game templates — our subtitles move above the game's own subtitles."""
from scripts.shared.crop.smart_crop_adapter import text_zones
from scripts.shared.subtitles import Cue, placement
from scripts.shared.subtitles import SubtitleStyle


def _track(kind="corner", masks=()):
    return {"layout": "game", "game": [0, 0, 1920, 1080], "game_masks": list(masks), "tpl": {"kind": kind}, "seam_y": 1500}


def _an(*boxes, t=1.0, key="captions"):
    return {"text": [{"t": t, "boxes": [], "captions": []} | {key: list(boxes)}]}


def test_game_subtitle_in_view_becomes_a_zone():
    z = text_zones(_an([700, 800, 500, 40]), _track())
    assert len(z) == 1 and abs(z[0][2] - 800 * 1920 / 1080) < 2 and z[0][0] == 0.5


def test_hud_at_top_sides_and_masks_ignored():
    assert text_zones(_an([800, 40, 300, 30], key="boxes"), _track()) == []        # upper half: HUD / objective
    assert text_zones(_an([1500, 900, 300, 30]), _track()) == []                   # cropped away at the side
    assert text_zones(_an([700, 800, 500, 40]), _track(masks=[[600, 700, 800, 300]])) == []


def test_templates_1_3_5_and_no_analysis():
    assert text_zones(_an([700, 800, 500, 40]), _track(kind="framed")) == []
    assert text_zones(None, _track()) == []


def test_cue_moves_above_a_tall_game_subtitle():
    st = SubtitleStyle()
    c = Cue(start=0.6, end=1.4, lines=["СМОТРИТЕ, ОБОБРАТЬ", "МОЖНО КАЖДОГО"], words=4)
    centered = [[0.0, 5.0, 1500]]
    zones = text_zones(_an([660, 790, 600, 40], [660, 930, 600, 40]), _track())
    tag = placement(c, st, (1080, 1920), centered, zones)
    y = int(tag.split(",")[1].rstrip(")}"))
    assert y <= zones[0][2] - 30
