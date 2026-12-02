"""«Ещё клипы» button in sonya-tg-deliver (2026-12-01)."""
import json

from scripts import more_clips_routes as mc
from scripts import tg_deliver as td


def _job(**kw):
    j = {"id": "11111111-2222-3333-4444-555555555555", "user_id": "u1", "mode": "virality", "status": "completed",
         "params": {"clipType": "virality"}, "s3_input_key": "users/u1/in.mp4"}
    j.update(kw)
    return j


def test_button_free_first(monkeypatch):
    monkeypatch.setattr(mc, "family", lambda u, r: [_job()])
    m = json.loads(td._more_markup(_job()))
    b = m["inline_keyboard"][0][0]
    assert b["callback_data"] == "more:11111111-2222-3333-4444-555555555555"
    assert "бесплатно" in b["text"]


def test_button_paid_after_one(monkeypatch):
    kid = _job(id="k1", params={"more_root_job_id": "11111111-2222-3333-4444-555555555555", "more_index": 1})
    monkeypatch.setattr(mc, "family", lambda u, r: [_job(), kid])
    assert "1 обработка" in json.loads(td._more_markup(_job()))["inline_keyboard"][0][0]["text"]


def test_no_button_for_bot_run_root_or_beep_or_error(monkeypatch):
    monkeypatch.setattr(mc, "family", lambda u, r: [])
    assert td._more_markup(_job(params={"frontend": "telegram_bot"})) is None
    assert td._more_markup(_job(mode="beep")) is None
    assert td._more_markup(_job(s3_input_key=None)) is None
    monkeypatch.setattr(mc, "family", lambda u, r: 1 / 0)
    assert td._more_markup(_job()) is None


def test_bot_run_child_gets_button(monkeypatch):
    monkeypatch.setattr(mc, "family", lambda u, r: [])
    j = _job(params={"frontend": "telegram_bot", "more_index": 1, "more_root_job_id": "r"})
    assert td._more_markup(j) is not None


def test_off_switch(monkeypatch):
    monkeypatch.setenv("SONYA_MORE_CLIPS", "off")
    assert td._more_markup(_job()) is None
