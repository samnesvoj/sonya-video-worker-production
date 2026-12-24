"""scripts/shared/ads_guard.py + the «general» profile of stream_ads (owner 2026-12-23: «Соня нарезает рекламу»)."""
from __future__ import annotations

import json

import pytest

from scripts.shared import ads_guard, stream_ads as sa

# ── real ad reads (ASR of published videos) and their shapes ──
ADS = {
    "promo_code": "Друзья, по промокоду СОНЯ дают скидку двадцать процентов на первый заказ в приложении.",
    "link_in_description": "Сканируйте QR-код или переходите по ссылке в описании и вводите мой код, чтобы получить "
                           "бонусы на старте.",
    "ggsel_premium": "Это доступно лишь с подпиской Ютуб Премиум. Оформить её удобно через маркетплейс GGSel, там "
                     "выгодные цены. Все ссылки оставили в описании.",
    "casino": "Регистрируйтесь в казино по моей ссылке, там фриспины и бонус на первый депозит.",
    "car": "Система безопасного выхода из авто и проекционный экран на лобовом стекле, панорамная крыша и "
           "аудиосистема премиум-класса. Мчим по ссылке в описании. Все подробности там!",
}
# ── ordinary speech: purchases, subscriptions, casino, even talk ABOUT advertising, without a call ──
TALK = {
    "purchase": "Я вчера купил новый телефон в магазине, заказал доставку, цена вышла сорок тысяч рублей. Сервис "
                "удобный, приложение у них быстрое, скидка была десять процентов, бонусы начислили на карту.",
    "subscriptions": "У меня сейчас подписка на Ютуб Премиум и ещё на пару сервисов. Я посчитал, в месяц это тысяча "
                     "рублей, и на маркетплейсе я тоже подписку оформил, потому что доставка бесплатная.",
    "casino_story": "Мой друг проиграл в казино всю зарплату, потом ставки на спорт, депозит за депозитом. Букмекеры "
                    "на этом и зарабатывают, это страшная история.",
    "business": "Наша платформа вышла на маркетплейсы, рекламный бюджет вырос, спонсоры пришли сами, интеграции "
                "подорожали. Мы считаем каждый процент и каждый рубль.",
    "about_ads": "Я спрашивал про рекламу Мирамистина. Мои рекламные кампании прошли в момент кризиса. Почти вся "
                 "реклама, это деньги. Я позвонил в МТС и говорю: напишите сценарий, где я буду хохотать в кадре.",
    "link_story": "Мне прислали письмо, я перешёл по ссылке, и с карты списали деньги. Банк потом вернул всё.",
}
FILLER = "Мы долго гуляли по городу и разговаривали о жизни, о детях и о том, как прошло лето."


def _words(chunks):
    out, t = [], 0.0
    for txt in chunks:
        for w in txt.split():
            out.append({"word": w, "start": round(t, 2), "end": round(t + 0.35, 2)})
            t += 0.4
        t += 1.5
    return out


def _video(middle, side=15):
    return _words([FILLER] * side + [middle] + [FILLER] * side)


def _at(words, phrase):
    first = phrase.split()[0]
    return next(w["start"] for w in words if w["word"] == first)


@pytest.fixture(autouse=True)
def _on(monkeypatch):
    monkeypatch.delenv("SONYA_ADS_GUARD", raising=False)


@pytest.mark.parametrize("name", sorted(ADS))
def test_ad_reads_are_found(name):
    w = _video(ADS[name])
    ranges, meta = ads_guard.find(w)
    assert len(ranges) == 1, meta
    a, b = ranges[0]
    a0 = _at(w, ADS[name])
    assert a <= a0 + 0.1 and b >= a0 + len(ADS[name].split()) * 0.4 - 3


@pytest.mark.parametrize("name", sorted(TALK))
def test_ordinary_speech_is_kept(name):
    assert ads_guard.find(_video(TALK[name]))[0] == []
    assert ads_guard.find(_words([TALK[name]] * 4))[0] == []      # nor when the whole talk is about it


def test_a_formula_without_a_verdict_takes_the_lead_in_a_verdict_replaces_it():
    w = _video(ADS["link_in_description"])
    a0 = _at(w, ADS["link_in_description"])
    (a, _), = ads_guard.find(w)[0]
    assert 30 < a0 - a <= sa.GENERAL_LEAD_SEC
    seen = {}

    def chat(msgs, **kw):
        seen["system"] = msgs[0]["content"]
        ph = json.loads(msgs[1]["content"].split("\n")[1])[0]["phrases"]
        i = next(k for k, p in enumerate(ph) if "QR-код" in p)
        seen["before"] = i

        class R:
            text = json.dumps({"regions": [{"id": "r0", "ad": True, "first": i - 2, "last": i}]})
        return R()
    (a2, _), = ads_guard.find(w, editor=True, chat=chat)[0]
    assert "подкаст" in seen["system"] and seen["before"] >= 10          # the model reads far back
    assert a < a2 < a0


def _no(msgs, **kw):
    class R:
        text = json.dumps({"regions": [{"id": "r0", "ad": False, "first": 0, "last": 0}]})
    return R()


def test_editor_no_drops_one_formula_keeps_two():
    assert ads_guard.find(_video(ADS["casino"]), editor=True, chat=_no)[0] == []
    two = "Спонсор этого выпуска — банк. Промокод СОНЯ, ссылка в описании."
    assert ads_guard.find(_video(two), editor=True, chat=_no)[0]


def test_model_failure_and_broken_input_never_raise(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("down")
    w = _video(ADS["promo_code"])
    ranges, meta = ads_guard.find(w, editor=True, chat=boom)
    assert ranges and meta["llm"]["status"] == "error"
    monkeypatch.setattr(sa, "detect", boom)
    ranges, meta = ads_guard.find(w)
    assert ranges == [] and meta["status"] == "error"
    segs = [{"start": 0.0, "duration": 30.0}]
    assert ads_guard.clean(segs, [(5.0, 20.0)], [{"broken": 1}]) == segs


def test_switch_off(monkeypatch):
    monkeypatch.setenv("SONYA_ADS_GUARD", "off")
    assert ads_guard.find(_video(ADS["casino"])) == ([], {"status": "off"})


def _sentences(n=30):
    return _words(["Это обычная законченная фраза про лето и город."] * n)      # 8 words, 4.7 s each


def test_clean_trims_drops_and_keeps_neighbour_words():
    w = _sentences()
    starts = [x["start"] for x in w if x["word"] == "Это"]
    a, b = starts[10], w[[x["start"] for x in w].index(starts[12]) - 1]["end"]     # sentences 10 and 11 are the ad
    before = {"start": starts[6], "duration": starts[11] - starts[6]}
    after = {"start": starts[11], "duration": starts[18] - starts[11]}
    apart = {"start": starts[20], "duration": 20.0}
    inside = {"start": a, "duration": b - a}
    meta = {}
    out = ads_guard.clean([before, after, apart, inside], [(a, b)], w, meta=meta)
    assert len(out) == 3 and out[2] == apart and len(meta["clip_notes"]) == 3
    assert out[0]["start"] + out[0]["duration"] == pytest.approx(starts[10] - 1.55, abs=0.02)   # sentence 9 stays whole
    assert out[1]["start"] == pytest.approx(starts[12])                                        # first word not lost


def test_clean_jump_cut_clip_teaser_and_never_empty():
    w = _sentences()
    story = {"start": 0.0, "duration": 100.0, "pieces": [[0.0, 20.0], [40.0, 20.0]]}
    assert ads_guard.clean([story, {"start": 120.0, "duration": 20.0}], [(45.0, 55.0)], w)[0]["start"] == 120.0
    skipped = dict(story, pieces=[[0.0, 20.0], [70.0, 20.0]], teaser={"start": 48.0, "end": 51.0})
    out = ads_guard.clean([skipped], [(45.0, 55.0)], w)                     # the ad was already jump-cut out
    assert len(out) == 1 and "teaser" not in out[0] and out[0]["teaser_status"] == "ad_skipped"
    only = {"start": 45.0, "duration": 10.0}
    assert ads_guard.clean([only], [(40.0, 60.0)], w)[0]["ad_check"] == "kept_only_clip"
    assert ads_guard.clean([only], [(40.0, 60.0)], w, keep_one=False) == []


# ── the selectors skip the ad before choosing (the number of clips is not lost) ──

def _long_video():
    talk = ["Однажды мы поехали на море и застряли в дороге на целых два дня.",
            "Почему так вышло, я расскажу, потому что это важно понимать каждому водителю.",
            "В итоге машину пришлось толкать до ближайшей деревни, и это был настоящий урок.",
            "Таким образом мы узнали, что дорогу всегда надо проверять заранее."]
    ad = ["А теперь о спонсоре этого выпуска, это наш любимый банк.",
          "Карта бесплатная, и это значит, что вы ничего не платите за обслуживание.",
          "Промокод СОНЯ даёт бонус, ссылка в описании."]
    return _words(talk * 10 + ad * 3 + talk * 10)


def _no_overlap(spans, ranges):
    assert spans and not any(ads_guard.touches(a, b, ranges) for a, b in spans)


def test_selectors_skip_ads():
    from modes.educational import selection as sl
    from scripts.shared import story_mode as sm
    from scripts.shared.cut_selection import StoryConfig, select_story_clips
    w = _long_video()
    ranges, _ = ads_guard.find(w)
    assert ranges
    for strategy in ("qa", "story"):
        segs, meta = select_story_clips(w, 20, StoryConfig(strategy=strategy, ads=ranges, skip_intro_sec=0))
        _no_overlap([(s["start"], s["start"] + s["duration"]) for s in segs], ranges)
        assert "ads" not in meta["params"]
    segs, _ = sm.select_stories(w, 20, use_llm=False, ads=ranges)
    _no_overlap([(s["start"], s["end"]) for s in segs], ranges)
    segs, _ = sl.select_lesson_clips(w, sl.EduConfig(max_clips=10, ads=ranges, skip_intro_sec=0))
    _no_overlap([(s["start"], s["start"] + s["duration"]) for s in segs], ranges)


def test_fixed_segments_keep_their_bounds_and_only_the_teaser_is_guarded(monkeypatch, tmp_path):
    """A re-render of exactly given moments (A/B test): no trimming, no dropping, but no hook taken from an ad."""
    from modes.virality import runner
    from scripts.shared import hooks
    seen = {}

    def compose(video, enrichment, selected, out, params, sel):
        seen.update(selected=selected, ads=enrichment.get("ad_ranges"))
        return []
    monkeypatch.setattr(runner, "_compose", compose)
    words = _video(ADS["casino"])
    a0 = _at(words, ADS["casino"])
    params = {"selection": "story", "crop": {"mode": "tracked"}, "fixed_segments": [{"start": a0, "end": a0 + 30}]}
    for teaser in (False, True):
        monkeypatch.setattr(hooks, "enabled", lambda p, env=None: teaser)
        runner._select_and_compose("x.mp4", {"word_timestamps": words}, params, tmp_path)
        assert [(s["start"], s["duration"]) for s in seen["selected"]] == [(round(a0, 3), 30.0)]
        assert bool(seen["ads"]) == teaser


def test_two_verdicts_for_one_region_stay_two_inserts_and_a_later_no_cancels_nothing():
    w = _words([FILLER] * 8 + [ADS["promo_code"]] + [FILLER] * 8)

    def reply(*entries):
        def chat(msgs, **kw):
            ph = json.loads(msgs[1]["content"].split("\n")[1])[0]["phrases"]
            ad = next(k for k, p in enumerate(ph) if "промокоду" in p)

            class R:
                text = json.dumps({"regions": [{"id": "r0", "ad": yes, "first": ad + d, "last": ad + d}
                                               for yes, d in entries]})
            return R()
        return chat
    two, _ = ads_guard.find(w, editor=True, chat=reply((True, -6), (True, 0)))
    assert len(two) == 2 and two[1][0] - two[0][1] > 10          # the talk between them stays
    assert ads_guard.find(w, editor=True, chat=reply((True, 0), (False, 0)))[0]
