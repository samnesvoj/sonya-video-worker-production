"""«Ещё клипы» (owner 2026-12-01): an inline button under delivered clips -> NEW clips from the same video.

The button (callback ``more:<job_id>``) comes from the bot's own final message (bot/cut_texts.final_keyboard) and from
sonya-tg-deliver on the site VPS (clips of site jobs and of earlier «Ещё клипы»). The API decides everything
(POST /api/telegram/bot/more, scripts/more_clips_routes.py on 217): owner, finished job, price (first one free, then
1 processing), no repeated moments. The new clips arrive here through sonya-tg-deliver like any job.
One press = one job: the idempotency key is the message + job, so a double tap never makes two jobs.
"""

from __future__ import annotations

import logging
import re

from aiogram import F, Router
from aiogram.types import CallbackQuery, InlineKeyboardButton, InlineKeyboardMarkup

from ..services.cut_api import CutApiError
from ..services.cut_flow import CutFlow

logger = logging.getLogger(__name__)
router = Router(name="more")

SITE = "https://sonya.group"
_JOB = re.compile(r"^[0-9a-fA-F-]{8,64}$")


def _units(n: int) -> str:
    m10, m100 = n % 10, n % 100
    word = "обработка" if m10 == 1 and m100 != 11 else "обработки" if 2 <= m10 <= 4 and not 12 <= m100 <= 14 else "обработок"
    return f"{n} {word}"


def started_text(r: dict) -> str:
    n = r.get("more_index") or ""
    if r.get("replayed"):
        return f"«Ещё клипы #{n}» уже делаю — пришлю сюда, как только будут готовы."
    price = "бесплатно" if r.get("billing") == "free" else f"списана {_units(int(r.get('units') or 1))}"
    return (f"Делаю «Ещё клипы #{n}» из того же видео — {price}.\n"
            "Возьму только новые моменты, без повторов. Клипы придут сюда, обычно через несколько минут.")


@router.callback_query(F.data.startswith("more:"))
async def on_more(callback: CallbackQuery, cut_flow: CutFlow) -> None:
    job_id = (callback.data or "")[5:]
    if callback.from_user is None or not _JOB.match(job_id):
        await callback.answer()
        return
    msg_id = callback.message.message_id if callback.message else 0
    try:
        r = await cut_flow.api.more(callback.from_user.id, job_id, key=f"{msg_id}-{job_id[:8]}")
    except CutApiError as exc:
        logger.info("more: refused job=%s status=%s code=%s", job_id[:8], exc.status, exc.code)
        if exc.status == 402:
            await callback.answer()
            kb = InlineKeyboardMarkup(inline_keyboard=[[InlineKeyboardButton(text="Тарифы", url=SITE + "/?paywall=1")]])
            await cut_flow.bot.send_message(callback.from_user.id, exc.message or
                                            "Обработки закончились — продлите или повысьте тариф.", reply_markup=kb)
            return
        if exc.status == 401:
            await callback.answer("Не вижу привязанного аккаунта SONYA. Войдите на сайте и нажмите «Подключить Telegram».",
                                  show_alert=True)
            return
        if exc.status == 429:
            await callback.answer("Слишком часто — попробуйте через минуту.", show_alert=True)
            return
        await callback.answer((exc.message or "Не получилось запустить. Попробуйте ещё раз чуть позже.")[:190],
                              show_alert=True)
        return
    logger.info("more: job=%s child=%s #%s billing=%s", job_id[:8], str(r.get("job_id"))[:8], r.get("more_index"),
                r.get("billing"))
    await callback.answer(f"Запустил «Ещё клипы #{r.get('more_index') or ''}»")
    if callback.message is not None:
        await cut_flow.bot.send_message(callback.message.chat.id, started_text(r))


def more_row(job_id: str | None, preview: dict | None) -> list | None:
    """The «Ещё клипы» button row for a finished job (None = not offered)."""
    if not job_id or not preview or not preview.get("available"):
        return None
    label = "Ещё клипы · бесплатно" if preview.get("free") else "Ещё клипы"
    return [InlineKeyboardButton(text=label, callback_data=f"more:{job_id}")]
