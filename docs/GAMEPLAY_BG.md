# Геймплей-фон (залипалка под клипом) — 2026-12-19

Вирал / Сторителлинг / Хуки (`modes/virality`) и Стример (`modes/streamer`, с 2026-12-19). Educational / Trailer / Beep игнорируют поле.

Вход: `params.settings.gameplay_bg = {"url", "caption", "title", "author", "platform"}` (API уже проверил; воркер проверяет заново:
https/http, хосты youtube / youtu.be / rutube / vk / vkvideo / tiktok, без логина и нестандартных портов; `assert_safe_url` = защита от SSRF).

Кадр 1080x1920: сверху 1080x960 — говорящий (окно 9:8 по пути трекера лица, лицо не режется; для раскладок fit/closeup/split/game —
весь кадр целиком на размытой копии), снизу 1080x960 — геймплей (cover-crop по центру), звук только речь клипа, субтитры речи на шве,
подпись «Фон: <название> · <автор>, <платформа>» ПОВЕРХ нижней половины: белая, полупрозрачная (ASS alpha 0x66 ≈ 60 % видимости), тонкий прозрачный контур + мягкая тень, Montserrat SemiBold 32, 150 px от низа кадра (`CAPTION_*` в `gameplay_bg.py`). Одинакова во всех режимах; `caption:false` убирает только надпись.

Скачивание: yt-dlp через `scripts/url_ingest` (≤1080p, ≤700 МБ), кэш `<project>/cache/gbg_<sha1(url)>.mp4`. Видео ≤ 15 мин берётся целиком,
длиннее (до 4 ч) — только 10-минутный кусок с фиксированного для ссылки места; live — отказ. Отрезок под клип выбирается детерминированно
(`split_filler.segment_plan`, seed = url + начало клипа), короткий фон зацикливается.

Результат клипа (selected_segments.json): `gameplay_bg_status` = `ok` | `failed:<код>` (bad_url, unsafe_url, probe_failed, live, too_long,
too_big, download_failed, unreadable, no_video, output_size, ffmpeg, render …) и `gameplay_bg` = {url,title,author,platform,start_s,caption}.
Любая ошибка — клип делается обычным способом, задача не падает.

Выключатель — не присылать поле (API: `SONYA_GAMEPLAY_BG=off`). Тесты: `tests/test_gameplay_bg.py` (реальный рендер нужен ffmpeg с libass:
`SONYA_FFMPEG`, по умолчанию `/opt/homebrew/opt/ffmpeg-full/bin/ffmpeg`; без него эти два теста пропускаются).

## Стример (2026-12-19)
`streamer_crop()` кладёт проверенный spec в `crop["gameplay_bg"]` — он едет вместе с crop-hints (обычная задача: `run()`; пакетный путь
analyze → compose: `streamer_crop_hints` в строке сегмента). `compose_one()` готовит фон на каждый клип (кэш по ссылке + замок + «помнит» неудачу
10 минут) и собирает верхнюю половину 1080x960:
- есть игра + вебка: геометрия шаблона 1 в половине кадра — вебка-полоса сверху (до 1080x352, апскейл ≤ ×1.5, как раньше) и ВСЯ игра 16:9 (1080x608) под ней;
  слишком «высокая» игра подрезается сверху/снизу, а не сжимается (`stream_layout.full_game_geometry(out_h=960)`). Шаблоны 2–5 в этом режиме не применяются
  (уголок/кружок/рамка в половине кадра закрыли бы игру); `layout_template` = 1;
- нет игры (говорящая голова) или нет вебки: окно 9:8 вокруг лица (`gameplay_bg.top_track`, как у Вирала);
- субтитры речи — целиком на геймплей-половине (шов 960 + `STREAMER_SUB_DROP`), чтобы не закрывать лицо и текст/HUD игры;
- не вышло (скачивание, ffmpeg) → тот же клип обычным способом + `gameplay_bg_status=failed:<код>`.
Пакетный путь (`/api/streamer/batches`) настроек сайта не несёт вовсе — фон работает только в обычной задаче `/api/generation/jobs` (clipType=streamer).
