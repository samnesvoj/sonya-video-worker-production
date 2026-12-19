# Геймплей-фон (залипалка под клипом) — 2026-12-19

Только Вирал / Сторителлинг / Хуки (`modes/virality`). Educational / Streamer / Trailer / Beep игнорируют поле.

Вход: `params.settings.gameplay_bg = {"url", "caption", "title", "author", "platform"}` (API уже проверил; воркер проверяет заново:
https/http, хосты youtube / youtu.be / rutube / vk / vkvideo / tiktok, без логина и нестандартных портов; `assert_safe_url` = защита от SSRF).

Кадр 1080x1920: сверху 1080x960 — говорящий (окно 9:8 по пути трекера лица, лицо не режется; для раскладок fit/closeup/split/game —
весь кадр целиком на размытой копии), снизу 1080x960 — геймплей (cover-crop по центру), звук только речь клипа, субтитры речи на шве,
серая подпись «Фон: <название> · <автор>, <платформа>» (#A8A8A8, Montserrat SemiBold 30, 150 px от низа кадра).

Скачивание: yt-dlp через `scripts/url_ingest` (≤1080p, ≤700 МБ), кэш `<project>/cache/gbg_<sha1(url)>.mp4`. Видео ≤ 15 мин берётся целиком,
длиннее (до 4 ч) — только 10-минутный кусок с фиксированного для ссылки места; live — отказ. Отрезок под клип выбирается детерминированно
(`split_filler.segment_plan`, seed = url + начало клипа), короткий фон зацикливается.

Результат клипа (selected_segments.json): `gameplay_bg_status` = `ok` | `failed:<код>` (bad_url, unsafe_url, probe_failed, live, too_long,
too_big, download_failed, unreadable, no_video, output_size, ffmpeg, render …) и `gameplay_bg` = {url,title,author,platform,start_s,caption}.
Любая ошибка — клип делается обычным способом, задача не падает.

Выключатель — не присылать поле (API: `SONYA_GAMEPLAY_BG=off`). Тесты: `tests/test_gameplay_bg.py` (реальный рендер нужен ffmpeg с libass:
`SONYA_FFMPEG`, по умолчанию `/opt/homebrew/opt/ffmpeg-full/bin/ffmpeg`; без него эти два теста пропускаются).
