"""
stream_templates.py
===================
Five «webcam + game» layouts for the streamer mode (parameter ``layout_template`` = 1..5, chosen on the site;
owner 2026-11-10). All are 1080x1920, no chat / overlays, the webcam is never upscaled more than MAX_UPSCALE (×2),
text stays inside the frame (subtitles are placed by ``seam_y``: the text sits just above that line).

  1 top_bottom  webcam on top, the whole game below (the v2 default, unchanged)
  2 bubble      game full-screen 9:16 (centre of the action), a round webcam bubble in the top-right corner
  3 cam_big     webcam large on top (60 %), game below (40 %, sides trimmed)
  4 cinema      the game full-screen 9:16 (centre of the action), the webcam in a framed window in the top-left
                corner (owner 2026-11-19: the old «game strip in the middle of a dark blurred frame» left half the
                frame black — «игра должна занимать кадр»)
  5 framed      blurred background, the game on top, the webcam in a thin frame below with the nickname

Quiet look (Emil Kowalski): flat shapes, hairline light frames, no glass, no gold, no shadows.
``apply_template`` only changes the track dict; ``track_graph`` (smart_crop_adapter) renders it.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from .stream_layout import MAX_UPSCALE, OUT_H, OUT_W, cam_fit, _even

TEMPLATES = {1: "top_bottom", 2: "bubble", 3: "cam_big", 4: "cinema", 5: "framed"}
TITLES_RU = {1: "Вебка сверху, игра снизу", 2: "Игра на весь экран + вебка-кружок",
             3: "Крупная вебка сверху 60 %, игра 40 %", 4: "Игра на весь экран + вебка окном в углу",
             5: "Игра сверху, вебка в рамке с ником"}
DEFAULT_TEMPLATE = 1
RING = "0xE6E6E6"                      # hairline frame colour
CORNER_MAX_W, CORNER_MAX_H, CORNER_X, CORNER_Y = 420, 320, 40, 230   # template 4 webcam window


def normalize_template(value: Any) -> int:
    """1..5 (int / numeric string / name) → template number; anything else → the default (1)."""
    if isinstance(value, str):
        v = value.strip().lower()
        for n, name in TEMPLATES.items():
            if v == name:
                return n
    try:
        n = int(value)
    except (TypeError, ValueError):
        return DEFAULT_TEMPLATE
    return n if n in TEMPLATES else DEFAULT_TEMPLATE


def clean_nick(nick: Any) -> Optional[str]:
    """Nickname for the caption: letters / digits / space . _ - @ only (it goes into a filtergraph), ≤ 24 chars."""
    s = re.sub(r"[^\w .@\-]", "", str(nick or ""), flags=re.UNICODE).strip()[:24].strip()
    return s or None


def _crop_box(game: List[int], masks: List[List[int]], aspect: float):
    """Trim the game box (centred) to width/height = aspect; masks (game-box px) follow."""
    x, y, w, h = game
    if w / float(h) > aspect:
        nw, nh = _even(h * aspect), h
    else:
        nw, nh = w, _even(w / aspect)
    dx, dy = (w - nw) // 2 // 2 * 2, (h - nh) // 2 // 2 * 2
    out = []
    for mx, my, mw, mh in masks:
        x0, y0, x1, y1 = max(0, mx - dx), max(0, my - dy), min(nw, mx + mw - dx), min(nh, my + mh - dy)
        if x1 - x0 >= 8 and y1 - y0 >= 8:
            out.append([x0 // 2 * 2, y0 // 2 * 2, (x1 - x0) // 2 * 2, (y1 - y0) // 2 * 2])
    return [x + dx, y + dy, nw, nh], out


def apply_template(track: Optional[Dict[str, Any]], template: Any, *, nick: Any = None) -> Optional[Dict[str, Any]]:
    """Track of the game layout → the same track in the chosen template (a copy). Other layouts: unchanged."""
    n = normalize_template(template)
    if not track or track.get("layout") != "game" or not track.get("cam_src") or n == 1:
        if track is not None:
            track = dict(track, template=1 if track.get("layout") == "game" else None)
        return track
    t = dict(track, template=n, template_name=TEMPLATES[n])
    cam = [float(v) for v in t["cam_src"]]
    # no face found inside the webcam (by="survey" rect, a borderless camera): centre of the webcam box.
    # 2026-11-18: this used `cam` in the same tuple assignment → UnboundLocalError on every clip of templates 2–5
    face = t.get("face") or [cam[0] + cam[2] / 2, cam[1] + cam[3] / 2, 0, 0]
    game, masks = list(t["game"]), [list(m) for m in t.get("game_masks") or []]
    gh_full = _even(OUT_W * game[3] / float(game[2]))
    if n == 3:                                          # 60 % webcam / 40 % game: the same graph as 1, other split
        game_h = 768
        g, m = _crop_box(game, masks, OUT_W / float(game_h))
        top_h = OUT_H - game_h
        crop, size = cam_fit(cam, face[0], top_h)
        t.update(game=g, game_masks=m, game_h=game_h, top_h=top_h, cam=crop, cam_size=size,
                 cam_pos=[(OUT_W - size[0]) // 2 // 2 * 2, (top_h - size[1]) // 2 // 2 * 2],
                 cam_upscale=round(size[0] / float(crop[2]), 3), seam_y=top_h)
    elif n == 2:
        side = min(cam[2], cam[3])
        if face[2]:
            side = min(side, max(2.4 * face[2], 0.45 * min(cam[2], cam[3])))     # face-centred, not the whole room
        side = _even(side)
        d = min(320, _even(MAX_UPSCALE * side))
        sx = min(max(cam[0], face[0] - side / 2.0), cam[0] + cam[2] - side)
        sy = min(max(cam[1], face[1] - side / 2.0), cam[1] + cam[3] - side)
        t["tpl"] = {"kind": "bubble", "crop": [int(sx) // 2 * 2, int(sy) // 2 * 2, side, side], "d": d,
                    "pos": [OUT_W - d - 48, 250]}
        t.update(cam_upscale=round(d / float(side), 3), seam_y=1500)
    elif n == 4:
        crop, size = cam_fit(cam, face[0], CORNER_MAX_H, out_w=CORNER_MAX_W)
        t["tpl"] = {"kind": "corner", "cam": crop, "cam_size": size, "cam_pos": [CORNER_X, CORNER_Y]}
        t.update(cam_upscale=round(size[0] / float(crop[2]), 3), seam_y=1500)
    else:
        gh = min(640, gh_full)
        crop, size = cam_fit(cam, face[0], 440, out_w=760)
        card_y = 1120
        t["tpl"] = {"kind": "framed", "game_y": 250, "game_h": gh, "cam": crop, "cam_size": size,
                    "cam_pos": [(OUT_W - size[0] - 8) // 2 // 2 * 2, card_y], "nick": clean_nick(nick),
                    "nick_y": card_y + size[1] + 8 + 26}
        t.update(cam_upscale=round(size[0] / float(crop[2]), 3), seam_y=1090)
    return t


# ── graphs ──────────────────────────────────────────────────────────────────

def _polish(crop: List[int], size: List[int]) -> str:
    from .smart_crop_adapter import CAM_DENOISE, CAM_SHARPEN
    up = size[0] / float(crop[2])
    p = [CAM_DENOISE] if up >= 1.5 and CAM_DENOISE else []
    p.append(f"scale={size[0]}:{size[1]}:flags=lanczos")
    if up > 1.05 and CAM_SHARPEN:
        p.append(CAM_SHARPEN)
    return ",".join(p)


def _game_native(track: Dict[str, Any], src: str, out: str) -> List[str]:
    """The game box of the source with the webcam / chat boxes blurred over → [out] (native size)."""
    gx, gy, gw, gh = track["game"]
    masks = track.get("game_masks") or []
    g = f"[{src}]crop={gw}:{gh}:{gx}:{gy}"
    if not masks:
        return [f"{g}[{out}]"]
    parts = [f"{g},split={len(masks) + 1}[gm0]" + "".join(f"[gm{i + 1}]" for i in range(len(masks)))]
    cur = "gm0"
    for i, (mx, my, mw, mh) in enumerate(masks):
        parts.append(f"[gm{i + 1}]crop={mw}:{mh}:{mx}:{my},gblur=sigma=18,eq=brightness=-0.08[mb{i}]")
        parts.append(f"[{cur}][mb{i}]overlay={mx}:{my}[{'gdone' if i == len(masks) - 1 else f'go{i}'}]")
        cur = f"go{i}"
    return parts[:-1] + [parts[-1].replace("[gdone]", f"[{out}]")]


def _full_game(src: str, out: str) -> str:
    """The game scaled to cover 1080x1920, centre crop (templates 2 and 4)."""
    return (f"[{src}]scale={OUT_W}:{OUT_H}:force_original_aspect_ratio=increase:flags=lanczos,"
            f"crop={OUT_W}:{OUT_H},setsar=1[{out}]")


def _blur_bg(src: str, out: str) -> str:
    return (f"[{src}]scale=270:480:force_original_aspect_ratio=increase,crop=270:480,gblur=sigma=6,"
            f"scale={OUT_W}:{OUT_H}:flags=bicubic,eq=brightness=-0.2:saturation=0.75,setsar=1[{out}]")


def _framed_cam(crop: List[int], size: List[int], frame: int) -> str:
    cx, cy, cw, ch = crop
    return (f"crop={cw}:{ch}:{cx}:{cy},{_polish(crop, size)},"
            f"pad={size[0] + 2 * frame}:{size[1] + 2 * frame}:{frame}:{frame}:color={RING},setsar=1")


def _font_arg() -> str:
    from scripts.shared.subtitle_styles import FONTS_DIR
    p = str(FONTS_DIR / "Montserrat-SemiBold.ttf").replace("\\", "/").replace(":", "\\:")
    return f"fontfile='{p}'"


def template_graph(track: Dict[str, Any]) -> str:
    """-vf graph (source → 1080x1920) of templates 2, 4, 5."""
    tp = track["tpl"]
    kind = tp["kind"]
    if kind == "bubble":
        sx, sy, side, _ = tp["crop"]
        d = tp["d"]
        r = f"hypot(X-W/2+0.5,Y-H/2+0.5)"
        ring = f"gt({r},W/2-3)"
        parts = ["split=2[fa][fc]"] + _game_native(track, "fc", "gn")
        parts.append(_full_game("gn", "gbg"))
        parts.append(f"[fa]crop={side}:{side}:{sx}:{sy},{_polish(tp['crop'], [d, d])},setsar=1,format=yuva444p,"
                     f"geq=lum='if({ring},230,lum(X,Y))':cb='if({ring},128,cb(X,Y))':cr='if({ring},128,cr(X,Y))':"
                     f"a='clip(255*(W/2-{r}),0,255)'[bub]")
        parts.append(f"[gbg][bub]overlay={tp['pos'][0]}:{tp['pos'][1]}:format=auto")
        return ";".join(parts)
    if kind == "corner":
        parts = ["split=2[fa][fc]"] + _game_native(track, "fc", "gn") + [_full_game("gn", "gbg")]
        parts.append(f"[fa]{_framed_cam(tp['cam'], tp['cam_size'], 3)}[cm]")
        parts.append(f"[gbg][cm]overlay={tp['cam_pos'][0]}:{tp['cam_pos'][1]}")
        return ";".join(parts)
    parts = ["split=3[fa][fb][fc]", _blur_bg("fb", "bg")] + _game_native(track, "fc", "gn")
    parts.append(f"[gn]scale={OUT_W}:{tp['game_h']}:flags=lanczos,setsar=1[gm]")
    frame = 3 if kind == "cinema" else 4
    parts.append(f"[fa]{_framed_cam(tp['cam'], tp['cam_size'], frame)}[cm]")
    parts.append(f"[bg][gm]overlay=0:{tp['game_y']}[b1]")
    cx, cy = tp["cam_pos"]
    if kind == "framed" and tp.get("nick"):
        parts.append(f"[b1][cm]overlay={cx}:{cy}[b2]")
        parts.append(f"[b2]drawtext={_font_arg()}:text='{tp['nick']}':fontsize=38:fontcolor=white@0.9:"
                     f"x=(w-text_w)/2:y={tp['nick_y']}")
    else:
        parts.append(f"[b1][cm]overlay={cx}:{cy}")
    return ";".join(parts)


# ── blur guards (buyer 086bd757, 2026-12-04: a huge blurred face in template 4) ──────────────────────────────
MAX_MASK_SHARE = 0.25          # blurred-over boxes may cover at most this share of the game that is on screen
SHARP_MIN_RATIO = 0.35         # layout still vs the plain 9:16 face crop of the same frame (Laplacian variance)
SHARP_MIN_BASE = 15.0          # flatter (dark / empty) frames give no verdict: the ratio of two tiny numbers is noise
SHARP_KINDS = ("bubble", "corner")   # full-screen templates: the whole frame is picture. 1/3/5 have an intended
                                     # blurred backdrop behind the webcam (the ratio would flag it) → mask/upscale guards


def visible_mask_share(track: Optional[Dict[str, Any]]) -> float:
    """Share of the on-screen game area that is blurred over (webcam / chat boxes on the game). Templates 2 and 4
    show only the centre strip of the game (cover crop 9:16): a «webcam» box in the middle of the frame then
    becomes most of the picture."""
    if not track or track.get("layout") != "game" or not track.get("game"):
        return 0.0
    gx, gy, gw, gh = (float(v) for v in track["game"])
    vx, vy, vw, vh = 0.0, 0.0, gw, gh
    if (track.get("tpl") or {}).get("kind") in ("bubble", "corner"):
        if gw / gh > OUT_W / float(OUT_H):
            vw = gh * OUT_W / float(OUT_H)
            vx = (gw - vw) / 2
        else:
            vh = gw * OUT_H / float(OUT_W)
            vy = (gh - vh) / 2
    area = 0.0
    for mx, my, mw, mh in track.get("game_masks") or []:
        w = min(vx + vw, mx + mw) - max(vx, mx)
        h = min(vy + vh, my + mh) - max(vy, my)
        if w > 0 and h > 0:
            area += w * h
    return round(min(1.0, area / (vw * vh)), 3) if vw > 0 and vh > 0 else 0.0


def _tile_sharpness(gray) -> float:
    """Median Laplacian variance of 96 px tiles of a 540x960 copy (top/bottom 10 % left out: titles, subtitles)."""
    import cv2
    import numpy as np
    g = cv2.resize(gray, (540, 960), interpolation=cv2.INTER_AREA)
    lap = cv2.Laplacian(g, cv2.CV_64F)
    n = 96
    v = [lap[y:y + n, x:x + n].var() for y in range(96, 960 - 96 - n + 1, n) for x in range(0, 540 - n + 1, n)]
    return float(np.median(v)) if v else 0.0


def sharpness_ratio(video: str, times: List[float], track: Dict[str, Any], base: Dict[str, Any],
                    ffmpeg: str = "ffmpeg") -> Optional[Dict[str, Any]]:
    """Laplacian-variance check of a layout before it is rendered: one still per time through the real filtergraph
    of `track`, compared with the plain 9:16 crop `base` of the same frame. -> {"ratio", "layout", "base"} or None
    (no frame could be read / a flat black frame: no verdict)."""
    import subprocess
    import tempfile
    import cv2
    from .smart_crop_adapter import track_graph
    ratios, lay, bas = [], [], []
    with tempfile.TemporaryDirectory() as td:
        for i, t in enumerate(times):
            vals = []
            for k, tr in (("l", track), ("b", base)):
                out = f"{td}/{k}{i}.png"
                r = subprocess.run([ffmpeg, "-v", "error", "-y", "-ss", f"{max(0.0, t):.3f}", "-i", video,
                                    "-frames:v", "1", "-filter_complex", track_graph(tr), out],
                                   capture_output=True, timeout=60)
                g = cv2.imread(out, cv2.IMREAD_GRAYSCALE) if r.returncode == 0 else None
                vals.append(None if g is None else _tile_sharpness(g))
            if vals[0] is None or vals[1] is None or vals[1] < SHARP_MIN_BASE:
                continue
            lay.append(round(vals[0], 1))
            bas.append(round(vals[1], 1))
            ratios.append(vals[0] / vals[1])
    if not ratios:
        return None
    ratios.sort()
    return {"ratio": round(ratios[len(ratios) // 2], 3), "layout": lay, "base": bas}
