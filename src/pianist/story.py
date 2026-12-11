"""piano-cam as a short presentation of one `run`, in the style of the demo video.

reset  -> the hands in a frame, "Ready: send {"command": "run"}"
run    -> 2.5 s title cards, then the hands play while the strikes the mic hears appear on a staff,
          then the staff turns green / red note by note, then the verdict: music F1, PASS / FAIL.

Pure drawing: `compose(sim_img, test, clock)` returns the frame; live.py owns timing marks (MARKS).
"""
from __future__ import annotations

import math
import random
import time

from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H = 960, 540
INTRO_S = 2.6          # title cards before the hands start
SWEEP_S = 1.6          # staff turns green / red
MARKS: dict = {}       # run_start, play_start, done (time.time())

NAVY0, NAVY1 = (4, 8, 20), (14, 32, 64)
LINE = (90, 130, 190)
WHITE, DIM = (235, 240, 250), (140, 155, 180)
BLUE = (120, 190, 255)
GREEN, RED = (90, 225, 150), (255, 110, 110)


def _font(size, bold=False):
    for path, idx in (("/System/Library/Fonts/HelveticaNeue.ttc", 1 if bold else 0),
                      ("/System/Library/Fonts/Helvetica.ttc", 1 if bold else 0),
                      ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", 0)):
        try:
            return ImageFont.truetype(path, size, index=idx)
        except Exception:
            pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


F = {s: _font(s) for s in (14, 16, 20, 30, 40)}
FB = {s: _font(s, True) for s in (16, 22, 64, 72)}

_bg_cache: dict = {}


def _background() -> Image.Image:
    if "bg" not in _bg_cache:
        img = Image.new("RGB", (W, H))
        d = ImageDraw.Draw(img)
        for y in range(H):
            a = y / H
            d.line([(0, y), (W, y)], fill=tuple(int(NAVY0[i] + (NAVY1[i] - NAVY0[i]) * a) for i in range(3)))
        rnd = random.Random(3)
        for _ in range(140):
            x, y, b = rnd.randrange(W), rnd.randrange(H), rnd.randrange(60, 200)
            d.point((x, y), fill=(b, b, min(255, b + 30)))
        _bg_cache["bg"] = img
    return _bg_cache["bg"].copy()


def _center(d, y, text, font, fill):
    w = d.textlength(text, font=font)
    d.text(((W - w) / 2, y), text, font=font, fill=fill)


def _fade(c, a):
    return tuple(int(v * a) for v in c)


def _inset(bg, sim_img, box):
    x0, y0, x1, y1 = box
    bg.paste(sim_img.resize((x1 - x0, y1 - y0)), (x0, y0))
    ImageDraw.Draw(bg).rectangle(box, outline=LINE, width=1)


def _staff(d, test, box, now_s, sweep):
    """Written notes as faint dots, heard strikes as bright dots; after the run, written notes turn
    green (heard right) or red (missed) left to right as `sweep` goes 0 -> 1."""
    from .audio import MIN_STRIKE
    x0, y0, x1, y1 = box
    written = test.written_notes()
    dur = max(1e-3, len(test.score) * 0.05)
    keys = [k for _, k in written] or [40]
    lo, hi = min(keys) - 2, max(keys) + 2
    for i in range(5):
        yy = y0 + 8 + i * (y1 - y0 - 16) / 4
        d.line([(x0, yy), (x1, yy)], fill=(40, 60, 95))

    def pos(t, k):
        return x0 + (x1 - x0) * t / dur, y1 - 8 - (y1 - y0 - 16) * (k - lo) / max(1, hi - lo)

    for i, (t, k) in enumerate(written):
        x, y = pos(t, k)
        if sweep > 0 and x <= x0 + (x1 - x0) * sweep:
            col = GREEN if i in test.matched else RED
            r = 5
        else:
            col, r = (70, 95, 135), 4
        d.ellipse([x - r, y - r, x + r, y + r], fill=col)
    if sweep == 0:
        sim = test.sim
        for t, k, v in (sim.strikes if sim else []):
            if v < MIN_STRIKE or t > now_s:
                continue
            x, y = pos(t, min(max(k, lo), hi))
            glow = max(0.0, 1 - (now_s - t) / 0.6)
            r = 4 + 5 * glow
            d.ellipse([x - r, y - r, x + r, y + r], fill=BLUE)
        px = x0 + (x1 - x0) * min(1.0, now_s / dur)
        d.line([(px, y0), (px, y1)], fill=(200, 220, 255), width=2)


def compose(sim_img: Image.Image, test, clock=time.time) -> Image.Image:
    now = clock()
    st = test.state
    bg = _background()
    d = ImageDraw.Draw(bg)
    song = (test.cfg.get("song") or "twinkle").replace("_", " ")
    title = "Twinkle, Twinkle, Little Star" if song.startswith("twinkle") else song.capitalize()

    # 1. title cards
    rs = MARKS.get("run_start")
    if rs and MARKS.get("play_start") is None:
        t = now - rs
        if t < 1.3:
            a = min(1, t / 0.35, (1.3 - t) / 0.3)
            _center(d, 225, "Introducing Robot Pianist", F[40], _fade(WHITE, a))
        else:
            a = min(1, (t - 1.3) / 0.35)
            _center(d, 215, "A test that listens.", F[40], _fade(WHITE, a))
            _center(d, 275, f"{title}: two robot hands play it, a microphone judges it", F[16], _fade(DIM, a))
        return bg

    # 2. the hands, framed
    inset = (150, 44, 810, 415)
    _inset(bg, sim_img, inset)
    d.text((150, 16), "Two Shadow Hands, 88 keys", font=F[16], fill=WHITE)
    w = d.textlength("MuJoCo simulation", font=F[14])
    d.text((810 - w, 18), "MuJoCo simulation", font=F[14], fill=BLUE)
    staff_box = (170, 452, 790, 522)
    cfg = test.cfg
    who = {"rl": "RL policy", "scripted": "scripted player", "random": "random motion", "idle": "idle"}.get(cfg.get("player"), cfg.get("player", ""))
    if cfg.get("noise"):
        who += f" + {int(round(cfg['noise'] * 100))}% action noise"

    if st in ("ready", "idle"):
        d.text((170, 428), f"{title} · {who}", font=F[16], fill=DIM)
        box = (300, 455, 660, 515)
        d.rounded_rectangle(box, 14, fill=(250, 250, 252))
        d.text((318, 461), "simjam-test", font=F[14], fill=(110, 110, 120))
        d.text((318, 480), '{"command": "run"}', font=F[20], fill=(30, 30, 40))
        d.ellipse([618, 470, 646, 498], fill=(30, 120, 240))
        d.polygon([(628, 477), (628, 491), (640, 484)], fill=WHITE)
        return bg

    if st == "running":
        ps = MARKS.get("play_start") or now
        d.text((170, 428), f"{title} · {who}", font=F[16], fill=DIM)
        # mic indicator
        mx = 790 - 92
        d.ellipse([mx, 432, mx + 8, 440], fill=RED if int(now * 2) % 2 else (150, 60, 60))
        d.text((mx + 14, 428), "mic listening", font=F[14], fill=DIM)
        _staff(d, test, staff_box, now - ps, 0)
        return bg

    # 3. verdict
    res = test.result or {}
    m = res.get("metrics") or {}
    dn = MARKS.get("done") or 0
    t = now - dn if dn else 99
    sweep = min(1.0, t / SWEEP_S)
    if t < SWEEP_S + 0.4:
        d.text((170, 428), "What the mic heard, checked against the score", font=F[16], fill=DIM)
        _staff(d, test, staff_box, 1e9, max(sweep, 1e-3))
        return bg
    a = min(1.0, (t - SWEEP_S - 0.4) / 0.4)
    ok = bool(res.get("passed"))
    col = GREEN if ok else RED
    panel = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    pd = ImageDraw.Draw(panel)
    pd.rounded_rectangle((250, 120, 710, 360), 24, fill=(6, 14, 30, int(225 * a)), outline=(*LINE, int(255 * a)))
    bg.paste(panel, (0, 0), panel)
    f1 = m.get("music_f1", 0.0)
    lab = "PASS" if ok else "FAIL"
    _center(d, 140, "Music F1", F[16], _fade(DIM, a))
    num = f"{f1:.3f}"
    wn = d.textlength(num, font=FB[72])
    wl = d.textlength(lab, font=FB[22])
    x = (W - wn - 16 - wl - 28) / 2
    d.text((x, 160), num, font=FB[72], fill=_fade(WHITE, a))
    lx = x + wn + 16
    d.rounded_rectangle((lx, 200, lx + wl + 28, 236), 10, fill=_fade(col, a))
    d.text((lx + 14, 206), lab, font=FB[22], fill=_fade((10, 20, 30), 1))
    _center(d, 258, f"{m.get('notes_matched', 0)} of {m.get('notes_written', 0)} notes correct", F[20], _fade(WHITE, a))
    # pass line
    y = 312
    d.line([(300, y), (660, y)], fill=_fade(LINE, a), width=2)
    px = 300 + 360 * 0.6
    fx = 300 + 360 * max(0.0, min(1.0, f1))
    d.line([(px, y - 10), (px, y + 10)], fill=_fade(WHITE, a), width=2)
    d.text((px - 18, y + 12), "0.60", font=F[14], fill=_fade(DIM, a))
    d.ellipse([fx - 7, y - 7, fx + 7, y + 7], fill=_fade(col, a))
    d.text((170, 428), "What the mic heard, checked against the score", font=F[16], fill=DIM)
    _staff(d, test, staff_box, 1e9, 1.0)
    return bg
