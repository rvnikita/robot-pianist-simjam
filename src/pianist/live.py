"""One piano per module process, shared by the simjam-test service and the piano-cam camera.

All MuJoCo work (stepping and rendering) runs on one dedicated thread: OpenGL contexts are bound
to the thread that made them.
"""
from __future__ import annotations

import asyncio
import io
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from PIL import Image, ImageDraw, ImageFont

from . import story
from .task import PianistTest

EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mujoco")
TEST = PianistTest()
_lock = threading.Lock()
_latest: bytes | None = None
BUSY = threading.Event()  # set while a run or practice holds the MuJoCo thread
_renderers: dict = {}
CAMERA = os.environ.get("PIANO_CAMERA", "piano/closeup")
W, H = 960, 540
STORY = os.environ.get("PIANO_STORY", "1") != "0"   # piano-cam tells each run as a short presentation


def _font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


FONT, FONT_BIG, FONT_SM = _font(20), _font(64), _font(16)
GREEN, RED, AMBER = (60, 200, 90), (220, 60, 60), (255, 225, 120)


def overlay(img) -> None:
    """The verdict, impossible to miss: a big PASS / FAIL badge, and during practice the attempt
    number with every attempt's F1 so far against the pass line."""
    d = ImageDraw.Draw(img)
    st = TEST.status()
    res = st["result"]
    line = f"{st.get('player', '')} / {st.get('song', '')}  {st['state']}  {int(100 * st['progress'])}%"
    if res:
        line = res["summary"]
    d.rectangle([0, H - 34, W, H], fill=(0, 0, 0))
    d.text((10, H - 29), line, font=FONT, fill=(255, 255, 255) if not res else (120, 255, 140) if res["passed"] else (255, 110, 110))
    if res and st["state"] == "done":
        ok = res["passed"]
        d.rectangle([W - 250, 14, W - 14, 130], fill=GREEN if ok else RED)
        d.text((W - 232, 18), "PASS" if ok else "FAIL", font=FONT_BIG, fill=(255, 255, 255))
        f1 = (res.get("metrics") or {}).get("music_f1")
        if f1 is not None:
            d.text((W - 232, 100), f"F1 {f1:.2f}  (pass >= {TEST.pass_f1:.2f})", font=FONT, fill=(255, 255, 255))
    p = TEST.practice_info
    if p and st["state"] in ("running", "done", "ready"):
        hist = p["history"]
        x0, y0, cw, ch = 14, 14, 300, 120
        d.rectangle([x0, y0, x0 + cw, y0 + ch + 34], fill=(0, 0, 0))
        title = (f"Practice by ear: attempt {p['attempt']}/{p['attempts']}" if not p.get("done")
                 else f"Practised: {len(hist) - 1} attempts")
        d.text((x0 + 8, y0 + 6), title, font=FONT, fill=AMBER)
        top, base = y0 + 34, y0 + ch + 26
        pass_y = base - TEST.pass_f1 * (base - top)
        n = max(p["attempts"] + 1, 1)
        bw = (cw - 16) / n
        for h in hist:
            hx = x0 + 8 + h["attempt"] * bw
            d.rectangle([hx + 1, base - h["music_f1"] * (base - top), hx + bw - 2, base], fill=GREEN if h["passed"] else RED)
        for xx in range(x0 + 8, x0 + cw - 8, 8):
            d.line([xx, pass_y, xx + 4, pass_y], fill=(255, 255, 255))
        d.text((x0 + cw - 70, pass_y - 18), "pass 0.6", font=FONT_SM, fill=(255, 255, 255))


def _render_now() -> bytes:
    """Render the current scene to JPEG (MuJoCo thread only)."""
    sim = TEST.sim
    if sim is None:
        TEST.reset()
        sim = TEST.sim
    try:
        import mujoco
        r = _renderers.get(id(sim))
        if r is None:
            r = _renderers[id(sim)] = mujoco.Renderer(sim.m, H, W)
        r.update_scene(sim.d, camera=CAMERA)
        img = Image.fromarray(r.render())
    except Exception as e:  # no OpenGL (e.g. a headless Linux box without EGL)
        img = Image.new("RGB", (W, H), (20, 20, 20))
        ImageDraw.Draw(img).text((20, 20), f"render unavailable: {e}", fill=(255, 255, 255))
    if TEST.practice_info is None and STORY:
        img = story.compose(img, TEST)
    else:
        overlay(img)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=85)
    return buf.getvalue()


def _publish() -> None:
    global _latest
    data = _render_now()
    with _lock:
        _latest = data


async def call(fn, *a, **kw):
    """Run fn on the MuJoCo thread."""
    return await asyncio.get_running_loop().run_in_executor(EXECUTOR, lambda: fn(*a, **kw))


def _run(realtime: bool, render_every: int) -> dict:
    n = [0]

    def on_step():
        n[0] += 1
        if render_every and n[0] % render_every == 0:
            _publish()

    BUSY.set()
    try:
        story.MARKS.clear()
        if realtime and STORY and TEST.state == "ready":
            story.MARKS["run_start"] = t0 = time.time()
            while time.time() - t0 < story.INTRO_S:   # title cards
                _publish()
                time.sleep(0.05)
        story.MARKS["play_start"] = time.time()
        res = TEST.run(realtime=realtime, on_step=on_step)
        story.MARKS["done"] = time.time()
        _publish()
    finally:
        BUSY.clear()
    return res


def _practice(song: str, attempts: int, seed: int, watch: str) -> dict:
    from .practice import practice
    n = [0]

    def on_step():
        n[0] += 1
        if n[0] % 2 == 0:
            _publish()

    def on_attempt(_):
        _publish()
        time.sleep(1.5)  # let piano-cam show the verdict

    last = attempts
    BUSY.set()
    try:
        return practice(TEST, song=song, attempts=attempts, seed=seed, on_step=on_step, on_attempt=on_attempt,
                        realtime=lambda a: watch == "all" or (watch == "some" and a in (0, 1, last)))
    finally:
        BUSY.clear()


async def practice(song: str = "twinkle", attempts: int = 12, seed: int = 1, watch: str = "some") -> dict:
    return await call(_practice, song, attempts, seed, watch)


async def reset(**kw) -> dict:
    story.MARKS.clear()
    out = await call(TEST.reset, **kw)
    await call(_publish)
    return out


async def run(realtime: bool = True, render_every: int = 2) -> dict:
    return await call(_run, realtime, render_every)


async def frame() -> bytes:
    """Latest frame; while a run is going, the one the run published (never blocks on the run)."""
    with _lock:
        data = _latest
    if data is not None and (TEST.state == "running" or BUSY.is_set()):
        return data
    await call(_publish)
    with _lock:
        return _latest
