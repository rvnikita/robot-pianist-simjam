"""One piano per module process, shared by the simjam-test service and the piano-cam camera.

All MuJoCo work (stepping and rendering) runs on one dedicated thread: OpenGL contexts are bound
to the thread that made them.
"""
from __future__ import annotations

import asyncio
import io
import os
import threading
from concurrent.futures import ThreadPoolExecutor

from PIL import Image, ImageDraw, ImageFont

from .task import PianistTest

EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mujoco")
TEST = PianistTest()
_lock = threading.Lock()
_latest: bytes | None = None
_renderers: dict = {}
CAMERA = os.environ.get("PIANO_CAMERA", "piano/closeup")
W, H = 960, 540
try:
    FONT = ImageFont.load_default(size=20)
except TypeError:  # Pillow < 10.1
    FONT = ImageFont.load_default()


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
    d = ImageDraw.Draw(img)
    st = TEST.status()
    line = f"{st.get('player', '')} / {st.get('song', '')}  {st['state']}  {int(100 * st['progress'])}%"
    if st["result"]:
        line = st["result"]["summary"]
    d.rectangle([0, H - 34, W, H], fill=(0, 0, 0))
    d.text((10, H - 29), line, font=FONT, fill=(255, 255, 255) if not st["result"] else (120, 255, 140) if st["result"]["passed"] else (255, 110, 110))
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

    res = TEST.run(realtime=realtime, on_step=on_step)
    _publish()
    return res


async def reset(**kw) -> dict:
    out = await call(TEST.reset, **kw)
    await call(_publish)
    return out


async def run(realtime: bool = True, render_every: int = 2) -> dict:
    return await call(_run, realtime, render_every)


async def frame() -> bytes:
    """Latest frame; while a run is going, the one the run published (never blocks on the run)."""
    with _lock:
        data = _latest
    if data is not None and TEST.state == "running":
        return data
    await call(_publish)
    with _lock:
        return _latest
