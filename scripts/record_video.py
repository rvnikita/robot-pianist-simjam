"""Record the demo video without viam-server: several reset+run cases back to back, piano-cam's view,
with audio synthesized from the keys the hands actually pressed. Needs ffmpeg.

    venv/bin/python scripts/record_video.py out.mp4
"""
import io
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from pianist import live  # noqa: E402
from pianist.sim import CONTROL_DT  # noqa: E402

CASES = [  # (song, player, noise)
    ("twinkle", "rl", 0.0),
    ("twinkle", "rl", 0.1),
    ("twinkle", "scripted", 0.0),
    ("twinkle", "idle", 0.0),
]
FPS, SR, HOLD_S = 20, 22050, 1.5


def tone(key: int, dur: float) -> np.ndarray:
    f = 27.5 * 2 ** (key / 12)  # key 0 = A0
    t = np.arange(int(dur * SR)) / SR
    env = np.exp(-3.0 * t) * np.minimum(1, t / 0.005)
    return env * (np.sin(2 * np.pi * f * t) + 0.3 * np.sin(4 * np.pi * f * t) + 0.1 * np.sin(6 * np.pi * f * t))


def main(out: str) -> None:
    frames, audio_events, t_off = [], [], 0.0
    for song, player, noise in CASES:
        live.TEST.reset(song=song, player=player, noise=noise)
        frames.append(live._render_now())
        down: dict[int, int] = {}

        def on_step():
            frames.append(live._render_now())

        live.TEST.run(on_step=on_step)
        presses = live.TEST.presses + [np.zeros(88, bool)]
        for t, p in enumerate(presses):
            for k in list(down):
                if not p[k]:
                    audio_events.append((t_off + down.pop(k) * CONTROL_DT, k, (t - 1) * CONTROL_DT - 0 + CONTROL_DT))
            for k in np.flatnonzero(p):
                down.setdefault(int(k), t)
        print(live.TEST.result["summary"])
        frames += [live._render_now()] * int(HOLD_S * FPS)  # hold on the result line
        t_off += (1 + len(live.TEST.score) + int(HOLD_S * FPS)) / FPS
    total = len(frames) / FPS
    audio = np.zeros(int(total * SR) + SR)
    for start, k, _ in audio_events:
        s = tone(k, 1.2)
        i = int((start + 1 / FPS) * SR)
        audio[i:i + len(s)] += s[: len(audio) - i]
    audio = (0.3 * audio / max(1e-6, np.abs(audio).max()) * 32767).astype(np.int16)
    wav = Path(out).with_suffix(".wav")
    import wave
    with wave.open(str(wav), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes(audio.tobytes())
    first = Image.open(io.BytesIO(frames[0]))
    p = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                          "-s", f"{first.width}x{first.height}", "-r", str(FPS), "-i", "-", "-i", str(wav),
                          "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", out], stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(np.asarray(Image.open(io.BytesIO(f)).convert("RGB")).tobytes())
    p.stdin.close(); p.wait()
    wav.unlink()
    print(f"{out}: {total:.1f} s")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "demo.mp4")
