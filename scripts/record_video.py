"""Record the demo video without viam-server: title cards, a practice session (random motion ->
PASS, learning only from the microphone), then the RL policy for comparison, all in piano-cam's view. The soundtrack is exactly what piano-mic recorded in each run (the audio
the test transcribes and scores). Needs ffmpeg.

    venv/bin/python scripts/record_video.py out.mp4
"""
import io
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from pianist import audio, live  # noqa: E402

FPS = 20
W, H = live.W, live.H
PRACTICE = dict(song="twinkle", attempts=12, seed=1)
FULL = {0, 1}            # practice attempts shown whole, in real time (plus the first PASS)
SHORT_S = 3.0            # other attempts: their first seconds, then the verdict
CASES = [  # (song, player, noise, caption)
    ("twinkle", "rl", 0.0, "For comparison: RoboPianist's policy, trained with RL for hours on GPUs"),
    ("twinkle", "rl", 0.1, "The same policy + 10% random noise on its motor commands"),
]
CARDS_START = [
    (4.0, ["Robot Pianist", "", "A Viam Sim Jam test: can two robot hands play a song?",
           "MuJoCo simulation, packaged as a Viam module"]),
    (6.0, ["Why it's hard", "",
           "Two Shadow Dexterous Hands: 24 joints each, 22 motors each (44 in all)",
           "The last two joints of each finger share one tendon-driven motor",
           "Fingertips 1.5 cm wide, white keys 2.3 cm, black keys 1 cm: mm matter",
           "New motor targets every 50 ms; the right keys at the right moment"]),
    (7.0, ["Judged by ear: PASS or FAIL", "",
           "piano-mic, a simulated microphone, hears the piano:",
           "a key sounds only when struck fast enough, louder when faster",
           "It writes down the notes it hears (pitch + onset) and compares them",
           "with the score: music F1 >= 0.6 is PASS, anything less is FAIL"]),
    (6.0, ["Learning by ear", "",
           "Attempt 0 knows nothing: random motor commands",
           "Then it reads the score but its aim is off, note by note",
           "After each attempt the only feedback is the microphone:",
           "notes heard right are kept, wrong ones are re-aimed"]),
]
CARDS_END = [
    (6.0, ["reset -> run -> PASS / FAIL", "",
           "Viam module hackathons:robot-pianist: simjam-test (reset, run, status, practice),",
           "piano-cam, piano-mic, right-hand and left-hand (arm components), piano-world (3D)",
           "", "github.com/rvnikita/robot-pianist-simjam"]),
]


def font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


F_BIG, F_MED, F_CAP = font(44), font(26), font(24)


def card(lines) -> np.ndarray:
    img = Image.new("RGB", (W, H), (14, 16, 22))
    d = ImageDraw.Draw(img)
    y = 110
    for i, line in enumerate(lines):
        f = F_BIG if i == 0 else F_MED
        d.text((60, y), line, font=f, fill=(255, 255, 255) if i == 0 else (205, 215, 230))
        y += 70 if i == 0 else 40
    return np.asarray(img)


def captioned(jpeg: bytes, caption: str | None) -> np.ndarray:
    img = Image.open(io.BytesIO(jpeg)).convert("RGB")
    if caption:
        d = ImageDraw.Draw(img)
        d.rectangle([0, H - 80, W, H - 36], fill=(0, 0, 0))
        d.text((14, H - 71), caption, font=F_CAP, fill=(255, 225, 120))
    return np.asarray(img)


class Out:
    """Frames stream to a raw file (a 100 s video would not fit in memory), sound to a list."""

    def __init__(self, raw: Path):
        self.fh, self.sound, self.n = open(raw, "wb"), [], 0

    def frame(self, f: np.ndarray, times: int = 1) -> None:
        b = np.ascontiguousarray(f, dtype=np.uint8).tobytes()
        for _ in range(times):
            self.fh.write(b)
        self.n += times

    def clip(self, jpegs, rec, caption=None, seconds=None) -> None:
        if seconds is not None:
            jpegs = jpegs[: int(seconds * FPS)]
        for j in jpegs:
            self.frame(captioned(j, caption))
        n = int(len(jpegs) / FPS * audio.SR)
        self.sound.append(np.pad(rec[:n], (0, max(0, n - len(rec)))))

    def hold(self, f: np.ndarray, seconds: float) -> None:
        k = int(round(seconds * FPS))
        self.frame(f, k)
        self.sound.append(np.zeros(int(k / FPS * audio.SR), np.float32))


def main(out: str) -> None:
    from pianist.practice import practice
    raw = Path(out).with_suffix(".rgb")
    o = Out(raw)
    for secs, lines in CARDS_START:
        o.hold(card(lines), secs)

    takes, clip = [], []
    def on_step():
        clip.append(live._render_now())
    def on_attempt(h):
        takes.append((list(clip), live.TEST.audio.copy(), live._render_now(), h))
        clip.clear()
    res = practice(live.TEST, on_step=on_step, on_attempt=on_attempt, **PRACTICE)
    print(res["summary"])
    first = res["first_pass_attempt"]
    for jpegs, rec, verdict, h in takes:
        a = h["attempt"]
        if a in FULL or a == first:
            o.clip(jpegs, rec)
            o.hold(captioned(verdict, None), 2.5 if a != first else 4.0)
        elif a < first or first < 0:
            o.clip(jpegs, rec, seconds=SHORT_S)
            o.hold(captioned(verdict, None), 1.2)
        else:
            o.hold(captioned(verdict, None), 0.7)

    for song, player, noise, caption in CASES:
        live.TEST.reset(song=song, player=player, noise=noise)
        jpegs = [live._render_now()]
        live.TEST.run(on_step=lambda: jpegs.append(live._render_now()))
        o.clip(jpegs, live.TEST.audio, caption)
        print(live.TEST.result["summary"])
        o.hold(captioned(live._render_now(), caption), 3.0)
    for secs, lines in CARDS_END:
        o.hold(card(lines), secs)
    o.fh.close()

    track = np.concatenate(o.sound)
    track = (0.45 * track / max(1e-6, float(np.abs(track).max())) * 32767).astype(np.int16)
    wav = Path(out).with_suffix(".wav")
    with wave.open(str(wav), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(audio.SR); w.writeframes(track.tobytes())
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                    "-r", str(FPS), "-i", str(raw), "-i", str(wav), "-c:v", "libx264", "-preset", "veryfast",
                    "-pix_fmt", "yuv420p", "-ar", "44100", "-c:a", "aac", "-shortest", out], check=True)  # the aac encoder hangs on 16 kHz input
    raw.unlink()
    wav.unlink()
    print(f"{out}: {o.n / FPS:.1f} s")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "demo.mp4")
    sys.stdout.flush()
    import os
    os._exit(0)  # the MuJoCo worker thread would keep the process alive
