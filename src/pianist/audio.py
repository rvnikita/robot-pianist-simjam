"""The piano's sound and a microphone that listens to it.

MuJoCo has no sound, so the piano makes it the way a real one does: a key sounds when it is struck,
i.e. when it reaches the bottom of its travel moving fast enough (a hammer needs speed; a slow,
mushy press is silent), louder the faster it was moving, and it stops when the key comes back up
(the damper). `render` turns those strikes into audio.

The test never looks at the keys after that: `transcribe` hears the audio and writes down the notes
it hears (pitch + onset time), like an automatic music transcriber, and `note_f1` compares them
with the notes the song asked for, using the standard music-transcription score (mir_eval's note
F1: right pitch, onset within ONSET_TOL_S).
"""
from __future__ import annotations

import io
import wave

import numpy as np

SR = 16000
MIN_STRIKE = 0.5       # rad/s: slower than this at the bottom and the key makes no sound
LOUD_STRIKE = 4.0      # rad/s: full volume
ONSET_TOL_S = 0.1      # a heard note matches a written one if the pitch is right and the onset within 100 ms
N_FFT, HOP = 4096, 160
ONSET_LAG_S = 0.0     # calibrated below against perfectly played songs  # 256 ms window (4 Hz bins: low left-hand notes need it), 10 ms hop
NAMES = ["A", "A#", "B", "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#"]


def key_name(k: int) -> str:
    """Key 0 = A0, 39 = C4 (middle C)."""
    return f"{NAMES[k % 12]}{(k + 9) // 12}"


def key_freq(k: int) -> float:
    return 27.5 * 2 ** (k / 12)


def parse_note(s: str) -> int:
    """'C4' / 'F#3' / 'Bb2' -> key index."""
    s = s.strip()
    name, octave = s[:-1], int(s[-1])
    flats = {"Db": "C#", "Eb": "D#", "Gb": "F#", "Ab": "G#", "Bb": "A#"}
    name = flats.get(name, name).upper()
    return NAMES.index(name) + 12 * octave - (12 if NAMES.index(name) >= 3 else 0)


def _tone(k: int, amp: float, dur: float, release_at: float | None) -> np.ndarray:
    f = key_freq(k)
    t = np.arange(int(dur * SR)) / SR
    env = amp * np.exp(-2.5 * t) * np.minimum(1, t / 0.004)
    if release_at is not None:  # damper: fast decay once the key is back up
        env *= np.where(t < release_at, 1.0, np.exp(-25 * (t - release_at)))
    partials = sum(a * np.sin(2 * np.pi * n * f * t) for n, a in ((1, 1.0), (2, 0.45), (3, 0.2), (4, 0.1)) if n * f < SR / 2)
    return (env * partials).astype(np.float32)


def strikes_to_notes(strikes: list[tuple[float, int, float]], releases: dict) -> list[tuple[float, int, float, float | None]]:
    """(onset_s, key, amplitude 0..1, held_s or None) for each strike that sounds."""
    out = []
    for i, (t, k, speed) in enumerate(strikes):
        if speed < MIN_STRIKE:
            continue
        amp = float(np.clip(0.25 + 0.75 * (speed - MIN_STRIKE) / (LOUD_STRIKE - MIN_STRIKE), 0.25, 1.0))
        rel = releases.get((k, i))
        out.append((t, k, amp, None if rel is None else max(0.03, rel - t)))
    return out


def render(notes: list[tuple[float, int, float, float | None]], duration: float) -> np.ndarray:
    audio = np.zeros(int((duration + 1.5) * SR), np.float32)
    for t, k, amp, held in notes:
        s = _tone(k, amp, 1.5, held)
        i = int(t * SR)
        audio[i:i + len(s)] += s[: max(0, len(audio) - i)]
    return audio


def wav_bytes(audio: np.ndarray) -> bytes:
    peak = max(1e-6, float(np.abs(audio).max()))
    pcm = (0.5 * audio / peak * 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes(pcm.tobytes())
    return buf.getvalue()


_W: np.ndarray | None = None


def _spectrogram(audio: np.ndarray) -> np.ndarray:
    x = np.concatenate([np.zeros(N_FFT // 2, np.float32), audio, np.zeros(N_FFT // 2, np.float32)])
    n = 1 + (len(x) - N_FFT) // HOP
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(n)[:, None]
    return np.abs(np.fft.rfft(x[idx] * np.hanning(N_FFT), axis=1)).T  # (freq, frames), frame i centred at i*HOP


def _templates() -> np.ndarray:
    """One spectrum per key: what that key sounds like (the instrument is known, as a real
    transcriber would be trained on the instrument)."""
    global _W
    if _W is None:
        cols = []
        for k in range(88):
            S = _spectrogram(_tone(k, 1.0, 0.4, None))
            cols.append(S[:, 5:20].mean(1))
        W = np.stack(cols, 1)
        _W = W / (np.linalg.norm(W, axis=0, keepdims=True) + 1e-9)
    return _W


def transcribe(audio: np.ndarray, iters: int = 60) -> list[tuple[float, int]]:
    """Notes heard: (onset_s, key). Non-negative decomposition of each frame onto the 88 key
    templates, then an onset wherever a key's activation jumps up."""
    W = _templates()
    V = _spectrogram(audio)
    H = np.full((88, V.shape[1]), 0.1, np.float32)
    WtV, WtW = W.T @ V, W.T @ W
    for _ in range(iters):  # multiplicative updates with W fixed
        H *= WtV / (WtW @ H + 1e-9)
    floor = 0.08 * H.max() if H.size else 0
    peak = H.copy()  # a key only counts where it beats both neighbours (semitone leakage)
    peak[1:] = np.maximum(peak[1:], 0); 
    neigh = np.zeros_like(H)
    neigh[1:] = np.maximum(neigh[1:], H[:-1]); neigh[:-1] = np.maximum(neigh[:-1], H[1:])
    notes = []
    for k in range(88):
        h = H[k]
        rise = h[4:] - h[:-4]  # 40 ms rise
        ok = (rise > floor) & (h[4:] > floor) & (h[4:] > neigh[k, 4:])
        last = -1e9
        for i in np.flatnonzero(ok):
            if i - last > 12:  # one onset per jump (120 ms)
                j = i + int(np.argmax(rise[i:i + 12]))  # where the rise is steepest
                notes.append((max(0.0, (j + 4) * HOP / SR - ONSET_LAG_S), k))
            last = i
    return sorted(notes)


def note_f1(reference: list[tuple[float, int]], heard: list[tuple[float, int]], tol: float = ONSET_TOL_S) -> dict:
    """mir_eval-style note matching on onset + pitch, one-to-one, closest onset first."""
    pairs = sorted((abs(rt - ht), i, j) for i, (rt, rk) in enumerate(reference)
                   for j, (ht, hk) in enumerate(heard) if rk == hk and abs(rt - ht) <= tol)
    used_r, used_h, errs = set(), set(), []
    for d, i, j in pairs:
        if i not in used_r and j not in used_h:
            used_r.add(i); used_h.add(j); errs.append(d)
    tp = len(used_r)
    p = tp / len(heard) if heard else (1.0 if not reference else 0.0)
    r = tp / len(reference) if reference else 1.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"music_f1": round(f, 3), "music_precision": round(p, 3), "music_recall": round(r, 3),
            "notes_heard": len(heard), "notes_written": len(reference), "notes_matched": tp,
            "onset_error_ms": round(1000 * float(np.mean(errs)), 1) if errs else None,
            "_matched": sorted(used_r)}
