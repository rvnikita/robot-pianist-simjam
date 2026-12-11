"""Practice: learn a song by ear, by trial and error.

Attempt 0 knows nothing: random motor commands. From attempt 1 the hands read the score (which key,
which finger, when) and reach for each note with inverse kinematics, but their aim is off: each
note gets a random correction (up to a key's width sideways, and in depth and height). After every
attempt the only feedback is the microphone: the notes it heard right keep their aim; the ones it
heard wrong or not at all get a new random aim, from a range that narrows as practice goes on. The
test is the same as `run`: music F1 >= 0.6 passes.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

SIGMA0 = np.array([0.01, 0.02, 0.008])  # m: depth, sideways (white key 2.3 cm), height
DECAY = 0.8


def practice(test, song: str = "twinkle", attempts: int = 12, seed: int = 0,
             on_step: Callable[[], None] | None = None,
             on_attempt: Callable[[dict], None] | None = None,
             realtime: Callable[[int], bool] = lambda a: False) -> dict:
    rng = np.random.default_rng(seed)
    history, aim, best = [], None, None
    for a in range(attempts + 1):
        if a == 0:
            test.reset(song=song, player="random", seed=seed)
        else:
            ids = test.note_ids()
            if aim is None:
                aim = {n: rng.normal(0, SIGMA0) for n in ids}
            else:
                sigma = SIGMA0 * DECAY ** (a - 1)
                aim = {n: (aim[n] if i in last_matched else rng.normal(0, sigma)) for i, n in enumerate(ids)}
            test.reset(song=song, player="scripted", aim=aim)
        test.practice_info = {"attempt": a, "attempts": attempts, "history": history}
        res = test.run(realtime=realtime(a), on_step=on_step)
        last_matched = set(test.matched)
        m = res["metrics"]
        h = {"attempt": a, "music_f1": m["music_f1"], "passed": res["passed"],
             "notes_right": m["notes_matched"], "notes_written": m["notes_written"],
             "notes_wrong": m["notes_heard"] - m["notes_matched"]}
        history.append(h)
        if a and (best is None or m["music_f1"] > best[0]):
            best = (m["music_f1"], dict(aim))
        if on_attempt:
            on_attempt(h)
    test.learned[song] = best[1] if best else {}
    first = next((h["attempt"] for h in history if h["passed"]), None)
    test.practice_info = {"attempt": attempts, "attempts": attempts, "history": history, "done": True}
    return {"passed": first is not None,
            "summary": (f"{'PASS' if first is not None else 'FAIL'}: practised {song} by ear: F1 "
                        + " -> ".join(f"{h['music_f1']:.2f}" for h in history)
                        + (f"; first PASS on attempt {first}" if first is not None else "")),
            "history": history, "first_pass_attempt": first if first is not None else -1}
