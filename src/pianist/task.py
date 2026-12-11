"""The Sim Jam test: reset the piano scene for a song and player, play it once, PASS or FAIL on F1."""
from __future__ import annotations

import time
from typing import Callable

import numpy as np

from . import audio
from .players import PLAYERS
from .sim import CONTROL_DT, PianoSim, key_metrics, load_song, songs

DEFAULT_PASS_F1 = 0.6


class PianistTest:
    def __init__(self, pass_f1: float = DEFAULT_PASS_F1):
        self.pass_f1 = pass_f1
        self.sims: dict[str, PianoSim] = {}
        self.sim: PianoSim | None = None
        self.state = "idle"
        self.result: dict | None = None
        self.progress = 0.0
        self.cfg: dict = {}
        self.audio = None   # what piano-mic recorded during the last run
        self.heard: list[tuple[float, int]] = []
        self.matched: set[int] = set()
        self.learned: dict[str, dict] = {}   # song -> per-note aim learned by practice
        self.practice_info: dict | None = None

    def reset(self, song: str = "twinkle", player: str = "rl", noise: float = 0.0, seed: int = 0,
              aim: dict | None = None) -> dict:
        if player == "practiced":  # the scripted player with the aim practice learned
            if song not in self.learned:
                raise ValueError(f"no practice for {song!r} yet: run the practice command first")
            player, aim = "scripted", self.learned[song]
        if player not in PLAYERS:
            raise ValueError(f"unknown player {player!r}; have {sorted(PLAYERS)}")
        if player == "rl" and song != "twinkle":
            raise ValueError("the rl player only knows 'twinkle' (its rollout was trained for it)")
        # The scripted player needs the forearms to slide 6 cm toward the player to reach the front
        # of the white keys, and was tuned without gravity compensation. The RL rollout was trained
        # on the stock hands (gravity compensated, stock forearm range).
        variant = "scripted" if player in ("scripted", "random") else "stock"
        if variant not in self.sims:
            self.sims[variant] = (PianoSim(forearm_reach=0.06, gravity_compensation=False) if variant == "scripted"
                                  else PianoSim())
        self.sim = self.sims[variant]
        self.sim.reset()
        self.score = load_song(song, buffer_s=0.5 if variant == "scripted" else 0.0)
        kw = (dict(noise=noise, seed=seed) if player == "rl" else dict(seed=seed) if player == "random"
              else dict(aim=aim) if player == "scripted" else {})
        self.player = PLAYERS[player](self.sim, self.score, **kw)
        self.presses: list[np.ndarray] = []
        self.cfg = dict(song=song, player=player, noise=noise, seed=seed)
        self.audio, self.heard = None, []
        self.practice_info = None  # practice() sets it again after each of its resets
        self.state, self.result, self.progress = "ready", None, 0.0
        return {"state": self.state, **self.cfg, "steps": len(self.score), "seconds": len(self.score) * CONTROL_DT,
                "songs": songs(), "players": sorted(PLAYERS)}

    def run(self, realtime: bool = False, on_step: Callable[[], None] | None = None) -> dict:
        if self.state != "ready":
            raise RuntimeError("call reset first")
        self.state = "running"
        t0 = time.time()
        sim = self.sim
        for t, notes in enumerate(self.score):
            ctrl = self.player.act(sim, t)
            self.presses.append(sim.step(ctrl, expected={k for k, _ in notes}).copy())
            self.progress = (t + 1) / len(self.score)
            if on_step:
                on_step()
            if realtime:
                time.sleep(max(0.0, t0 + (t + 1) * CONTROL_DT - time.time()))
        k = key_metrics(self.score, self.presses)
        # The verdict is by ear: render what the hammers struck, transcribe it, compare with the score.
        notes = audio.strikes_to_notes(sim.strikes, sim.releases)
        self.audio = audio.render(notes, len(self.score) * CONTROL_DT)
        self.heard = audio.transcribe(self.audio)
        written = self.written_notes()
        music = audio.note_f1(written, self.heard)
        self.matched = set(music.pop("_matched"))
        passed = music["music_f1"] >= self.pass_f1
        wrong = int(sum(len(set(np.flatnonzero(p)) - {kk for kk, _ in n}) for n, p in zip(self.score, self.presses)))
        self.result = {
            "passed": passed,
            "summary": (f"{'PASS' if passed else 'FAIL'}: {self.cfg['player']} played {self.cfg['song']}: heard "
                        f"{music['notes_matched']}/{music['notes_written']} notes right, {music['notes_heard'] - music['notes_matched']} wrong, "
                        f"music F1 {music['music_f1']:.2f} (need >= {self.pass_f1})"),
            "metrics": {**music,
                        "silent_presses": sum(1 for _, _, v in sim.strikes if v < audio.MIN_STRIKE),
                        **{f"key_{kk}": round(v, 3) if isinstance(v, float) else v for kk, v in k.items()},
                        "wrong_key_steps": wrong, "sim_seconds": round(len(self.score) * CONTROL_DT, 2),
                        "wall_seconds": round(time.time() - t0, 2)},
            "heard": " ".join(audio.key_name(kk) for _, kk in self.heard[:60]),
            **self.cfg,
        }
        self.state = "done"
        return self.result

    def written_notes(self) -> list[tuple[float, int]]:
        """(onset_s, key) of every note in the score: the middle of the control step it starts in."""
        out, prev = [], set()
        for t, notes in enumerate(self.score):
            keys = {kk for kk, _ in notes}
            out += [((t + 0.5) * CONTROL_DT, kk) for kk in sorted(keys - prev)]
            prev = keys
        return out

    def note_ids(self) -> list[tuple[int, int]]:
        """(start_step, key) of each written note, in written_notes() order."""
        out, prev = [], set()
        for t, notes in enumerate(self.score):
            keys = {kk for kk, _ in notes}
            out += [(t, kk) for kk in sorted(keys - prev)]
            prev = keys
        return out

    def status(self) -> dict:
        return {"state": self.state, "progress": round(self.progress, 3), **self.cfg, "result": self.result}
