"""The Sim Jam test: reset the piano scene for a song and player, play it once, PASS or FAIL on F1."""
from __future__ import annotations

import time
from typing import Callable

import numpy as np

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

    def reset(self, song: str = "twinkle", player: str = "rl", noise: float = 0.0, seed: int = 0) -> dict:
        if player not in PLAYERS:
            raise ValueError(f"unknown player {player!r}; have {sorted(PLAYERS)}")
        if player == "rl" and song != "twinkle":
            raise ValueError("the rl player only knows 'twinkle' (its rollout was trained for it)")
        # The scripted player needs the forearms to slide 6 cm toward the player to reach the front
        # of the white keys, and was tuned without gravity compensation. The RL rollout was trained
        # on the stock hands (gravity compensated, stock forearm range).
        variant = "scripted" if player == "scripted" else "stock"
        if variant not in self.sims:
            self.sims[variant] = (PianoSim(forearm_reach=0.06, gravity_compensation=False) if variant == "scripted"
                                  else PianoSim())
        self.sim = self.sims[variant]
        self.sim.reset()
        self.score = load_song(song, buffer_s=0.5 if player == "scripted" else 0.0)
        kw = dict(noise=noise, seed=seed) if player == "rl" else {}
        self.player = PLAYERS[player](self.sim, self.score, **kw)
        self.presses: list[np.ndarray] = []
        self.cfg = dict(song=song, player=player, noise=noise, seed=seed)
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
        m = key_metrics(self.score, self.presses)
        passed = m["f1"] >= self.pass_f1
        wrong = int(sum(len(set(np.flatnonzero(p)) - {k for k, _ in n}) for n, p in zip(self.score, self.presses)))
        self.result = {
            "passed": passed,
            "summary": (f"{'PASS' if passed else 'FAIL'}: {self.cfg['player']} played {self.cfg['song']} with key-press "
                        f"F1 {m['f1']:.2f} (need >= {self.pass_f1}), {m['notes_hit']}/{m['notes_total']} notes hit"),
            "metrics": {**{k: round(v, 3) if isinstance(v, float) else v for k, v in m.items()},
                        "wrong_key_steps": wrong, "sim_seconds": round(len(self.score) * CONTROL_DT, 2),
                        "wall_seconds": round(time.time() - t0, 2)},
            **self.cfg,
        }
        self.state = "done"
        return self.result

    def status(self) -> dict:
        return {"state": self.state, "progress": round(self.progress, 3), **self.cfg, "result": self.result}
