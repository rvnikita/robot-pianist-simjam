"""Piano + two Shadow hands in plain MuJoCo (scene exported from RoboPianist, Apache-2.0).

Reimplements the bits of RoboPianist the test needs: 20 Hz control with 10 physics substeps,
key "pressed" = key joint within 0.5 degrees of full travel, key colouring, and RoboPianist's
per-step key precision / recall / F1 (sklearn binary average, zero_division=1).
"""
from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np

ASSETS = Path(__file__).resolve().parent.parent.parent / "assets"
N_KEYS = 88
KEY_THRESHOLD = 0.00872665  # 0.5 deg, as RoboPianist
CONTROL_DT = 0.05
TIPS = ("thdistal_site", "ffdistal_site", "mfdistal_site", "rfdistal_site", "lfdistal_site")
HANDS = ("rh_shadow_hand", "lh_shadow_hand")  # fingering 0-4 right (thumb..little), 5-9 left
GREEN, RED = np.array([0.2, 0.85, 0.3, 1.0]), np.array([0.9, 0.2, 0.2, 1.0])


def songs() -> list[str]:
    return sorted(p.stem for p in (ASSETS / "songs").glob("*.json"))


def load_song(name: str, buffer_s: float = 0.0) -> list[list[tuple[int, int]]]:
    """Per control step, the (key, finger) pairs that should be down. `buffer_s` of silence first."""
    path = ASSETS / "songs" / f"{name}.json"
    if not path.exists():
        raise ValueError(f"unknown song {name!r}; have {songs()}")
    notes = [[tuple(kf) for kf in step] for step in json.loads(path.read_text())["notes"]]
    return [[] for _ in range(int(round(buffer_s / CONTROL_DT)))] + notes


class PianoSim:
    def __init__(self, scene: Path | None = None, forearm_reach: float = 0.0, gravity_compensation: bool = True):
        """forearm_reach > 0 lets each forearm also slide that far toward the player (m)."""
        self.m = mujoco.MjModel.from_xml_path(str(scene or ASSETS / "scene" / "piano_scene.xml"))
        self.m.vis.global_.offwidth, self.m.vis.global_.offheight = 1280, 720
        self.d = mujoco.MjData(self.m)
        m = self.m
        self.n_sub = int(round(CONTROL_DT / m.opt.timestep))
        jid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
        self.key_jnt = np.array([jid(f"piano/{'black' if self._black(k) else 'white'}_joint_{k}") for k in range(N_KEYS)])
        self.key_qadr = m.jnt_qposadr[self.key_jnt]
        self.key_dadr = m.jnt_dofadr[self.key_jnt]
        self.key_max = m.jnt_range[self.key_jnt, 1].copy()
        self.key_min = m.jnt_range[self.key_jnt, 0].copy()
        self.key_geom = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM,
                                  f"piano/{'black' if self._black(k) else 'white'}_key_geom_{k}") for k in range(N_KEYS)])
        self.key_rgba = m.geom_rgba[self.key_geom].copy()
        self.hand_acts = [np.array([i for i in range(m.nu) if mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i).startswith(h + "/")])
                          for h in HANDS]
        self.acts = np.concatenate(self.hand_acts)
        self.stock_ctrlrange = m.actuator_ctrlrange[self.acts].copy()
        self.tips = [np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, f"{h}/{t}") for t in TIPS]) for h in HANDS]
        if forearm_reach > 0:
            for h in HANDS:
                a = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{h}/forearm_ty")
                j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{h}/forearm_ty")
                m.actuator_ctrlrange[a, 0] = -forearm_reach
                m.jnt_range[j, 0] = -forearm_reach
        if not gravity_compensation:
            m.body_gravcomp[:] = 0
        self.ctrlrange = m.actuator_ctrlrange[self.acts].copy()
        self.reset()

    @staticmethod
    def _black(k: int) -> bool:
        return (k + 9) % 12 in (1, 3, 6, 8, 10)  # key 0 = A0

    def reset(self) -> None:
        mujoco.mj_resetData(self.m, self.d)
        self.m.geom_rgba[self.key_geom] = self.key_rgba
        mujoco.mj_forward(self.m, self.d)
        self.t = 0
        self.pressed = np.zeros(N_KEYS, bool)
        # what the piano's hammers do, for the microphone: strikes (time_s, key, speed rad/s) and,
        # per strike index, when that key came back up
        self.strikes: list[tuple[float, int, float]] = []
        self.releases: dict[tuple[int, int], float] = {}
        self._down = np.zeros(N_KEYS, bool)
        self._speed = np.zeros(N_KEYS)
        self._open: dict[int, int] = {}

    def key_activation(self) -> np.ndarray:
        q = np.clip(self.d.qpos[self.key_qadr], self.key_min, self.key_max)
        return np.abs(q - self.key_max) <= KEY_THRESHOLD

    def step(self, ctrl: np.ndarray, expected: set[int] | None = None) -> np.ndarray:
        """Apply 44 actuator targets (right hand then left), advance one control step, return pressed keys."""
        self.d.ctrl[self.acts] = np.clip(ctrl, self.ctrlrange[:, 0], self.ctrlrange[:, 1])
        for _ in range(self.n_sub):
            mujoco.mj_step(self.m, self.d)
            self._listen()
        self.pressed = self.key_activation()
        self.t += 1
        rgba = self.key_rgba.copy()
        for k in np.flatnonzero(self.pressed):
            rgba[k] = GREEN if expected is None or k in expected else RED
        self.m.geom_rgba[self.key_geom] = rgba
        return self.pressed

    def _listen(self) -> None:
        """After each physics substep: a key reaching the bottom is a strike, at the fastest downward
        speed it had on the way; coming back up releases it."""
        v = self.d.qvel[self.key_dadr]
        self._speed = np.where(v > 0, np.maximum(self._speed, v), 0.0)
        down = self.key_activation()
        t = self.d.time
        for k in np.flatnonzero(down & ~self._down):
            self._open[int(k)] = len(self.strikes)
            self.strikes.append((t, int(k), float(self._speed[k])))
            self._speed[k] = 0.0
        for k in np.flatnonzero(self._down & ~down):
            i = self._open.pop(int(k), None)
            if i is not None:
                self.releases[(int(k), i)] = t
        self._down = down

    def fingertips(self, hand: int) -> np.ndarray:
        return self.d.site_xpos[self.tips[hand]].copy()

    def key_top(self, key: int) -> np.ndarray:
        g = self.key_geom[key]
        p = self.d.geom_xpos[g].copy()
        p[2] += self.m.geom_size[g][2]
        return p


def key_metrics(score: list[list[tuple[int, int]]], presses: list[np.ndarray]) -> dict:
    """RoboPianist's metric: mean over control steps of binary precision/recall/F1 (zero_division=1)."""
    P, R, F = [], [], []
    for notes, pr in zip(score, presses):
        gt = {k for k, _ in notes}
        pd = set(np.flatnonzero(pr).tolist())
        tp = len(gt & pd)
        p = tp / len(pd) if pd else 1.0
        r = tp / len(gt) if gt else 1.0
        f = 2 * p * r / (p + r) if (p + r) else 0.0
        if not pd and not gt:
            f = 1.0
        P.append(p); R.append(r); F.append(f)
    spans, open_ = [], {}
    for t, notes in enumerate(score + [[]]):
        keys = {k for k, _ in notes}
        for k in list(open_):
            if k not in keys:
                spans.append((k, open_.pop(k), t))
        for k in keys:
            open_.setdefault(k, t)
    hit = sum(any(presses[t][k] for t in range(a, min(b, len(presses)))) for k, a, b in spans)
    return {"precision": float(np.mean(P)), "recall": float(np.mean(R)), "f1": float(np.mean(F)),
            "notes_total": len(spans), "notes_hit": int(hit)}
