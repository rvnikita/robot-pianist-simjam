"""Players: produce 44 actuator targets per control step for a PianoSim.

- `rl`: the pretrained RoboPianist policy's rollout for `twinkle` (open-loop action replay,
  canonical [-1, 1] actions scaled to the stock actuator ranges). Twinkle only.
- `scripted`: no learning. Score + fingering -> fingertip targets (hover over the next key, press
  into the current one) -> damped-least-squares IK in actuator space. Any song.
- `idle`: hands stay put (negative control; must FAIL).
"""
from __future__ import annotations

import mujoco
import numpy as np

from .sim import ASSETS, PianoSim

HOVER, PRESS, GATE, LOOKAHEAD_S, WHITE_X = 0.02, 0.025, 0.012, 0.4, 0.02
KEY_TOP, IDLE_Z, IDLE_W, BOOST, MU = 0.0225, 0.03, 0.5, 1.0, 2e-3


class IdlePlayer:
    name = "idle"

    def __init__(self, sim: PianoSim, score):
        self.ctrl = sim.d.ctrl[sim.acts].copy()

    def act(self, sim: PianoSim, t: int) -> np.ndarray:
        return self.ctrl


class RLRolloutPlayer:
    name = "rl"

    def __init__(self, sim: PianoSim, score, noise: float = 0.0, seed: int = 0):
        self.actions = np.load(ASSETS / "policies" / "twinkle_rl_rollout.npy", allow_pickle=False)[:, :44]
        if noise:
            self.actions = self.actions + np.random.default_rng(seed).normal(0, noise, self.actions.shape)
        lo, hi = sim.stock_ctrlrange[:, 0], sim.stock_ctrlrange[:, 1]
        self.ctrl = lo + (np.clip(self.actions, -1, 1) + 1) / 2 * (hi - lo)

    def act(self, sim: PianoSim, t: int) -> np.ndarray:
        return self.ctrl[min(t, len(self.ctrl) - 1)]


class RandomPlayer:
    """Knows nothing: smooth random motor commands (attempt 0 of `practice`)."""
    name = "random"

    def __init__(self, sim: PianoSim, score, seed: int = 0):
        rng = np.random.default_rng(seed)
        lo, hi = sim.m.actuator_ctrlrange[sim.acts, 0], sim.m.actuator_ctrlrange[sim.acts, 1]
        u, out = rng.uniform(0, 1, len(lo)), []
        for _ in range(len(score)):
            u = np.clip(u + rng.normal(0, 0.15, len(lo)), 0, 1)
            out.append(lo + u * (hi - lo))
        self.ctrl = out

    def act(self, sim: PianoSim, t: int) -> np.ndarray:
        return self.ctrl[min(t, len(self.ctrl) - 1)]


def note_starts(score) -> dict:
    """(step, key) -> the step that note started in (a held key is one note)."""
    out, prev = {}, {}
    for t, notes in enumerate(score):
        cur = {}
        for k, _ in notes:
            cur[k] = prev.get(k, t)
            out[(t, k)] = cur[k]
        prev = cur
    return out


class _HandIK:
    """Damped least squares on one hand's actuator targets u, with q_hand = T @ u (tendons split)."""

    def __init__(self, sim: PianoSim, hand: int):
        m = self.m = sim.m
        self.acts, self.sites = sim.hand_acts[hand], sim.tips[hand]
        self.lo, self.hi = m.actuator_ctrlrange[self.acts, 0], m.actuator_ctrlrange[self.acts, 1]
        entries = []
        for i, a in enumerate(self.acts):
            if m.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT:
                j = m.actuator_trnid[a][0]
                entries.append((m.jnt_qposadr[j], m.jnt_dofadr[j], i, 1.0))
            else:
                t = m.actuator_trnid[a][0]
                adr, num = m.tendon_adr[t], m.tendon_num[t]
                for w in range(adr, adr + num):
                    j = m.wrap_objid[w]
                    entries.append((m.jnt_qposadr[j], m.jnt_dofadr[j], i, 1.0 / (num * m.wrap_prm[w])))
        self.qadr = np.array(sorted({e[0] for e in entries}))
        dadr = sorted({e[1] for e in entries})
        self.dadr = np.array(dadr)
        self.T = np.zeros((len(dadr), len(self.acts)))
        for _, da, i, w in entries:
            self.T[dadr.index(da), i] = w
        self.Tpinv = np.linalg.pinv(self.T)
        self.rest = np.clip(np.zeros(len(self.acts)), self.lo, self.hi)
        self.d = mujoco.MjData(m)

    def solve(self, qpos, u0, targets, weights, iters=8, lam=1e-3):
        d, u = self.d, u0.copy()
        d.qpos[:] = qpos
        jac = np.zeros((3, self.m.nv))
        for _ in range(iters):
            d.qpos[self.qadr] = self.T @ u
            mujoco.mj_kinematics(self.m, d)
            mujoco.mj_comPos(self.m, d)
            JJ, ee = [], []
            for k, s in enumerate(self.sites):
                w = np.broadcast_to(np.asarray(weights[k], float), (3,))
                if w.sum() <= 0:
                    continue
                mujoco.mj_jacSite(self.m, d, jac, None, s)
                JJ.append(w[:, None] * (jac[:, self.dadr] @ self.T))
                ee.append(w * (targets[k] - d.site_xpos[s]))
            J, e = np.vstack(JJ), np.concatenate(ee)
            H = J.T @ J + (lam + MU) * np.eye(len(u))
            u = np.clip(u + np.linalg.solve(H, J.T @ e - MU * (u - self.rest)), self.lo, self.hi)
        return u


class ScriptedPlayer:
    name = "scripted"

    def __init__(self, sim: PianoSim, score, aim: dict | None = None):
        """aim: optional per-note correction {(start_step, key): (dx, dy, dz) in m} added to that
        note's fingertip target (what `practice` learns from the microphone)."""
        self.score = score
        self.aim = aim or {}
        self.start = note_starts(score)
        self.iks = [_HandIK(sim, h) for h in range(2)]
        self.u = [np.clip(sim.d.ctrl[ik.acts], ik.lo, ik.hi) for ik in self.iks]
        self.n_ahead = int(LOOKAHEAD_S / 0.05)

    def _key_target(self, sim, key, step):
        p = sim.key_top(key)
        if not sim._black(key):
            p[0] += WHITE_X
        a = self.aim.get((self.start.get((step, key), step), key))
        if a is not None:
            p = p + a
        return p

    def _plan(self, sim, t, hand, tips):
        notes = self.score
        targets, weights, idle = tips.copy(), np.zeros(5), np.zeros(5, bool)
        for f in range(5):
            fid = f + 5 * hand
            cur = [k for k, fg in notes[t] if fg == fid] if t < len(notes) else []
            if cur and t + 1 < len(notes) and not any(k == cur[0] for k, _ in notes[t + 1]):
                cur = []  # release just before the note ends so a repeat re-strikes
            if cur:
                tgt = self._key_target(sim, cur[0], t)
                tgt[2] += HOVER if np.linalg.norm(tips[f, :2] - tgt[:2]) > GATE else -PRESS
                targets[f], weights[f] = tgt, 1.0
                continue
            nxt = next(((ks[0], s) for s, ks in ((s, [k for k, fg in notes[s] if fg == fid])
                        for s in range(t + 1, min(len(notes), t + 1 + self.n_ahead))) if ks), None)
            if nxt is not None:
                tgt = self._key_target(sim, nxt[0], nxt[1])
                tgt[2] += HOVER
                targets[f], weights[f] = tgt, 1.0
            else:
                idle[f] = True
        return targets, weights, idle

    def act(self, sim: PianoSim, t: int) -> np.ndarray:
        t = min(t, len(self.score) - 1)
        out = []
        for h, ik in enumerate(self.iks):
            targets, weights, idle = self._plan(sim, t, h, sim.fingertips(h))
            if weights.sum() == 0:
                self.u[h] = 0.9 * self.u[h] + 0.1 * ik.rest
            else:
                W = [np.full(3, w) for w in weights]
                for f in np.flatnonzero(idle):
                    targets[f] = np.array([0, 0, KEY_TOP + IDLE_Z])
                    W[f] = np.array([0, 0, IDLE_W])
                self.u[h] = ik.solve(sim.d.qpos.copy(), self.u[h], targets, W)
            qa = ik.Tpinv @ sim.d.qpos[ik.qadr]
            out.append(np.clip(self.u[h] + BOOST * (self.u[h] - qa), ik.lo, ik.hi))
        return np.concatenate(out)


PLAYERS = {"rl": RLRolloutPlayer, "scripted": ScriptedPlayer, "idle": IdlePlayer, "random": RandomPlayer}
