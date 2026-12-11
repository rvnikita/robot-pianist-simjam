# Decisions

## 2026-12-11 — Own MuJoCo in the module instead of viam-labs:mujoco-sim
**Decision:** The module runs the piano + hands MJCF itself (plain `mujoco`), not as a scene/robot in mujoco-sim.
**Why:** mujoco-sim arms need one position actuator per joint, and the Shadow hand couples two finger joints per tendon actuator; key-press state also needs 88 joint readouts. Doing it in-process was the only way to finish in an afternoon. Revisit: hands as mujoco-sim arm limbs with a decoupled MJCF.

## 2026-12-11 — Export RoboPianist to plain MJCF + JSON, no robopianist/dm_control at runtime
**Decision:** `scripts/export_assets.py` exports the scene, songs and rollout once; the module reimplements key activation, colouring and the metric.
**Why:** dm_control/robopianist are heavy to install and package. Verified the port reproduces the RL rollout exactly (F1 0.888, 34/34).

## 2026-12-11 — Player-specific robot variants
**Decision:** `scripted` gets forearms that slide 6 cm further back and no gravity compensation; `rl` gets the stock hands.
**Why:** the open-loop RL rollout only reproduces on the stock model; the IK player can't reach the front of the white keys on the stock forearm range (1/34 notes) and was tuned without gravity compensation. Documented in README.

## 2026-12-11 — Pass threshold F1 >= 0.6
**Decision:** default `pass_f1` 0.6.
**Why:** separates RL (0.89) and scripted (0.66) on Twinkle from idle (0.06) and RL with 10% action noise (0.47). The scripted margin is thin and it fails other songs, which makes them challenges.
