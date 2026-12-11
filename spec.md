# robot-pianist-simjam: spec

Viam Sim Jam (2026-12-11) project. A Viam Python module (`hackathons:robot-pianist`) that runs a
MuJoCo piano with two Shadow hands in-process and exposes the `simjam-test` service (reset / run /
status, PASS when key-press F1 >= `pass_f1`), the `piano-cam` camera and the `piano-world` world state store (the 3D scene). User docs: README.md.

## Map

| Path | Owns |
| --- | --- |
| `src/main.py` | Module entry point |
| `src/models/simjam_test.py` | The service: attributes (`song`, `player`, `pass_f1`), DoCommand routing |
| `src/models/piano_cam.py` | Camera: serves `live.frame()` |
| `src/models/piano_world.py` | World state store for the Viam app's 3D scene: every visible geom (hand meshes as PLY, keys as boxes) streamed with live poses; a key that changes colour is removed and re-added. Reads `sim.d` without the MuJoCo thread (a run holds it) |
| `src/pianist/live.py` | The one shared `PianistTest` per process; all MuJoCo work on one thread; latest JPEG |
| `src/pianist/task.py` | `PianistTest`: reset (song, player, robot variant), run (step loop, realtime pacing), result |
| `src/pianist/sim.py` | `PianoSim` (plain MuJoCo: substeps, key activation, colouring, fingertips) and `key_metrics` |
| `src/pianist/players.py` | `rl` (action replay), `scripted` (fingering -> IK), `idle` |
| `assets/` | Exported scene MJCF + meshes, song JSONs, RL rollout (made by `scripts/export_assets.py`) |
| `scripts/demo.py` | Client: reset -> run -> PASS/FAIL exit code |
| `scripts/record_video.py` | Offline demo video with synthesized audio |
| `machine-configs/local.json` | Local viam-server config (port 8082); `REPO` placeholder for the checkout path |
| `run.sh`, `setup.sh`, `build.sh`, `meta.json` | Registry packaging: source tarball, venv made on first start. On a box that already runs another viam-server, start this one with its own `HOME` (two servers sharing `~/.viam` delete each other's packages on sync) |

## Contracts

- Key indices 0..87 = A0..C8; fingering 0-4 right hand thumb..little, 5-9 left.
- Control: 44 actuator targets (right hand then left), 0.05 s per step, 10 substeps of 0.005 s.
- Metric equals RoboPianist's `MidiEvaluationWrapper` key metrics (verified: RL rollout F1 0.888
  in both).
- The `rl` rollout is canonical [-1, 1] actions scaled to the stock actuator ranges; it only
  reproduces on the stock hands (gravity compensation on, stock forearm range).

Decisions: docs/decisions.md.
