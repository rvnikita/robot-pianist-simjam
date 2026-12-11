# robot-pianist-simjam: spec

Viam Sim Jam (2026-12-11) project. A Viam Python module (`hackathons:robot-pianist`) that runs a
MuJoCo piano with two Shadow hands in-process and exposes the `simjam-test` service (reset / run /
status / practice, PASS when the music F1 heard by the simulated microphone >= `pass_f1`), the
`piano-cam` camera, the `piano-mic` sensor, the `right-hand` / `left-hand` arm components and the
`piano-world` world state store (the 3D scene). User docs: README.md.

## Map

| Path | Owns |
| --- | --- |
| `src/main.py` | Module entry point |
| `src/models/simjam_test.py` | The service: attributes (`song`, `player`, `pass_f1`), DoCommand routing |
| `src/models/piano_cam.py` | Camera: serves `live.frame()` |
| `src/models/piano_world.py` | World state store for the Viam app's 3D scene: every visible geom (hand meshes as PLY, keys as boxes) streamed with live poses; a key that changes colour is removed and re-added. Reads `sim.d` without the MuJoCo thread (a run holds it) |
| `src/models/piano_mic.py` | Sensor: notes heard in the last run, recording as base64 WAV |
| `src/models/piano_hand.py` | Arm per hand: its 22 actuators as joints (deg / mm), palm pose; refused during a run |
| `src/pianist/audio.py` | The judge: strikes -> synthesized piano audio -> NMF transcription -> mir_eval-style note F1 |
| `src/pianist/practice.py` | Learning by ear: random attempt 0, then per-note aim re-sampled for notes the mic heard wrong |
| `src/pianist/live.py` | The one shared `PianistTest` per process; all MuJoCo work on one thread; latest JPEG: during reset/run the `story` frames, during practice the PASS/FAIL badge and chart (`overlay`) |
| `src/pianist/story.py` | piano-cam as a short presentation of one run (title cards, heard notes on a staff, green/red check, F1 verdict); `PIANO_STORY=0` turns it off |
| `src/pianist/task.py` | `PianistTest`: reset (song, player, robot variant), run (step loop, realtime pacing), result |
| `src/pianist/sim.py` | `PianoSim` (plain MuJoCo: substeps, key activation, colouring, fingertips, strike detection) and `key_metrics` |
| `src/pianist/players.py` | `rl` (action replay), `scripted` (fingering -> IK, optional per-note `aim`), `random`, `idle` |
| `assets/` | Exported scene MJCF + meshes, song JSONs, RL rollout (made by `scripts/export_assets.py`) |
| `scripts/demo.py` | Client: reset -> run -> PASS/FAIL exit code |
| `scripts/record_video.py` | Offline demo video: cards, a practice session, RL comparison; soundtrack = piano-mic's recording |
| `machine-configs/mujoco.json`, `cloud.json` | Registry config (`cloud.json` adds port 8082 for the Mac mini that also runs another viam-server) |
| `machine-configs/local.json` | Local viam-server config (port 8082); `REPO` placeholder for the checkout path |
| `run.sh`, `setup.sh`, `build.sh`, `meta.json` | Registry packaging: source tarball, venv made on first start. On a box that already runs another viam-server, start this one with its own `HOME` (two servers sharing `~/.viam` delete each other's packages on sync) |

## Contracts

- Key indices 0..87 = A0..C8; fingering 0-4 right hand thumb..little, 5-9 left.
- Control: 44 actuator targets (right hand then left), 0.05 s per step, 10 substeps of 0.005 s.
- PASS/FAIL is the music F1 (audio.note_f1, 100 ms onset tolerance). A strike sounds only at >= 0.5
  rad/s key speed. The `key_*` metrics equal RoboPianist's `MidiEvaluationWrapper` (verified: RL
  rollout key F1 0.888 in both) and are reported, not judged.
- The `rl` rollout is canonical [-1, 1] actions scaled to the stock actuator ranges; it only
  reproduces on the stock hands (gravity compensation on, stock forearm range).

Decisions: docs/decisions.md.
