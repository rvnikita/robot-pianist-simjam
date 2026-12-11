# Robot Pianist: can two robot hands play Twinkle Twinkle?

Two dexterous Shadow hands (44 actuators) sit at an 88-key MuJoCo piano. `reset` loads a song and
a player; `run` plays it once in real time and scores every 50 ms step: which keys should be down
and which ones the fingers actually pressed down.

**A passing run** has key-press F1 >= 0.6, using RoboPianist's metric: precision, recall and F1 of
the pressed-key set against the score at each control step, averaged over the song. Keys light up
green when pressed on time and red when they're wrong.

![piano-cam after a passing run: hands on the keys, a key lit green, "PASS: rl played twinkle with key-press F1 0.89"](docs/img/piano-cam.jpg)

| `reset` with | what plays | result |
| --- | --- | --- |
| `"player": "rl"` | a policy trained with reinforcement learning (RoboPianist's shipped Twinkle rollout) | **PASS**, F1 0.89, 34/34 notes |
| `"player": "rl", "noise": 0.1` | the same policy with Gaussian action noise, std 0.1 on its [-1, 1] actions | **FAIL**, F1 0.47, 22/34 notes |
| `"player": "scripted"` | no learning: score + fingering -> fingertip targets -> inverse kinematics | **PASS**, F1 0.66, 26/34 notes |
| `"player": "idle"` | hands don't move | **FAIL**, F1 0.06, 0/34 notes |

- Simulator: MuJoCo, run inside this module, no GPU. Tested on an Apple-silicon Mac; Linux is untested
- Module: [`hackathons:robot-pianist`](https://app.viam.com/module/hackathons/robot-pianist)
- Video (38 s, with the notes the hands actually pressed): [docs/robot_pianist_demo.mp4](docs/robot_pianist_demo.mp4): RL PASS, RL + noise FAIL, scripted PASS, idle FAIL
- Machine (Sim Jam location): `robot-pianist`, config in `machine-configs/cloud.json`

Why it's useful: dexterous hands are the hard end of manipulation, and "did it press the right
keys at the right time" is an exact, cheap, automatic score. Add your own player (a policy, teleop
or mocap retargeting) as a class in `src/pianist/players.py` and this is a regression test for it. It was inspired by Kevin
Zakka's RoboPianist and his recent humanoid piano demo trained from mocap.

## Run it (about 5 minutes)

You need an Apple-silicon Mac (Linux should work but is untested), Python 3.10+, and [viam-server](https://docs.viam.com/installation/).

```sh
git clone https://github.com/rvnikita/robot-pianist-simjam && cd robot-pianist-simjam
./setup.sh                                   # makes venv/ with viam-sdk, mujoco, numpy, Pillow
sed "s#REPO#$PWD#" machine-configs/local.json > /tmp/piano.json
viam-server -config /tmp/piano.json          # serves on localhost:8082; leave it running
```

In a second terminal:

```sh
venv/bin/python scripts/demo.py                       # rl player: PASS, exit code 0
venv/bin/python scripts/demo.py --noise 0.1           # FAIL, exit code 1
venv/bin/python scripts/demo.py --player scripted     # PASS
venv/bin/python scripts/demo.py --player idle         # FAIL
venv/bin/python scripts/demo.py --player scripted --song c_major_scale   # try other songs
```

Each run prints one line and the metrics:

```
reset: rl will play twinkle (7.9 s)
PASS: rl played twinkle with key-press F1 0.89 (need >= 0.6), 34/34 notes hit
  f1=0.888, notes_hit=34, notes_total=34, precision=0.923, recall=0.916, ...
```

On a machine in the Viam app, paste `machine-configs/cloud.json` as its config (or add the
`hackathons:robot-pianist` module with the service and camera below), then run `scripts/demo.py --address <machine>.viam.cloud` with `VIAM_API_KEY` and
`VIAM_API_KEY_ID` set. Open `piano-cam` on the CONTROL tab, or the 3D tab, to watch it play.

## The service and the camera

```json
{ "name": "simjam-test", "api": "rdk:service:generic", "model": "hackathons:robot-pianist:simjam-test",
  "attributes": { "song": "twinkle", "player": "rl", "pass_f1": 0.6 } },
{ "name": "piano-cam", "api": "rdk:component:camera", "model": "hackathons:robot-pianist:piano-cam", "attributes": {} },
{ "name": "piano-world", "api": "rdk:service:world_state_store", "model": "hackathons:robot-pianist:piano-world", "attributes": {} }
```

`piano-world` puts the piano and both hands in the Viam app's 3D scene (the machine's 3D tab), moving
live while a run plays, keys turning green or red.

DoCommands on `simjam-test` (also from the Viam app's DoCommand box):

| command | does |
| --- | --- |
| `{"command": "reset", "song": "twinkle", "player": "rl", "noise": 0, "seed": 0}` | puts the hands at rest, keys up, loads the song and player. All fields optional; defaults come from the attributes. |
| `{"command": "run"}` | plays once in real time (`"realtime": false` for as fast as possible), returns `{"passed", "summary", "metrics"}` |
| `{"command": "status"}` | last result plus state and progress |

Songs: `twinkle`, `twinkle_simple`, `c_major_scale`, `d_major_scale`, `chords`, `nocturne`. The
`rl` player only knows `twinkle`; `scripted` plays any of them (it passes `twinkle` and
`twinkle_simple`; scales, chords and the nocturne are open challenges).

Metrics: `f1`, `precision`, `recall` (RoboPianist's per-step key metrics), `notes_hit` /
`notes_total` (a note counts if its key went down at any point while it should sound),
`wrong_key_steps`, `sim_seconds`, `run_time_s`.

## How it works

- `assets/scene/piano_scene.xml`: RoboPianist's piano and two Shadow hands, exported to plain MJCF
  (`scripts/export_assets.py`). The module needs only `mujoco` and `numpy` at runtime.
- `src/pianist/sim.py`: 20 Hz control with 10 physics substeps. A key counts as pressed within 0.5
  degrees of full travel, as in RoboPianist.
- `src/pianist/players.py`: the three players. The `scripted` player plans fingertip targets
  from the score's fingering (hover over the next key, press 2.5 cm into the current one) and
  solves damped least squares IK in actuator space (the hand's coupled finger joints included).
  It gets a slightly different robot: forearms can slide 6 cm further toward the player, and no
  gravity compensation. The `rl` player uses the stock hands.
- `src/models/`: the Viam services and camera. All share one simulation in the module process.
- `scripts/record_video.py`: renders the demo video, with audio of the keys actually pressed.

Make it fail on purpose: `--noise 0.05..0.3` (action-noise std) on the `rl` player shows how brittle open-loop
policies are; `--player scripted --song d_major_scale` shows the IK player missing black keys.

## Credits and licenses

Apache-2.0. The piano model, songs and the pretrained Twinkle rollout come from
[RoboPianist](https://github.com/google-research/robopianist) (Apache-2.0; the twinkle and nocturne notes are
derived from its Rousseau MIDI snippets, see its `music/data/README.md`). The Shadow Hand model is from
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (Apache-2.0). See NOTICE.
