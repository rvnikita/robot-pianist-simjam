# Robot Pianist: two robot hands learn Twinkle Twinkle, judged by ear

[![Robot Pianist video: click to watch with sound](docs/img/highlights.gif)](https://youtu.be/rADC4Wi0Jek)

**▶ Full Explanatory Video (79 s): [youtu.be/rADC4Wi0Jek](https://youtu.be/rADC4Wi0Jek)** (also in the repo: [docs/robot_pianist_demo.mp4](docs/robot_pianist_demo.mp4))

Two Shadow Dexterous Hands (44 motors) sit at an 88-key MuJoCo piano. `run` plays a song once and
a simulated microphone listens: the piano sounds only when a key is struck fast enough, the audio
is transcribed back into notes, and the notes are compared with the score. **A passing run has
music F1 >= 0.6** (pitch right, onset within 100 ms); piano-cam shows a big green PASS or red FAIL.
`practice` shows the hands learn the song from random flailing to PASS, with the microphone as the
only feedback.

![Two Shadow hands, 88 keys, MuJoCo simulation](docs/img/two-hands.jpg)

![The microphone hears the piano and writes down the notes it heard](docs/img/score.jpg)

- Simulator: MuJoCo on a laptop (runs inside the module, no GPU; tested on an Apple-silicon Mac)
- Module: [`hackathons:robot-pianist`](https://app.viam.com/module/hackathons/robot-pianist)
- Team: Robot Pianist

## Run it

1. Create a machine in the Viam app and install viam-server on an Apple-silicon Mac (the app's setup
   steps). Linux amd64 builds are published too but untested.
2. CONFIGURE tab, JSON view, paste [`machine-configs/mujoco.json`](machine-configs/mujoco.json). Save.
3. The module installs itself: on first start it makes a venv with `mujoco`, `numpy`, `Pillow` and
   `viam-sdk` (about 1 minute). Wait for `piano-cam` to show the hands in the CONTROL tab.
4. Open `piano-cam` (CONTROL tab) and the 3D tab (`piano-world`) to watch.

![piano-cam in the CONTROL tab: keys turn green when right, red when wrong; big PASS/FAIL and the practice chart](docs/img/piano-cam.jpg)

## Run the task

Send these to the `simjam-test` service (its DoCommand box):

![simjam-test DoCommand: {"command": "run"}](docs/img/run-command.jpg)

| Command | Returns |
| --- | --- |
| `{"command": "reset"}` | `{"reset": true, ...}`: hands at rest, keys up, song and player loaded |
| `{"command": "run"}` | `{"passed": true or false, "summary": "...", "metrics": {...}}`; plays in real time (8 s) |
| `{"command": "status"}` | The last `run` result, plus state and progress |
| `{"command": "practice", "attempts": 12}` | Learns the song by ear (about 60 s; `"watch": "none"` 40 s): F1 per attempt, the first PASS attempt |

![PASS is music F1 of 0.6 or more; below is FAIL](docs/img/pass-fail-rule.jpg)

`run` plays the configured song with the configured player (default: twinkle, `rl`), records
what the piano sounded like, transcribes it and scores it (see [`src/pianist/task.py`](src/pianist/task.py)).
Example summary: `PASS: rl played twinkle: heard 28/34 notes right, 4 wrong, music F1 0.85 (need >= 0.6)`.
Metrics include `music_f1`, `music_precision`, `music_recall`, `notes_heard`, `notes_matched`,
`onset_error_ms`, `silent_presses` (keys pressed too slowly to sound), RoboPianist's per-step key
metrics (`key_f1`, ...), `sim_seconds` and `run_time_s`.

![The RL policy passes (0.848, 28 of 34 notes); with 10% action noise it fails (0.400, 15 of 34)](docs/img/rl-vs-noise.jpg)

Try other runs with `reset` options (`song`, `player`, `noise`, `seed`):

| `reset` with | what plays | result |
| --- | --- | --- |
| `{"player": "rl"}` | RoboPianist's policy, trained with RL (its shipped Twinkle rollout) | **PASS**, F1 0.85 |
| `{"player": "rl", "noise": 0.1}` | the same policy, Gaussian noise std 0.1 on its [-1, 1] actions | **FAIL**, F1 0.40 |
| `{"player": "practiced"}` (after `practice`) | the aim `practice` learned | **PASS**, F1 0.70 |
| `{"player": "scripted", "song": "twinkle_simple"}` | no learning: score -> fingertip targets -> inverse kinematics | **PASS**, F1 0.64 |
| `{"player": "scripted"}` | the same on full twinkle | **FAIL**, F1 0.58 |
| `{"player": "random"}` | random motor commands | **FAIL**, F1 0.02 |
| `{"player": "idle"}` | hands don't move | **FAIL**, F1 0.00 |

Songs: `twinkle`, `twinkle_simple`, `c_major_scale`, `d_major_scale`, `chords`, `nocturne` (the `rl`
player only knows `twinkle`).

![Attempt 0: random motor commands, FAIL, F1 0.017](docs/img/attempt0-fail.jpg)

**Practice.** Attempt 0 knows nothing: smooth random motor commands. From attempt 1 the hands read
the score (key, finger, timing) and reach with inverse kinematics, but each note's aim gets a
random error of up to about a key's width. After each attempt the only feedback is what the
microphone heard: notes heard right keep their aim, the rest are re-aimed from a range that narrows
each attempt. With the default seed: F1 0.02 -> 0.24 -> 0.33 -> 0.42 -> 0.55 -> **0.66 (first PASS,
attempt 5)** ... 0.70. Options: `song`, `attempts`, `seed`, `watch` (`some`: attempts 0, 1 and the
last in real time; `all`; `none`).

![Attempt 5: first PASS, F1 0.658; the curve shows F1 per attempt against the 0.6 line](docs/img/attempt5-pass.jpg)

Is the climb really from the feedback? Part of it is the narrowing range, so we ran the same
practice with the microphone ignored (every note re-aimed each time). Average F1 at attempt 5 over
seeds 0-3: **0.61 with feedback, 0.44 without**; with feedback 2 of 4 seeds pass by attempt 5,
without it none do. By attempt 12 both reach the line on 3 of 4 seeds and plateau near 0.6: the
feedback makes it learn faster, and per-note aim is a small search space, which is where a learned
policy (the `rl` player, 0.85) takes over. The default seed (1) is the best of the four.

**The hands are components.** Viam has no hand API, and the MuJoCo module's arms need one motor per
joint in a single chain; a Shadow hand is a tree of five fingers whose last two joints share one
tendon-driven motor. So `right-hand` and `left-hand` are arm components whose 22 "joints" are the
hand's actuators (degrees; mm for the forearm slides): `GetJointPositions`, `MoveToJointPositions`
(refused while a run plays), `GetEndPosition` (the palm), DoCommand `{"command": "joint_names"}`.
`piano-mic` is a sensor: the notes it heard, and DoCommand `{"command": "wav"}` returns the recording
as base64 WAV. `piano-world` streams the piano and hands to the 3D tab, keys turning green or red.

## What can go wrong

- First start takes about a minute while `setup.sh` builds the venv; `ERROR ... StdErr` lines in LOGS
  at that time are its pip output.
- Commands queue: a `run` sent while another run or practice plays waits for it, then plays; `status`
  shows progress. The hands refuse `MoveToJointPositions` while either plays.
- piano-cam needs OpenGL: on a headless Linux box without EGL it shows "render unavailable" (the
  test still runs and scores).
- `{"player": "rl"}` with another song is an error: the policy was trained for Twinkle only.
- The judge is strict on purpose: a key pressed too slowly makes no sound, and a note 100 ms late
  counts as wrong. Scales, chords and the nocturne are open challenges for the scripted player.

## Assets

The scene (`assets/scene`, 3.2 MB of MJCF and meshes), songs and the RL rollout ship inside the
registry module, so a machine needs nothing else. The piano, songs and the Twinkle rollout are from
[RoboPianist](https://github.com/google-research/robopianist) (Apache-2.0); the Shadow Hand model is
from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (Apache-2.0). See NOTICE.
`scripts/export_assets.py` regenerates the scene from those projects.

## Develop

| Do | Command, from this directory |
| --- | --- |
| Set up | `./setup.sh` (makes `venv/`) |
| Run locally | `sed "s#REPO#$PWD#" machine-configs/local.json > /tmp/piano.json && viam-server -config /tmp/piano.json` (port 8082) |
| Drive it from a script | `venv/bin/python scripts/demo.py [--player scripted] [--noise 0.1]` (exit code 0 on PASS) |
| Record the video | `venv/bin/python scripts/record_video.py out.mp4` (needs ffmpeg) |
| Publish a version | `./build.sh && viam module upload --version 0.0.X --platform darwin/arm64 --module meta.json dist/archive.tar.gz` |

Code map: [`spec.md`](spec.md). Add your own player (a policy, teleop, mocap retargeting) as a class in
`src/pianist/players.py` and this becomes a regression test for it.

## License

Apache-2.0. See [LICENSE](LICENSE).
