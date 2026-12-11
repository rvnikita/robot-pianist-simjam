"""Dev-only: export the RoboPianist scene, songs and the shipped pretrained rollout into assets/.

Needs a venv with robopianist installed (github.com/google-research/robopianist). The module itself
only needs mujoco + numpy at runtime.
    python scripts/export_assets.py <robopianist repo dir>
"""
import json, shutil, sys
from pathlib import Path

import numpy as np
from dm_control import mjcf
from robopianist import music, suite

ROOT = Path(__file__).resolve().parent.parent
SONGS = {  # our name -> robopianist debug song
    "twinkle": "TwinkleTwinkleRousseau",
    "twinkle_simple": "TwinkleTwinkleLittleStar",
    "c_major_scale": "CMajorScaleTwoHands",
    "d_major_scale": "DMajorScaleTwoHands",
    "chords": "CMajorChordProgressionTwoHands",
    "nocturne": "NocturneRousseau",
}


def main(rp_dir: Path) -> None:
    kw = dict(change_color_on_activation=True, trim_silence=True, control_timestep=0.05,
              gravity_compensation=True, n_steps_lookahead=10)
    env = suite.load("RoboPianist-debug-TwinkleTwinkleRousseau-v0", task_kwargs=kw)
    env.reset()
    out = ROOT / "assets/scene"
    shutil.rmtree(out, ignore_errors=True)
    mjcf.export_with_assets(env.task.root_entity.mjcf_model, str(out), out_file_name="piano_scene.xml")
    print("scene ->", out, "timestep", env.physics.model.opt.timestep)
    for name, rp in SONGS.items():
        e = suite.load(f"RoboPianist-debug-{rp}-v0", task_kwargs=dict(kw, initial_buffer_time=0.0))
        e.reset()
        notes = [[[int(n.key), int(n.fingering)] for n in step] for step in e.task._notes]
        (ROOT / f"assets/songs/{name}.json").write_text(json.dumps(
            {"name": name, "source": f"robopianist debug song {rp}", "control_timestep": 0.05, "notes": notes}))
        print("song", name, len(notes), "steps")
    shutil.copy(rp_dir / "examples/twinkle_twinkle_actions.npy", ROOT / "assets/policies/twinkle_rl_rollout.npy")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
