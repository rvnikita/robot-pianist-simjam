"""Reset the piano, play the song once, print PASS or FAIL (exit code 0 / 1).

Local machine (no auth):   python scripts/demo.py --address localhost:8082
Cloud machine:             VIAM_API_KEY=... VIAM_API_KEY_ID=... python scripts/demo.py --address <machine>.viam.cloud
Options: --song twinkle --player rl|scripted|idle --noise 0.1 --save-frame out.jpg
"""
import argparse
import asyncio
import os
import sys

from viam.components.camera import Camera
from viam.robot.client import RobotClient
from viam.rpc.dial import DialOptions
from viam.services.generic import Generic


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--address", default="localhost:8082")
    ap.add_argument("--service", default="simjam-test")
    ap.add_argument("--song")
    ap.add_argument("--player")
    ap.add_argument("--noise", type=float)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--save-frame", help="save piano-cam's last frame to this .jpg")
    a = ap.parse_args()

    key, key_id = os.environ.get("VIAM_API_KEY"), os.environ.get("VIAM_API_KEY_ID")
    if key and key_id:
        opts = RobotClient.Options.with_api_key(api_key=key, api_key_id=key_id)
    else:
        opts = RobotClient.Options(dial_options=DialOptions(insecure=True, disable_webrtc=True))
    machine = await RobotClient.at_address(a.address, opts)
    try:
        svc = Generic.from_robot(machine, a.service)
        reset = {k: v for k, v in dict(command="reset", song=a.song, player=a.player, noise=a.noise, seed=a.seed).items()
                 if v is not None}
        loaded = await svc.do_command(reset)
        print(f"reset: {loaded.get('player')} will play {loaded.get('song')} ({loaded.get('seconds')} s)")
        res = await svc.do_command({"command": "run"}, timeout=300)
        print(res["summary"])
        print("  " + ", ".join(f"{k}={res['metrics'][k]}" for k in sorted(res["metrics"])))
        if a.save_frame:
            images, _ = await Camera.from_robot(machine, "piano-cam").get_images()
            open(a.save_frame, "wb").write(images[0].data)
        return 0 if res["passed"] else 1
    finally:
        await machine.close()


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
