"""The simjam-test service: two robot hands play a song on a simulated piano; PASS or FAIL by ear (music F1).

DoCommands:

    {"command": "reset", "song": "twinkle", "player": "rl"}   -> what was loaded
    {"command": "run"}                                       -> {"passed", "summary", "metrics"}
    {"command": "status"}                                    -> state, progress and the last result
    {"command": "practice", "attempts": 12}                  -> learn the song by ear from random motion;
                                                                F1 per attempt, first PASS attempt

`reset` options: `song` (twinkle, twinkle_simple, c_major_scale, d_major_scale, chords, nocturne),
`player` (rl | scripted | idle | random | practiced: the aim the last practice learned), `noise` (std of Gaussian noise added to the rl player's actions),
`seed`. `run` options: `realtime` (default true, so piano-cam shows it live). `practice` options:
`song`, `attempts`, `seed` (default 1), `watch` ("some": attempts 0, 1 and the last in real time,
the rest fast; "all"; "none").
"""
import time
from typing import ClassVar, Mapping, Optional, Sequence, Tuple

from typing_extensions import Self
from viam.logging import getLogger
from viam.proto.app.robot import ComponentConfig
from viam.proto.common import ResourceName
from viam.resource.base import ResourceBase
from viam.resource.easy_resource import EasyResource
from viam.resource.types import Model, ModelFamily
from viam.services.generic import Generic
from viam.utils import ValueTypes, struct_to_dict

from pianist import live

LOGGER = getLogger(__name__)


class SimJamTest(Generic, EasyResource):
    MODEL: ClassVar[Model] = Model(ModelFamily("hackathons", "robot-pianist"), "simjam-test")

    defaults: dict = {}

    @classmethod
    def new(cls, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]) -> Self:
        resource = super().new(config, dependencies)
        resource.reconfigure(config, dependencies)
        return resource

    @classmethod
    def validate_config(cls, config: ComponentConfig) -> Tuple[Sequence[str], Sequence[str]]:
        return [], []

    def reconfigure(self, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]) -> None:
        attrs = struct_to_dict(config.attributes)
        live.TEST.pass_f1 = float(attrs.get("pass_f1", 0.6))
        self.defaults = {"song": str(attrs.get("song", "twinkle")), "player": str(attrs.get("player", "rl"))}

    async def reset(self, **kw) -> dict:
        args = {**self.defaults, **{k: v for k, v in kw.items() if v is not None}}
        if "seed" in args:
            args["seed"] = int(args["seed"])
        if "noise" in args:
            args["noise"] = float(args["noise"])
        out = await live.reset(**args)
        return {"reset": True, **out}

    async def run(self, realtime: bool = True) -> dict:
        start = time.monotonic()
        if live.TEST.state != "ready":
            await self.reset()
        try:
            result = await live.run(realtime=realtime)
        except Exception as e:
            LOGGER.exception("run failed")
            result = {"passed": False, "summary": f"run raised {type(e).__name__}: {e}", "metrics": {}}
        result.setdefault("metrics", {})["run_time_s"] = round(time.monotonic() - start, 2)
        return result

    async def status(self) -> dict:
        st = live.TEST.status()
        res = st.pop("result") or {"passed": False, "summary": "no run yet", "metrics": {}}
        return {**res, "state": st}

    async def do_command(self, command: Mapping[str, ValueTypes], *, timeout: Optional[float] = None,
                         **kwargs) -> Mapping[str, ValueTypes]:
        cmd = command.get("command")
        if cmd == "reset":
            return await self.reset(**{k: command.get(k) for k in ("song", "player", "noise", "seed")})
        if cmd == "run":
            return await self.run(bool(command.get("realtime", True)))
        if cmd == "status":
            return await self.status()
        if cmd == "practice":
            start = time.monotonic()
            out = await live.practice(song=str(command.get("song", "twinkle")), attempts=int(command.get("attempts", 12)),
                                      seed=int(command.get("seed", 1)), watch=str(command.get("watch", "some")))
            out["run_time_s"] = round(time.monotonic() - start, 2)
            return out
        raise ValueError(f"Unknown command {cmd!r}. Use reset, run, status or practice.")
