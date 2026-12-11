"""piano-mic: a microphone over the simulated piano (a Viam sensor).

GetReadings: the notes it heard in the last run (transcribed from the audio, not read from the
keys), how many, and the music score the test gave them. DoCommand {"command": "wav"} returns the
recording as base64 WAV (16 kHz mono). Same simulation as simjam-test (pianist.live). No attributes.
"""
import base64
from typing import Any, ClassVar, Mapping, Optional, Sequence, Tuple

from typing_extensions import Self
from viam.components.sensor import Sensor
from viam.proto.app.robot import ComponentConfig
from viam.proto.common import ResourceName
from viam.resource.base import ResourceBase
from viam.resource.easy_resource import EasyResource
from viam.resource.types import Model, ModelFamily
from viam.utils import SensorReading, ValueTypes

from pianist import audio, live


class PianoMic(Sensor, EasyResource):
    MODEL: ClassVar[Model] = Model(ModelFamily("hackathons", "robot-pianist"), "piano-mic")

    @classmethod
    def new(cls, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]) -> Self:
        return super().new(config, dependencies)

    @classmethod
    def validate_config(cls, config: ComponentConfig) -> Tuple[Sequence[str], Sequence[str]]:
        return [], []

    async def get_readings(self, *, extra: Optional[Mapping[str, Any]] = None, timeout: Optional[float] = None,
                           **kwargs) -> Mapping[str, SensorReading]:
        t = live.TEST
        heard = list(t.heard)
        res = t.result or {}
        return {
            "state": t.state,
            "notes_heard": len(heard),
            "heard": " ".join(audio.key_name(k) for _, k in heard[:80]),
            "heard_onsets_s": [round(s, 2) for s, _ in heard[:80]],
            "seconds_recorded": round(len(t.audio) / audio.SR, 2) if t.audio is not None else 0.0,
            "music_f1": (res.get("metrics") or {}).get("music_f1", -1.0),
        }

    async def do_command(self, command: Mapping[str, ValueTypes], *, timeout: Optional[float] = None,
                         **kwargs) -> Mapping[str, ValueTypes]:
        if command.get("command") == "wav":
            a = live.TEST.audio
            if a is None:
                return {"wav_base64": "", "note": "no recording yet: reset and run simjam-test first"}
            return {"wav_base64": base64.b64encode(audio.wav_bytes(a)).decode(), "sample_rate": audio.SR}
        raise ValueError('Unknown command; use {"command": "wav"}')

    async def get_geometries(self, **kwargs):
        return []
