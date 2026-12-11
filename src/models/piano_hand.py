"""right-hand / left-hand: each Shadow hand as a Viam arm component.

Viam has no hand API, and the MuJoCo module's arms need one motor per joint in a single chain; a
Shadow hand is a tree of five fingers whose last two joints share one tendon-driven motor. So each
hand is an arm whose "joints" are its 22 actuators, in this order (degrees, mm for the slides):

    WRJ2 WRJ1 | THJ5 THJ4 THJ3 THJ2 THJ1 | FFJ4 FFJ3 FFJ0 | MFJ4 MFJ3 MFJ0 | RFJ4 RFJ3 RFJ0 |
    LFJ5 LFJ4 LFJ3 LFJ0 | forearm_tx forearm_ty

(J0 = the tendon that bends a finger's two end joints together.) GetJointPositions reads them,
MoveToJointPositions sets the targets and lets the hand settle for 0.5 s (refused while a run
plays), GetEndPosition is the palm. simjam-test drives the same actuators at 20 Hz in-process: one
gRPC call per finger per 50 ms step would add jitter the RL policy can't absorb.

Attribute: "hand": "right" | "left".
"""
from typing import Any, ClassVar, Mapping, Optional, Sequence, Tuple

import mujoco
import numpy as np
from typing_extensions import Self
from viam.components.arm import Arm, JointPositions, KinematicsFileFormat, Pose
from viam.proto.app.robot import ComponentConfig
from viam.proto.common import ResourceName
from viam.resource.base import ResourceBase
from viam.resource.easy_resource import EasyResource
from viam.resource.types import Model, ModelFamily
from viam.utils import ValueTypes, struct_to_dict

from pianist import live

HANDS = {"right": 0, "left": 1}


def _units(sim, acts) -> np.ndarray:
    """Per actuator: 1000 (m -> mm) for slide joints, degrees per radian otherwise."""
    m = sim.m
    out = []
    for a in acts:
        slide = m.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT and m.jnt_type[m.actuator_trnid[a, 0]] == mujoco.mjtJoint.mjJNT_SLIDE
        out.append(1000.0 if slide else 180.0 / np.pi)
    return np.array(out)


class PianoHand(Arm, EasyResource):
    MODEL: ClassVar[Model] = Model(ModelFamily("hackathons", "robot-pianist"), "hand")

    hand: int = 0

    @classmethod
    def new(cls, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]) -> Self:
        r = super().new(config, dependencies)
        r.reconfigure(config, dependencies)
        return r

    @classmethod
    def validate_config(cls, config: ComponentConfig) -> Tuple[Sequence[str], Sequence[str]]:
        h = struct_to_dict(config.attributes).get("hand", "right")
        if h not in HANDS:
            raise ValueError(f'{config.name}: "hand" must be "right" or "left", got {h!r}')
        return [], []

    def reconfigure(self, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]) -> None:
        self.hand = HANDS[struct_to_dict(config.attributes).get("hand", "right")]

    def _sim(self):
        if live.TEST.sim is None:
            live.EXECUTOR.submit(live.TEST.reset).result()
        return live.TEST.sim

    def _names(self, sim) -> list[str]:
        return [mujoco.mj_id2name(sim.m, mujoco.mjtObj.mjOBJ_ACTUATOR, a).split("/")[-1].replace("rh_A_", "").replace("lh_A_", "")
                for a in sim.hand_acts[self.hand]]

    async def get_joint_positions(self, *, extra=None, timeout=None, **kwargs) -> JointPositions:
        sim = self._sim()
        acts = sim.hand_acts[self.hand]
        return JointPositions(values=list(np.asarray(sim.d.actuator_length[acts]) * _units(sim, acts)))

    async def move_to_joint_positions(self, positions: JointPositions, *, extra=None, timeout=None, **kwargs) -> None:
        if live.TEST.state == "running" or live.BUSY.is_set():
            raise RuntimeError("a run is playing; wait for it to finish")
        sim = self._sim()
        acts = sim.hand_acts[self.hand]
        vals = list(positions.values)
        if len(vals) != len(acts):
            raise ValueError(f"need {len(acts)} values ({' '.join(self._names(sim))}), got {len(vals)}")

        def move():
            ctrl = sim.d.ctrl[sim.acts].copy()
            off = 0 if self.hand == 0 else len(sim.hand_acts[0])
            ctrl[off:off + len(acts)] = np.asarray(vals) / _units(sim, acts)
            for _ in range(10):  # 0.5 s to settle
                sim.step(ctrl)
            live._publish()

        await live.call(move)

    async def get_end_position(self, *, extra=None, timeout=None, **kwargs) -> Pose:
        sim = self._sim()
        b = sim.d.body(f"{('rh', 'lh')[self.hand]}_shadow_hand/{('rh', 'lh')[self.hand]}_palm")
        x, y, z = (float(v) * 1000 for v in b.xpos)
        from viam.spatialmath import Quaternion
        return Quaternion(*(float(v) for v in b.xquat)).to_pose(x, y, z)

    async def move_to_position(self, pose: Pose, *, extra=None, timeout=None, **kwargs) -> None:
        raise NotImplementedError("a hand has no single end effector: use move_to_joint_positions")

    async def stop(self, *, extra=None, timeout=None, **kwargs) -> None:
        return None

    async def is_moving(self) -> bool:
        return live.TEST.state == "running" or live.BUSY.is_set()

    async def get_kinematics(self, *, extra=None, timeout=None, **kwargs):
        raise NotImplementedError("a Shadow hand is a tree of fingers with coupled joints, not one kinematic chain; "
                                  "see piano-world for its live 3D shape")

    async def get_geometries(self, *, extra=None, timeout=None, **kwargs):
        return []

    async def move_through_joint_positions(self, positions, options=None, *, extra=None, timeout=None, **kwargs):
        for p in positions:
            await self.move_to_joint_positions(p)

    async def move_through_joint_positions_streamed(self, batches, *, extra=None, timeout=None, **kwargs):
        raise NotImplementedError("use move_to_joint_positions")

    async def get_3d_models(self, *, extra=None, timeout=None, **kwargs):
        return {}

    async def set_manual_mode(self, manual_mode: bool, enabled_for: int = 0, *, extra=None, timeout=None, **kwargs):
        raise NotImplementedError("no manual mode in simulation")

    async def get_manual_mode(self, *, extra=None, timeout=None, **kwargs) -> bool:
        return False

    async def get_properties(self, *, extra=None, timeout=None, **kwargs):
        from viam.proto.component.arm import GetPropertiesResponse
        return GetPropertiesResponse()

    async def do_command(self, command: Mapping[str, ValueTypes], *, timeout: Optional[float] = None,
                         **kwargs) -> Mapping[str, ValueTypes]:
        if command.get("command") == "joint_names":
            return {"joint_names": self._names(self._sim())}
        raise ValueError('Unknown command; use {"command": "joint_names"}')
