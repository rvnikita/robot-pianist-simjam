"""piano-world: the piano and both hands in the Viam app's 3D scene, moving live.

A world state store (rdk:service:world_state_store), the API the 3D scene viewer streams from. Every
visible geom of the simulation is one transform: the Shadow hands' visual meshes as PLY meshes, the
keys and piano body as boxes. It streams pose changes ~10 times a second while a run plays; a key
that changes colour (green on time, red wrong) is sent again with its new colour. Same simulation as
simjam-test and piano-cam (pianist.live). No attributes. Pattern from viam-labs/viam-mujoco-sim's
world_state model.
"""
from __future__ import annotations

import asyncio
import math
import uuid
from typing import Any, AsyncGenerator, ClassVar, Mapping, Sequence, Tuple

import mujoco
import numpy as np
from google.protobuf.field_mask_pb2 import FieldMask
from typing_extensions import Self
from viam.proto.app.robot import ComponentConfig
from viam.proto.common import (Capsule, Geometry, Mesh, Pose, PoseInFrame, RectangularPrism, ResourceName,
                               Sphere, Transform, Vector3)
from viam.resource.base import ResourceBase
from viam.resource.easy_resource import EasyResource
from viam.resource.types import Model, ModelFamily
from viam.services.worldstatestore import StreamTransformChangesResponse, TransformChangeType, WorldStateStore
from viam.spatialmath import Quaternion
from viam.utils import dict_to_struct

from pianist import live

UPDATE_PERIOD_S = 0.1
MOVE_MM, TURN_DEG = 0.5, 0.5
G = mujoco.mjtGeom


def _ply(vertices: np.ndarray, faces: np.ndarray) -> bytes:
    """ASCII PLY, vertices in metres (RDK scales PLY to mm)."""
    lines = ["ply", "format ascii 1.0", f"element vertex {len(vertices)}", "property float x",
             "property float y", "property float z", f"element face {len(faces)}",
             "property list uchar int vertex_indices", "end_header",
             *(f"{x:.5f} {y:.5f} {z:.5f}" for x, y, z in vertices), *(f"3 {a} {b} {c}" for a, b, c in faces)]
    return ("\n".join(lines) + "\n").encode()


def _cylinder_ply(radius: float, height: float, n: int = 16) -> bytes:
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.stack([radius * np.cos(a), radius * np.sin(a)], 1)
    v = np.vstack([np.c_[ring, np.full(n, -height / 2)], np.c_[ring, np.full(n, height / 2)],
                   [[0, 0, -height / 2], [0, 0, height / 2]]])
    f = []
    for i in range(n):
        j = (i + 1) % n
        f += [(i, j, n + j), (i, n + j, n + i), (2 * n, j, i), (2 * n + 1, n + i, n + j)]
    return _ply(v, np.array(f))


def _visible(m: mujoco.MjModel) -> list[int]:
    """Geoms the 3D scene shows: what the camera renders (groups 0-2), not the floor or the
    hands' collision proxies (group 3)."""
    return [g for g in range(m.ngeom)
            if m.geom_group[g] <= 2 and m.geom_type[g] != G.mjGEOM_PLANE and m.geom_rgba[g, 3] > 0]


def _geometry(m: mujoco.MjModel, g: int, label: str) -> Geometry:
    """Geom g's shape (mm), centred on its own frame."""
    t, s, c = m.geom_type[g], m.geom_size[g], Pose(o_z=1)
    if t == G.mjGEOM_BOX:
        return Geometry(center=c, box=RectangularPrism(dims_mm=Vector3(x=s[0] * 2000, y=s[1] * 2000, z=s[2] * 2000)), label=label)
    if t == G.mjGEOM_SPHERE:
        return Geometry(center=c, sphere=Sphere(radius_mm=s[0] * 1000), label=label)
    if t == G.mjGEOM_CAPSULE:
        return Geometry(center=c, capsule=Capsule(radius_mm=s[0] * 1000, length_mm=(2 * s[1] + 2 * s[0]) * 1000), label=label)
    if t == G.mjGEOM_CYLINDER:
        return Geometry(center=c, mesh=Mesh(content_type="ply", mesh=_cylinder_ply(s[0], 2 * s[1])), label=label)
    if t == G.mjGEOM_MESH:
        k = m.geom_dataid[g]
        v0, nv, f0, nf = m.mesh_vertadr[k], m.mesh_vertnum[k], m.mesh_faceadr[k], m.mesh_facenum[k]
        return Geometry(center=c, mesh=Mesh(content_type="ply", mesh=_ply(m.mesh_vert[v0:v0 + nv], m.mesh_face[f0:f0 + nf])), label=label)
    # ellipsoid and anything else: its bounding box
    return Geometry(center=c, box=RectangularPrism(dims_mm=Vector3(x=s[0] * 2000, y=s[1] * 2000, z=s[2] * 2000)), label=label)


def _color(m: mujoco.MjModel, g: int) -> tuple[int, int, int]:
    rgba = m.geom_rgba[g]
    mat = m.geom_matid[g]
    if mat >= 0 and np.allclose(rgba, (0.5, 0.5, 0.5, 1.0)):
        rgba = m.mat_rgba[mat]
    return tuple(int(round(float(x) * 255)) for x in rgba[:3])


class PianoWorld(WorldStateStore, EasyResource):
    MODEL: ClassVar[Model] = Model(ModelFamily("hackathons", "robot-pianist"), "piano-world")

    def __init__(self, name: str) -> None:
        super().__init__(name)
        self._closed = False
        self._shapes: dict[tuple[int, int], Geometry] = {}  # (id(model), geom) -> geometry, built once

    @classmethod
    def new(cls, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]) -> Self:
        return super().new(config, dependencies)

    @classmethod
    def validate_config(cls, config: ComponentConfig) -> Tuple[Sequence[str], Sequence[str]]:
        return [], []

    async def close(self) -> None:
        self._closed = True

    def _sim(self):
        if live.TEST.sim is None:  # first use before any reset: build the default scene on the MuJoCo thread
            live.EXECUTOR.submit(live.TEST.reset).result()
        return live.TEST.sim

    def _snapshot(self) -> list[tuple]:
        """(uuid, label, pose, quat, colour, geom) per visible geom. Reads the live arrays without the
        MuJoCo thread (a run holds it for the whole song); a torn frame is at worst one step stale."""
        sim = self._sim()
        m, d = sim.m, sim.d
        xpos, xmat, out = d.geom_xpos.copy(), d.geom_xmat.copy(), []
        for g in _visible(m):
            q = np.zeros(4)
            mujoco.mju_mat2Quat(q, xmat[g])
            quat = tuple(float(v) for v in q)
            pose = Quaternion(*quat).to_pose(*(float(v) * 1000.0 for v in xpos[g]))
            label = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or f"geom{g}"
            uid = str(uuid.uuid5(uuid.NAMESPACE_URL, f"robot-pianist/{self.name}/{g}")).encode()
            out.append((uid, label, pose, quat, _color(m, g), (m, g)))
        return out

    def _transform(self, entry) -> Transform:
        uid, label, pose, _, (r, gr, b), (m, g) = entry
        key = (id(m), g)
        if key not in self._shapes:
            self._shapes[key] = _geometry(m, g, label)
        return Transform(reference_frame=label, pose_in_observer_frame=PoseInFrame(reference_frame="world", pose=pose),
                         physical_object=self._shapes[key], uuid=uid,
                         metadata=dict_to_struct({"color": {"r": r, "g": gr, "b": b}}))

    async def list_uuids(self, **kwargs: Any) -> list[bytes]:
        return [e[0] for e in await asyncio.to_thread(self._snapshot)]

    async def get_transform(self, uuid: bytes, **kwargs: Any) -> Transform:
        for e in await asyncio.to_thread(self._snapshot):
            if e[0] == uuid:
                return self._transform(e)
        raise ValueError(f"unknown transform uuid {uuid!r}")

    async def stream_transform_changes(self, **kwargs: Any) -> AsyncGenerator[StreamTransformChangesResponse, None]:
        # viam-server's client drops a stream's first message (RDK sends an empty one first): do the same.
        yield StreamTransformChangesResponse()
        last: dict[bytes, tuple] = {}
        for e in await asyncio.to_thread(self._snapshot):
            last[e[0]] = (e[2], e[3], e[4])
            yield StreamTransformChangesResponse(change_type=TransformChangeType.TRANSFORM_CHANGE_TYPE_ADDED,
                                                 transform=self._transform(e))
        while not self._closed:
            await asyncio.sleep(UPDATE_PERIOD_S)
            for e in await asyncio.to_thread(self._snapshot):
                uid, _, pose, quat, color, _ = e
                old = last.get(uid)
                if old is None or old[2] != color:  # new, or a key changed colour: send it again whole
                    if old is not None:
                        yield StreamTransformChangesResponse(change_type=TransformChangeType.TRANSFORM_CHANGE_TYPE_REMOVED,
                                                             transform=Transform(uuid=uid))
                    last[uid] = (pose, quat, color)
                    yield StreamTransformChangesResponse(change_type=TransformChangeType.TRANSFORM_CHANGE_TYPE_ADDED,
                                                         transform=self._transform(e))
                    continue
                p, q = old[0], old[1]
                dot = min(1.0, abs(sum(a * b for a, b in zip(q, quat))))
                if math.dist((p.x, p.y, p.z), (pose.x, pose.y, pose.z)) <= MOVE_MM and math.degrees(2 * math.acos(dot)) <= TURN_DEG:
                    continue
                last[uid] = (pose, quat, color)
                yield StreamTransformChangesResponse(
                    change_type=TransformChangeType.TRANSFORM_CHANGE_TYPE_UPDATED,
                    transform=Transform(uuid=uid, pose_in_observer_frame=PoseInFrame(reference_frame="world", pose=pose)),
                    updated_fields=FieldMask(paths=["poseInObserverFrame.pose"]))
