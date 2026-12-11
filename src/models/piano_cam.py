"""piano-cam: a camera on the simulated piano. Keys light green when pressed on time, red when wrong;
the bottom line shows the player, the song, progress and the last result. No attributes needed."""
from typing import ClassVar, List, Mapping, Optional, Sequence, Tuple

from google.protobuf.timestamp_pb2 import Timestamp
from typing_extensions import Self
from viam.components.camera import Camera
from viam.media.video import CameraMimeType, NamedImage
from viam.proto.app.robot import ComponentConfig
from viam.proto.common import ResourceName, ResponseMetadata
from viam.proto.component.camera import GetPropertiesResponse
from viam.resource.base import ResourceBase
from viam.resource.easy_resource import EasyResource
from viam.resource.types import Model, ModelFamily

from pianist import live


class PianoCam(Camera, EasyResource):
    MODEL: ClassVar[Model] = Model(ModelFamily("hackathons", "robot-pianist"), "piano-cam")

    @classmethod
    def new(cls, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]) -> Self:
        return super().new(config, dependencies)

    @classmethod
    def validate_config(cls, config: ComponentConfig) -> Tuple[Sequence[str], Sequence[str]]:
        return [], []

    async def get_images(self, *, filter_source_names: Optional[Sequence[str]] = None,
                         **kwargs) -> Tuple[List[NamedImage], ResponseMetadata]:
        captured = Timestamp()
        captured.GetCurrentTime()
        data = await live.frame()
        return [NamedImage("color", data, CameraMimeType.JPEG)], ResponseMetadata(captured_at=captured)

    async def get_point_cloud(self, **kwargs) -> Tuple[bytes, str]:
        raise NotImplementedError("piano-cam is a 2D camera")

    async def get_properties(self, **kwargs) -> GetPropertiesResponse:
        return GetPropertiesResponse(supports_pcd=False)

    async def get_geometries(self, **kwargs):
        return []
