import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from viam.module.module import Module

from models.piano_cam import PianoCam  # noqa: F401
from models.piano_world import PianoWorld  # noqa: F401
from models.piano_mic import PianoMic  # noqa: F401
from models.piano_hand import PianoHand  # noqa: F401
from models.simjam_test import SimJamTest  # noqa: F401

if __name__ == "__main__":
    asyncio.run(Module.run_from_registry())
