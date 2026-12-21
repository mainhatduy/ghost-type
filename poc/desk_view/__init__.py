"""Local MacBook Desk View webcam proof of concept."""

from poc.desk_view.calibration import KEY_SPECS, KeyboardCalibration, KeySpec
from poc.desk_view.decoder import BaseDecoder, DeskViewGeometricDecoder, TapEvent

__all__ = [
    "BaseDecoder",
    "DeskViewGeometricDecoder",
    "KEY_SPECS",
    "KeySpec",
    "KeyboardCalibration",
    "TapEvent",
]
