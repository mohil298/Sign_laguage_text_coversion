"""Fixed low-latency camera profile for the live sign recognition app."""

from dataclasses import dataclass


@dataclass(frozen=True)
class LiveCameraSettings:
    """Camera and inference limits shared by the live video pipeline."""

    width: int = 640
    height: int = 480
    minimum_fps: int = 30
    target_fps: int = 60
    max_fps: int = 60
    recognition_fps: int = 12
    detector_width: int = 384


# Keep capture smooth while limiting CPU-heavy sign recognition to 12 samples/s.
LIVE_CAMERA = LiveCameraSettings()
