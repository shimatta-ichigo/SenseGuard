"""Hardware and replay capture utilities for video and contactless audio."""

from senseguard.capture.audio_io import (
    AudioCaptureResult,
    AudioProgressCallback,
    generate_chime_wav,
    load_wav,
    record_with_prompt,
)
from senseguard.capture.live_service import (
    ActiveModelRunner,
    LiveCameraService,
    LiveTrialBuffer,
)
from senseguard.capture.preview import (
    FrameCallback,
    draw_gaze_overlay,
    draw_header_banner,
    draw_pose_overlay,
)
from senseguard.capture.video_stream import (
    VideoFrame,
    configure_camera_capture,
    frame_to_mp_image,
    iter_video_frames,
    open_camera_capture,
)

__all__ = [
    "ActiveModelRunner",
    "AudioCaptureResult",
    "AudioProgressCallback",
    "FrameCallback",
    "LiveCameraService",
    "LiveTrialBuffer",
    "VideoFrame",
    "configure_camera_capture",
    "draw_gaze_overlay",
    "draw_header_banner",
    "draw_pose_overlay",
    "frame_to_mp_image",
    "generate_chime_wav",
    "iter_video_frames",
    "load_wav",
    "open_camera_capture",
    "record_with_prompt",
]
