from __future__ import annotations

import shutil
import sys
from pathlib import Path

try:
    import imageio_ffmpeg
except ImportError:  # pragma: no cover - optional fallback
    imageio_ffmpeg = None


class HDRFrameExportError(RuntimeError):
    """Raised when video metadata tooling cannot be located."""


def find_ffmpeg() -> str:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        sibling = Path(sys.executable).with_name("ffmpeg")
        if sibling.exists():
            ffmpeg = str(sibling)
    if ffmpeg is None and imageio_ffmpeg is not None:
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    if ffmpeg is None:
        raise HDRFrameExportError("ffmpeg was not found.")
    return ffmpeg


def find_ffprobe() -> str:
    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        sibling = Path(sys.executable).with_name("ffprobe")
        if sibling.exists():
            ffprobe = str(sibling)
    if ffprobe is None:
        ffmpeg_path = Path(find_ffmpeg())
        sibling = ffmpeg_path.with_name("ffprobe")
        if sibling.exists():
            ffprobe = str(sibling)
    if ffprobe is None:
        raise HDRFrameExportError("ffprobe is required for video timestamp metadata but was not found.")
    return ffprobe
