from __future__ import annotations

import math
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

try:
    import imageio_ffmpeg
except ImportError:  # pragma: no cover - optional fallback
    imageio_ffmpeg = None


class HDRFrameExportError(RuntimeError):
    """Raised when a HDR-aware frame export cannot be completed."""


def find_ffmpeg() -> str:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None and imageio_ffmpeg is not None:
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    if ffmpeg is None:
        raise HDRFrameExportError(
            "ffmpeg is required for HDR-aware frame export but was not found."
        )
    return ffmpeg


def _srgb_oetf(linear: np.ndarray) -> np.ndarray:
    linear = np.clip(linear, 0.0, 1.0)
    return np.where(
        linear <= 0.0031308,
        12.92 * linear,
        1.055 * np.power(linear, 1.0 / 2.4) - 0.055,
    )


def _inverse_hlg_oetf(signal: np.ndarray) -> np.ndarray:
    signal = np.clip(signal, 0.0, 1.0)
    a = 0.17883277
    b = 1.0 - 4.0 * a
    c = 0.55991073
    return np.where(
        signal <= 0.5,
        (signal * signal) / 3.0,
        (np.exp((signal - c) / a) + b) / 12.0,
    )


def _bt2020_to_bt709(linear_rgb: np.ndarray) -> np.ndarray:
    matrix = np.array(
        [
            [1.660491, -0.587641, -0.072850],
            [-0.124550, 1.132900, -0.008349],
            [-0.018151, -0.100579, 1.118730],
        ],
        dtype=np.float32,
    )
    return np.tensordot(linear_rgb, matrix.T, axes=1)


def _yuv444p16_to_hlg_rgb(raw: bytes, width: int, height: int) -> np.ndarray:
    expected = width * height * 3 * 2
    if len(raw) != expected:
        raise HDRFrameExportError(
            f"Unexpected raw frame size: got {len(raw)} bytes, expected {expected} bytes."
        )

    planes = np.frombuffer(raw, dtype=np.uint16).reshape(3, height, width).astype(np.float32)
    y_raw, cb_raw, cr_raw = planes

    # ffmpeg scales the source yuv420p10le limited-range values into 16-bit words
    # when asked for yuv444p16le. Fall back to 10-bit constants if needed.
    scale = 64.0 if float(np.nanmax(y_raw)) > 4095.0 else 1.0
    y_min = 64.0 * scale
    y_max = 940.0 * scale
    c_mid = 512.0 * scale
    c_span = 448.0 * scale

    y = np.clip((y_raw - y_min) / (y_max - y_min), 0.0, 1.0)
    cb = np.clip((cb_raw - c_mid) / c_span, -1.0, 1.0)
    cr = np.clip((cr_raw - c_mid) / c_span, -1.0, 1.0)

    r = y + 1.4746 * cr
    b = y + 1.8814 * cb
    g = (y - 0.2627 * r - 0.0593 * b) / 0.6780
    return np.clip(np.dstack([r, g, b]), 0.0, 1.0).astype(np.float32)


def hlg_to_sdr_rgb8(
    hlg_rgb: np.ndarray,
    *,
    percentile: float = 99.8,
    exposure: float = 1.0,
) -> np.ndarray:
    linear_bt2020 = _inverse_hlg_oetf(hlg_rgb)
    linear_bt709 = np.clip(_bt2020_to_bt709(linear_bt2020), 0.0, None)

    luminance = (
        0.2126 * linear_bt709[..., 0]
        + 0.7152 * linear_bt709[..., 1]
        + 0.0722 * linear_bt709[..., 2]
    )
    white = float(np.percentile(luminance, np.clip(percentile, 90.0, 99.99)))
    if not math.isfinite(white) or white <= 1e-6:
        white = float(np.max(luminance)) if luminance.size else 1.0
    white = max(white, 1e-6)

    scaled = linear_bt709 * (float(exposure) / white)
    mapped = scaled / (1.0 + scaled)
    srgb = _srgb_oetf(mapped)
    return np.clip(np.rint(srgb * 255.0), 0, 255).astype(np.uint8)


def extract_hlg_sdr_frame(
    video_path: str | Path,
    timestamp_sec: float,
    width: int,
    height: int,
    *,
    percentile: float = 99.8,
    exposure: float = 1.0,
) -> np.ndarray:
    ffmpeg = find_ffmpeg()
    command = [
        ffmpeg,
        "-v",
        "error",
        "-ss",
        f"{max(0.0, float(timestamp_sec)):.6f}",
        "-i",
        str(video_path),
        "-frames:v",
        "1",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "yuv444p16le",
        "-",
    ]
    completed = subprocess.run(command, capture_output=True)
    if completed.returncode != 0:
        stderr = completed.stderr.decode("utf-8", errors="replace").strip()
        raise HDRFrameExportError(f"ffmpeg failed to export a raw HDR frame:\n{stderr}")
    hlg_rgb = _yuv444p16_to_hlg_rgb(completed.stdout, width, height)
    return hlg_to_sdr_rgb8(hlg_rgb, percentile=percentile, exposure=exposure)


def save_hlg_sdr_frame(
    video_path: str | Path,
    timestamp_sec: float,
    output_path: str | Path,
    width: int,
    height: int,
    *,
    percentile: float = 99.8,
    exposure: float = 1.0,
) -> Path:
    rgb = extract_hlg_sdr_frame(
        video_path,
        timestamp_sec,
        width,
        height,
        percentile=percentile,
        exposure=exposure,
    )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(output_path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise HDRFrameExportError(f"Failed to write SDR frame: {output_path}")
    return output_path.resolve()


def save_hlg_single_frame_mov(
    video_path: str | Path,
    timestamp_sec: float,
    output_path: str | Path,
    *,
    preset: str = "medium",
) -> Path:
    """Save one decoded frame as a 10-bit HLG HEVC movie.

    This preserves the HDR signalling needed by QuickTime-style playback, but
    it is not a packet-level copy because arbitrary HEVC frames cannot generally
    stand alone without decoding their reference frames.
    """
    ffmpeg = find_ffmpeg()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    params = "lossless=1:repeat-headers=1:colorprim=bt2020:transfer=arib-std-b67:colormatrix=bt2020nc"
    command = [
        ffmpeg,
        "-y",
        "-v",
        "error",
        "-ss",
        f"{max(0.0, float(timestamp_sec)):.6f}",
        "-i",
        str(video_path),
        "-frames:v",
        "1",
        "-an",
        "-c:v",
        "libx265",
        "-preset",
        preset,
        "-x265-params",
        params,
        "-pix_fmt",
        "yuv420p10le",
        "-tag:v",
        "hvc1",
        "-color_primaries",
        "bt2020",
        "-color_trc",
        "arib-std-b67",
        "-colorspace",
        "bt2020nc",
        str(output_path),
    ]
    completed = subprocess.run(command, capture_output=True, text=True)
    if completed.returncode != 0:
        raise HDRFrameExportError(
            "ffmpeg failed to export a single-frame HDR movie:\n"
            f"{completed.stderr.strip() or completed.stdout.strip()}"
        )
    return output_path.resolve()


def save_streamcopy_hdr_clip(
    video_path: str | Path,
    start_sec: float,
    duration_sec: float,
    output_path: str | Path,
) -> Path:
    """Save a short original-codec HDR clip by stream-copying the source video."""
    ffmpeg = find_ffmpeg()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        ffmpeg,
        "-y",
        "-v",
        "error",
        "-ss",
        f"{max(0.0, float(start_sec)):.6f}",
        "-i",
        str(video_path),
        "-t",
        f"{max(0.001, float(duration_sec)):.6f}",
        "-map",
        "0:v:0",
        "-an",
        "-c:v",
        "copy",
        str(output_path),
    ]
    completed = subprocess.run(command, capture_output=True, text=True)
    if completed.returncode != 0:
        raise HDRFrameExportError(
            "ffmpeg failed to export a stream-copy HDR clip:\n"
            f"{completed.stderr.strip() or completed.stdout.strip()}"
        )
    return output_path.resolve()


def _run_text_command(command: list[str], label: str) -> None:
    completed = subprocess.run(command, capture_output=True, text=True)
    if completed.returncode != 0:
        raise HDRFrameExportError(
            f"{label} failed:\n{completed.stderr.strip() or completed.stdout.strip()}"
        )


def save_quicklook_srgb_png(
    video_path: str | Path,
    timestamp_sec: float,
    output_path: str | Path,
    *,
    size: int = 1920,
    keep_hdr_mov: str | Path | None = None,
) -> Path:
    """Render a timestamp through macOS QuickLook and bake the result to sRGB PNG.

    The intermediate frame is a 10-bit HLG HEVC MOV, so QuickLook/ColorSync sees
    HDR video metadata before it produces a normal image. The final sRGB PNG is
    the artifact to use for annotation and model training, because its pixels no
    longer depend on a viewer honoring the embedded QuickTime video profile.
    """
    qlmanage = shutil.which("qlmanage")
    sips = shutil.which("sips")
    if qlmanage is None:
        raise HDRFrameExportError("qlmanage is required for QuickLook rendering on macOS.")
    if sips is None:
        raise HDRFrameExportError("sips is required for ColorSync sRGB conversion on macOS.")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    srgb_profile = Path("/System/Library/ColorSync/Profiles/sRGB Profile.icc")
    if not srgb_profile.exists():
        raise HDRFrameExportError(f"sRGB ColorSync profile not found: {srgb_profile}")

    with tempfile.TemporaryDirectory(prefix="bend-counter-quicklook-") as tmp:
        tmp_dir = Path(tmp)
        if keep_hdr_mov is None:
            mov_path = tmp_dir / "frame.mov"
        else:
            mov_path = Path(keep_hdr_mov)
        save_hlg_single_frame_mov(video_path, timestamp_sec, mov_path)

        quicklook_dir = tmp_dir / "quicklook"
        quicklook_dir.mkdir(parents=True, exist_ok=True)
        _run_text_command(
            [
                qlmanage,
                "-t",
                "-s",
                str(max(64, int(size))),
                "-o",
                str(quicklook_dir),
                str(mov_path),
            ],
            "qlmanage",
        )
        quicklook_png = quicklook_dir / f"{mov_path.name}.png"
        if not quicklook_png.exists():
            matches = sorted(quicklook_dir.glob("*.png"))
            if not matches:
                raise HDRFrameExportError("qlmanage did not produce a PNG thumbnail.")
            quicklook_png = matches[0]

        _run_text_command(
            [
                sips,
                "-m",
                str(srgb_profile),
                str(quicklook_png),
                "--out",
                str(output_path),
            ],
            "sips",
        )
    return output_path.resolve()
