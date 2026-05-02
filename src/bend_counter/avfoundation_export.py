from __future__ import annotations

import csv
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .io_utils import ensure_dir


@dataclass(frozen=True)
class AVFrameRequest:
    event_index: int
    timestamp_sec: float


def _compile_exporter(output_dir: Path, clang_cache_dir: str) -> Path:
    source_path = Path(__file__).resolve().parents[2] / "scripts" / "export_avfoundation_frames.m"
    if not source_path.exists():
        raise RuntimeError(f"AVFoundation exporter source not found: {source_path}")

    binary_path = ensure_dir(output_dir / "_bin") / "export_avfoundation_frames"
    command = [
        "/usr/bin/clang",
        "-fobjc-arc",
        str(source_path),
        "-framework",
        "Foundation",
        "-framework",
        "AVFoundation",
        "-framework",
        "CoreGraphics",
        "-framework",
        "CoreImage",
        "-framework",
        "CoreMedia",
        "-framework",
        "ImageIO",
        "-framework",
        "UniformTypeIdentifiers",
        "-o",
        str(binary_path),
    ]
    env = dict(os.environ)
    env.setdefault("CLANG_MODULE_CACHE_PATH", clang_cache_dir)
    completed = subprocess.run(command, capture_output=True, text=True, env=env)
    (output_dir / "_bin" / "compile_avfoundation.log").write_text(
        completed.stdout + completed.stderr,
        encoding="utf-8",
    )
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr.strip() or "failed to compile AVFoundation exporter")
    return binary_path


def export_avfoundation_frames(
    video_path: str | Path,
    requests: Iterable[AVFrameRequest],
    output_dir: str | Path,
    *,
    output_format: str = "png",
    preserve_orientation: bool = True,
    tone_map_hdr: bool = True,
    clang_cache_dir: str = "/private/tmp/codex-clang-cache",
) -> list[dict[str, str]]:
    request_list = list(requests)
    if not request_list:
        return []

    output_dir = ensure_dir(Path(output_dir))
    binary_path = _compile_exporter(output_dir, clang_cache_dir)
    command = [
        str(binary_path),
        "--video",
        str(video_path),
        "--output-dir",
        str(output_dir),
        "--frame-times-sec",
        ",".join(f"{request.timestamp_sec:.6f}" for request in request_list),
        "--event-indices",
        ",".join(str(request.event_index) for request in request_list),
        "--preserve-orientation",
        "true" if preserve_orientation else "false",
        "--tone-map-hdr",
        "true" if tone_map_hdr else "false",
        "--output-format",
        output_format,
    ]
    completed = subprocess.run(command, capture_output=True, text=True)
    (output_dir / "avfoundation_command.log").write_text(
        "$ " + " ".join(command) + "\n\n" + completed.stdout + completed.stderr,
        encoding="utf-8",
    )
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr.strip() or "AVFoundation export failed")

    manifest_name = "avfoundation_srgb_manifest.csv" if tone_map_hdr else "avfoundation_direct_manifest.csv"
    manifest_path = output_dir / manifest_name
    with manifest_path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))
