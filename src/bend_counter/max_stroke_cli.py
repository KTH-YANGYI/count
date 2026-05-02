from __future__ import annotations

import argparse
import json
from pathlib import Path

from .max_stroke import run_max_stroke_video


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract max-stroke keyframes from a bending experiment video.")
    parser.add_argument("--video", required=True, help="Path to the input video file.")
    parser.add_argument("--output", required=True, help="Output directory for max-stroke artifacts.")
    parser.add_argument("--config", default="configs/default.yaml", help="Path to the config file.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    result = run_max_stroke_video(
        video_path=Path(args.video),
        output_dir=Path(args.output),
        config_path=Path(args.config),
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
