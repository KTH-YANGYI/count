from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Iterable

from .config import dump_simple_yaml
from .types import RunArtifacts


def ensure_dir(path: str | Path) -> Path:
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def make_run_artifacts(output_dir: str | Path) -> RunArtifacts:
    root = ensure_dir(output_dir)
    return RunArtifacts(
        output_dir=root,
        summary_path=root / "summary.json",
        events_csv_path=root / "events.csv",
        main_peaks_csv_path=root / "main_peaks.csv",
        audio_plot_path=root / "audio_envelope.png",
        config_snapshot_path=root / "config_used.yaml",
        wav_path=root / "audio.wav",
    )


def write_json(path: str | Path, payload: object) -> None:
    Path(path).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def write_csv(path: str | Path, fieldnames: list[str], rows: Iterable[dict[str, object]]) -> None:
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_config_snapshot(path: str | Path, config: dict[str, object]) -> None:
    Path(path).write_text(dump_simple_yaml(config), encoding="utf-8")
