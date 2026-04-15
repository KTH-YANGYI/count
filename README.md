# Bend Counter

This project extracts audio from an MP4 file and counts bending events from the
audio signal. The current implementation is audio-only and does not use any
video-side event detection or fusion logic.

## Runtime requirements

- Python 3.11+
- `ffmpeg` available on `PATH` for audio extraction, or `imageio-ffmpeg` installed
- `numpy`, `scipy`, `opencv-python`, `matplotlib`

The current code does not require `PyYAML` or `pytest` at runtime. If those
packages are not installed, the project still runs with the bundled minimal
YAML parser and `unittest` test suite.

## Quick start

```powershell
$env:PYTHONPATH = "src"
python -m bend_counter.cli `
  --video "C:\path\to\4.mp4" `
  --config "configs\default.yaml" `
  --output "outputs\run_demo"
```

## Current pipeline

For each video, the code runs:

1. Extract mono WAV audio from the MP4.
2. Band-pass filter the waveform and build a smoothed envelope.
3. Detect main peaks from the envelope.
4. Build a slower trend envelope and detect valley candidates.
5. Filter valleys by depth, timing consistency, gap limits, and start/end
   margins.
6. Count the remaining valleys as final bending events.

## Outputs

Each run writes:

- `summary.json`
- `events.csv`
- `audio_envelope.png`
- `main_peaks.csv`
- `audio.wav`
- `config_used.yaml`

Batch runs additionally write:

- `batch_counts.csv`
- `batch_counts.json`
- `batch_main_peaks.csv`
- `batch_main_peaks.json`
- `batch_failures.json`
- `batch_artifact_summary.json`

`batch_artifact_summary.json` is the single-file bundle for each processed
video. It includes the `wav` path, peak rows, raw valley candidate rows, final
valley rows, event rows, and the corresponding time points.

## Batch run

```powershell
$env:PYTHONPATH = "src"
python -m bend_counter.batch `
  --video-dir "C:\path\to\videos" `
  --config "configs\default.yaml" `
  --output-root "outputs\batch_run"
```

The batch command expects video filenames such as `1.mp4`, `2.mp4`, `3.mp4`,
because files are sorted by the numeric stem.

## Tests

```powershell
$env:PYTHONPATH = "src"
python -m unittest discover -s tests -v
```
