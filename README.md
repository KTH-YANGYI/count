# Bend Counter

Bend Counter analyzes bending-test videos by using the audio track to select
event timestamps, then exports review/training frames from those timestamps.
The event-selection logic is audio based; video pixels are not used to decide
where events occur.

The current frame exporter is optimized for iPhone MOV files, including
HDR/HLG/Dolby Vision clips. It uses macOS AVFoundation and ColorSync so saved
PNG frames visually match the QuickTime-style system rendering much more
closely than OpenCV frame extraction.

## What The Pipeline Does

1. Extract mono WAV audio from a video.
2. Filter and score the waveform for bending-stroke events.
3. Select event timestamps from the audio signal.
4. Export frames at those timestamps through AVFoundation/ColorSync.
5. Write CSV/JSON summaries, keyframes, frame strips, plots, and contact sheets.

## Requirements

- macOS for AVFoundation frame export.
- Python 3.11+.
- `ffmpeg` and `ffprobe` available in the active environment or on `PATH`.
- Python packages: `numpy`, `scipy`, `opencv-python`, `matplotlib`,
  `imageio-ffmpeg`, `PyYAML`.

The project has been run with the local conda environment:

```bash
/Users/yangyi/miniforge3/envs/bend-counter/bin/python
```

## Install

```bash
python -m pip install -e .
```

For ad-hoc runs from the repository root, setting `PYTHONPATH=src` is also
enough:

```bash
export PYTHONPATH=src
```

## Single Video Audio Analysis

```bash
PYTHONPATH=src python -m bend_counter.cli \
  --video "/path/to/video.MOV" \
  --config "configs/default.yaml" \
  --output "outputs/run_demo"
```

This writes:

- `summary.json`
- `events.csv`
- `main_peaks.csv`
- `audio.wav`
- `audio_envelope.png`
- `config_used.yaml`

## Max-Stroke Event Detection With AV Frames

Use this command when you want the full event-selection pipeline plus
AVFoundation-rendered keyframes:

```bash
PYTHONPATH=src python -m bend_counter.max_stroke_cli \
  --video "/path/to/IMG_0241.MOV" \
  --config "configs/default.yaml" \
  --output "outputs/max_stroke_img0241"
```

The default `max_stroke.keyframe_export_mode` is `avfoundation_srgb`. The audio
algorithm selects timestamps; AVFoundation only renders frames for those already
selected timestamps.

Key frame outputs are written under:

- `keyframes_avfoundation_srgb/`
- `frame_strips_avfoundation_srgb/`
- `contact_sheet.png`
- `valid_contact_sheet.png`
- `max_stroke_events.csv`
- `valid_events.csv`

## Batch Max-Stroke Run

```bash
PYTHONPATH=src python -m bend_counter.max_stroke_batch \
  --video-dir "/path/to/videos" \
  --config "configs/default.yaml" \
  --output-root "outputs/max_stroke_batch"
```

The batch iterator accepts `.mov`, `.mp4`, and `.m4v` files and sorts filenames
naturally.

## Export Frames From Existing Event CSV

If timestamps have already been selected, export only AVFoundation/ColorSync
frames:

```bash
PYTHONPATH=src python -m bend_counter.quicktime_frame_match \
  --video-path "/path/to/IMG_0241.MOV" \
  --events-csv "outputs/max_stroke_img0241/max_stroke_events.csv" \
  --output-dir "outputs/av_frames" \
  --preserve-orientation \
  --tone-map-hdr \
  --output-format png
```

You can also export by explicit timestamps:

```bash
PYTHONPATH=src python -m bend_counter.quicktime_frame_match \
  --video-path "/path/to/IMG_0241.MOV" \
  --frame-times-sec "9.365187,11.325875,13.267125" \
  --output-dir "outputs/av_frames"
```

Or by PTS-sorted frame indices:

```bash
PYTHONPATH=src python -m bend_counter.quicktime_frame_match \
  --video-path "/path/to/IMG_0241.MOV" \
  --frame-indices "688,689,690,691,692" \
  --output-dir "outputs/event008_nearby"
```

This exporter writes:

- `metadata_summary.json`
- `packet_timing_summary.json`
- `frame_requests.csv`
- `avfoundation_srgb/event_*.png`
- `avfoundation_srgb/avfoundation_srgb_manifest.csv`

## Why AVFoundation

iPhone HDR/Dolby Vision videos can look wrong when frames are read with OpenCV:
brightness, contrast, and color mapping may differ from QuickTime Player. This
project therefore keeps OpenCV out of the final frame-rendering path and uses
AVFoundation/CoreImage/ColorSync to produce 8-bit sRGB images suitable for
annotation and deep-learning datasets.

## Tests

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```
