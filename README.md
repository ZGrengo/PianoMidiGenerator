# Synthesia Video to MIDI

Desktop MVP that reconstructs an approximate MIDI file from a **local** video showing a Synthesia-style falling-note piano visualization.

It does **not** use AI, cloud services, or YouTube downloads. It analyses a fixed horizontal stripe just above the on-screen keyboard using HSV colour masks and a simple per-key state machine.

## What it does

1. Open a local video (MP4 and similar formats supported by OpenCV).
2. Scrub frames and calibrate:
   - detection line (where notes meet the keyboard)
   - left/right keyboard edges
   - keyboard size (49 / 61 / 76 / 88 / custom) and lowest MIDI note
   - left-hand and right-hand bar colours
   - HSV tolerances and detection thresholds
3. Optionally test detection on the current frame.
4. Analyse a selected frame range in a background thread (with progress and cancel).
5. Export a Type-1 MIDI file with **Left Hand** and **Right Hand** tracks.

Calibration can be saved/loaded as JSON for reuse on similar videos.

## Limitations (MVP)

- Optimised for **fixed-camera** Synthesia-like videos only (no zoom, cuts, or moving UI).
- Requires clearly distinct colours for left vs right hand.
- Approximate key geometry; overlapping bars or heavy compression can cause wrong notes.
- Fixed MIDI tempo (120 BPM); real timing is preserved via seconds→ticks conversion.
- Fixed note velocity (90); no pedal, quantisation, or chord detection.
- Not a universal keyboard detector — you must calibrate manually.

## Requirements

- Windows (primary target; code avoids unnecessary OS coupling)
- Python **3.12**
- Dependencies: PySide6, OpenCV, NumPy, Mido, Pytest (dev)

## Setup (PowerShell)

From the project root (`PianoMidiGenerator`):

```powershell
# Create virtual environment
py -3.12 -m venv .venv

# Activate
.\.venv\Scripts\Activate.ps1

# If execution policy blocks activation:
# Set-ExecutionPolicy -Scope CurrentUser RemoteSigned

# Install package + test extras
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

## Run the application

```powershell
.\.venv\Scripts\Activate.ps1
python -m synthesia_video_to_midi.main
```

Or, after editable install:

```powershell
synthesia-video-to-midi
```

## Run tests

```powershell
.\.venv\Scripts\Activate.ps1
pytest -q
```

## How to calibrate a video

1. **Open video** — choose a local MP4 (or similar).
2. Use the **timeline slider** to find a clear frame where coloured bars meet the keyboard.
3. **Mark detection line** — click the horizontal line where falling notes touch the keys.
4. **Mark keyboard left / right** — click the outer edges of the visible keyboard.
5. Choose **keyboard preset** (or Custom) and the **lowest MIDI note** visible.
6. **Pick left-hand colour** — click a left-hand bar.
7. **Pick right-hand colour** — click a right-hand bar.
8. Adjust **HSV tolerance**, **min occupancy**, and **min note duration** if needed.
9. Click **Test current frame** — active keys appear as dots on the preview.
10. Set **start/end** frames for the section to analyse.
11. Click **Analyze video**, wait for progress, then **Export MIDI**.
12. Optionally **Save calibration** to reuse on similar videos.

## Videos that work best

- Fixed camera and UI for the whole song
- Keyboard visible at all times
- Clear, high-contrast left/right colours
- No cuts, zooms, or perspective changes
- One colour per hand
- At least ~720p
- File stored locally on disk

## Why there is no YouTube download

This MVP only processes **local files**. Downloading from YouTube would add network complexity, API/ToS issues, and fragile dependencies that are outside the scope of a reliable first version. Export or save the video yourself, then open it here.

## Known issues

- OpenCV may report invalid FPS on some files; the app falls back to 30 FPS and logs a warning.
- Frame seeking can be slightly imprecise on certain codecs; analysis prefers sequential reading.
- Very thin bars, glow effects, or almost-identical hand colours reduce accuracy.
- Custom ranges that start/end mid-pattern may place edge black keys less accurately.
- Skipping frames (`Every 2nd/3rd`) speeds analysis but can shorten or miss very brief notes.

## Planned improvements

- Better stripe / occupancy heuristics
- Optional velocity from bar brightness or height
- Pedal detection
- Semi-automatic keyboard bounds
- Improved black-key placement on partial ranges
- Quantisation / tempo map options

## Project layout

```
synthesia-video-to-midi/
├── README.md
├── pyproject.toml
├── src/synthesia_video_to_midi/
│   ├── main.py
│   ├── models/
│   ├── video/
│   ├── keyboard/
│   ├── midi/
│   ├── services/
│   ├── workers/
│   └── ui/
└── tests/
```

## License

MIT (see `pyproject.toml`).
