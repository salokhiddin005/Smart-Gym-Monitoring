# Smart Gym Monitoring

[![CI](https://github.com/salokhiddin005/Smart-Gym-Monitoring/actions/workflows/ci.yml/badge.svg)](https://github.com/salokhiddin005/Smart-Gym-Monitoring/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)

Real-time workout form coach and rep counter built on [MediaPipe Pose](https://developers.google.com/mediapipe/solutions/vision/pose_landmarker). Counts reps from a webcam or video file across **four exercises** (push-up, pull-up, squat, bicep curl), flags sloppy form, and overlays live joint-angle telemetry — no wearables, no cloud, single-machine.

![demo](docs/demo.gif)

## Features

- **Auto-detection of exercise type** — heuristic classifier on body orientation + joint angles, debounced via a windowed majority vote so it commits to a label without flickering
- **Live rep counting** — single-axis state machine driven by elbow angle, with hysteresis to prevent jitter-induced double counts
- **Per-rep tempo + range-of-motion tracking** — descent/ascent phase timing in seconds, ROM in degrees
- **Per-rep quality score (0-100)** — weighted blend of ROM completeness and tempo plausibility, tunable per exercise
- **One-Euro filter smoothing** on the drive angle — suppresses landmark noise without adding the latency a low-pass filter would
- **Form analysis per exercise** — back alignment, head position, arm symmetry, shoulder shrug detection
- **SQLite session logging + `smart-gym stats` CLI** — every rep persisted with full metrics; query daily totals and avg quality, render trends to PNG
- **Pluggable exercise architecture** — adding a new exercise is a single subclass of `Exercise`
- **Webcam or video file input**, optional annotated MP4 export for sharing/review
- **Typed, tested, lint-clean codebase** — `mypy`, `ruff`, `pytest` enforced on every push via GitHub Actions

## Demo

```bash
smart-gym                                    # webcam, auto-detect exercise type
smart-gym --video clip.mp4                   # analyze a recording, auto-detect, auto-saves clip_annotated.mp4
smart-gym --exercise pullup                  # lock to pull-up mode
smart-gym --video clip.mp4 --record out.mp4  # explicit annotated output path
smart-gym --video clip.mp4 --no-record       # analyze without writing a copy
smart-gym --no-log                           # don't persist this session
smart-gym stats                              # 7-day text summary
smart-gym stats --days 30 --plot trend.png   # 30-day trend chart
```

In-app controls: `A` auto · `P` push-up · `U` pull-up · `S` squat · `B` bicep curl · `R` reset · `Q` quit.

| Exercise | Drive angle | Camera | Up threshold | Down threshold | Form checks |
| --- | --- | --- | --- | --- | --- |
| Push-up | elbow (shoulder-elbow-wrist) | side-on | 155° | 90° | hip alignment, head/neck position |
| Pull-up | elbow (averaged L/R) | front-on | 150° | 70° | arm symmetry, shoulder shrug |
| Squat | knee (hip-knee-ankle) | side-on | 160° | 100° | excessive forward lean |
| Bicep curl | elbow (averaged L/R) | front-on | 150° | 60° | elbow flare, arm symmetry |

## Architecture

```mermaid
flowchart LR
    Cam[Webcam / Video] --> Pose[MediaPipe Pose]
    Pose -- 33 landmarks --> Ex{Exercise}
    Ex --> Drive[compute_drive_angle]
    Drive --> Smooth[One-Euro filter]
    Smooth --> Counter[RepCounter<br/>state machine]
    Counter --> Reps[per-rep<br/>tempo + ROM]
    Reps --> Q[Quality score]
    Ex --> Form[analyze_form]
    Counter --> UI[HUD overlay]
    Q --> UI
    Form --> UI
    UI --> Out[Window / MP4]
    Q --> DB[(SQLite<br/>sessions.db)]
    DB --> Stats[smart-gym stats<br/>text + PNG]
```

The `Exercise` abstract base owns a `RepCounter` and a `OneEuroFilter`, and exposes three small hooks that subclasses fill in: `is_body_visible`, `compute_drive_angle`, `analyze_form`. The capture loop is exercise-agnostic.

Each completed rep is captured as an immutable `Rep` dataclass with timing (`descent_s`, `ascent_s`, `total_s`) and motion (`top_angle`, `bottom_angle`, `rom_deg`) properties. A `quality_score` blends ROM completeness against tempo plausibility (too-fast = momentum, too-slow = stalled), tunable per exercise via `target_rom` and `ideal_rep_s`.

## Installation

### From source

```bash
git clone https://github.com/salokhiddin005/Smart-Gym-Monitoring
cd Smart-Gym-Monitoring
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pre-commit install                 # optional: auto-format on commit
```

Requires Python 3.10–3.12. MediaPipe wheels are published for Linux, macOS, and Windows.

### Docker

```bash
docker build -t smart-gym .
docker run --rm -v "$PWD:/data" smart-gym --video /data/clip.mp4 --record /data/out.mp4
```

(Webcam input from inside Docker is platform-specific and not configured by default.)

## Usage

### `smart-gym` (run)

| Flag | Default | Description |
| --- | --- | --- |
| `--video PATH` | _(none)_ | Analyze a video file instead of the webcam. |
| `--camera N` | `0` | Webcam device index (when `--video` is not set). |
| `--exercise {pushup,pullup,squat,bicep_curl}` | `pushup` | Initial exercise mode (toggle in-app with `P`/`U`/`S`/`B`). |
| `--record PATH` | auto | Path for the annotated MP4. With `--video` and no `--record`, defaults to `<input>_annotated.mp4` next to the input. |
| `--no-record` | _(off)_ | Disable auto-recording when `--video` is set. |
| `--no-log` | _(off)_ | Don't persist reps to the session DB. |
| `--db PATH` | `~/.smart-gym/sessions.db` | Custom SQLite DB path. |

### `smart-gym stats`

| Flag | Default | Description |
| --- | --- | --- |
| `--days N` | `7` | Window size in days. |
| `--exercise {pushup,pullup,squat,bicep_curl}` | _(all)_ | Filter to one exercise. |
| `--plot PATH` | _(text)_ | Save a 2-row PNG (reps/day + avg quality/day). |
| `--db PATH` | `~/.smart-gym/sessions.db` | Custom SQLite DB path. |

Example output:

```
Smart Gym Monitoring — Stats

Total: 142 reps across 8 session(s)

Last 7 day(s):
  pushup   ████████████████████  87
  pullup   ████████░░░░░░░░░░░░  35

Avg quality (last 7 day(s)):
  pushup   82.3
  pullup   76.1
```

Exit code `0` on a clean `Q`, non-zero on capture failure.

## Project structure

```
src/smart_gym/
├── app.py              # capture loop + dispatch
├── cli.py              # argparse entry point
├── config.py           # tunables and color palette
├── core/
│   ├── geometry.py     # angle math
│   ├── rep_counter.py  # state machine + Rep dataclass
│   ├── quality.py      # per-rep quality scoring
│   └── smoothing.py    # One-Euro filter
├── exercises/
│   ├── base.py         # Exercise ABC
│   ├── pushup.py
│   ├── pullup.py
│   ├── squat.py
│   └── bicep_curl.py
├── storage/
│   ├── db.py           # SQLite schema + session/rep writes
│   └── stats.py        # queries + matplotlib trend rendering
└── ui/overlay.py       # HUD drawing
tests/
├── test_db.py
├── test_geometry.py
├── test_quality.py
├── test_rep_counter.py
├── test_smoothing.py
└── test_stats.py
```

## Development

```bash
pytest -v                    # unit tests
ruff check src tests         # lint
ruff format src tests        # auto-format
mypy src                     # type check
pre-commit run --all-files   # run everything
```

CI (`.github/workflows/ci.yml`) runs the lint / format / type-check / test pipeline on Python 3.10 and 3.11.

### Adding a new exercise

1. Subclass `Exercise` in `src/smart_gym/exercises/<name>.py`
2. Implement `is_body_visible`, `compute_drive_angle`, `analyze_form`
3. Set class attributes: `name`, `label`, `accent_color`, `target_rom`, `ideal_rep_s`
4. Pass `up_thresh` / `down_thresh` to `super().__init__`
5. Register it in `src/smart_gym/app.py`

See `pushup.py` and `pullup.py` for reference implementations.

## Tech stack

- **MediaPipe Pose** — 33-keypoint pose estimation
- **OpenCV** — video I/O and HUD rendering
- **NumPy** — angle math
- **One-Euro filter** — adaptive low-latency smoothing ([Casiez et al., CHI 2012](https://gery.casiez.net/1euro/))
- **SQLite** (stdlib `sqlite3`) — per-rep session persistence
- **matplotlib** — daily trend rendering
- **pytest, ruff, mypy, pre-commit** — testing, linting, formatting, type checking
- **GitHub Actions** — CI

## License

MIT — see [LICENSE](LICENSE).
