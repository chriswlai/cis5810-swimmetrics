# SwimMetrics

## Overview
Single-camera swimming analytics with an offline numerical pipeline and an interactive three-session dashboard.

## Features
Swimmer localization, longitudinal progress, distance, speed, observed splits/lengths, approximate stroke count/rate, Ghost Pace and Compare Lanes.

## Method
Reviewed pool/lane geometry constrains background difference and optical flow. Persistent fusion stabilizes swimmer localization. A 25-yard longitudinal trajectory supports distance, speed and reversal/checkpoint proxies. Stroke count/rate comes separately from frozen `light/acf_automatic` motion periodicity, not learned pose or hand-entry detection.

## Final Results
| Evidence | Result | Scope |
|---|---|---|
| Calibration | 4.05 px held-out reprojection error; 2.48 m recovered lane width versus 2.50 m expected | Earlier Rio calibration; not Tennessee 2D validation |
| Persistent localization | 97.6% box availability; zero jumps >80 px | Ten Tennessee development clips; availability is not independent localization accuracy |
| Stroke count | 2.683 held-out MAE (cycles) | Tennessee, same camera |
| Stroke rate | 5.722 cycles/min held-out MAE | Same-camera held-out footage |

Tracking and trajectory are the strongest demonstrated components; approximate stroke counting remains the main limitation.

## Repository Structure
- `scripts/`: final localization, motion, trajectory, periodicity, server and checks.
- `swimmetrics_cv/`: calibration and lane geometry helpers.
- `configs/pool_geometry.json`: saved camera geometry.
- `outputs/final/`: dashboard source and Session 1 video.
- `outputs/product_demo/sessions/`: three prepared session datasets and remaining videos.
- `tests/`: numerical regression tests.
- `supporting_materials/`: [final presentation](supporting_materials/final_presentation.pptx); final report pending.

## Setup
Demo viewing needs only Python 3; all required media/data are included. Numerical source was checked with Python 3.13:

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Run the Demo
From this directory:

```sh
python3 scripts/serve_demo.py
```

Open http://127.0.0.1:8780/outputs/final/ . Choose a session and optionally enable Ghost Pace or Compare Lanes. `?debug=1` exposes support notes.

Checks (after numerical setup):

```sh
python scripts/verify_submission.py
python -m pip install -r requirements-test.txt
python -m pytest -q -p no:cacheprovider tests
```

Optional Node 18+ checks:

```sh
node scripts/test_comparison_state.cjs
node scripts/test_cumulative_race.cjs
```

## Notes / Limitations
The dashboard uses precomputed outputs; raw research videos/annotation archives are omitted. Processing is offline and can use future context. Target lane, geometry and evaluation annotations were manually reviewed. Tennessee metrics use a 1D 25-yard axis, not validated full 2D reconstruction. Reversal events are turn proxies; internal checkpoint splits are not official full-lap timing. Missing support remains unavailable. Held-out stroke results do not establish cross-camera generalization.

## Team Contributions
- **Dylan Ling:** calibration, trajectory/metrics, visualization.
- **Christopher Lai:** detection/tracking, event detection, evaluation.
- **Shared:** dataset preparation/annotation, integration, experiments, debugging, demo, report writing.

## AI Usage
See [AI_USE.md](AI_USE.md) for AI assistance, including directly incorporated code and documentation.

## Attribution
See [ATTRIBUTIONS.md](ATTRIBUTIONS.md) for libraries, models and footage credit. Submission checklist: [SUBMISSION_MANIFEST.md](SUBMISSION_MANIFEST.md).
