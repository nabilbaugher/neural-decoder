# MC Maze Setup

This workspace is set up to pull and load the Neural Latents Benchmark `MC_Maze` dataset from DANDI.

## Environment

The local virtual environment lives at `.venv/` and includes:

- `numpy`
- `pandas`
- `scipy`
- `h5py`
- `pynwb`
- `requests`

The workspace also includes a Vite + React frontend under `frontend/`.

## Dataset Location

The standard `MC_Maze` variant (`DANDI:000128`) was downloaded to:

`data/mc_maze/000128/sub-Jenkins/`

That directory contains:

- `sub-Jenkins_ses-full_desc-train_behavior+ecephys.nwb`
- `sub-Jenkins_ses-full_desc-test_ecephys.nwb`

## Reuse

Print a quick summary:

```bash
.venv/bin/python mc_maze.py --variant standard --split train --bin-width-ms 5 --skip-download
```

Download again from scratch and load:

```bash
.venv/bin/python mc_maze.py --variant standard --split train --bin-width-ms 5
```

Use it from Python:

```python
from mc_maze import load_session

session = load_session("data/mc_maze/000128", split="train", bin_width_ms=20)
print(session.summary())

spikes, trials, offsets = session.make_trial_tensor(
    "spikes",
    align_field="move_onset_time",
    window_ms=(-250, 450),
)
hand_vel, _, _ = session.make_trial_tensor(
    "hand_vel",
    align_field="move_onset_time",
    window_ms=(-250, 450),
)
```

## Notebook

An executed exploration notebook lives at:

`notebooks/mc_maze_dataset_tour.ipynb`

It includes:

- task and trial-structure summaries
- condition-averaged hand trajectories
- movement-aligned speed and population firing plots
- an example trial raster and trajectory
- condition-specific neuron tuning curves
- a low-dimensional population trajectory view

## Frontend Explorer

A local React app now provides a more natural inspection surface for the same dataset. It includes:

- a trial browser with split/version filters
- maze geometry and movement-scrubbed trajectory playback
- aligned hand-speed and population-rate plots
- condition-averaged reach and neural manifold views
- a small unit inspector for movement-modulated example neurons

Refresh the browser payload from the local NWB files:

```bash
.venv/bin/python export_mc_maze_frontend_data.py
```

Or from inside the frontend workspace:

```bash
cd frontend
npm run refresh-data
```

Install frontend dependencies once:

```bash
cd frontend
npm install
```

Run the explorer:

```bash
cd frontend
npm run dev
```

Build a production bundle:

```bash
cd frontend
npm run build
```
