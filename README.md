# Neural Decoder

Neural Decoder is a local workspace for exploring the Neural Latents Benchmark
`MC_Maze` dataset, building trajectory decoders, and comparing decoder runs in a
React/Vite browser interface.

The project has three main parts:

- Python data loading utilities for DANDI-hosted MC_Maze NWB files.
- A small decoder interface with baseline, population-vector, Kalman, and GRU
  decoders.
- A frontend explorer for inspecting trials, conditions, neural activity, and
  exported decoder summaries.

## Repository Layout

```text
.
├── mc_maze.py                         # Download and load MC_Maze NWB sessions
├── decoder_tasks.py                   # Build aligned train/tuning/report/test batches
├── decoder_runner.py                  # Train decoders and write comparable run artifacts
├── decoder_metrics.py                 # Shared trajectory metrics
├── decoders/                          # Decoder interface and implementations
├── export_mc_maze_frontend_data.py    # Build frontend JSON payloads
├── docs/                              # Dataset notes
├── notebooks/                         # Executed dataset exploration notebook
├── validation_plots/                  # Plot-coordinate validation images
└── frontend/                          # Vite + React explorer
```

Generated or heavy local outputs are intentionally ignored, including
`data/`, `decoder_runs/`, `frontend/public/data/`, `frontend/dist/`, and local
Python/frontend caches.

## Requirements

- Python 3.12 or newer
- `uv`
- Node.js and npm

Python dependencies are declared in `pyproject.toml` and locked in `uv.lock`.
Frontend dependencies are declared in `frontend/package.json`.

## Python Setup

Sync the local Python environment:

```bash
uv sync
```

Print a quick MC_Maze session summary:

```bash
uv run python mc_maze.py --variant standard --split train --bin-width-ms 5 --skip-download
```

If the dataset is not present locally, omit `--skip-download` to download the
standard MC_Maze variant from DANDI:

```bash
uv run python mc_maze.py --variant standard --split train --bin-width-ms 5
```

By default, the standard dataset is expected under:

```text
data/mc_maze/000128/sub-Jenkins/
```

with the train and test NWB files:

```text
sub-Jenkins_ses-full_desc-train_behavior+ecephys.nwb
sub-Jenkins_ses-full_desc-test_ecephys.nwb
```

## Loading Data In Python

```python
from mc_maze import load_session

session = load_session("data/mc_maze/000128", split="train", bin_width_ms=20)
print(session.summary())

spikes, trials, offsets = session.make_trial_tensor(
    "spikes",
    align_field="move_onset_time",
    window_ms=(-250, 450),
)

cursor_pos, _, _ = session.make_trial_tensor(
    "cursor_pos",
    align_field="move_onset_time",
    window_ms=(-250, 450),
)
```

## Decoder Workflow

The decoder scaffold standardizes data preparation, model execution, metrics,
and export artifacts.

Core files:

- `decoders/base.py`: `DecoderBatch`, `DecoderTaskConfig`, and
  `TrajectoryDecoder`.
- `decoder_tasks.py`: train/tuning/report/test batch construction.
- `decoder_metrics.py`: RMSE, R2, endpoint, per-trial, and per-condition metrics.
- `decoder_runner.py`: decoder loading, training, prediction, and artifact export.
- `decoders/template.py`: copyable starting point for a custom decoder.

Run a simple baseline:

```bash
uv run python decoder_runner.py --decoder condition-mean
```

Run other built-in decoders:

```bash
uv run python decoder_runner.py --decoder population-vector
uv run python decoder_runner.py --decoder kalman
uv run python decoder_runner.py --decoder gru
```

Pass decoder-specific settings inline:

```bash
uv run python decoder_runner.py --decoder gru --decoder-config-json '{"n_epochs": 50, "hidden_size": 128, "batch_size": 64}'
```

Or point the runner at a custom decoder class:

```bash
uv run python decoder_runner.py --decoder my_decoder.module:MyDecoder
```

Each run writes a timestamped directory under `decoder_runs/` containing:

- `config.json`
- `metrics.json`
- `summary.json`
- `predictions_val.npz`
- `predictions_report.npz`
- `predictions_test.npz`

The default supervised split layout is:

- `train`: 80% of source `train` trials for fitting.
- `tuning`: 20% of source `train` trials for early stopping or model selection.
- `report`: source `val` trials for reported labeled metrics.
- `test`: unlabeled eval-session trials for prediction export.

## Frontend Explorer

Install frontend dependencies:

```bash
cd frontend
npm install
```

Build the browser payloads from local NWB files and decoder summaries:

```bash
uv run python export_mc_maze_frontend_data.py
```

The same export can be run from the frontend workspace:

```bash
cd frontend
npm run refresh-data
```

Start the local explorer:

```bash
cd frontend
npm run dev
```

Build a production bundle:

```bash
cd frontend
npm run build
```

The explorer includes:

- A trial browser with split and version filters.
- Maze geometry and movement-scrubbed trajectory playback.
- Aligned hand-speed and population-rate plots.
- Condition-averaged reach and neural manifold views.
- Unit summaries for movement-modulated example neurons.
- Decoder run comparison using exported `summary.json` files.

## Notebook And Documentation

An executed exploration notebook lives at:

```text
notebooks/mc_maze_dataset_tour.ipynb
```

It covers task structure, condition-averaged trajectories, movement-aligned
activity, example rasters, tuning curves, and low-dimensional population views.

Additional dataset notes are in:

```text
docs/mc_maze_data_guide.md
```

## Notes

This repository does not vendor the raw MC_Maze NWB files or generated decoder
runs. Rebuild those local artifacts with the commands above after cloning.
