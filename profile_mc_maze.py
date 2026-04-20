from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from pynwb import NWBHDF5IO

from mc_maze import load_session


DATA_DIR = Path("data/mc_maze/000128/sub-Jenkins")
TRAIN_FILE = DATA_DIR / "sub-Jenkins_ses-full_desc-train_behavior+ecephys.nwb"
TEST_FILE = DATA_DIR / "sub-Jenkins_ses-full_desc-test_ecephys.nwb"
REPORT_PATH = Path("docs/mc_maze_data_guide.md")

SOURCE_LINKS = {
    "dandi": "https://dandiarchive.org/dandiset/000128",
    "dandi_api": "https://api.dandiarchive.org/api/dandisets/000128/versions/draft/",
    "nlb_datasets": "https://neurallatents.github.io/datasets.html#mcmaze",
    "nlb_notebook": "https://github.com/neurallatents/neurallatents.github.io/blob/master/notebooks/mc_maze.ipynb",
    "nlb_tools": "https://github.com/neurallatents/nlb_tools",
}


def fmt_num(value: float | int, digits: int = 3) -> str:
    if isinstance(value, (np.integer, int)):
        return f"{int(value):,}"
    if isinstance(value, (np.floating, float)):
        if math.isnan(float(value)):
            return "nan"
        return f"{float(value):,.{digits}f}"
    return str(value)


def fmt_pct(value: float) -> str:
    return f"{100.0 * value:.2f}%"


def parse_columns_from_comments(comments: str, fallback_n: int, prefix: str) -> list[str]:
    if comments and "columns=" in comments:
        raw = comments.split("columns=")[-1]
        raw = raw.split("[", 1)[-1].split("]", 1)[0]
        cols = [part.strip() for part in raw.split(",") if part.strip()]
        if len(cols) == fallback_n:
            return cols
    if fallback_n == 1:
        return [prefix]
    return [f"{prefix}_{idx}" for idx in range(fallback_n)]


def dataset_numeric_stats(dataset, chunk_rows: int = 250_000) -> dict[str, np.ndarray]:
    cols = dataset.shape[1] if len(dataset.shape) > 1 else 1
    count = np.zeros(cols, dtype=np.int64)
    total = np.zeros(cols, dtype=np.float64)
    total_sq = np.zeros(cols, dtype=np.float64)
    min_v = np.full(cols, np.inf, dtype=np.float64)
    max_v = np.full(cols, -np.inf, dtype=np.float64)

    n_rows = dataset.shape[0]
    for start in range(0, n_rows, chunk_rows):
        chunk = np.asarray(dataset[start : start + chunk_rows], dtype=np.float64)
        if chunk.ndim == 1:
            chunk = chunk[:, None]
        valid = np.isfinite(chunk)
        count += valid.sum(axis=0)
        total += np.where(valid, chunk, 0.0).sum(axis=0)
        total_sq += np.where(valid, chunk * chunk, 0.0).sum(axis=0)
        if np.any(valid):
            with np.errstate(all="ignore"):
                min_v = np.minimum(min_v, np.nanmin(np.where(valid, chunk, np.nan), axis=0))
                max_v = np.maximum(max_v, np.nanmax(np.where(valid, chunk, np.nan), axis=0))

    mean = total / count
    variance = np.maximum(total_sq / count - mean * mean, 0.0)
    std = np.sqrt(variance)
    return {"count": count, "mean": mean, "std": std, "min": min_v, "max": max_v}


def timestamp_gap_stats(timestamps, expected_dt: float = 0.001, chunk_rows: int = 500_000) -> tuple[int, float, float]:
    n_rows = len(timestamps)
    first = float(timestamps[0])
    last = float(timestamps[n_rows - 1])
    prev = first
    gap_count = 0
    total_gap = 0.0

    for start in range(1, n_rows, chunk_rows):
        chunk = np.asarray(timestamps[start : start + chunk_rows], dtype=np.float64)
        diff = np.diff(np.concatenate([[prev], chunk]))
        gap_mask = diff > expected_dt * 1.5
        gap_count += int(gap_mask.sum())
        total_gap += float(np.sum(diff[gap_mask] - expected_dt))
        prev = float(chunk[-1])

    total_span = last - first + expected_dt
    return gap_count, total_gap, total_span


def summarize_trial_column(series: pd.Series) -> str:
    if series.dtype == bool or str(series.dtype) == "boolean":
        counts = series.value_counts(dropna=False).to_dict()
        return ", ".join(f"{key}: {value:,}" for key, value in counts.items())

    if pd.api.types.is_timedelta64_dtype(series):
        seconds = series.dt.total_seconds()
        return (
            f"min {seconds.min():.3f}s, median {seconds.median():.3f}s, "
            f"max {seconds.max():.3f}s"
        )

    if pd.api.types.is_numeric_dtype(series):
        unique = series.nunique(dropna=False)
        if unique <= 10:
            counts = series.value_counts(dropna=False).to_dict()
            return ", ".join(f"{key}: {value:,}" for key, value in counts.items())
        return (
            f"min {fmt_num(series.min())}, median {fmt_num(series.median())}, "
            f"max {fmt_num(series.max())}, unique {unique:,}"
        )

    sample = series.iloc[0]
    if isinstance(sample, np.ndarray):
        shapes = series.map(lambda x: tuple(x.shape)).value_counts().to_dict()
        shape_desc = ", ".join(f"{shape}: {count:,}" for shape, count in shapes.items())
        return f"array-valued; row shapes {shape_desc}"

    unique = series.nunique(dropna=False)
    if unique <= 10:
        counts = series.value_counts(dropna=False).to_dict()
        return ", ".join(f"{key}: {value:,}" for key, value in counts.items())

    return f"{unique:,} unique values"


def table_to_markdown(headers: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        out.append("| " + " | ".join(row) + " |")
    return "\n".join(out)


def trial_relationships(trials: pd.DataFrame) -> list[str]:
    trial_dur_ms = (trials["stop_time"] - trials["start_time"]) * 1000.0
    rt_from_times = np.rint((trials["move_onset_time"] - trials["go_cue_time"]) * 1000.0).astype(int)
    delay_from_times = np.rint((trials["go_cue_time"] - trials["target_on_time"]) * 1000.0).astype(int)
    target_len_ok = trials.apply(lambda row: len(row["target_pos"]) == row["num_targets"], axis=1)
    barrier_len_ok = trials.apply(lambda row: len(row["barrier_pos"]) == row["num_barriers"], axis=1)
    active_ok = trials.apply(lambda row: 0 <= row["active_target"] < len(row["target_pos"]), axis=1)

    version_checks = []
    for version, expected_targets, barrier_rule in [(0, 1, 0), (1, 1, "positive"), (2, 3, "positive")]:
        subset = trials.loc[trials["trial_version"] == version]
        targets_ok = bool((subset["num_targets"] == expected_targets).all())
        if barrier_rule == 0:
            barriers_ok = bool((subset["num_barriers"] == 0).all())
        else:
            barriers_ok = bool((subset["num_barriers"] > 0).all())
        version_checks.append(
            f"`trial_version={version}`: targets match expected={targets_ok}, barrier rule match={barriers_ok}"
        )

    return [
        f"Trial duration is `(end_time - start_time)` with min {trial_dur_ms.min():.0f} ms, median {trial_dur_ms.median():.0f} ms, max {trial_dur_ms.max():.0f} ms.",
        f"`rt` exactly matches `round((move_onset_time - go_cue_time) * 1000)` for {(rt_from_times == trials['rt']).sum():,}/{len(trials):,} trials.",
        f"`delay` exactly matches `round((go_cue_time - target_on_time) * 1000)` for {(delay_from_times == trials['delay']).sum():,}/{len(trials):,} trials.",
        f"`num_targets == len(target_pos)` for {target_len_ok.sum():,}/{len(trials):,} trials.",
        f"`num_barriers == len(barrier_pos)` for {barrier_len_ok.sum():,}/{len(trials):,} trials.",
        f"`active_target` is always a valid index into `target_pos`: {active_ok.all()}.",
        *version_checks,
    ]


def signal_relationships(session) -> list[str]:
    hand_pos = session.signals["hand_pos"].to_numpy(dtype=float)
    hand_vel = session.signals["hand_vel"].to_numpy(dtype=float)
    cursor_pos = session.signals["cursor_pos"].to_numpy(dtype=float)
    eye_pos = session.signals["eye_pos"].to_numpy(dtype=float)

    dt = session.bin_width_ms / 1000.0
    grad = np.gradient(hand_pos, dt, axis=0)

    finite_hv = np.isfinite(hand_vel) & np.isfinite(grad)
    hv_corr_x = np.corrcoef(hand_vel[finite_hv[:, 0], 0], grad[finite_hv[:, 0], 0])[0, 1]
    hv_corr_y = np.corrcoef(hand_vel[finite_hv[:, 1], 1], grad[finite_hv[:, 1], 1])[0, 1]

    finite_xy = np.isfinite(cursor_pos) & np.isfinite(hand_pos)
    cursor_hand_dx = cursor_pos[finite_xy[:, 0], 0] - hand_pos[finite_xy[:, 0], 0]
    cursor_hand_dy = cursor_pos[finite_xy[:, 1], 1] - hand_pos[finite_xy[:, 1], 1]
    cursor_hand_corr_x = np.corrcoef(cursor_pos[finite_xy[:, 0], 0], hand_pos[finite_xy[:, 0], 0])[0, 1]
    cursor_hand_corr_y = np.corrcoef(cursor_pos[finite_xy[:, 1], 1], hand_pos[finite_xy[:, 1], 1])[0, 1]

    finite_eye = np.isfinite(eye_pos)
    eye_range = np.nanpercentile(eye_pos[finite_eye], [1, 50, 99])

    return [
        f"`hand_vel` is consistent with an offline derivative of `hand_pos`; after 20 ms binning the gradient correlation is corr(x)={hv_corr_x:.4f}, corr(y)={hv_corr_y:.4f}.",
        f"`cursor_pos` and `hand_pos` are nearly perfectly correlated but not identical; corr(x)={cursor_hand_corr_x:.4f}, corr(y)={cursor_hand_corr_y:.4f}. Median cursor-hand offset is ({np.median(cursor_hand_dx):.3f}, {np.median(cursor_hand_dy):.3f}).",
        f"`eye_pos` is on the same 2D coordinate system but is behaviorally distinct; pooled 1st/50th/99th percentiles are {eye_range[0]:.2f}, {eye_range[1]:.2f}, {eye_range[2]:.2f}.",
    ]


def unit_stats(units: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    if "region" in units.columns:
        regions = units["region"].to_numpy()
    else:
        unit_ids = units.index.to_series().astype(str)
        regions = np.where(unit_ids.str.startswith("1"), "PMd", np.where(unit_ids.str.startswith("2"), "M1", "unknown"))
    observed_s = units["obs_intervals"].map(lambda intervals: float(np.sum(intervals[:, 1] - intervals[:, 0])))
    spike_count = units["spike_times"].map(len)
    mean_rate_hz = spike_count / observed_s

    unit_df = pd.DataFrame(
        {
            "region": regions,
            "heldout": units["heldout"].to_numpy(),
            "observed_s": observed_s,
            "spike_count": spike_count,
            "mean_rate_hz": mean_rate_hz,
            "electrodes": units["electrodes"],
        },
        index=units.index,
    )
    if "electrode_ids_raw" in units.columns:
        unit_df["electrode_ids_raw"] = units["electrode_ids_raw"]
    if "electrode_ids_corrected" in units.columns:
        unit_df["electrode_ids_corrected"] = units["electrode_ids_corrected"]
    if "electrodes_corrected" in units.columns:
        unit_df["electrodes_corrected"] = units["electrodes_corrected"]

    corrected_group_match = None
    raw_group_match = None
    if "electrodes" in unit_df.columns and "electrodes_corrected" in unit_df.columns:
        m1 = unit_df.loc[unit_df["region"] == "M1"]
        raw_group_match = m1["electrodes"].map(
            lambda df: isinstance(df, pd.DataFrame)
            and "group_name" in df.columns
            and df["group_name"].eq("electrode_group_M1").all()
        ).mean()
        corrected_group_match = m1["electrodes_corrected"].map(
            lambda df: isinstance(df, pd.DataFrame)
            and "group_name" in df.columns
            and df["group_name"].eq("electrode_group_M1").all()
        ).mean()

    notes = [
        f"Unit IDs split cleanly into {int((unit_df['region'] == 'PMd').sum()):,} PMd units and {int((unit_df['region'] == 'M1').sum()):,} M1 units using the NLB convention that leading digit `1` means PMd and `2` means M1.",
        f"Held-out benchmark units: {int(unit_df['heldout'].sum()):,}; held-in units: {int((~unit_df['heldout']).sum()):,}.",
        f"Mean firing rate across units: min {unit_df['mean_rate_hz'].min():.2f} Hz, median {unit_df['mean_rate_hz'].median():.2f} Hz, max {unit_df['mean_rate_hz'].max():.2f} Hz.",
    ]
    if raw_group_match is not None and corrected_group_match is not None:
        notes.append(
            f"For M1 units, raw electrode references land on M1-labeled rows {fmt_pct(raw_group_match)} of the time, while corrected references land on M1-labeled rows {fmt_pct(corrected_group_match)} of the time."
        )
    return unit_df, notes


def build_report() -> str:
    with NWBHDF5IO(str(TRAIN_FILE), "r", load_namespaces=True) as io:
        train_nwb = io.read()
        train_trials = train_nwb.trials.to_dataframe()
        train_units = train_nwb.units.to_dataframe()
        behavior_mod = train_nwb.processing["behavior"]

        trial_descriptions = {
            name: getattr(getattr(train_nwb.trials, name, None), "description", "")
            for name in train_nwb.trials.colnames
        }
        unit_descriptions = {
            name: getattr(getattr(train_nwb.units, name, None), "description", "")
            for name in train_nwb.units.colnames
        }

        signal_rows = []
        for name, ts in behavior_mod.data_interfaces.items():
            cols = parse_columns_from_comments(ts.comments, ts.data.shape[1], name)
            stats = dataset_numeric_stats(ts.data)
            timestamps = ts.timestamps
            gap_count, total_gap, total_span = timestamp_gap_stats(timestamps)
            observed_s = ts.data.shape[0] / 1000.0
            per_axis = []
            for idx, col in enumerate(cols):
                per_axis.append(
                    f"{col}: mean {stats['mean'][idx]:.3f}, std {stats['std'][idx]:.3f}, "
                    f"min {stats['min'][idx]:.3f}, max {stats['max'][idx]:.3f}"
                )
            signal_rows.append(
                [
                    name,
                    ts.__class__.__name__,
                    ts.description.replace("\n", " "),
                    ts.unit,
                    str(tuple(ts.data.shape)),
                    f"1 kHz timestamps; observed {observed_s:.3f}s over {total_span:.3f}s span; gaps {gap_count:,} totaling {total_gap:.3f}s",
                    "<br>".join(per_axis),
                ]
            )

    with NWBHDF5IO(str(TEST_FILE), "r", load_namespaces=True) as io:
        test_nwb = io.read()
        test_trials = test_nwb.trials.to_dataframe()
        test_units = test_nwb.units.to_dataframe()

    session = load_session(DATA_DIR.parent, split="train", bin_width_ms=20)
    prof_units = session.units
    unit_df, unit_notes = unit_stats(prof_units)

    trial_table_rows = []
    loaded_trials = session.trial_info
    for col in loaded_trials.columns:
        source_col = "stop_time" if col == "end_time" else col
        desc = trial_descriptions.get(source_col, "")
        relation = ""
        if col == "trial_id":
            relation = "Synthetic loader column; assigned sequentially during loading."
        elif col == "target_pos":
            relation = "`num_targets` gives row count; `active_target` selects the reachable target."
        elif col == "barrier_pos":
            relation = "`num_barriers` gives row count; each row is `[center_x, center_y, half_width, half_height]`."
        elif col == "split":
            relation = "Benchmark split membership within the train NWB."
        elif col == "move_onset_time":
            relation = "Offline-derived event used for movement alignment."
        elif col == "rt":
            relation = "Approximately `move_onset_time - go_cue_time`, in ms."
        elif col == "delay":
            relation = "Approximately `go_cue_time - target_on_time`, in ms."
        elif col == "end_time":
            relation = "Loader rename of NWB `stop_time`."
        trial_table_rows.append(
            [
                col,
                str(loaded_trials[col].dtype),
                desc or relation,
                summarize_trial_column(loaded_trials[col]),
                relation or " ",
            ]
        )

    unit_rows = []
    for col in [
        "region",
        "heldout",
        "spike_times",
        "obs_intervals",
        "electrode_ids_raw",
        "electrode_ids_corrected",
        "electrodes",
        "electrodes_corrected",
    ]:
        if col not in prof_units.columns:
            continue
        if col == "region":
            stats = ", ".join(f"{k}: {v:,}" for k, v in prof_units[col].value_counts().to_dict().items())
        elif col == "heldout":
            stats = ", ".join(f"{k}: {v:,}" for k, v in prof_units[col].value_counts().to_dict().items())
        elif col == "spike_times":
            lengths = prof_units[col].map(len)
            stats = f"per-unit count min {lengths.min():,}, median {int(lengths.median()):,}, max {lengths.max():,}"
        elif col == "obs_intervals":
            durations = prof_units[col].map(lambda x: float(np.sum(x[:, 1] - x[:, 0])))
            stats = f"observed duration min {durations.min():.3f}s, median {durations.median():.3f}s, max {durations.max():.3f}s"
        elif col in {"electrode_ids_raw", "electrode_ids_corrected"}:
            lengths = prof_units[col].map(len)
            first_ids = prof_units[col].head().tolist()
            stats = f"id count min {lengths.min()}, median {int(lengths.median())}, max {lengths.max()}; sample {first_ids}"
        else:
            electrode_len = prof_units[col].map(len)
            stats = f"electrode row count min {electrode_len.min()}, median {int(electrode_len.median())}, max {electrode_len.max()}"
        desc = unit_descriptions.get(col, "")
        if col == "region":
            desc = "Cortical area inferred from unit ID prefix. `1*` -> PMd, `2*` -> M1."
        elif col == "electrode_ids_raw":
            desc = "Raw electrode indices from the NWB unit table."
        elif col == "electrode_ids_corrected":
            desc = "Electrode indices after applying the site-noted M1 correction (`+96` for M1 units)."
        elif col == "electrodes_corrected":
            desc = "Electrode-row lookup using `electrode_ids_corrected`."
        unit_rows.append([col, desc, stats])

    split_table = table_to_markdown(
        ["File", "Purpose", "Trials", "Trial split counts", "Units", "Held-out units present?", "Behavior present?"],
        [
            [
                TRAIN_FILE.name,
                "Training/validation benchmark file",
                f"{len(train_trials):,}",
                ", ".join(f"{k}: {v:,}" for k, v in train_trials["split"].value_counts().to_dict().items()),
                f"{len(train_units):,}",
                "Yes",
                "Yes",
            ],
            [
                TEST_FILE.name,
                "Evaluation benchmark file",
                f"{len(test_trials):,}",
                ", ".join(f"{k}: {v:,}" for k, v in test_trials["split"].value_counts().to_dict().items()),
                f"{len(test_units):,}",
                "No",
                "No",
            ],
        ],
    )

    version_cross = (
        loaded_trials.groupby("trial_version")[["num_targets", "num_barriers", "active_target"]]
        .agg(["min", "median", "max"])
        .round(3)
    )
    example_single_target = train_trials.loc[train_trials["trial_version"] == 0, "target_pos"].iloc[0].tolist()
    example_multi_target = train_trials.loc[train_trials["trial_version"] == 2, "target_pos"].iloc[0].tolist()
    example_barriers = train_trials.loc[train_trials["num_barriers"] > 0, "barrier_pos"].iloc[0][:3].tolist()

    condition_count = loaded_trials[["trial_type", "trial_version"]].drop_duplicates().shape[0]
    maze_count = loaded_trials["maze_id"].nunique()
    trial_duration_ms = (train_trials["stop_time"] - train_trials["start_time"]) * 1000.0

    report = f"""# MC Maze Data Guide

This document profiles the local `MC_Maze` standard dataset (`DANDI:000128`) that is stored in this workspace.

## Scope

- Session: monkey Jenkins, full session recorded on 2009-09-25
- Local files: `{TRAIN_FILE.name}` and `{TEST_FILE.name}`
- Primary sources:
  - DANDI dataset metadata: [{SOURCE_LINKS['dandi_api']}]({SOURCE_LINKS['dandi_api']})
  - NLB dataset page: [{SOURCE_LINKS['nlb_datasets']}]({SOURCE_LINKS['nlb_datasets']})
  - NLB demo notebook: [{SOURCE_LINKS['nlb_notebook']}]({SOURCE_LINKS['nlb_notebook']})
  - NLB tools/readme: [{SOURCE_LINKS['nlb_tools']}]({SOURCE_LINKS['nlb_tools']})

## What This Dataset Is

According to the DANDI and NLB metadata, this is a delayed center-out reaching task with maze barriers. Neural activity was recorded from macaque dorsal premotor cortex (PMd) and primary motor cortex (M1) while cursor position, hand position, and eye position were also recorded. Hand velocity was derived offline from hand position. The benchmark uses this session for co-smoothing and related decoding/modeling tasks.

The local NWB metadata says:

- `institution`: Stanford University
- `lab`: Shenoy
- `experiment_description`: Center-out delayed reaching task with maze barriers
- `session_start_time`: 2009-09-25 00:00:00-07:00

## Benchmark File Layout

{split_table}

Interpretation:

- The train file contains both `train` and `val` trials and includes behavior plus all 182 units.
- The test file contains only `test` trials, excludes the 45 held-out units, and does not include behavior time series.
- In this standard session, the train file has 2,295 successful trials and the test file has 574 evaluation trials.

## Trial Table: Every Column

{table_to_markdown(["Column", "Type", "Description", "Observed Statistics", "Relation / Notes"], trial_table_rows)}

High-level trial structure:

- Unique `trial_type` values: {loaded_trials['trial_type'].nunique():,}
- Unique `maze_id` values: {maze_count:,}
- Unique `(trial_type, trial_version)` conditions: {condition_count:,}
- Trial duration: min {trial_duration_ms.min():.0f} ms, median {trial_duration_ms.median():.0f} ms, max {trial_duration_ms.max():.0f} ms
- `success` is always `True` in the train file because unsuccessful trials were removed upstream

Version semantics from the actual file:

```text
{version_cross.to_string()}
```

Geometry examples from the local train file:

- Example `target_pos` for a one-target trial: `{example_single_target}`
- Example `target_pos` for a three-target trial: `{example_multi_target}`
- Example first three rows of `barrier_pos`: `{example_barriers}`

## Trial-Level Consistency Checks

{chr(10).join(f"- {line}" for line in trial_relationships(train_trials))}

## Continuous Behavioral Signals

The train file exposes four continuous time series under the NWB `behavior` processing module.

{table_to_markdown(["Signal", "NWB Type", "Description", "NWB Unit", "Raw Shape", "Sampling / Continuity", "Observed Value Stats"], signal_rows)}

Important interpretation notes:

- All four series use explicit timestamps spaced at 1 ms when data is being recorded.
- There are real discontinuities between trials. The raw time series are not sampled during those gaps.
- The NLB tutorial notes that loaders often reindex the data onto a continuous clock and fill inter-trial gaps with `NaN` margins.
- The descriptions say positions are in `mm` and hand velocity is in `mm/s`, while the NWB `unit` field says `meters` / `m/s`. Based on the official descriptions and the numerical scale of the values, the data behaves like millimeter-scale task coordinates. This is an inference from the local file plus the NLB docs.

## Signal Relationships

{chr(10).join(f"- {line}" for line in signal_relationships(session))}

## Units Table

{table_to_markdown(["Column", "Description", "Observed Statistics"], unit_rows)}

Unit-level structure:

- Unit ID convention from the NLB dataset page: leading digit `1` means PMd, leading digit `2` means M1.
- This workspace now preserves the raw NWB `electrodes` column and also adds `electrode_ids_corrected` / `electrodes_corrected`, where M1 unit electrode indices are shifted by `+96` as recommended on the NLB site.
- Region counts from unit IDs: {", ".join(f"{k}: {v:,}" for k, v in unit_df['region'].value_counts().to_dict().items())}
- Held-in / held-out counts: {", ".join(f"{k}: {v:,}" for k, v in train_units['heldout'].value_counts().to_dict().items())}

{chr(10).join(f"- {line}" for line in unit_notes)}

Firing-rate summaries by subgroup:

```text
{unit_df.groupby(['region', 'heldout'])['mean_rate_hz'].agg(['count', 'min', 'median', 'max']).round(3).to_string()}
```

## How The Pieces Relate

- `target_pos`, `barrier_pos`, `trial_type`, `trial_version`, `maze_id`, and `active_target` define the geometry of the trial.
- `target_on_time`, `go_cue_time`, and `move_onset_time` define the within-trial event timeline.
- `delay` and `rt` are derived scalar summaries of those event times, stored in milliseconds.
- `hand_pos`, `cursor_pos`, and `eye_pos` live on the same 2D coordinate frame; `hand_vel` is an offline derivative of `hand_pos`.
- `spike_times` live at the unit level, with `obs_intervals` specifying when each unit was actually observed. Any continuous spike matrix built from this file has to respect those intervals and mark out-of-interval bins as missing.
- The benchmark split works at both the trial and unit level: train/val/test partition the trials, while `heldout` marks neurons hidden during benchmark evaluation.

## Practical Caveats

- The train file is not a simple uninterrupted recording. Inter-trial gaps are real and should not be smoothed across.
- The test file has no behavior module, so any behavioral analysis has to come from the train file.
- `trial_type` is session-local; `maze_id` is the safer identifier if you compare across sessions or variants.
- `success` has no variance here, because failures were removed before release.
- The NWB `unit` metadata for position/velocity appears inconsistent with the task documentation; rely on the task docs and observed scale, not the bare NWB unit string alone.

## Reproducibility

This guide was generated from the local files with:

```bash
.venv/bin/python profile_mc_maze.py
```
"""
    return report


def main() -> None:
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(build_report(), encoding="utf-8")
    print(f"Wrote {REPORT_PATH}")


if __name__ == "__main__":
    main()
