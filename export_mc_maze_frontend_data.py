from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from mc_maze import load_session


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data/mc_maze/000128"
DEFAULT_OUTPUT = PROJECT_ROOT / "frontend/public/data/mc_maze_explorer.json"
DEFAULT_DECODER_RUNS_ROOT = PROJECT_ROOT / "decoder_runs"
DEFAULT_DECODER_OUTPUT = PROJECT_ROOT / "frontend/public/data/decoder_runs.json"


def timedelta_ms(value: object) -> int | None:
    if pd.isna(value):
        return None
    return int(round(pd.to_timedelta(value).total_seconds() * 1000.0))


def sanitize_number(value: float | int | np.number | None, digits: int = 3) -> float | int | None:
    if value is None:
        return None
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        if not np.isfinite(value):
            return None
        return round(float(value), digits)
    return value  # type: ignore[return-value]


def sanitize_vector(values: np.ndarray, digits: int = 3) -> list[float | None]:
    return [sanitize_number(value, digits=digits) for value in values.tolist()]


def sanitize_pairs(values: np.ndarray, digits: int = 3) -> list[list[float | None]]:
    return [
        [sanitize_number(pair[0], digits=digits), sanitize_number(pair[1], digits=digits)]
        for pair in values.tolist()
    ]


def histogram(values: np.ndarray, bins: int) -> dict[str, list[float | int]]:
    counts, edges = np.histogram(values, bins=bins)
    centers = (edges[:-1] + edges[1:]) / 2.0
    return {
        "centers": [round(float(value), 3) for value in centers],
        "counts": counts.astype(int).tolist(),
    }


def unit_rate_hz(spike_frame: pd.DataFrame, bin_width_ms: int) -> np.ndarray:
    spike_arr = spike_frame.to_numpy(dtype=np.float32)
    valid_bins = np.sum(~np.isnan(spike_arr), axis=0)
    spike_counts = np.nansum(spike_arr, axis=0)
    valid_seconds = valid_bins * (bin_width_ms / 1000.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        rates = spike_counts / valid_seconds
    return rates.astype(np.float32)


def build_decoder_payload(runs_root: Path) -> dict[str, Any]:
    summaries = []
    if runs_root.exists():
        for summary_path in sorted(runs_root.glob("*/summary.json")):
            try:
                with summary_path.open("r", encoding="utf-8") as handle:
                    summaries.append(json.load(handle))
            except (json.JSONDecodeError, OSError):
                continue

    def sort_key(summary: dict[str, Any]) -> tuple[float, float, float]:
        step_r2 = summary.get("metrics", {}).get("stepR2")
        sort_step_r2 = (
            -float(step_r2)
            if isinstance(step_r2, (int, float)) and np.isfinite(step_r2)
            else float("inf")
        )
        rmse = summary.get("metrics", {}).get("rmse")
        sort_rmse = (
            float(rmse) if isinstance(rmse, (int, float)) and np.isfinite(rmse) else float("inf")
        )
        created_at = pd.to_datetime(summary.get("createdAt"), utc=True, errors="coerce")
        created_at_sort = -created_at.timestamp() if not pd.isna(created_at) else float("inf")
        return (sort_step_r2, sort_rmse, created_at_sort)

    return {
        "generatedAt": pd.Timestamp.now("UTC").isoformat(),
        "runs": sorted(summaries, key=sort_key),
    }


def build_payload(data_root: Path, bin_width_ms: int) -> dict[str, Any]:
    session = load_session(data_root, split="train", bin_width_ms=bin_width_ms)
    trial_info = session.trial_info.copy()

    target_xy = np.vstack(
        [row["target_pos"][int(row["active_target"])] for _, row in trial_info.iterrows()]
    )
    trial_info["target_x"] = target_xy[:, 0]
    trial_info["target_y"] = target_xy[:, 1]
    trial_info["reach_angle"] = np.arctan2(trial_info["target_y"], trial_info["target_x"])
    trial_info["condition"] = trial_info.apply(
        lambda row: f"type {int(row['trial_type']):02d} | v{int(row['trial_version'])}",
        axis=1,
    )

    spikes, aligned_trials, spike_offsets = session.make_trial_tensor(
        "spikes", align_field="move_onset_time", window_ms=(-300, 500)
    )
    cursor_pos, _, trajectory_offsets = session.make_trial_tensor(
        "cursor_pos", align_field="move_onset_time", window_ms=(-300, 700)
    )
    hand_vel, _, _ = session.make_trial_tensor(
        "hand_vel", align_field="move_onset_time", window_ms=(-300, 500)
    )

    trial_lookup = trial_info.set_index("trial_id")
    speed = np.linalg.norm(hand_vel, axis=2)
    population_rate = np.nanmean(spikes, axis=2) / (bin_width_ms / 1000.0)

    unit_regions = session.units["region"].to_numpy()
    m1_mask = unit_regions == "M1"
    pmd_mask = unit_regions == "PMd"
    mean_rate_hz = unit_rate_hz(session.spikes, bin_width_ms=bin_width_ms)
    movement_modulation_hz = (
        np.nanmean(spikes[:, spike_offsets >= 0, :], axis=(0, 1))
        - np.nanmean(spikes[:, spike_offsets < 0, :], axis=(0, 1))
    ) / (bin_width_ms / 1000.0)

    condition_counts = trial_info["condition"].value_counts()
    top_conditions = condition_counts.head(8).index.tolist()
    selected_unit_indices = np.argsort(movement_modulation_hz)[-6:][::-1]

    mean_speed = np.nanmean(speed, axis=0)
    mean_population_rate = np.nanmean(population_rate, axis=0)
    mean_m1_rate = np.nanmean(spikes[:, :, m1_mask], axis=(0, 2)) / (bin_width_ms / 1000.0)
    mean_pmd_rate = np.nanmean(spikes[:, :, pmd_mask], axis=(0, 2)) / (bin_width_ms / 1000.0)

    condition_meta = (
        trial_info.groupby("condition")[["target_x", "target_y", "reach_angle"]].first()
    )
    condition_summaries: list[dict[str, Any]] = []
    selected_conditions = top_conditions[:4]

    for condition in top_conditions:
        mask = aligned_trials["trial_id"].map(trial_lookup["condition"]).eq(condition).to_numpy()
        condition_summaries.append(
            {
                "id": condition,
                "count": int(mask.sum()),
                "target": [
                    sanitize_number(condition_meta.loc[condition, "target_x"], digits=2),
                    sanitize_number(condition_meta.loc[condition, "target_y"], digits=2),
                ],
                "reachAngle": sanitize_number(condition_meta.loc[condition, "reach_angle"], digits=4),
                "meanTrajectory": sanitize_pairs(np.nanmean(cursor_pos[mask], axis=0), digits=2),
                "meanSpeed": sanitize_vector(np.nanmean(speed[mask], axis=0), digits=2),
                "meanPopulationRate": sanitize_vector(
                    np.nanmean(population_rate[mask], axis=0), digits=2
                ),
            }
        )

    condition_means = []
    trajectory_labels = []
    for condition in top_conditions:
        mask = aligned_trials["trial_id"].map(trial_lookup["condition"]).eq(condition).to_numpy()
        if int(mask.sum()) < 5:
            continue
        condition_means.append(np.nanmean(spikes[mask], axis=0))
        trajectory_labels.append(condition)

    stack = np.vstack(condition_means)
    feature_means = np.nanmean(stack, axis=0, keepdims=True)
    stack = np.where(np.isnan(stack), feature_means, stack)
    stack = stack - stack.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(stack, full_matrices=False)
    proj = stack @ vt[:3].T
    traj_len = condition_means[0].shape[0]
    neural_trajectories = proj.reshape(len(condition_means), traj_len, 3)

    trials_payload: list[dict[str, Any]] = []
    aligned_trial_ids = aligned_trials["trial_id"].astype(int).tolist()
    for trial_idx, trial_id in enumerate(aligned_trial_ids):
        row = trial_lookup.loc[trial_id]
        trials_payload.append(
            {
                "trialId": int(trial_id),
                "split": str(row["split"]),
                "condition": str(row["condition"]),
                "trialType": int(row["trial_type"]),
                "trialVersion": int(row["trial_version"]),
                "mazeId": int(row["maze_id"]),
                "numTargets": int(row["num_targets"]),
                "numBarriers": int(row["num_barriers"]),
                "activeTarget": int(row["active_target"]),
                "target": [
                    sanitize_number(row["target_x"], digits=2),
                    sanitize_number(row["target_y"], digits=2),
                ],
                "reachAngle": sanitize_number(row["reach_angle"], digits=4),
                "delayMs": int(row["delay"]),
                "rtMs": int(row["rt"]),
                "timesMs": {
                    "start": timedelta_ms(row["start_time"]),
                    "targetOn": timedelta_ms(row["target_on_time"]),
                    "goCue": timedelta_ms(row["go_cue_time"]),
                    "moveOnset": timedelta_ms(row["move_onset_time"]),
                    "end": timedelta_ms(row["end_time"]),
                },
                "targets": [
                    [sanitize_number(point[0], digits=2), sanitize_number(point[1], digits=2)]
                    for point in np.asarray(row["target_pos"], dtype=float).tolist()
                ],
                "barriers": [
                    [
                        sanitize_number(barrier[0], digits=2),
                        sanitize_number(barrier[1], digits=2),
                        sanitize_number(barrier[2], digits=2),
                        sanitize_number(barrier[3], digits=2),
                    ]
                    for barrier in np.asarray(row["barrier_pos"], dtype=float).tolist()
                ],
                "trajectory": sanitize_pairs(cursor_pos[trial_idx], digits=2),
                "speed": sanitize_vector(speed[trial_idx], digits=2),
                "populationRate": sanitize_vector(population_rate[trial_idx], digits=2),
            }
        )

    units_payload = []
    for unit_idx, (unit_id, row) in enumerate(session.units.iterrows()):
        units_payload.append(
            {
                "unitId": str(unit_id),
                "region": str(row["region"]),
                "heldout": bool(row["heldout"]),
                "meanRateHz": sanitize_number(mean_rate_hz[unit_idx], digits=3),
                "movementModulationHz": sanitize_number(
                    movement_modulation_hz[unit_idx], digits=3
                ),
                "electrodeIds": [int(value) for value in row["electrode_ids_corrected"]],
            }
        )

    featured_units = []
    for unit_idx in selected_unit_indices.tolist():
        unit_id = str(session.spikes.columns[unit_idx])
        psth_by_condition = {}
        for condition in selected_conditions:
            mask = aligned_trials["trial_id"].map(trial_lookup["condition"]).eq(condition).to_numpy()
            psth = np.nanmean(spikes[mask, :, unit_idx], axis=0) / (bin_width_ms / 1000.0)
            psth_by_condition[condition] = sanitize_vector(psth, digits=2)

        featured_units.append(
            {
                "unitId": unit_id,
                "region": str(session.units.loc[int(unit_id), "region"]),
                "heldout": bool(session.units.loc[int(unit_id), "heldout"]),
                "meanRateHz": sanitize_number(mean_rate_hz[unit_idx], digits=3),
                "movementModulationHz": sanitize_number(
                    movement_modulation_hz[unit_idx], digits=3
                ),
                "psthByCondition": psth_by_condition,
            }
        )

    return {
        "meta": {
            "sessionName": "MC_Maze standard | Jenkins",
            "sourcePath": str(session.source_path),
            "binWidthMs": bin_width_ms,
            "durationS": sanitize_number(session.duration_s, digits=3),
            "trialCount": int(len(trial_info)),
            "unitCount": int(session.n_units),
            "signalFields": sorted(session.signals.keys()),
            "splitCounts": {
                str(key): int(value)
                for key, value in trial_info["split"].value_counts().sort_index().items()
            },
            "trialVersionCounts": {
                str(int(key)): int(value)
                for key, value in trial_info["trial_version"].value_counts().sort_index().items()
            },
            "regionCounts": {
                str(key): int(value)
                for key, value in session.units["region"].value_counts().sort_index().items()
            },
            "heldoutCounts": {
                str(bool(key)).lower(): int(value)
                for key, value in session.units["heldout"].value_counts().sort_index().items()
            },
            "topConditions": [
                {"id": condition, "count": int(condition_counts[condition])}
                for condition in top_conditions
            ],
            "caveats": [
                "Inter-trial gaps are real and should not be smoothed across.",
                "Behavioral signals exist only in the train file.",
                "Held-out units are present in the train file but excluded from benchmark test behavior.",
                "Position values behave like millimeter-scale task coordinates despite NWB unit metadata mismatches.",
            ],
        },
        "overview": {
            "reactionTimeHistogram": histogram(trial_info["rt"].to_numpy(dtype=float), bins=40),
            "delayHistogram": histogram(trial_info["delay"].to_numpy(dtype=float), bins=40),
            "firingRateHistogram": histogram(mean_rate_hz.astype(float), bins=28),
            "meanSpeed": sanitize_vector(mean_speed, digits=2),
            "meanPopulationRate": sanitize_vector(mean_population_rate, digits=2),
            "meanM1Rate": sanitize_vector(mean_m1_rate, digits=2),
            "meanPMdRate": sanitize_vector(mean_pmd_rate, digits=2),
            "spikeOffsetsMs": spike_offsets.astype(int).tolist(),
            "trajectoryOffsetsMs": trajectory_offsets.astype(int).tolist(),
        },
        "conditions": {
            "selectedConditionIds": selected_conditions,
            "summaries": condition_summaries,
            "neuralTrajectories": [
                {
                    "condition": label,
                    "points": [
                        [
                            sanitize_number(point[0], digits=3),
                            sanitize_number(point[1], digits=3),
                            sanitize_number(point[2], digits=3),
                        ]
                        for point in path.tolist()
                    ],
                }
                for label, path in zip(trajectory_labels, neural_trajectories, strict=False)
            ],
            "zeroIndex": int(np.argmin(np.abs(spike_offsets))),
        },
        "units": {
            "all": units_payload,
            "featured": featured_units,
        },
        "trials": trials_payload,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export MC Maze data for the Vite frontend.")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=DEFAULT_DATA_ROOT,
        help="Path to the local MC_Maze dataset root.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Where to write the frontend JSON payload.",
    )
    parser.add_argument(
        "--bin-width-ms",
        type=int,
        default=20,
        help="Temporal bin width used for exported summaries.",
    )
    parser.add_argument(
        "--decoder-runs-root",
        type=Path,
        default=DEFAULT_DECODER_RUNS_ROOT,
        help="Directory containing decoder run artifacts.",
    )
    parser.add_argument(
        "--decoder-output",
        type=Path,
        default=DEFAULT_DECODER_OUTPUT,
        help="Where to write the decoder comparison JSON payload.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = build_payload(args.data_root, args.bin_width_ms)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, separators=(",", ":"))
    print(f"Wrote {args.output}")

    decoder_payload = build_decoder_payload(args.decoder_runs_root)
    args.decoder_output.parent.mkdir(parents=True, exist_ok=True)
    with args.decoder_output.open("w", encoding="utf-8") as handle:
        json.dump(decoder_payload, handle, separators=(",", ":"))
    print(f"Wrote {args.decoder_output}")


if __name__ == "__main__":
    main()
