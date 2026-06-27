from __future__ import annotations

import argparse
import importlib
import json
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from decoder_metrics import trajectory_metrics
from decoder_tasks import load_decoder_batches
from decoders.base import DecoderBatch, DecoderTaskConfig, TrajectoryDecoder

BUILTIN_DECODERS = {
    "condition-mean": "decoders.examples:ConditionMeanDecoder",
    "population-vector": "decoders.population_vector:PopulationVectorDecoder",
    "kalman": "decoders.kalman:KalmanDecoder",
    "control-kalman": "decoders.control_kalman:ControlKalmanDecoder",
    "gru": "decoders.gru:GRUDecoder",
}


def _parse_decoder_ref(value: str) -> tuple[str, str]:
    decoder_ref = BUILTIN_DECODERS.get(value, value)
    if ":" not in decoder_ref:
        raise ValueError(
            "Decoder must be provided as 'module.path:ClassName' or a known alias such as 'condition-mean'."
        )
    module_name, class_name = decoder_ref.split(":", 1)
    return module_name, class_name


def _load_decoder_class(value: str) -> type[TrajectoryDecoder]:
    module_name, class_name = _parse_decoder_ref(value)
    module = importlib.import_module(module_name)
    decoder_cls = getattr(module, class_name)
    if not issubclass(decoder_cls, TrajectoryDecoder):
        raise TypeError(f"{value} does not inherit from TrajectoryDecoder.")
    return decoder_cls


def _load_decoder_config(
    inline_json: str | None, config_path: Path | None
) -> dict[str, Any]:
    if inline_json and config_path:
        raise ValueError(
            "Use either --decoder-config-json or --decoder-config-path, not both."
        )
    if inline_json:
        return json.loads(inline_json)
    if config_path:
        return json.loads(config_path.read_text(encoding="utf-8"))
    return {}


def _sanitize_number(value: float | int | None, digits: int = 4) -> float | int | None:
    if value is None:
        return None
    if isinstance(value, int):
        return value
    if not np.isfinite(value):
        return None
    return round(float(value), digits)


def _sanitize_pairs(array: np.ndarray, digits: int = 3) -> list[list[float | None]]:
    return [
        [
            _sanitize_number(float(point[0]), digits),
            _sanitize_number(float(point[1]), digits),
        ]
        for point in array.tolist()
    ]


def _positions_to_velocity(positions: np.ndarray) -> np.ndarray:
    velocity = np.full_like(positions, np.nan, dtype=np.float32)
    velocity[:, 1:, :] = positions[:, 1:, :] - positions[:, :-1, :]
    return velocity


def _integrate_velocity_predictions(
    initial_position: np.ndarray,
    velocity_prediction: np.ndarray,
) -> np.ndarray:
    position_prediction = np.zeros_like(velocity_prediction, dtype=np.float32)
    position_prediction[:, 0, :] = initial_position.astype(np.float32, copy=False)
    for t in range(1, velocity_prediction.shape[1]):
        position_prediction[:, t, :] = position_prediction[:, t - 1, :]
        valid = np.all(np.isfinite(velocity_prediction[:, t, :]), axis=-1)
        if np.any(valid):
            position_prediction[valid, t, :] = (
                position_prediction[valid, t - 1, :] + velocity_prediction[valid, t, :]
            )
    return position_prediction


def _json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _json_ready(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_ready(item) for item in value]
    if isinstance(value, tuple):
        return [_json_ready(item) for item in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (np.floating, float)):
        if not np.isfinite(float(value)):
            return None
        return float(value)
    return value


def _headline_axis(metrics: dict[str, Any], axis_name: str, key: str) -> float | None:
    for axis_metrics in metrics["axis"]:
        if axis_metrics["axis"] == axis_name:
            value = axis_metrics[key]
            return float(value) if value is not None else None
    return None


def _example_trials(
    batch: DecoderBatch,
    prediction: np.ndarray,
    metrics: dict[str, Any],
) -> list[dict[str, Any]]:
    per_trial = [row for row in metrics["per_trial"] if row["rmse"] is not None]
    if not per_trial:
        return []
    ordered = sorted(per_trial, key=lambda row: float(row["rmse"]))
    n_examples = min(12, len(ordered))
    if n_examples == 1:
        example_indices = [0]
    else:
        example_indices = sorted(
            {
                int(round(position))
                for position in np.linspace(0, len(ordered) - 1, num=n_examples)
            }
        )
    examples = []
    trial_lookup = batch.trial_info.reset_index(drop=True).set_index("trial_id")
    trial_ids = batch.trial_ids
    for example_rank, row_index in enumerate(example_indices):
        trial_id = int(ordered[row_index]["trial_id"])
        batch_index = int(np.flatnonzero(trial_ids == trial_id)[0])
        trial_row = trial_lookup.loc[trial_id]
        examples.append(
            {
                "slot": f"rank {row_index + 1}",
                "trialId": trial_id,
                "condition": str(trial_row["condition"]),
                "rmse": _sanitize_number(float(ordered[row_index]["rmse"])),
                "truth": _sanitize_pairs(batch.target[batch_index]),
                "prediction": _sanitize_pairs(prediction[batch_index]),
            }
        )
    return examples


def _condition_summaries(
    batch: DecoderBatch, prediction: np.ndarray, metrics: dict[str, Any]
) -> list[dict[str, Any]]:
    if batch.target is None:
        return []
    condition_rows = []
    ordered_conditions = metrics["per_condition"][:4]
    for row in ordered_conditions:
        condition = str(row["condition"])
        mask = batch.trial_info["condition"].eq(condition).to_numpy()
        mean_truth = np.nanmean(batch.target[mask], axis=0)
        mean_prediction = np.nanmean(prediction[mask], axis=0)
        condition_rows.append(
            {
                "condition": condition,
                "count": int(row["count"]),
                "rmse": _sanitize_number(row["rmse"]),
                "r2": _sanitize_number(row["r2"]),
                "truth": _sanitize_pairs(mean_truth),
                "prediction": _sanitize_pairs(mean_prediction),
            }
        )
    return condition_rows


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(_json_ready(payload), indent=2), encoding="utf-8")


def build_summary(
    *,
    run_id: str,
    created_at: str,
    decoder: TrajectoryDecoder,
    decoder_ref: str,
    task_config: DecoderTaskConfig,
    train_batch: DecoderBatch,
    val_batch: DecoderBatch,
    report_batch: DecoderBatch,
    test_batch: DecoderBatch,
    report_position_prediction: np.ndarray,
    metrics: dict[str, Any],
    fit_seconds: float,
    predict_val_seconds: float,
    predict_report_seconds: float,
    predict_test_seconds: float,
) -> dict[str, Any]:
    return {
        "runId": run_id,
        "createdAt": created_at,
        "decoder": {
            "id": decoder.decoder_id,
            "label": decoder.display_name,
            "ref": decoder_ref,
            "config": decoder.get_config(),
        },
        "task": task_config.to_dict(),
        "dataset": {
            "nTrainTrials": train_batch.n_trials,
            "nValTrials": val_batch.n_trials,
            "nReportTrials": report_batch.n_trials,
            "nTestTrials": test_batch.n_trials,
            "nUnits": train_batch.n_units,
            "offsetsMs": train_batch.offsets_ms.astype(int).tolist(),
        },
        "metrics": {
            "rmse": _sanitize_number(metrics["overall"]["rmse"]),
            "r2": _sanitize_number(metrics["overall"]["r2"]),
            "stepRmse": _sanitize_number(metrics["overall"]["step_rmse"]),
            "stepR2": _sanitize_number(metrics["overall"]["step_r2"]),
            "endpointRmse": _sanitize_number(metrics["overall"]["endpoint_rmse"]),
            "endpointDistance": _sanitize_number(
                metrics["overall"]["endpoint_distance"]
            ),
            "rmseX": _sanitize_number(_headline_axis(metrics, "x", "rmse")),
            "rmseY": _sanitize_number(_headline_axis(metrics, "y", "rmse")),
            "stepRmseX": _sanitize_number(_headline_axis({"axis": metrics["step_axis"]}, "x", "rmse")),
            "stepRmseY": _sanitize_number(_headline_axis({"axis": metrics["step_axis"]}, "y", "rmse")),
            "stepR2X": _sanitize_number(_headline_axis({"axis": metrics["step_axis"]}, "x", "r2")),
            "stepR2Y": _sanitize_number(_headline_axis({"axis": metrics["step_axis"]}, "y", "r2")),
        },
        "timing": {
            "fitSeconds": _sanitize_number(fit_seconds),
            "predictValSeconds": _sanitize_number(predict_val_seconds),
            "predictReportSeconds": _sanitize_number(predict_report_seconds),
            "predictTestSeconds": _sanitize_number(predict_test_seconds),
        },
        "examples": _example_trials(report_batch, report_position_prediction, metrics),
        "conditions": _condition_summaries(
            report_batch,
            report_position_prediction,
            metrics,
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a decoder and export comparable run artifacts."
    )
    parser.add_argument(
        "--decoder",
        default="condition-mean",
        help="Decoder alias or module path, e.g. 'condition-mean' or 'my_decoder.module:MyDecoder'.",
    )
    parser.add_argument(
        "--decoder-config-json",
        help="Inline JSON config for the decoder.",
        default=None,
    )
    parser.add_argument(
        "--decoder-config-path",
        type=Path,
        help="Path to a JSON config file.",
        default=None,
    )
    parser.add_argument("--data-root", type=Path, default=Path("data/mc_maze/000128"))
    parser.add_argument("--runs-root", type=Path, default=Path("decoder_runs"))
    parser.add_argument("--target-name", default="cursor_pos")
    parser.add_argument("--align-field", default="move_onset_time")
    parser.add_argument("--window-start-ms", type=int, default=-300)
    parser.add_argument("--window-end-ms", type=int, default=700)
    parser.add_argument("--bin-width-ms", type=int, default=20)
    parser.add_argument(
        "--report-trial-split",
        default="val",
        help="Labeled train-session split reserved for final report metrics.",
    )
    parser.add_argument(
        "--tuning-fraction",
        type=float,
        default=0.2,
        help="Fraction of source train trials held out for early stopping/tuning.",
    )
    parser.add_argument(
        "--split-seed",
        type=int,
        default=0,
        help="Seed for deterministic tuning holdout selection.",
    )
    parser.add_argument(
        "--include-heldout", action="store_true", help="Include held-out train units."
    )
    parser.add_argument(
        "--run-name", default=None, help="Optional label appended to the run directory."
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    decoder_config = _load_decoder_config(
        args.decoder_config_json, args.decoder_config_path
    )
    task_config = DecoderTaskConfig(
        data_root=args.data_root,
        target_name=args.target_name,
        align_field=args.align_field,
        window_ms=(args.window_start_ms, args.window_end_ms),
        bin_width_ms=args.bin_width_ms,
        report_trial_split=args.report_trial_split,
        tuning_fraction=args.tuning_fraction,
        split_seed=args.split_seed,
        held_in_only=not args.include_heldout,
    )
    batches = load_decoder_batches(task_config)
    train_batch = batches["train"]
    val_batch = batches["val"]
    report_batch = batches["report"]
    test_batch = batches["test"]

    decoder_cls = _load_decoder_class(args.decoder)
    decoder = decoder_cls(config=decoder_config)

    fit_start = perf_counter()
    decoder.fit(train_batch, val_batch)
    fit_seconds = perf_counter() - fit_start

    predict_val_start = perf_counter()
    val_prediction = decoder.predict(val_batch).astype(np.float32, copy=False)
    predict_val_seconds = perf_counter() - predict_val_start
    if val_prediction.shape != (val_batch.n_trials, val_batch.n_time, 2):
        raise ValueError(
            f"Decoder returned val prediction shape {val_prediction.shape}, expected {(val_batch.n_trials, val_batch.n_time, 2)}."
        )

    predict_report_start = perf_counter()
    report_prediction = decoder.predict(report_batch).astype(np.float32, copy=False)
    predict_report_seconds = perf_counter() - predict_report_start
    if report_prediction.shape != (report_batch.n_trials, report_batch.n_time, 2):
        raise ValueError(
            f"Decoder returned report prediction shape {report_prediction.shape}, expected {(report_batch.n_trials, report_batch.n_time, 2)}."
        )

    predict_test_start = perf_counter()
    test_prediction = decoder.predict(test_batch).astype(np.float32, copy=False)
    predict_test_seconds = perf_counter() - predict_test_start
    if test_prediction.shape != (test_batch.n_trials, test_batch.n_time, 2):
        raise ValueError(
            f"Decoder returned test prediction shape {test_prediction.shape}, expected {(test_batch.n_trials, test_batch.n_time, 2)}."
        )

    if report_batch.target is None:
        raise ValueError("Report batch is missing trajectory targets.")
    report_target_velocity = _positions_to_velocity(report_batch.target)
    report_position_prediction = _integrate_velocity_predictions(
        report_batch.target[:, 0, :],
        report_prediction,
    )
    metrics = trajectory_metrics(
        report_batch.trial_info,
        report_batch.target,
        report_position_prediction,
        report_target_velocity,
        report_prediction,
    )

    timestamp = datetime.now(tz=UTC)
    slug = decoder.decoder_id.replace("_", "-")
    run_id = f"{timestamp.strftime('%Y%m%d-%H%M%S')}_{slug}"
    if args.run_name:
        run_id = f"{run_id}_{args.run_name.strip().replace(' ', '-')}"
    run_dir = args.runs_root / run_id
    run_dir.mkdir(parents=True, exist_ok=False)

    summary = build_summary(
        run_id=run_id,
        created_at=timestamp.isoformat(),
        decoder=decoder,
        decoder_ref=args.decoder,
        task_config=task_config,
        train_batch=train_batch,
        val_batch=val_batch,
        report_batch=report_batch,
        test_batch=test_batch,
        report_position_prediction=report_position_prediction,
        metrics=metrics,
        fit_seconds=fit_seconds,
        predict_val_seconds=predict_val_seconds,
        predict_report_seconds=predict_report_seconds,
        predict_test_seconds=predict_test_seconds,
    )
    _write_json(
        run_dir / "config.json",
        {
            "decoder": summary["decoder"],
            "task": task_config.to_dict(),
        },
    )
    _write_json(run_dir / "metrics.json", metrics)
    _write_json(run_dir / "summary.json", summary)

    np.savez_compressed(
        run_dir / "predictions_val.npz",
        prediction=val_prediction,
        target=val_batch.target,
        trial_ids=val_batch.trial_ids,
        offsets_ms=val_batch.offsets_ms,
    )
    np.savez_compressed(
        run_dir / "predictions_report.npz",
        prediction=report_prediction,
        position_prediction=report_position_prediction,
        target=report_batch.target,
        target_velocity=report_target_velocity,
        trial_ids=report_batch.trial_ids,
        offsets_ms=report_batch.offsets_ms,
    )
    np.savez_compressed(
        run_dir / "predictions_test.npz",
        prediction=test_prediction,
        trial_ids=test_batch.trial_ids,
        offsets_ms=test_batch.offsets_ms,
    )

    print(f"Wrote decoder run to {run_dir}")
    print(
        "Report metrics:"
        f" rmse={summary['metrics']['rmse']},"
        f" r2={summary['metrics']['r2']},"
        f" step_rmse={summary['metrics']['stepRmse']},"
        f" step_r2={summary['metrics']['stepR2']},"
        f" endpoint_rmse={summary['metrics']['endpointRmse']}"
    )


if __name__ == "__main__":
    main()
