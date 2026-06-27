from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _safe_float(value: float) -> float | None:
    if not np.isfinite(value):
        return None
    return float(value)


def _axis_metrics(target: np.ndarray, prediction: np.ndarray) -> list[dict[str, float | None]]:
    metrics = []
    for axis_index, axis_name in enumerate(("x", "y")):
        target_axis = target[:, :, axis_index]
        prediction_axis = prediction[:, :, axis_index]
        valid = np.isfinite(target_axis) & np.isfinite(prediction_axis)
        if not np.any(valid):
            metrics.append({"axis": axis_name, "rmse": None, "r2": None})
            continue

        residual = prediction_axis[valid] - target_axis[valid]
        rmse = float(np.sqrt(np.mean(np.square(residual))))
        centered = target_axis[valid] - np.mean(target_axis[valid])
        denom = float(np.sum(np.square(centered)))
        r2 = None if denom == 0.0 else float(1.0 - np.sum(np.square(residual)) / denom)
        metrics.append({"axis": axis_name, "rmse": _safe_float(rmse), "r2": _safe_float(r2)})
    return metrics


def _step_arrays(array: np.ndarray) -> np.ndarray:
    return array[:, 1:, :] - array[:, :-1, :]


def _trial_r2(target: np.ndarray, prediction: np.ndarray, valid: np.ndarray) -> float | None:
    if not np.any(valid):
        return None
    target_valid = target[valid]
    prediction_valid = prediction[valid]
    residual = prediction_valid - target_valid
    denom = float(np.sum(np.square(target_valid - np.mean(target_valid))))
    if denom == 0.0:
        return None
    return _safe_float(1.0 - float(np.sum(np.square(residual))) / denom)


def _endpoint_error(target: np.ndarray, prediction: np.ndarray) -> tuple[float | None, float | None]:
    valid_steps = np.all(np.isfinite(target), axis=-1) & np.all(np.isfinite(prediction), axis=-1)
    if not np.any(valid_steps):
        return None, None
    last_index = int(np.flatnonzero(valid_steps)[-1])
    endpoint_delta = prediction[last_index] - target[last_index]
    endpoint_rmse = float(np.sqrt(np.mean(np.square(endpoint_delta))))
    endpoint_distance = float(np.linalg.norm(endpoint_delta))
    return _safe_float(endpoint_rmse), _safe_float(endpoint_distance)


def _pooled_rmse_r2(
    target: np.ndarray,
    prediction: np.ndarray,
) -> tuple[float | None, float | None]:
    valid = np.isfinite(target) & np.isfinite(prediction)
    if not np.any(valid):
        return None, None

    residual = prediction[valid] - target[valid]
    rmse = float(np.sqrt(np.mean(np.square(residual))))
    target_valid = target[valid]
    denom = float(np.sum(np.square(target_valid - np.mean(target_valid))))
    r2 = None if denom == 0.0 else float(1.0 - np.sum(np.square(residual)) / denom)
    return _safe_float(rmse), _safe_float(r2 if r2 is not None else np.nan)


def trajectory_metrics(
    trial_info: pd.DataFrame,
    target_position: np.ndarray,
    position_prediction: np.ndarray,
    target_control: np.ndarray,
    control_prediction: np.ndarray,
) -> dict[str, Any]:
    overall_rmse, overall_r2 = _pooled_rmse_r2(target_position, position_prediction)
    step_rmse, step_r2 = _pooled_rmse_r2(target_control, control_prediction)

    endpoint_distances = []
    endpoint_rmses = []
    trial_rows = []
    for row_index, row in trial_info.reset_index(drop=True).iterrows():
        row_target = target_position[row_index]
        row_prediction = position_prediction[row_index]
        row_valid = np.isfinite(row_target) & np.isfinite(row_prediction)
        row_residual = row_prediction[row_valid] - row_target[row_valid]
        row_rmse = None
        if row_residual.size:
            row_rmse = _safe_float(float(np.sqrt(np.mean(np.square(row_residual)))))
        row_target_step = target_control[row_index]
        row_prediction_step = control_prediction[row_index]
        step_trial_rmse, step_trial_r2 = _pooled_rmse_r2(
            row_target_step,
            row_prediction_step,
        )
        endpoint_rmse, endpoint_distance = _endpoint_error(row_target, row_prediction)
        if endpoint_rmse is not None:
            endpoint_rmses.append(endpoint_rmse)
        if endpoint_distance is not None:
            endpoint_distances.append(endpoint_distance)

        trial_rows.append(
            {
                "trial_id": int(row["trial_id"]),
                "condition": str(row["condition"]),
                "rmse": row_rmse,
                "r2": _trial_r2(row_target, row_prediction, row_valid),
                "step_rmse": step_trial_rmse,
                "step_r2": step_trial_r2,
                "endpoint_rmse": endpoint_rmse,
                "endpoint_distance": endpoint_distance,
            }
        )

    per_trial = pd.DataFrame(trial_rows)
    grouped = per_trial.groupby("condition", dropna=False)
    per_condition = (
        grouped.agg(
            count=("trial_id", "size"),
            rmse=("rmse", "mean"),
            r2=("r2", "mean"),
            step_rmse=("step_rmse", "mean"),
            step_r2=("step_r2", "mean"),
            endpoint_rmse=("endpoint_rmse", "mean"),
            endpoint_distance=("endpoint_distance", "mean"),
        )
        .reset_index()
        .sort_values(["count", "rmse", "condition"], ascending=[False, True, True], na_position="last")
    )

    axis_metrics = _axis_metrics(target_position, position_prediction)
    step_axis_metrics = _axis_metrics(target_control, control_prediction)
    return {
        "overall": {
            "rmse": overall_rmse,
            "r2": overall_r2,
            "step_rmse": step_rmse,
            "step_r2": step_r2,
            "endpoint_rmse": _safe_float(float(np.mean(endpoint_rmses)) if endpoint_rmses else np.nan),
            "endpoint_distance": _safe_float(
                float(np.mean(endpoint_distances)) if endpoint_distances else np.nan
            ),
        },
        "axis": axis_metrics,
        "step_axis": step_axis_metrics,
        "per_trial": per_trial.to_dict(orient="records"),
        "per_condition": per_condition.to_dict(orient="records"),
    }
