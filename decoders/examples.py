from __future__ import annotations

import numpy as np

from .base import DecoderBatch, TrajectoryDecoder


class ConditionMeanDecoder(TrajectoryDecoder):
    decoder_id = "condition_mean"
    display_name = "Condition Mean Baseline"

    def __init__(self, config: dict | None = None) -> None:
        super().__init__(config=config)
        self._condition_means: dict[str, np.ndarray] = {}
        self._global_mean: np.ndarray | None = None

    @staticmethod
    def _positions_to_velocity(positions: np.ndarray) -> np.ndarray:
        velocity = np.full_like(positions, np.nan, dtype=np.float32)
        velocity[:, 1:, :] = positions[:, 1:, :] - positions[:, :-1, :]
        return velocity

    def fit(self, train: DecoderBatch, val: DecoderBatch | None = None) -> None:
        if train.target is None:
            raise ValueError("ConditionMeanDecoder requires supervised targets for fitting.")

        target_velocity = self._positions_to_velocity(train.target.astype(np.float32, copy=False))
        global_mean = np.zeros((train.n_time, 2), dtype=np.float32)
        global_mean[0] = np.nan
        if train.n_time > 1:
            mean_tail = np.nanmean(target_velocity[:, 1:, :], axis=0)
            mean_tail = np.where(np.isfinite(mean_tail), mean_tail, 0.0)
            global_mean[1:] = mean_tail.astype(np.float32, copy=False)
        self._global_mean = global_mean.astype(np.float32)
        self._condition_means = {}

        for condition, rows in train.trial_info.groupby("condition", sort=False):
            row_indices = rows.index.to_numpy(dtype=int)
            mean_velocity = self._global_mean.copy()
            if train.n_time > 1:
                mean_tail = np.nanmean(target_velocity[row_indices, 1:, :], axis=0)
                mean_tail = np.where(
                    np.isfinite(mean_tail),
                    mean_tail,
                    self._global_mean[1:],
                )
                mean_velocity[1:] = mean_tail.astype(np.float32, copy=False)
            self._condition_means[str(condition)] = mean_velocity.astype(np.float32)

    def predict(self, batch: DecoderBatch) -> np.ndarray:
        if self._global_mean is None:
            raise RuntimeError("Decoder has not been fit yet.")

        predictions = np.repeat(self._global_mean[None, :, :], batch.n_trials, axis=0)
        for row_index, condition in enumerate(batch.trial_info["condition"].astype(str).tolist()):
            condition_mean = self._condition_means.get(condition)
            if condition_mean is not None:
                predictions[row_index] = condition_mean
        return predictions.astype(np.float32, copy=False)
