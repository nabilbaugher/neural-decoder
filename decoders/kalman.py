from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d  # type: ignore[import-untyped]

from .base import DecoderBatch, TrajectoryDecoder


def _stabilize_covariance(
    matrix: np.ndarray,
    size: int,
    jitter: float = 1e-3,
) -> np.ndarray:
    cov = np.asarray(matrix, dtype=np.float32)
    if cov.shape == ():
        cov = np.eye(size, dtype=np.float32) * float(cov)
    if cov.shape != (size, size):
        cov = np.eye(size, dtype=np.float32)
    cov = np.nan_to_num(cov, nan=0.0, posinf=0.0, neginf=0.0)
    return cov + (np.eye(size, dtype=np.float32) * jitter)


class KalmanDecoder(TrajectoryDecoder):
    decoder_id = "kalman"
    display_name = "Kalman Decoder"

    def _selected_unit_indices(self, unit_regions: np.ndarray) -> np.ndarray:
        regions = self.config.get("regions", ["M1", "PMd"])
        if isinstance(regions, str):
            region_names = [regions]
        else:
            region_names = [str(region) for region in regions]
        self.regions = tuple(region_names)
        return np.flatnonzero(np.isin(unit_regions, self.regions))

    def fit(self, train: DecoderBatch, val: DecoderBatch | None = None) -> None:
        assert train.target is not None

        self.lag_bins = int(self.config.get("lag_bins", 7))

        unit_regions = np.asarray(train.unit_regions)
        self.unit_indices = self._selected_unit_indices(unit_regions)
        if not len(self.unit_indices):
            raise ValueError(
                f"KalmanDecoder found no units in the selected regions {self.regions}."
            )

        self.move_onset_bin = int(np.flatnonzero(train.offsets_ms == 0)[0])
        self.observation_start_bin = self.move_onset_bin
        self.state_start_bin = self.move_onset_bin + self.lag_bins
        if self.state_start_bin >= train.n_time:
            raise ValueError(
                f"KalmanDecoder state start bin {self.state_start_bin} exceeds train.n_time={train.n_time}."
            )
        self.n_aligned_steps = train.n_time - self.state_start_bin
        if self.n_aligned_steps <= 0:
            raise ValueError("KalmanDecoder found no aligned state/observation steps to fit.")

        spikes_smooth = gaussian_filter1d(
            train.spikes.astype(np.float32), sigma=2, axis=1
        )
        self.baseline = np.nanmean(
            spikes_smooth[:, :, self.unit_indices], axis=(0, 1)
        ).astype(
            np.float32,
            copy=False,
        )
        observation_end_bin = self.observation_start_bin + self.n_aligned_steps
        observations = spikes_smooth[
            :, self.observation_start_bin : observation_end_bin, self.unit_indices
        ]
        observations = observations - self.baseline[None, None, :]

        pos = train.target.astype(np.float32, copy=False)
        vel = np.zeros_like(pos)
        vel[:, 1:, :] = pos[:, 1:, :] - pos[:, :-1, :]
        states = np.concatenate(
            [pos[:, self.state_start_bin :, :], vel[:, self.state_start_bin :, :]],
            axis=-1,
        )

        valid_state = np.all(np.isfinite(states), axis=-1)
        valid_obs = np.all(np.isfinite(observations), axis=-1)
        valid = valid_state & valid_obs
        if not np.any(valid):
            raise ValueError("KalmanDecoder found no valid state/observation pairs.")

        x_flat = states[valid]
        y_flat = observations[valid]
        self.initial_state = np.nanmean(states[:, 0, :], axis=0).astype(
            np.float32, copy=False
        )

        x_prev_parts: list[np.ndarray] = []
        x_next_parts: list[np.ndarray] = []
        for trial_index in range(train.n_trials):
            pair_valid = valid[trial_index, :-1] & valid[trial_index, 1:]
            if np.any(pair_valid):
                x_prev_parts.append(states[trial_index, :-1, :][pair_valid])
                x_next_parts.append(states[trial_index, 1:, :][pair_valid])
        if not x_prev_parts:
            raise ValueError("KalmanDecoder found no valid within-trial transitions.")

        x_prev = np.concatenate(x_prev_parts, axis=0)
        x_next = np.concatenate(x_next_parts, axis=0)
        v_prev = x_prev[:, 2:4]
        v_next = x_next[:, 2:4]
        velocity_transition = np.linalg.lstsq(v_prev, v_next, rcond=None)[0].T.astype(
            np.float32,
            copy=False,
        )
        self.A = np.block(
            [
                [np.eye(2, dtype=np.float32), velocity_transition],
                [np.zeros((2, 2), dtype=np.float32), velocity_transition],
            ]
        ).astype(np.float32, copy=False)
        residuals_q = x_next - (x_prev @ self.A.T)
        q_cov = (
            np.cov(residuals_q.T)
            if residuals_q.shape[0] > 1
            else np.eye(4, dtype=np.float32)
        )
        self.Q = _stabilize_covariance(q_cov, size=4)

        design = np.concatenate(
            [x_flat, np.ones((x_flat.shape[0], 1), dtype=np.float32)],
            axis=1,
        )
        c_solution = np.linalg.lstsq(design, y_flat, rcond=None)[0].astype(
            np.float32, copy=False
        )
        self.C = c_solution[:-1].T
        self.observation_bias = c_solution[-1].astype(np.float32, copy=False)

        residuals_r = y_flat - ((x_flat @ self.C.T) + self.observation_bias[None, :])
        r_cov = (
            np.cov(residuals_r.T)
            if residuals_r.shape[0] > 1
            else np.eye(len(self.unit_indices), dtype=np.float32)
        )
        self.R = _stabilize_covariance(r_cov, size=len(self.unit_indices))

        p0_cov = (
            np.cov(x_flat.T) if x_flat.shape[0] > 1 else np.eye(4, dtype=np.float32)
        )
        self.P0 = _stabilize_covariance(p0_cov, size=4)

    def predict(self, batch: DecoderBatch) -> np.ndarray:
        spikes_smooth = gaussian_filter1d(
            batch.spikes.astype(np.float32), sigma=2, axis=1
        )
        observations = spikes_smooth[:, :, self.unit_indices]
        observations = observations - self.baseline[None, None, :]

        predictions = np.full((batch.n_trials, batch.n_time, 2), np.nan, dtype=np.float32)

        identity = np.eye(4, dtype=np.float32)
        for trial_index in range(batch.n_trials):
            state = self.initial_state.copy()
            covariance = self.P0.copy()
            for offset in range(self.n_aligned_steps):
                observation_bin = self.observation_start_bin + offset
                state_bin = self.state_start_bin + offset
                observation = observations[trial_index, observation_bin, :]
                if np.all(np.isfinite(observation)):
                    innovation_cov = self.C @ covariance @ self.C.T + self.R
                    kalman_gain = covariance @ self.C.T @ np.linalg.pinv(innovation_cov)
                    innovation = observation - (
                        (self.C @ state) + self.observation_bias
                    )
                    state = state + (kalman_gain @ innovation)
                    covariance = (identity - (kalman_gain @ self.C)) @ covariance

                predictions[trial_index, state_bin, :] = state[2:4]

                if offset < self.n_aligned_steps - 1:
                    state = self.A @ state
                    covariance = self.A @ covariance @ self.A.T + self.Q

        return predictions
