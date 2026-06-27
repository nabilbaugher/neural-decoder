from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d  # type: ignore[import-untyped]

from .base import DecoderBatch, TrajectoryDecoder


class PopulationVectorDecoder(TrajectoryDecoder):
    decoder_id = "population-vector"
    display_name = "Population Vector"

    def fit(self, train: DecoderBatch, val: DecoderBatch | None = None) -> None:
        assert train.target is not None

        self.lag_bins = int(self.config.get("lag_bins", 4))

        unit_regions = np.asarray(train.unit_regions)
        m1_indices = np.flatnonzero(unit_regions == "M1")
        if not len(m1_indices):
            raise ValueError("PopulationVectorDecoder found no M1 units in the batch.")
        move_onset_bin = int(np.flatnonzero(train.offsets_ms == 0)[0])
        self.observation_start_bin = move_onset_bin
        self.velocity_start_bin = move_onset_bin + self.lag_bins
        if self.velocity_start_bin >= train.n_time:
            raise ValueError(
                "PopulationVectorDecoder velocity start leaves no movement steps to fit."
            )
        self.n_aligned_steps = train.n_time - self.velocity_start_bin
        if self.n_aligned_steps <= 0:
            raise ValueError(
                "PopulationVectorDecoder found no aligned spike/velocity steps to fit."
            )

        pos = train.target.astype(np.float32, copy=False)
        velocity = np.full_like(pos, np.nan, dtype=np.float32)
        velocity[:, 1:, :] = pos[:, 1:, :] - pos[:, :-1, :]
        velocity_end_bin = self.velocity_start_bin + self.n_aligned_steps
        disp = velocity[:, self.velocity_start_bin : velocity_end_bin, :]

        spikes_all = gaussian_filter1d(train.spikes.astype(float), sigma=2, axis=1)
        baseline = np.nanmean(spikes_all[:, :, :][:, :, m1_indices], axis=(0, 1))
        centered_spikes_all = spikes_all[:, :, m1_indices] - baseline[None, None, :]
        observation_end_bin = self.observation_start_bin + self.n_aligned_steps
        spikes = centered_spikes_all[
            :,
            self.observation_start_bin : observation_end_bin,
            :,
        ]

        valid = np.all(np.isfinite(disp), axis=-1)
        spikes = np.where(valid[:, :, None], spikes, 0.0)
        disp = np.where(valid[:, :, None], disp, 0.0)

        weighted_sum = np.einsum("nti,ntj->ij", spikes, disp)  # (n_m1, 2)
        norms = np.linalg.norm(weighted_sum, axis=-1, keepdims=True)
        preferred_directions = np.divide(
            weighted_sum,
            norms,
            out=np.zeros_like(weighted_sum),
            where=norms > 1e-6,
        )

        self.m1_indices = m1_indices
        self.baseline = baseline.astype(np.float32, copy=False)
        self.preferred_directions = preferred_directions.astype(np.float32, copy=False)

        pv = np.einsum("nti,ij->ntj", spikes, self.preferred_directions)
        pv_flat = pv.reshape(-1, 2)
        disp_flat = disp.reshape(-1, 2)
        valid_flat = np.all(np.isfinite(pv_flat), axis=1) & np.all(
            np.isfinite(disp_flat), axis=1
        )
        if not np.any(valid_flat):
            raise ValueError(
                "PopulationVectorDecoder found no valid population-vector features."
            )
        design = np.concatenate(
            [pv_flat[valid_flat], np.ones((valid_flat.sum(), 1), dtype=np.float32)],
            axis=1,
        )
        solution, _, _, _ = np.linalg.lstsq(design, disp_flat[valid_flat], rcond=None)
        self.velocity_map = solution[:2].astype(np.float32, copy=False)
        self.velocity_bias = solution[2].astype(np.float32, copy=False)

    def predict(self, batch: DecoderBatch) -> np.ndarray:
        move_onset_bin = int(np.flatnonzero(batch.offsets_ms == 0)[0])
        observation_start_bin = move_onset_bin
        velocity_start_bin = move_onset_bin + self.lag_bins

        velocity_prediction = np.full((batch.n_trials, batch.n_time, 2), np.nan, dtype=np.float32)
        if velocity_start_bin >= batch.n_time:
            return velocity_prediction

        n_prediction_steps = batch.n_time - velocity_start_bin
        spikes_all = gaussian_filter1d(batch.spikes.astype(float), sigma=2, axis=1)
        centered_spikes_all = (
            spikes_all[:, :, self.m1_indices] - self.baseline[None, None, :]
        )
        observation_end_bin = observation_start_bin + n_prediction_steps
        spikes = centered_spikes_all[:, observation_start_bin:observation_end_bin, :]
        spikes = np.nan_to_num(spikes, nan=0.0)

        population_vector = np.einsum("nti,ij->ntj", spikes, self.preferred_directions)
        displacement_step = population_vector @ self.velocity_map + self.velocity_bias
        velocity_prediction[:, velocity_start_bin:, :] = displacement_step.astype(
            np.float32,
            copy=False,
        )

        return velocity_prediction
