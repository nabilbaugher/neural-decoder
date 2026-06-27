from __future__ import annotations

import numpy as np

from .base import DecoderBatch, TrajectoryDecoder


class DecoderTemplate(TrajectoryDecoder):
    decoder_id = "template"
    display_name = "Template Decoder"

    def fit(self, train: DecoderBatch, val: DecoderBatch | None = None) -> None:
        # Use train.spikes, train.target, and train.trial_info to fit your model.
        # Keep any learned state on self so predict() can reuse it.
        raise NotImplementedError("Implement fit() in your decoder subclass.")

    def predict(self, batch: DecoderBatch) -> np.ndarray:
        # Return one [vx, vy] / displacement prediction per trial and timestep.
        velocity = np.full((batch.n_trials, batch.n_time, 2), np.nan, dtype=np.float32)
        velocity[:, 1:, :] = 0.0
        return velocity
