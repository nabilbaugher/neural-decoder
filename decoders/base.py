from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class DecoderTaskConfig:
    data_root: Path = Path("data/mc_maze/000128")
    train_session_split: str = "train"
    eval_session_split: str = "test"
    train_trial_split: str = "train"
    val_trial_split: str = "tuning"
    report_trial_split: str = "val"
    tuning_fraction: float = 0.2
    split_seed: int = 0
    target_name: str = "cursor_pos"
    align_field: str = "move_onset_time"
    window_ms: tuple[int, int] = (-300, 700)
    bin_width_ms: int = 20
    held_in_only: bool = True

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["data_root"] = str(self.data_root)
        payload["window_ms"] = list(self.window_ms)
        return payload


@dataclass
class DecoderBatch:
    split_name: str
    spikes: np.ndarray
    target: np.ndarray | None
    trial_info: pd.DataFrame
    offsets_ms: np.ndarray
    bin_width_ms: int
    target_name: str
    unit_ids: list[str]
    unit_regions: list[str]

    @property
    def n_trials(self) -> int:
        return int(self.spikes.shape[0])

    @property
    def n_time(self) -> int:
        return int(self.spikes.shape[1])

    @property
    def n_units(self) -> int:
        return int(self.spikes.shape[2])

    @property
    def trial_ids(self) -> np.ndarray:
        return self.trial_info["trial_id"].to_numpy(dtype=int)

    @property
    def valid_timestep_mask(self) -> np.ndarray | None:
        if self.target is None:
            return None
        return np.all(np.isfinite(self.target), axis=-1)


class TrajectoryDecoder(ABC):
    decoder_id = "decoder"
    display_name = "Decoder"

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config = dict(config or {})

    @abstractmethod
    def fit(self, train: DecoderBatch, val: DecoderBatch | None = None) -> None:
        raise NotImplementedError

    @abstractmethod
    def predict(self, batch: DecoderBatch) -> np.ndarray:
        """Return one [vx, vy] / displacement command per trial and timestep."""
        raise NotImplementedError

    def get_config(self) -> dict[str, Any]:
        return dict(self.config)
