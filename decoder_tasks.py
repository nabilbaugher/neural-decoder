from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from decoders.base import DecoderBatch, DecoderTaskConfig
from mc_maze import McMazeSession, load_session


def condition_label(row: pd.Series) -> str:
    if "trial_type" in row and "trial_version" in row:
        return f"type {int(row['trial_type']):02d} | v{int(row['trial_version'])}"
    if "maze_id" in row and "trial_version" in row:
        return f"maze {int(row['maze_id']):02d} | v{int(row['trial_version'])}"
    if "trial_id" in row:
        return f"trial {int(row['trial_id'])}"
    return "unknown"


def _prepare_trial_info(trial_info: pd.DataFrame) -> pd.DataFrame:
    prepared = trial_info.reset_index(drop=True).copy()
    if "condition" not in prepared.columns:
        prepared["condition"] = prepared.apply(condition_label, axis=1)
    return prepared


def _make_tensor(
    session: McMazeSession,
    field: str,
    config: DecoderTaskConfig,
) -> tuple[np.ndarray, pd.DataFrame, np.ndarray]:
    tensor, trial_info, offsets_ms = session.make_trial_tensor(
        field,
        align_field=config.align_field,
        window_ms=config.window_ms,
    )
    return tensor, _prepare_trial_info(trial_info), offsets_ms


def _batch_from_mask(
    *,
    split_name: str,
    spikes: np.ndarray,
    target: np.ndarray | None,
    trial_info: pd.DataFrame,
    offsets_ms: np.ndarray,
    config: DecoderTaskConfig,
    unit_ids: list[str],
    unit_regions: list[str],
    mask: np.ndarray,
) -> DecoderBatch:
    subset_info = trial_info.loc[mask].reset_index(drop=True)
    subset_target = target[mask] if target is not None else None
    return DecoderBatch(
        split_name=split_name,
        spikes=spikes[mask].astype(np.float32, copy=False),
        target=subset_target.astype(np.float32, copy=False) if subset_target is not None else None,
        trial_info=subset_info,
        offsets_ms=offsets_ms.astype(int, copy=False),
        bin_width_ms=config.bin_width_ms,
        target_name=config.target_name,
        unit_ids=unit_ids,
        unit_regions=unit_regions,
    )


def _holdout_mask(
    trial_info: pd.DataFrame,
    base_mask: np.ndarray,
    fraction: float,
    seed: int,
) -> np.ndarray:
    if not 0.0 < fraction < 1.0:
        return np.zeros_like(base_mask, dtype=bool)

    candidate_indices = np.flatnonzero(base_mask)
    if len(candidate_indices) < 2:
        return np.zeros_like(base_mask, dtype=bool)

    rng = np.random.default_rng(seed)
    holdout_count = max(1, int(round(len(candidate_indices) * fraction)))
    holdout_count = min(holdout_count, len(candidate_indices) - 1)
    selected = rng.choice(candidate_indices, size=holdout_count, replace=False)
    mask = np.zeros_like(base_mask, dtype=bool)
    mask[selected] = True
    return mask


def load_decoder_batches(config: DecoderTaskConfig) -> dict[str, Any]:
    train_session = load_session(
        config.data_root,
        split=config.train_session_split,
        bin_width_ms=config.bin_width_ms,
        include_heldout=not config.held_in_only,
        signal_fields=[config.target_name],
    )
    unit_ids = [str(unit_id) for unit_id in train_session.spikes.columns.tolist()]
    unit_table = train_session.units.copy()
    unit_table.index = unit_table.index.map(str)
    unit_regions = unit_table.loc[unit_ids, "region"].astype(str).tolist()

    spikes_train, train_trial_info, offsets_ms = _make_tensor(train_session, "spikes", config)
    target_train, target_trial_info, target_offsets_ms = _make_tensor(
        train_session,
        config.target_name,
        config,
    )
    if not np.array_equal(offsets_ms, target_offsets_ms):
        raise ValueError("Spike and target offsets do not align.")
    if not train_trial_info["trial_id"].equals(target_trial_info["trial_id"]):
        raise ValueError("Spike and target trials do not align.")

    train_candidate_mask = train_trial_info["split"].eq(config.train_trial_split).to_numpy()
    report_mask = train_trial_info["split"].eq(config.report_trial_split).to_numpy()
    if not np.any(report_mask):
        raise ValueError(
            f"No trials found for report split '{config.report_trial_split}'."
        )

    tuning_mask = _holdout_mask(
        train_trial_info,
        train_candidate_mask,
        config.tuning_fraction,
        config.split_seed,
    )
    train_mask = train_candidate_mask & ~tuning_mask
    val_mask = tuning_mask
    if not np.any(train_mask):
        raise ValueError("No trials remain in the training split.")
    if not np.any(val_mask):
        raise ValueError("No trials were selected for the tuning validation split.")

    test_session = load_session(
        config.data_root,
        split=config.eval_session_split,
        bin_width_ms=config.bin_width_ms,
        include_heldout=not config.held_in_only,
        signal_fields=[],
    )
    # Keep the held-in unit order consistent across train/val/test batches.
    test_session.spikes = test_session.spikes.reindex(columns=train_session.spikes.columns)
    spikes_test, test_trial_info, test_offsets_ms = _make_tensor(test_session, "spikes", config)
    if not np.array_equal(offsets_ms, test_offsets_ms):
        raise ValueError("Train and test spike offsets do not align.")

    test_trial_info = test_trial_info.reset_index(drop=True)
    return {
        "config": config,
        "offsets_ms": offsets_ms.astype(int, copy=False),
        "unit_ids": unit_ids,
        "unit_regions": unit_regions,
        "train": _batch_from_mask(
            split_name=config.train_trial_split,
            spikes=spikes_train,
            target=target_train,
            trial_info=train_trial_info,
            offsets_ms=offsets_ms,
            config=config,
            unit_ids=unit_ids,
            unit_regions=unit_regions,
            mask=train_mask,
        ),
        "val": _batch_from_mask(
            split_name=config.val_trial_split,
            spikes=spikes_train,
            target=target_train,
            trial_info=train_trial_info,
            offsets_ms=offsets_ms,
            config=config,
            unit_ids=unit_ids,
            unit_regions=unit_regions,
            mask=val_mask,
        ),
        "report": _batch_from_mask(
            split_name=config.report_trial_split,
            spikes=spikes_train,
            target=target_train,
            trial_info=train_trial_info,
            offsets_ms=offsets_ms,
            config=config,
            unit_ids=unit_ids,
            unit_regions=unit_regions,
            mask=report_mask,
        ),
        "test": DecoderBatch(
            split_name="test",
            spikes=spikes_test.astype(np.float32, copy=False),
            target=None,
            trial_info=test_trial_info,
            offsets_ms=offsets_ms.astype(int, copy=False),
            bin_width_ms=config.bin_width_ms,
            target_name=config.target_name,
            unit_ids=unit_ids,
            unit_regions=unit_regions,
        ),
    }
