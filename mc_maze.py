from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import requests
from pynwb import NWBHDF5IO, TimeSeries
from pynwb.base import ProcessingModule
from pynwb.core import MultiContainerInterface


DANDISET_IDS = {
    "standard": "000128",
    "large": "000138",
    "medium": "000139",
    "small": "000140",
}

API_ROOT = "https://api.dandiarchive.org/api"


@dataclass(frozen=True)
class DandiAsset:
    asset_id: str
    path: str
    size_bytes: int

    @property
    def name(self) -> str:
        return Path(self.path).name


@dataclass
class McMazeSession:
    split: str
    source_path: Path
    bin_width_ms: int
    spikes: pd.DataFrame
    signals: dict[str, pd.DataFrame]
    trial_info: pd.DataFrame
    units: pd.DataFrame

    @property
    def duration_s(self) -> float:
        return len(self.spikes.index) * self.bin_width_ms / 1000.0

    @property
    def n_units(self) -> int:
        return self.spikes.shape[1]

    @property
    def available_fields(self) -> list[str]:
        return ["spikes", *sorted(self.signals.keys())]

    def summary(self) -> dict[str, object]:
        return {
            "split": self.split,
            "path": str(self.source_path),
            "bin_width_ms": self.bin_width_ms,
            "duration_s": round(self.duration_s, 3),
            "n_trials": int(len(self.trial_info)),
            "n_units": int(self.n_units),
            "signal_fields": sorted(self.signals.keys()),
            "spikes_shape": tuple(self.spikes.shape),
        }

    def get_field(self, field: str) -> pd.DataFrame:
        if field == "spikes":
            return self.spikes
        if field not in self.signals:
            raise KeyError(
                f"Unknown field '{field}'. Available fields: {', '.join(self.available_fields)}"
            )
        return self.signals[field]

    def make_trial_tensor(
        self,
        field: str = "spikes",
        align_field: str = "move_onset_time",
        window_ms: tuple[int, int] = (-250, 450),
        drop_invalid: bool = True,
    ) -> tuple[np.ndarray, pd.DataFrame, np.ndarray]:
        frame = self.get_field(field)
        start_ms, end_ms = window_ms
        offsets = np.arange(start_ms, end_ms, self.bin_width_ms, dtype=int)
        n_time = len(offsets)

        valid = self.trial_info[align_field].notna().to_numpy()
        if drop_invalid:
            trial_info = self.trial_info.loc[valid].reset_index(drop=True)
        else:
            trial_info = self.trial_info.copy().reset_index(drop=True)

        align_ms = (
            trial_info[align_field].dt.total_seconds().to_numpy(dtype=float) * 1000.0
        )
        align_bins = np.rint(align_ms / self.bin_width_ms).astype(int)

        data = frame.to_numpy()
        tensor = np.full(
            (len(trial_info), n_time, data.shape[1]), np.nan, dtype=np.float32
        )

        for idx, center_bin in enumerate(align_bins):
            bin_idx = center_bin + (offsets // self.bin_width_ms)
            in_bounds = (bin_idx >= 0) & (bin_idx < len(frame.index))
            if np.any(in_bounds):
                tensor[idx, in_bounds] = data[bin_idx[in_bounds]]

        return tensor, trial_info, offsets


def fetch_assets(variant: str) -> list[DandiAsset]:
    dandiset_id = DANDISET_IDS[variant]
    response = requests.get(
        f"{API_ROOT}/dandisets/{dandiset_id}/versions/draft/assets/", timeout=60
    )
    response.raise_for_status()
    results = response.json()["results"]
    return [
        DandiAsset(
            asset_id=asset["asset_id"],
            path=asset["path"],
            size_bytes=asset["size"],
        )
        for asset in results
    ]


def asset_download_url(asset_id: str) -> str:
    return f"{API_ROOT}/assets/{asset_id}/download/"


def download_variant(
    variant: str = "standard",
    dest_root: Path | str = Path("data/mc_maze"),
    overwrite: bool = False,
    chunk_size: int = 1024 * 1024,
) -> Path:
    dest_root = Path(dest_root)
    variant_root = dest_root / DANDISET_IDS[variant]
    assets = fetch_assets(variant)

    for asset in assets:
        dest_path = variant_root / asset.path
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        if dest_path.exists() and dest_path.stat().st_size == asset.size_bytes and not overwrite:
            continue

        with requests.get(
            asset_download_url(asset.asset_id), stream=True, timeout=60
        ) as response:
            response.raise_for_status()
            with dest_path.open("wb") as handle:
                for chunk in response.iter_content(chunk_size=chunk_size):
                    if chunk:
                        handle.write(chunk)

        size = dest_path.stat().st_size
        if size != asset.size_bytes:
            raise RuntimeError(
                f"Downloaded {dest_path} but size {size} != expected {asset.size_bytes}"
            )

    return variant_root


def load_session(
    variant_root: Path | str,
    split: str = "train",
    bin_width_ms: int = 5,
    include_heldout: bool = True,
    signal_fields: Iterable[str] | None = None,
) -> McMazeSession:
    variant_root = Path(variant_root)
    split_token = "train" if split == "train" else "test"
    matches = sorted(variant_root.rglob(f"*desc-{split_token}*.nwb"))
    if not matches:
        raise FileNotFoundError(f"No {split_token} NWB file found under {variant_root}")
    source_path = matches[0]

    with NWBHDF5IO(str(source_path), "r", load_namespaces=True) as io:
        nwbfile = io.read()
        trial_info = (
            nwbfile.trials.to_dataframe()
            .reset_index()
            .rename(columns={"id": "trial_id", "stop_time": "end_time"})
        )
        units = nwbfile.units.to_dataframe()
        units = _augment_units(units, nwbfile.electrodes.to_dataframe())

        duration_s = _infer_duration_s(units, trial_info)
        index = _time_index(duration_s, bin_width_ms)
        spikes = _bin_spikes(
            units=units,
            index=index,
            bin_width_ms=bin_width_ms,
            include_heldout=include_heldout,
        )

        raw_signals = _collect_timeseries(nwbfile)
        wanted = set(signal_fields) if signal_fields is not None else None
        signals = {}
        for name, ts in raw_signals.items():
            if wanted is not None and name not in wanted:
                continue
            signals[name] = _bin_timeseries(ts, index=index, bin_width_ms=bin_width_ms)

    trial_info = _convert_time_columns(trial_info)
    return McMazeSession(
        split=split,
        source_path=source_path,
        bin_width_ms=bin_width_ms,
        spikes=spikes,
        signals=signals,
        trial_info=trial_info,
        units=units,
    )


def _augment_units(units: pd.DataFrame, electrodes: pd.DataFrame) -> pd.DataFrame:
    units = units.copy()
    regions = units.index.to_series().map(_infer_unit_region)
    units["region"] = regions.to_numpy()
    units["electrode_ids_raw"] = units["electrodes"].map(_electrode_ids_from_reference)
    units["electrode_ids_corrected"] = [
        _correct_electrode_ids(ids, region)
        for ids, region in zip(units["electrode_ids_raw"], units["region"], strict=False)
    ]
    units["electrodes_corrected"] = units["electrode_ids_corrected"].map(
        lambda ids: _electrode_table_from_ids(ids, electrodes)
    )
    return units


def _infer_unit_region(unit_id: object) -> str:
    unit_str = str(unit_id)
    if unit_str.startswith("1"):
        return "PMd"
    if unit_str.startswith("2"):
        return "M1"
    return "unknown"


def _electrode_ids_from_reference(ref: object) -> list[int]:
    if isinstance(ref, pd.DataFrame):
        return [int(idx) for idx in ref.index.to_list()]
    if isinstance(ref, pd.Series):
        return [int(ref.name)]
    if pd.isna(ref):
        return []
    return [int(ref)]


def _correct_electrode_ids(ids: list[int], region: str) -> list[int]:
    if region != "M1":
        return list(ids)
    return [idx + 96 for idx in ids]


def _electrode_table_from_ids(ids: list[int], electrodes: pd.DataFrame) -> pd.DataFrame:
    if not ids:
        return electrodes.iloc[0:0].copy()
    return electrodes.loc[ids].copy()


def _infer_duration_s(units: pd.DataFrame, trial_info: pd.DataFrame) -> float:
    obs_end = 0.0
    if "obs_intervals" in units.columns and len(units):
        obs_end = max(intervals[-1][-1] for intervals in units["obs_intervals"])
    trial_end = float(trial_info["end_time"].iloc[-1]) if len(trial_info) else 0.0
    return max(obs_end, trial_end)


def _time_index(duration_s: float, bin_width_ms: int) -> pd.TimedeltaIndex:
    n_bins = int(math.ceil(duration_s * 1000.0 / bin_width_ms))
    timestamps_ms = np.arange(n_bins, dtype=np.int64) * bin_width_ms
    index = pd.to_timedelta(timestamps_ms, unit="ms")
    index.name = "clock_time"
    return index


def _convert_time_columns(frame: pd.DataFrame) -> pd.DataFrame:
    def convert(column: pd.Series) -> pd.Series:
        if column.name.endswith("_time"):
            return pd.to_timedelta(column, unit="s")
        return column

    return frame.apply(convert, axis=0)


def _collect_timeseries(nwbobj) -> dict[str, TimeSeries]:
    series = {}
    for child in getattr(nwbobj, "children", []):
        if isinstance(child, TimeSeries):
            series[child.name] = child
        elif isinstance(child, ProcessingModule):
            series.update(_collect_timeseries(child))
        elif isinstance(child, MultiContainerInterface):
            for field in getattr(child, "children", []):
                if isinstance(field, TimeSeries):
                    series[f"{child.name}_{field.name}"] = field
    return series


def _bin_spikes(
    units: pd.DataFrame,
    index: pd.TimedeltaIndex,
    bin_width_ms: int,
    include_heldout: bool,
) -> pd.DataFrame:
    unit_mask = np.ones(len(units), dtype=bool)
    if not include_heldout and "heldout" in units.columns:
        unit_mask &= ~units["heldout"].to_numpy(dtype=bool)

    selected_units = units.loc[unit_mask]
    n_bins = len(index)
    spike_arr = np.zeros((n_bins, len(selected_units)), dtype=np.float32)
    bin_width_s = bin_width_ms / 1000.0

    for col_idx, (_, unit) in enumerate(selected_units.iterrows()):
        spike_times = np.asarray(unit["spike_times"], dtype=np.float64)
        spike_bins = np.floor(spike_times / bin_width_s).astype(np.int64)
        spike_bins = spike_bins[(spike_bins >= 0) & (spike_bins < n_bins)]
        if spike_bins.size:
            unique_bins, counts = np.unique(spike_bins, return_counts=True)
            spike_arr[unique_bins, col_idx] = counts.astype(np.float32)

        if "obs_intervals" in selected_units.columns:
            invalid = _outside_obs_interval_mask(unit["obs_intervals"], n_bins, bin_width_s)
            if np.any(invalid):
                spike_arr[invalid, col_idx] = np.nan

    columns = [str(unit_id) for unit_id in selected_units.index.to_list()]
    return pd.DataFrame(spike_arr, index=index, columns=columns)


def _outside_obs_interval_mask(
    obs_intervals: np.ndarray, n_bins: int, bin_width_s: float
) -> np.ndarray:
    valid = np.zeros(n_bins, dtype=bool)
    for start_s, end_s in obs_intervals:
        start_bin = max(0, int(math.floor(start_s / bin_width_s)))
        end_bin = min(n_bins, int(math.ceil(end_s / bin_width_s)))
        valid[start_bin:end_bin] = True
    return ~valid


def _bin_timeseries(
    ts: TimeSeries,
    index: pd.TimedeltaIndex,
    bin_width_ms: int,
) -> pd.DataFrame:
    data = np.asarray(ts.data[()])
    if data.ndim == 1:
        data = data[:, None]

    if ts.timestamps is not None:
        timestamps_s = np.asarray(ts.timestamps[()], dtype=np.float64)
    else:
        rate = float(ts.rate)
        timestamps_s = (np.arange(data.shape[0], dtype=np.float64) / rate) + float(
            ts.starting_time
        )

    bin_width_s = bin_width_ms / 1000.0
    bin_ids = np.floor(timestamps_s / bin_width_s).astype(np.int64)
    in_bounds = (bin_ids >= 0) & (bin_ids < len(index))
    bin_ids = bin_ids[in_bounds]
    data = data[in_bounds]

    sums = np.zeros((len(index), data.shape[1]), dtype=np.float32)
    counts = np.zeros(len(index), dtype=np.int32)
    np.add.at(sums, bin_ids, data.astype(np.float32))
    np.add.at(counts, bin_ids, 1)

    with np.errstate(invalid="ignore", divide="ignore"):
        binned = sums / counts[:, None]
    binned[counts == 0] = np.nan

    columns = _timeseries_columns(ts, data.shape[1])
    return pd.DataFrame(binned, index=index, columns=columns)


def _timeseries_columns(ts: TimeSeries, n_cols: int) -> list[str]:
    comments = ts.comments or ""
    if "columns=" in comments:
        raw = comments.split("columns=")[-1]
        raw = raw.split("[", 1)[-1].split("]", 1)[0]
        columns = [item.strip() for item in raw.split(",") if item.strip()]
        if len(columns) == n_cols:
            return columns
    if n_cols == 1:
        return [ts.name]
    return [f"{ts.name}_{idx}" for idx in range(n_cols)]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download and load the MC Maze dataset.")
    parser.add_argument(
        "--variant",
        choices=sorted(DANDISET_IDS.keys()),
        default="standard",
        help="Which MC Maze DANDI variant to use.",
    )
    parser.add_argument(
        "--dest-root",
        type=Path,
        default=Path("data/mc_maze"),
        help="Directory where the dataset should live.",
    )
    parser.add_argument(
        "--split",
        choices=["train", "test"],
        default="train",
        help="Which session split to load after download.",
    )
    parser.add_argument(
        "--bin-width-ms",
        type=int,
        default=5,
        help="Bin width used when materializing spikes and signals.",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Assume the dataset is already on disk and only load it.",
    )
    parser.add_argument(
        "--exclude-heldout",
        action="store_true",
        help="Drop heldout units from the returned spike matrix.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.skip_download:
        variant_root = args.dest_root / DANDISET_IDS[args.variant]
    else:
        variant_root = download_variant(variant=args.variant, dest_root=args.dest_root)

    session = load_session(
        variant_root=variant_root,
        split=args.split,
        bin_width_ms=args.bin_width_ms,
        include_heldout=not args.exclude_heldout,
    )

    summary = session.summary()
    for key, value in summary.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
