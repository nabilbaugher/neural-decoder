# MC Maze Data Guide

This document profiles the local `MC_Maze` standard dataset (`DANDI:000128`) that is stored in this workspace.

## Scope

- Session: monkey Jenkins, full session recorded on 2009-09-25
- Local files: `sub-Jenkins_ses-full_desc-train_behavior+ecephys.nwb` and `sub-Jenkins_ses-full_desc-test_ecephys.nwb`
- Primary sources:
  - DANDI dataset metadata: [https://api.dandiarchive.org/api/dandisets/000128/versions/draft/](https://api.dandiarchive.org/api/dandisets/000128/versions/draft/)
  - NLB dataset page: [https://neurallatents.github.io/datasets.html#mcmaze](https://neurallatents.github.io/datasets.html#mcmaze)
  - NLB demo notebook: [https://github.com/neurallatents/neurallatents.github.io/blob/master/notebooks/mc_maze.ipynb](https://github.com/neurallatents/neurallatents.github.io/blob/master/notebooks/mc_maze.ipynb)
  - NLB tools/readme: [https://github.com/neurallatents/nlb_tools](https://github.com/neurallatents/nlb_tools)

## What This Dataset Is

According to the DANDI and NLB metadata, this is a delayed center-out reaching task with maze barriers. Neural activity was recorded from macaque dorsal premotor cortex (PMd) and primary motor cortex (M1) while cursor position, hand position, and eye position were also recorded. Hand velocity was derived offline from hand position. The benchmark uses this session for co-smoothing and related decoding/modeling tasks.

The local NWB metadata says:

- `institution`: Stanford University
- `lab`: Shenoy
- `experiment_description`: Center-out delayed reaching task with maze barriers
- `session_start_time`: 2009-09-25 00:00:00-07:00

## Benchmark File Layout

| File | Purpose | Trials | Trial split counts | Units | Held-out units present? | Behavior present? |
| --- | --- | --- | --- | --- | --- | --- |
| sub-Jenkins_ses-full_desc-train_behavior+ecephys.nwb | Training/validation benchmark file | 2,295 | train: 1,721, val: 574 | 182 | Yes | Yes |
| sub-Jenkins_ses-full_desc-test_ecephys.nwb | Evaluation benchmark file | 574 | test: 574 | 137 | No | No |

Interpretation:

- The train file contains both `train` and `val` trials and includes behavior plus all 182 units.
- The test file contains only `test` trials, excludes the 45 held-out units, and does not include behavior time series.
- In this standard session, the train file has 2,295 successful trials and the test file has 574 evaluation trials.

## Trial Table: Every Column

| Column | Type | Description | Observed Statistics | Relation / Notes |
| --- | --- | --- | --- | --- |
| trial_id | int64 | Synthetic loader column; assigned sequentially during loading. | min 0, median 1,147.000, max 2,294, unique 2,295 | Synthetic loader column; assigned sequentially during loading. |
| start_time | timedelta64[ns] | Start time of epoch, in seconds | min 0.000s, median 3484.500s, max 6949.300s |   |
| end_time | timedelta64[ns] | Stop time of epoch, in seconds | min 3.321s, median 3487.756s, max 6952.301s | Loader rename of NWB `stop_time`. |
| trial_type | int64 | A number representing the maze that was used for the trial | min 1, median 21.000, max 39, unique 36 |   |
| trial_version | int64 | A number 0-2 indicating which variant of the maze is presented. 0 is 1-target no-barrier, 1 is 1-target with barriers, 2 is 3-target with barriers | 0: 789, 2: 756, 1: 750 |   |
| maze_id | int64 | A unique identifier for each maze, lumping all 3 `trial_version`s. `trial_type` is not unique across datasets, but `maze_id` is | min 1, median 77.000, max 101, unique 36 |   |
| success | bool | If the monkey was successful on the trial. In these benchmark files, all unsuccessful trials have been removed | True: 2,295 |   |
| target_on_time | timedelta64[ns] | Time of target presentation, as detected by the photobox | min 0.880s, median 3485.274s, max 6950.025s |   |
| go_cue_time | timedelta64[ns] | Time of go cue delivery, as detected by the photobox | min 1.478s, median 3486.205s, max 6950.807s |   |
| move_onset_time | timedelta64[ns] | Time of movement onset, calculated offline using a robust algorithm | min 1.905s, median 3486.513s, max 6951.183s | Offline-derived event used for movement alignment. |
| rt | int64 | Delay between go cue and movement onset | min 218, median 325.000, max 1,100, unique 363 | Approximately `move_onset_time - go_cue_time`, in ms. |
| delay | int64 | Delay between target presentation and go cue, in ms | min -3, median 665.000, max 999, unique 127 | Approximately `go_cue_time - target_on_time`, in ms. |
| num_targets | int64 | The number of targets for the trial | 1: 1,539, 3: 756 |   |
| target_pos | object | Array with rows containing x and y coordinates of target location, respectively, for each target | array-valued; row shapes (1, 2): 1,539, (3, 2): 756 | `num_targets` gives row count; `active_target` selects the reachable target. |
| num_barriers | int64 | The number of barriers for the trial | 0: 789, 9: 634, 7: 372, 8: 370, 6: 130 |   |
| barrier_pos | object | Array with rows containing barrier location information. The first two values are the x and y coordinates of the center of the barrier, and the last two are half the width and height of the barrier, respectively | array-valued; row shapes (0, 4): 789, (9, 4): 634, (7, 4): 372, (8, 4): 370, (6, 4): 130 | `num_barriers` gives row count; each row is `[center_x, center_y, half_width, half_height]`. |
| active_target | int64 | Which target is reachable and was hit. Value is the index of the target in target_pos list | 0: 1,786, 2: 256, 1: 253 |   |
| split | object | Trial split that the trial belongs to for the Neural Latents Benchmark. Can be "train", "val", "test", or "none" | train: 1,721, val: 574 | Benchmark split membership within the train NWB. |

High-level trial structure:

- Unique `trial_type` values: 36
- Unique `maze_id` values: 36
- Unique `(trial_type, trial_version)` conditions: 108
- Trial duration: min 2041 ms, median 2976 ms, max 4201 ms
- `success` is always `True` in the train file because unsuccessful trials were removed upstream

Version semantics from the actual file:

```text
              num_targets            num_barriers            active_target           
                      min median max          min median max           min median max
trial_version                                                                        
0                       1    1.0   1            0    0.0   0             0    0.0   0
1                       1    1.0   1            6    8.0   9             0    0.0   0
2                       3    3.0   3            6    8.0   9             0    1.0   2
```

Geometry examples from the local train file:

- Example `target_pos` for a one-target trial: `[[27, 82]]`
- Example `target_pos` for a three-target trial: `[[-111, -82], [-108, 81], [118, 72]]`
- Example first three rows of `barrier_pos`: `[[69, 31, 14, 99], [69, 54, 5, 101], [-62, -48, 25, 8]]`

## Trial-Level Consistency Checks

- Trial duration is `(end_time - start_time)` with min 2041 ms, median 2976 ms, max 4201 ms.
- `rt` exactly matches `round((move_onset_time - go_cue_time) * 1000)` for 2,295/2,295 trials.
- `delay` exactly matches `round((go_cue_time - target_on_time) * 1000)` for 2,295/2,295 trials.
- `num_targets == len(target_pos)` for 2,295/2,295 trials.
- `num_barriers == len(barrier_pos)` for 2,295/2,295 trials.
- `active_target` is always a valid index into `target_pos`: True.
- `trial_version=0`: targets match expected=True, barrier rule match=True
- `trial_version=1`: targets match expected=True, barrier rule match=True
- `trial_version=2`: targets match expected=True, barrier rule match=True

## Continuous Behavioral Signals

The train file exposes four continuous time series under the NWB `behavior` processing module.

| Signal | NWB Type | Description | NWB Unit | Raw Shape | Sampling / Continuity | Observed Value Stats |
| --- | --- | --- | --- | --- | --- | --- |
| cursor_pos | SpatialSeries | Cursor position in mm. First column x, second column y | meters | (6809920, 2) | 1 kHz timestamps; observed 6809.920s over 6952.301s span; gaps 2,294 totaling 142.381s | x: mean 4.520, std 60.898, min -138.703, max 152.900<br>y: mean -1.376, std 40.732, min -138.411, max 135.326 |
| eye_pos | SpatialSeries | Monkey eye position in mm. First column x, second column y | meters | (6809920, 2) | 1 kHz timestamps; observed 6809.920s over 6952.301s span; gaps 2,294 totaling 142.381s | x: mean 0.786, std 68.654, min -357.500, max 225.100<br>y: mean -13.389, std 46.845, min -198.100, max 342.500 |
| hand_pos | SpatialSeries | Monkey hand position in mm. First column x, second column y | meters | (6809920, 2) | 1 kHz timestamps; observed 6809.920s over 6952.301s span; gaps 2,294 totaling 142.381s | x: mean 4.547, std 60.994, min -137.328, max 152.008<br>y: mean -36.359, std 40.761, min -170.567, max 98.475 |
| hand_vel | TimeSeries | Monkey hand velocity in mm/s, calculated from monkey hand position. First column x, second column y | m/s | (6809920, 2) | 1 kHz timestamps; observed 6809.920s over 6952.301s span; gaps 2,294 totaling 142.381s | x: mean 5.907, std 140.524, min -989.768, max 1263.723<br>y: mean -0.707, std 127.326, min -1153.425, max 1014.687 |

Important interpretation notes:

- All four series use explicit timestamps spaced at 1 ms when data is being recorded.
- There are real discontinuities between trials. The raw time series are not sampled during those gaps.
- The NLB tutorial notes that loaders often reindex the data onto a continuous clock and fill inter-trial gaps with `NaN` margins.
- The descriptions say positions are in `mm` and hand velocity is in `mm/s`, while the NWB `unit` field says `meters` / `m/s`. Based on the official descriptions and the numerical scale of the values, the data behaves like millimeter-scale task coordinates. This is an inference from the local file plus the NLB docs.

## Signal Relationships

- `hand_vel` is consistent with an offline derivative of `hand_pos`; after 20 ms binning the gradient correlation is corr(x)=0.8257, corr(y)=0.8962.
- `cursor_pos` and `hand_pos` are nearly perfectly correlated but not identical; corr(x)=0.9999, corr(y)=0.9999. Median cursor-hand offset is (-0.001, 34.995).
- `eye_pos` is on the same 2D coordinate system but is behaviorally distinct; pooled 1st/50th/99th percentiles are -142.87, -1.83, 155.22.

## Units Table

| Column | Description | Observed Statistics |
| --- | --- | --- |
| region | Cortical area inferred from unit ID prefix. `1*` -> PMd, `2*` -> M1. | PMd: 92, M1: 90 |
| heldout | Whether the unit is held out in the test data (True) or not (False) in the Neural Latents Benchmark | False: 137, True: 45 |
| spike_times | the spike times for each unit | per-unit count min 808, median 11,697, max 107,501 |
| obs_intervals | the observation intervals for each unit | observed duration min 6809.920s, median 6809.920s, max 6809.920s |
| electrode_ids_raw | Raw electrode indices from the NWB unit table. | id count min 1, median 1, max 1; sample [[1], [2], [2], [3], [3]] |
| electrode_ids_corrected | Electrode indices after applying the site-noted M1 correction (`+96` for M1 units). | id count min 1, median 1, max 1; sample [[1], [2], [2], [3], [3]] |
| electrodes | the electrodes that each spike unit came from | electrode row count min 1, median 1, max 1 |
| electrodes_corrected | Electrode-row lookup using `electrode_ids_corrected`. | electrode row count min 1, median 1, max 1 |

Unit-level structure:

- Unit ID convention from the NLB dataset page: leading digit `1` means PMd, leading digit `2` means M1.
- This workspace now preserves the raw NWB `electrodes` column and also adds `electrode_ids_corrected` / `electrodes_corrected`, where M1 unit electrode indices are shifted by `+96` as recommended on the NLB site.
- Region counts from unit IDs: PMd: 92, M1: 90
- Held-in / held-out counts: False: 137, True: 45

- Unit IDs split cleanly into 92 PMd units and 90 M1 units using the NLB convention that leading digit `1` means PMd and `2` means M1.
- Held-out benchmark units: 45; held-in units: 137.
- Mean firing rate across units: min 0.12 Hz, median 1.72 Hz, max 15.79 Hz.
- For M1 units, raw electrode references land on M1-labeled rows 0.00% of the time, while corrected references land on M1-labeled rows 100.00% of the time.

Firing-rate summaries by subgroup:

```text
                count    min  median     max
region heldout                              
M1     False       69  0.119   2.324  15.786
       True        21  0.226   2.314  11.113
PMd    False       68  0.140   1.240  14.274
       True        24  0.128   1.113   6.946
```

## How The Pieces Relate

- `target_pos`, `barrier_pos`, `trial_type`, `trial_version`, `maze_id`, and `active_target` define the geometry of the trial.
- `target_on_time`, `go_cue_time`, and `move_onset_time` define the within-trial event timeline.
- `delay` and `rt` are derived scalar summaries of those event times, stored in milliseconds.
- `hand_pos`, `cursor_pos`, and `eye_pos` live on the same 2D coordinate frame; `hand_vel` is an offline derivative of `hand_pos`.
- `spike_times` live at the unit level, with `obs_intervals` specifying when each unit was actually observed. Any continuous spike matrix built from this file has to respect those intervals and mark out-of-interval bins as missing.
- The benchmark split works at both the trial and unit level: train/val/test partition the trials, while `heldout` marks neurons hidden during benchmark evaluation.

## Practical Caveats

- The train file is not a simple uninterrupted recording. Inter-trial gaps are real and should not be smoothed across.
- The test file has no behavior module, so any behavioral analysis has to come from the train file.
- `trial_type` is session-local; `maze_id` is the safer identifier if you compare across sessions or variants.
- `success` has no variance here, because failures were removed before release.
- The NWB `unit` metadata for position/velocity appears inconsistent with the task documentation; rely on the task docs and observed scale, not the bare NWB unit string alone.

## Reproducibility

This guide was generated from the local files with:

```bash
.venv/bin/python profile_mc_maze.py
```
