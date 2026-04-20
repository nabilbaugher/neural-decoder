from __future__ import annotations

from pathlib import Path

import nbformat as nbf


NOTEBOOK_PATH = Path("notebooks/mc_maze_dataset_tour.ipynb")


def build_notebook() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    cells = []

    cells.append(
        nbf.v4.new_markdown_cell(
            """# MC Maze Dataset Tour

This notebook is a compact walk-through of the standard `MC_Maze` session from the Neural Latents Benchmark.

It focuses on three things:

- what the behavioral task structure looks like
- how movement and spiking evolve around movement onset
- how condition-averaged population activity organizes across reaches

The notebook uses the local loader in `mc_maze.py`, so it reads directly from the downloaded NWB files under `data/mc_maze/000128/`.
"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from mc_maze import load_session

plt.style.use("default")
plt.rcParams.update(
    {
        "figure.figsize": (10, 6),
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.2,
    }
)

data_root = Path("data/mc_maze/000128")
session = load_session(data_root, split="train", bin_width_ms=20)
summary = pd.Series(session.summary(), name="value")
summary"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """trial_info = session.trial_info.copy()
target_xy = np.vstack(
    [row["target_pos"][int(row["active_target"])] for _, row in trial_info.iterrows()]
)
trial_info["target_x"] = target_xy[:, 0]
trial_info["target_y"] = target_xy[:, 1]
trial_info["reach_angle"] = np.arctan2(trial_info["target_y"], trial_info["target_x"])
trial_info["condition"] = trial_info.apply(
    lambda row: f"type {int(row['trial_type']):02d} | v{int(row['trial_version'])}",
    axis=1,
)

condition_counts = trial_info["condition"].value_counts().rename("n_trials")
success_rate = float(np.mean(trial_info["success"]))

print(f"Success rate: {success_rate:.3f}")
print(f"Unique conditions: {trial_info['condition'].nunique()}")
print(f"Median reaction time: {trial_info['rt'].median():.3f} s")

trial_info[
    [
        "trial_id",
        "condition",
        "success",
        "rt",
        "delay",
        "target_x",
        "target_y",
        "move_onset_time",
    ]
].head()"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## Behavioral Geometry

The maze task contains many repeated reach configurations. A useful first pass is to look at which conditions are most common and how the hand trajectories differ across them.
"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """top_conditions = condition_counts.head(12).index.tolist()
condition_meta = (
    trial_info.groupby("condition")[["target_x", "target_y", "reach_angle"]].first()
)

hand_pos, aligned_trials, offsets = session.make_trial_tensor(
    "hand_pos", align_field="move_onset_time", window_ms=(-300, 700)
)
trial_to_condition = trial_info.set_index("trial_id")["condition"]

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

condition_counts.loc[top_conditions].sort_values().plot.barh(ax=axes[0], color="#4C72B0")
axes[0].set_title("Most Frequent Reach Conditions")
axes[0].set_xlabel("Trials")

for condition in top_conditions:
    mask = aligned_trials["trial_id"].map(trial_to_condition).eq(condition).to_numpy()
    mean_traj = np.nanmean(hand_pos[mask], axis=0)
    angle = condition_meta.loc[condition, "reach_angle"]
    color = plt.cm.hsv(angle / (2 * np.pi) + 0.5)
    axes[1].plot(mean_traj[:, 0], mean_traj[:, 1], color=color, lw=2, label=condition)
    axes[1].scatter(mean_traj[0, 0], mean_traj[0, 1], color=color, s=20)
    axes[1].scatter(mean_traj[-1, 0], mean_traj[-1, 1], color=color, s=30, marker="x")

axes[1].set_title("Condition-Averaged Hand Trajectories")
axes[1].set_xlabel("Hand x")
axes[1].set_ylabel("Hand y")
axes[1].axis("equal")
axes[1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)

plt.tight_layout()"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## Movement-Aligned Dynamics

The next view aligns everything to movement onset. This makes it easier to see how behavior and population firing co-evolve around the reach.
"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """spikes, aligned_trials, offsets = session.make_trial_tensor(
    "spikes", align_field="move_onset_time", window_ms=(-300, 500)
)
hand_vel, _, _ = session.make_trial_tensor(
    "hand_vel", align_field="move_onset_time", window_ms=(-300, 500)
)

time_ms = offsets
time_s = offsets / 1000.0
speed = np.linalg.norm(hand_vel, axis=2)
mean_speed = np.nanmean(speed, axis=0)
mean_rate_hz = np.nanmean(spikes, axis=(0, 2)) / (session.bin_width_ms / 1000.0)

fig, axes = plt.subplots(1, 3, figsize=(16, 4))

axes[0].plot(time_ms, mean_speed, color="#1B9E77", lw=2)
axes[0].axvline(0, color="black", ls="--", lw=1)
axes[0].set_title("Mean Hand Speed")
axes[0].set_xlabel("Time from move onset (ms)")
axes[0].set_ylabel("Speed")

axes[1].plot(time_ms, mean_rate_hz, color="#D95F02", lw=2)
axes[1].axvline(0, color="black", ls="--", lw=1)
axes[1].set_title("Mean Population Rate")
axes[1].set_xlabel("Time from move onset (ms)")
axes[1].set_ylabel("Firing rate (Hz)")

axes[2].hist(trial_info["rt"], bins=40, color="#7570B3", alpha=0.9)
axes[2].set_title("Reaction Time Distribution")
axes[2].set_xlabel("Reaction time (s)")
axes[2].set_ylabel("Trials")

plt.tight_layout()"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """successful_trials = trial_info.loc[trial_info["success"].astype(bool)].copy()
median_rt_idx = (successful_trials["rt"] - successful_trials["rt"].median()).abs().idxmin()
example_trial = successful_trials.loc[median_rt_idx]
example_trial_id = int(example_trial["trial_id"])

trial_lookup = {int(tid): idx for idx, tid in enumerate(aligned_trials["trial_id"])}
example_idx = trial_lookup[example_trial_id]

example_spikes = spikes[example_idx]
example_speed = speed[example_idx]
example_hand = hand_pos[example_idx]

movement_modulation = (
    np.nanmean(spikes[:, time_ms >= 0, :], axis=(0, 1))
    - np.nanmean(spikes[:, time_ms < 0, :], axis=(0, 1))
)
top_units = np.argsort(movement_modulation)[-40:]
raster = np.nan_to_num(example_spikes[:, top_units].T, nan=0.0)

target_xy = np.array([example_trial["target_x"], example_trial["target_y"]])

fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

axes[0].imshow(raster > 0, aspect="auto", interpolation="nearest", cmap="Greys")
axes[0].set_title(f"Example Trial Raster | trial {example_trial_id}")
axes[0].set_xlabel("Time bin")
axes[0].set_ylabel("Movement-modulated units")
axes[0].set_xticks(np.linspace(0, raster.shape[1] - 1, 5))
axes[0].set_xticklabels(np.linspace(time_ms[0], time_ms[-1], 5, dtype=int))

axes[1].plot(time_ms, example_speed, color="#1B9E77", lw=2)
axes[1].axvline(0, color="black", ls="--", lw=1)
axes[1].set_title("Example Trial Hand Speed")
axes[1].set_xlabel("Time from move onset (ms)")
axes[1].set_ylabel("Speed")

axes[2].plot(example_hand[:, 0], example_hand[:, 1], color="#4C72B0", lw=2)
axes[2].scatter(example_hand[0, 0], example_hand[0, 1], color="black", s=25, label="window start")
axes[2].scatter(example_hand[-1, 0], example_hand[-1, 1], color="#D95F02", s=35, marker="x", label="window end")
axes[2].scatter(target_xy[0], target_xy[1], color="#E7298A", s=40, label="active target")
axes[2].set_title("Example Trial Hand Trajectory")
axes[2].set_xlabel("Hand x")
axes[2].set_ylabel("Hand y")
axes[2].axis("equal")
axes[2].legend(frameon=False, loc="best")

plt.tight_layout()"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## Condition Tuning

Individual neurons are strongly condition-dependent. This view plots a few movement-modulated neurons across the most common reach conditions.
"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """selected_conditions = top_conditions[:4]
selected_neurons = np.argsort(movement_modulation)[-4:]
condition_colors = {
    condition: plt.cm.hsv(condition_meta.loc[condition, "reach_angle"] / (2 * np.pi) + 0.5)
    for condition in selected_conditions
}

fig, axes = plt.subplots(2, 2, figsize=(14, 8), sharex=True, sharey=True)

for ax, neuron_idx in zip(axes.flat, selected_neurons):
    neuron_id = session.spikes.columns[neuron_idx]
    for condition in selected_conditions:
        mask = aligned_trials["trial_id"].map(trial_to_condition).eq(condition).to_numpy()
        psth = np.nanmean(spikes[mask, :, neuron_idx], axis=0) / (session.bin_width_ms / 1000.0)
        ax.plot(time_ms, psth, lw=2, color=condition_colors[condition], label=condition)

    ax.axvline(0, color="black", ls="--", lw=1)
    ax.set_title(f"Neuron {neuron_id}")
    ax.set_xlabel("Time from move onset (ms)")
    ax.set_ylabel("Firing rate (Hz)")

handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
plt.tight_layout()"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## Low-Dimensional Population Structure

Finally, we project condition-averaged firing rates into a low-dimensional space. The resulting trajectories show that reach conditions separate cleanly while sharing a common movement-driven flow.
"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """selected_conditions = top_conditions[:8]
condition_means = []
condition_labels = []
condition_palette = []

for condition in selected_conditions:
    mask = aligned_trials["trial_id"].map(trial_to_condition).eq(condition).to_numpy()
    if mask.sum() < 5:
        continue
    condition_means.append(np.nanmean(spikes[mask], axis=0))
    condition_labels.append(condition)
    condition_palette.append(
        plt.cm.hsv(condition_meta.loc[condition, "reach_angle"] / (2 * np.pi) + 0.5)
    )

stack = np.vstack(condition_means)
feature_means = np.nanmean(stack, axis=0, keepdims=True)
stack = np.where(np.isnan(stack), feature_means, stack)
stack = stack - stack.mean(axis=0, keepdims=True)

_, _, vt = np.linalg.svd(stack, full_matrices=False)
proj = stack @ vt[:3].T
traj_len = condition_means[0].shape[0]
traj = proj.reshape(len(condition_means), traj_len, 3)

zero_idx = np.argmin(np.abs(time_ms))

fig, ax = plt.subplots(figsize=(9, 7))
for path, color, label in zip(traj, condition_palette, condition_labels):
    ax.plot(path[:, 0], path[:, 1], color=color, lw=2, label=label)
    ax.scatter(path[0, 0], path[0, 1], color=color, s=20)
    ax.scatter(path[zero_idx, 0], path[zero_idx, 1], color=color, s=35, marker="x")

ax.set_title("Condition-Averaged Neural Trajectories (PC1 vs PC2)")
ax.set_xlabel("PC1")
ax.set_ylabel("PC2")
ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
plt.tight_layout()"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## Takeaways

- The dataset contains many repeated but distinct reach conditions, which is why condition-averaging is already informative.
- Hand speed and mean firing both ramp sharply around movement onset, which makes this a clean alignment point.
- Single-neuron tuning is structured but incomplete; low-dimensional population trajectories give a better global picture of how the reach unfolds.

From here, a natural next step is building decoder-ready design matrices from the same alignment windows used above.
"""
        )
    )

    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.12",
        },
    }
    return nb


def main() -> None:
    notebook = build_notebook()
    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    with NOTEBOOK_PATH.open("w", encoding="utf-8") as handle:
        nbf.write(notebook, handle)
    print(f"Wrote {NOTEBOOK_PATH}")


if __name__ == "__main__":
    main()
