"""
Validate frontend plotting methodology by comparing with ground truth matplotlib plots.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "frontend/public/data/mc_maze_explorer.json"


def load_data():
    with DATA_PATH.open("r") as f:
        return json.load(f)


def plot_trial_comparison(trial_data, save_path=None):
    """
    Plot a trial using matplotlib with the same logic as the frontend.
    This lets us verify the coordinate transformations are correct.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

    # Extract data
    trajectory = np.array(
        [[p[0], p[1]] for p in trial_data["trajectory"] if p[0] is not None and p[1] is not None]
    )
    targets = np.array(
        [[t[0], t[1]] for t in trial_data["targets"] if t[0] is not None and t[1] is not None]
    )
    barriers = [
        b for b in trial_data["barriers"]
        if all(x is not None for x in b)
    ]
    active_target_idx = trial_data["activeTarget"]

    # Left plot: Direct matplotlib (ground truth)
    ax1.set_title("Ground Truth (Matplotlib)", fontsize=14, weight='bold')
    ax1.set_aspect('equal')
    ax1.grid(True, alpha=0.3)
    ax1.axhline(0, color='gray', linewidth=0.5, alpha=0.5)
    ax1.axvline(0, color='gray', linewidth=0.5, alpha=0.5)

    # Plot trajectory
    if len(trajectory) > 0:
        ax1.plot(trajectory[:, 0], trajectory[:, 1], 'g-', linewidth=2, label='Trajectory', alpha=0.8)
        ax1.plot(trajectory[0, 0], trajectory[0, 1], 'wo', markersize=8, markeredgecolor='gray',
                 markeredgewidth=1.5, label='Start', zorder=5)

    # Plot origin
    ax1.plot(0, 0, 'ko', markersize=10, label='Origin', zorder=5)

    # Plot targets
    for idx, target in enumerate(targets):
        if idx == active_target_idx:
            ax1.plot(target[0], target[1], 'yo', markersize=14, label='Active Target',
                    markeredgecolor='orange', markeredgewidth=2, zorder=4)
        else:
            ax1.plot(target[0], target[1], 'bo', markersize=10, label='Target' if idx == 0 else '',
                    alpha=0.6, zorder=4)

    # Plot barriers
    for barrier in barriers:
        x, y, param3, param4 = barrier
        # Try both interpretations
        rect = plt.Rectangle(
            (x - param3, y - param4),  # Assuming param3/4 are half-widths
            param3 * 2,
            param4 * 2,
            facecolor='red',
            edgecolor='darkred',
            alpha=0.4,
            linewidth=1.5
        )
        ax1.add_patch(rect)

    ax1.legend(loc='upper right', fontsize=9)
    ax1.set_xlabel('X position (mm?)', fontsize=10)
    ax1.set_ylabel('Y position (mm?)', fontsize=10)

    # Right plot: Simulating frontend extent calculation
    ax2.set_title("Frontend Extent Logic Simulation", fontsize=14, weight='bold')
    ax2.set_aspect('equal')
    ax2.grid(True, alpha=0.3)

    # Replicate pointExtent logic
    all_points = []
    all_points.extend(trajectory.tolist())
    all_points.extend(targets.tolist())
    all_points.extend([[b[0], b[1]] for b in barriers])

    if len(all_points) > 0:
        all_points = np.array(all_points)
        min_x, max_x = all_points[:, 0].min(), all_points[:, 0].max()
        min_y, max_y = all_points[:, 1].min(), all_points[:, 1].max()

        pad_x = max(18, (max_x - min_x) * 0.12)
        pad_y = max(18, (max_y - min_y) * 0.12)

        extent_min_x = min_x - pad_x
        extent_max_x = max_x + pad_x
        extent_min_y = min_y - pad_y
        extent_max_y = max_y + pad_y

        ax2.axvline(extent_min_x, color='purple', linestyle='--', alpha=0.5, label='Extent bounds')
        ax2.axvline(extent_max_x, color='purple', linestyle='--', alpha=0.5)
        ax2.axhline(extent_min_y, color='purple', linestyle='--', alpha=0.5)
        ax2.axhline(extent_max_y, color='purple', linestyle='--', alpha=0.5)

        ax2.set_xlim(extent_min_x, extent_max_x)
        ax2.set_ylim(extent_min_y, extent_max_y)

        print(f"\nExtent calculation:")
        print(f"  X range: [{min_x:.2f}, {max_x:.2f}] -> [{extent_min_x:.2f}, {extent_max_x:.2f}]")
        print(f"  Y range: [{min_y:.2f}, {max_y:.2f}] -> [{extent_min_y:.2f}, {extent_max_y:.2f}]")
        print(f"  X span: {extent_max_x - extent_min_x:.2f}")
        print(f"  Y span: {extent_max_y - extent_min_y:.2f}")
        print(f"  Aspect ratio: {(extent_max_x - extent_min_x) / (extent_max_y - extent_min_y):.3f}")

    # Plot same elements on right
    if len(trajectory) > 0:
        ax2.plot(trajectory[:, 0], trajectory[:, 1], 'g-', linewidth=2, alpha=0.8)
    ax2.plot(0, 0, 'ko', markersize=10, zorder=5)
    for idx, target in enumerate(targets):
        if idx == active_target_idx:
            ax2.plot(target[0], target[1], 'yo', markersize=14,
                    markeredgecolor='orange', markeredgewidth=2, zorder=4)
        else:
            ax2.plot(target[0], target[1], 'bo', markersize=10, alpha=0.6, zorder=4)

    for barrier in barriers:
        x, y, param3, param4 = barrier
        rect = plt.Rectangle(
            (x - param3, y - param4),
            param3 * 2,
            param4 * 2,
            facecolor='red',
            edgecolor='darkred',
            alpha=0.4,
            linewidth=1.5
        )
        ax2.add_patch(rect)

    ax2.legend(loc='upper right', fontsize=9)
    ax2.set_xlabel('X position (mm?)', fontsize=10)
    ax2.set_ylabel('Y position (mm?)', fontsize=10)

    plt.suptitle(f"Trial {trial_data['trialId']} - Condition: {trial_data['condition']}",
                 fontsize=16, weight='bold', y=0.98)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"\nSaved plot to {save_path}")
    else:
        plt.show()

    plt.close()


def analyze_barrier_format(data):
    """
    Analyze barrier data to determine if param3/param4 are half-widths or full widths.
    """
    print("\n" + "="*70)
    print("BARRIER FORMAT ANALYSIS")
    print("="*70)

    all_barriers = []
    for trial in data["trials"][:50]:  # Sample first 50 trials
        for barrier in trial["barriers"]:
            if all(x is not None for x in barrier):
                all_barriers.append(barrier)

    if not all_barriers:
        print("No valid barriers found!")
        return

    all_barriers = np.array(all_barriers)

    print(f"\nSampled {len(all_barriers)} barriers from first 50 trials")
    print(f"\nBarrier format: [x, y, param3, param4]")
    print(f"\nParam3 (width param) statistics:")
    print(f"  Min:    {all_barriers[:, 2].min():.4f}")
    print(f"  Max:    {all_barriers[:, 2].max():.4f}")
    print(f"  Mean:   {all_barriers[:, 2].mean():.4f}")
    print(f"  Median: {np.median(all_barriers[:, 2]):.4f}")

    print(f"\nParam4 (height param) statistics:")
    print(f"  Min:    {all_barriers[:, 3].min():.4f}")
    print(f"  Max:    {all_barriers[:, 3].max():.4f}")
    print(f"  Mean:   {all_barriers[:, 3].mean():.4f}")
    print(f"  Median: {np.median(all_barriers[:, 3]):.4f}")

    print("\nSample barriers:")
    for i, barrier in enumerate(all_barriers[:5]):
        print(f"  {i+1}. x={barrier[0]:7.2f}, y={barrier[1]:7.2f}, "
              f"param3={barrier[2]:6.2f}, param4={barrier[3]:6.2f}")

    print("\nInterpretation guide:")
    print("  - If param3/param4 are typically < 20: likely HALF-widths")
    print("  - If param3/param4 are typically 20-100: likely FULL widths")
    print("  - Frontend currently treats them as HALF-widths (multiplies by 2)")


def analyze_coordinate_ranges(data):
    """
    Analyze coordinate ranges across all trials.
    """
    print("\n" + "="*70)
    print("COORDINATE RANGE ANALYSIS")
    print("="*70)

    all_traj_x, all_traj_y = [], []
    all_target_x, all_target_y = [], []

    for trial in data["trials"]:
        for point in trial["trajectory"]:
            if point[0] is not None and point[1] is not None:
                all_traj_x.append(point[0])
                all_traj_y.append(point[1])

        for target in trial["targets"]:
            if target[0] is not None and target[1] is not None:
                all_target_x.append(target[0])
                all_target_y.append(target[1])

    print(f"\nTrajectory coordinates:")
    print(f"  X range: [{min(all_traj_x):.2f}, {max(all_traj_x):.2f}]")
    print(f"  Y range: [{min(all_traj_y):.2f}, {max(all_traj_y):.2f}]")

    print(f"\nTarget coordinates:")
    print(f"  X range: [{min(all_target_x):.2f}, {max(all_target_x):.2f}]")
    print(f"  Y range: [{min(all_target_y):.2f}, {max(all_target_y):.2f}]")

    print(f"\nCoordinate system notes:")
    print(f"  - Origin (0, 0) should be visible in most trials")
    print(f"  - Y-axis is flipped in SVG (SVG has y=0 at top)")
    print(f"  - Frontend does: py = height - ((y - minY) / spanY) * height")


def main():
    print("Loading data from:", DATA_PATH)
    data = load_data()

    print(f"\nDataset summary:")
    print(f"  Total trials: {len(data['trials'])}")
    print(f"  Total units: {len(data['units']['all'])}")

    # Analyze barrier format
    analyze_barrier_format(data)

    # Analyze coordinate ranges
    analyze_coordinate_ranges(data)

    # Plot a few example trials
    print("\n" + "="*70)
    print("GENERATING VALIDATION PLOTS")
    print("="*70)

    output_dir = PROJECT_ROOT / "validation_plots"
    output_dir.mkdir(exist_ok=True)

    # Plot first 3 trials
    for i in range(min(3, len(data["trials"]))):
        trial = data["trials"][i]
        save_path = output_dir / f"trial_{trial['trialId']}_validation.png"
        print(f"\nPlotting trial {trial['trialId']}...")
        print(f"  Condition: {trial['condition']}")
        print(f"  Targets: {trial['numTargets']}, Barriers: {trial['numBarriers']}")
        plot_trial_comparison(trial, save_path=save_path)

    print("\n" + "="*70)
    print("VALIDATION COMPLETE")
    print("="*70)
    print(f"\nCheck plots in: {output_dir}")
    print("\nKey things to verify:")
    print("  1. Origin (0,0) is positioned correctly")
    print("  2. Targets are at expected locations relative to origin")
    print("  3. Trajectory starts near origin and ends near active target")
    print("  4. Barriers don't extend beyond expected bounds")
    print("  5. Aspect ratio looks reasonable (not stretched)")


if __name__ == "__main__":
    main()
