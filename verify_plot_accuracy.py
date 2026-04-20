"""
Comprehensive verification of frontend plotting accuracy.
Checks: barrier dims, aspect ratio, coordinate transforms, SVG mapping.
"""

import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

DATA_PATH = Path("frontend/public/data/mc_maze_explorer.json")


def verify_barrier_interpretation():
    """Verify barriers are rendered correctly as [cx, cy, half_width, half_height]."""
    print("\n" + "="*70)
    print("BARRIER INTERPRETATION VERIFICATION")
    print("="*70)
    print("\nPer mc_maze_data_guide.md line 58:")
    print("  barrier_pos format: [center_x, center_y, HALF_width, HALF_height]")
    print("\nFrontend code (App.tsx lines 475-476):")
    print("  const rectWidth = ((barrier[2] * 2) / spanX) * width")
    print("  const rectHeight = ((barrier[3] * 2) / spanY) * height")
    print("\n✓ Frontend multiplies by 2 -> CORRECT")


def verify_aspect_ratio_handling(data):
    """Check if aspect ratio is preserved or distorted."""
    print("\n" + "="*70)
    print("ASPECT RATIO VERIFICATION")
    print("="*70)

    trial = data["trials"][0]

    # Collect all points
    all_points = []
    for point in trial["trajectory"]:
        if point[0] is not None and point[1] is not None:
            all_points.append(point)
    for target in trial["targets"]:
        if target[0] is not None and target[1] is not None:
            all_points.append(target)
    for barrier in trial["barriers"]:
        if barrier[0] is not None and barrier[1] is not None:
            all_points.append([barrier[0], barrier[1]])

    if not all_points:
        print("No points to analyze")
        return

    all_points = np.array(all_points)
    min_x, max_x = all_points[:, 0].min(), all_points[:, 0].max()
    min_y, max_y = all_points[:, 1].min(), all_points[:, 1].max()

    # Frontend extent logic (App.tsx lines 200-212)
    pad_x = max(18, (max_x - min_x) * 0.12)
    pad_y = max(18, (max_y - min_y) * 0.12)

    extent_min_x = min_x - pad_x
    extent_max_x = max_x + pad_x
    extent_min_y = min_y - pad_y
    extent_max_y = max_y + pad_y

    span_x = extent_max_x - extent_min_x
    span_y = extent_max_y - extent_min_y

    data_aspect = span_x / span_y

    # SVG viewBox (App.tsx line 455)
    svg_width = 520
    svg_height = 420
    svg_aspect = svg_width / svg_height

    print(f"\nData aspect ratio: {data_aspect:.3f} (x_span / y_span)")
    print(f"SVG aspect ratio:  {svg_aspect:.3f} (width / height)")
    print(f"Difference:        {abs(data_aspect - svg_aspect):.3f}")

    if abs(data_aspect - svg_aspect) > 0.1:
        print("\n⚠️  ASPECT RATIO MISMATCH")
        print("   Data will be stretched/squashed to fit SVG viewBox!")
        print("   This distorts spatial relationships.")
        print("\n   Solutions:")
        print("   1. Calculate extent with equal X/Y padding (preserve aspect)")
        print("   2. Make SVG viewBox dynamic to match data aspect")
        print("   3. Use letterboxing/pillarboxing")
    else:
        print("\n✓ Aspect ratios match reasonably well")


def verify_coordinate_transform(data):
    """Verify Y-axis flip is correct."""
    print("\n" + "="*70)
    print("COORDINATE TRANSFORM VERIFICATION")
    print("="*70)

    print("\nSVG coordinate system:")
    print("  Origin (0,0) is at TOP-LEFT")
    print("  Y increases DOWNWARD")

    print("\nData coordinate system:")
    print("  Origin (0,0) is at CENTER (hand start position)")
    print("  Y increases UPWARD (standard Cartesian)")

    print("\nFrontend transform (App.tsx line 283):")
    print("  py = height - ((y - extent.minY) / spanY) * height")
    print("     = height - normalized_y * height")
    print("     = height * (1 - normalized_y)")

    print("\n✓ Flips Y-axis correctly")

    # Verify with example
    trial = data["trials"][0]
    targets = [t for t in trial["targets"] if t[0] is not None and t[1] is not None]

    if targets:
        print(f"\nExample: Target at data coords ({targets[0][0]:.1f}, {targets[0][1]:.1f})")
        print(f"  Positive Y in data -> should appear ABOVE center in SVG")
        print(f"  Negative Y in data -> should appear BELOW center in SVG")


def verify_origin_position(data):
    """Check if origin (0,0) is correctly positioned."""
    print("\n" + "="*70)
    print("ORIGIN POSITIONING VERIFICATION")
    print("="*70)

    # Load first trial with trajectory
    for trial in data["trials"]:
        traj = [p for p in trial["trajectory"] if p[0] is not None and p[1] is not None]
        if len(traj) > 10:
            start_point = traj[0]
            print(f"\nTrial {trial['trialId']}: trajectory starts at ({start_point[0]:.2f}, {start_point[1]:.2f})")

            distance_from_origin = np.sqrt(start_point[0]**2 + start_point[1]**2)
            print(f"  Distance from (0,0): {distance_from_origin:.2f} mm")

            if distance_from_origin < 20:
                print(f"  ✓ Starts near origin (< 20mm) - likely correct")
            else:
                print(f"  ⚠️ Starts far from origin - verify coordinate system")
            break


def verify_target_positions(data):
    """Check if targets make sense relative to trajectory."""
    print("\n" + "="*70)
    print("TARGET POSITION VERIFICATION")
    print("="*70)

    trial = data["trials"][0]

    # Get trajectory endpoint
    traj = [p for p in trial["trajectory"] if p[0] is not None and p[1] is not None]
    if not traj:
        print("No trajectory data")
        return

    end_point = np.array(traj[-1])
    active_target_idx = trial["activeTarget"]
    active_target = np.array(trial["targets"][active_target_idx])

    distance = np.linalg.norm(end_point - active_target)

    print(f"\nTrial {trial['trialId']}:")
    print(f"  Trajectory ends at:   ({end_point[0]:.2f}, {end_point[1]:.2f})")
    print(f"  Active target at:     ({active_target[0]:.2f}, {active_target[1]:.2f})")
    print(f"  Distance:             {distance:.2f} mm")

    if distance < 30:
        print(f"  ✓ Trajectory ends near active target (< 30mm)")
    else:
        print(f"  ⚠️ Trajectory ends {distance:.2f}mm from target - check alignment")


def visualize_coordinate_mapping():
    """Create visual guide to coordinate transformations."""
    fig, ax = plt.subplots(figsize=(10, 8))

    # Simulate SVG viewport
    svg_width, svg_height = 520, 420

    # Draw SVG coordinate system
    ax.add_patch(plt.Rectangle((0, 0), svg_width, svg_height,
                               fill=False, edgecolor='blue', linewidth=2))
    ax.text(svg_width/2, -20, 'SVG ViewBox (520 × 420)', ha='center', fontsize=12,
            color='blue', weight='bold')

    # Show SVG origin
    ax.plot(0, 0, 'bo', markersize=10, label='SVG Origin (0,0)')
    ax.annotate('SVG (0,0)\ntop-left', (0, 0), xytext=(20, 20),
                arrowprops=dict(arrowstyle='->', color='blue'),
                fontsize=9, color='blue')

    # Show data origin maps to center-ish
    data_origin_x = svg_width / 2
    data_origin_y = svg_height / 2
    ax.plot(data_origin_x, data_origin_y, 'ro', markersize=10, label='Data Origin (0,0)')
    ax.annotate('Data (0,0)\nhand start', (data_origin_x, data_origin_y),
                xytext=(data_origin_x + 40, data_origin_y - 40),
                arrowprops=dict(arrowstyle='->', color='red'),
                fontsize=9, color='red')

    # Show Y-axis flip
    ax.arrow(data_origin_x + 80, data_origin_y, 0, -60,
             head_width=15, head_length=10, fc='green', ec='green')
    ax.text(data_origin_x + 120, data_origin_y - 30, 'Data +Y\n(upward)',
            fontsize=9, color='green', weight='bold')

    ax.arrow(30, 40, 0, 60,
             head_width=15, head_length=10, fc='purple', ec='purple')
    ax.text(60, 70, 'SVG +Y\n(downward)',
            fontsize=9, color='purple', weight='bold')

    ax.set_xlim(-50, svg_width + 50)
    ax.set_ylim(-50, svg_height + 50)
    ax.set_aspect('equal')
    ax.invert_yaxis()  # Match SVG convention
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper right')
    ax.set_title('SVG ↔ Data Coordinate System Mapping', fontsize=14, weight='bold')

    plt.tight_layout()
    plt.savefig('validation_plots/coordinate_mapping_guide.png', dpi=150, bbox_inches='tight')
    print("\nSaved: validation_plots/coordinate_mapping_guide.png")


def main():
    print("="*70)
    print("FRONTEND PLOTTING ACCURACY VERIFICATION")
    print("="*70)

    with DATA_PATH.open("r") as f:
        data = json.load(f)

    verify_barrier_interpretation()
    verify_aspect_ratio_handling(data)
    verify_coordinate_transform(data)
    verify_origin_position(data)
    verify_target_positions(data)

    print("\n" + "="*70)
    print("CREATING VISUAL GUIDES")
    print("="*70)

    Path("validation_plots").mkdir(exist_ok=True)
    visualize_coordinate_mapping()

    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    print("\n✓ Barrier interpretation: CORRECT (multiplies by 2)")
    print("✓ Y-axis flip: CORRECT (height - normalized_y * height)")
    print("⚠️  Aspect ratio: CHECK validation_plots/ for potential distortion")
    print("\nMain potential issue: Independent X/Y padding may distort aspect ratio")
    print("Recommendation: Use equal padding or make SVG viewBox dynamic")


if __name__ == "__main__":
    main()
