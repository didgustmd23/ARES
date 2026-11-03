"""Inspect the geometric foot trajectories of an H1 support-foot IK reference."""

import argparse
import json
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    """Read the motion file that should be inspected without physics."""
    project_root = Path(__file__).resolve().parents[1]
    motion_dir = project_root / "data" / "motions" / "cmu" / "subject_35"
    parser = argparse.ArgumentParser(description="Inspect H1 support-foot IK geometry.")
    parser.add_argument(
        "--motion",
        type=Path,
        default=motion_dir / "h1_targets_50hz_support_ik.npz",
        help="Support-foot IK NPZ file.",
    )
    parser.add_argument(
        "--kinematics",
        type=Path,
        default=motion_dir / "h1_leg_kinematics.json",
        help="H1 link-length JSON extracted from the USD asset.",
    )
    parser.add_argument("--output_dir", type=Path, default=None, help="Report output directory.")
    return parser.parse_args()


def load_leg_lengths(path: Path) -> tuple[float, float]:
    """Load the two sagittal H1 leg lengths saved from the USD inspection."""
    joints = json.loads(path.read_text(encoding="utf-8"))["joints"]
    return (
        abs(float(joints["left_knee"]["local_pos0"][2])),
        abs(float(joints["left_ankle"]["local_pos0"][2])),
    )


def forward_kinematics(
    hip: np.ndarray,
    knee: np.ndarray,
    thigh_length: float,
    shank_length: float,
) -> np.ndarray:
    """Return ankle positions relative to the hip for the planar H1 leg model."""
    knee_angle = hip + knee
    return np.column_stack(
        (
            thigh_length * np.sin(hip) + shank_length * np.sin(knee_angle),
            -thigh_length * np.cos(hip) - shank_length * np.cos(knee_angle),
        )
    )


def build_report(
    motion_path: Path,
    kinematics_path: Path,
    output_dir: Path,
) -> tuple[dict[str, float], Path, Path]:
    """Calculate symmetry, support-height, and loop-closure checks for one cycle."""
    motion = np.load(motion_path, allow_pickle=False)
    joint_names = [str(name) for name in motion["joint_names"]]
    targets = np.asarray(motion["joint_pos"], dtype=np.float64)
    fps = float(motion["fps"])
    indices = {name: index for index, name in enumerate(joint_names)}
    required = ("left_hip_pitch", "left_knee", "right_hip_pitch", "right_knee")
    missing = [name for name in required if name not in indices]
    if missing:
        raise KeyError(f"Missing joints in motion: {', '.join(missing)}")

    thigh_length, shank_length = load_leg_lengths(kinematics_path)
    left = forward_kinematics(
        targets[:, indices["left_hip_pitch"]],
        targets[:, indices["left_knee"]],
        thigh_length,
        shank_length,
    )
    right = forward_kinematics(
        targets[:, indices["right_hip_pitch"]],
        targets[:, indices["right_knee"]],
        thigh_length,
        shank_length,
    )

    # The retargeter uses a half-cycle offset between sides and a 50/50 support plan.
    frame_count = len(targets)
    half_cycle = frame_count // 2
    left_stance = np.arange(frame_count) / frame_count < 0.5
    right_stance = ~left_stance
    right_at_left_phase = np.roll(right, -half_cycle, axis=0)

    report = {
        "frames": float(frame_count),
        "fps": fps,
        "cycle_seconds": frame_count / fps,
        "left_x_range_m": float(np.ptp(left[:, 0])),
        "right_x_range_m": float(np.ptp(right[:, 0])),
        "left_support_height_std_m": float(np.std(left[left_stance, 1])),
        "right_support_height_std_m": float(np.std(right[right_stance, 1])),
        "left_right_phase_rmse_m": float(np.sqrt(np.mean((left - right_at_left_phase) ** 2))),
        "left_loop_gap_m": float(np.linalg.norm(left[0] - left[-1])),
        "right_loop_gap_m": float(np.linalg.norm(right[0] - right[-1])),
        "thigh_length_m": thigh_length,
        "shank_length_m": shank_length,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "h1_support_ik_reference_report.json"
    plot_path = output_dir / "h1_support_ik_reference_plot.png"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Render a physics-free plot so direct-playback falls cannot hide the target shape.
    import matplotlib.pyplot as plt

    time = np.arange(frame_count) / fps
    figure, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    axes[0].plot(time, left[:, 0], label="left ankle x")
    axes[0].plot(time, right[:, 0], label="right ankle x")
    axes[0].set_ylabel("forward position relative to hip (m)")
    axes[0].grid(True)
    axes[0].legend()
    axes[1].plot(time, left[:, 1], label="left ankle height")
    axes[1].plot(time, right[:, 1], label="right ankle height")
    axes[1].set_xlabel("cycle time (s)")
    axes[1].set_ylabel("vertical position relative to hip (m)")
    axes[1].grid(True)
    axes[1].legend()
    figure.tight_layout()
    figure.savefig(plot_path, dpi=160)
    plt.close(figure)
    return report, report_path, plot_path


def main() -> None:
    """Run the geometry-only checks and print the useful summary values."""
    args = parse_args()
    output_dir = args.output_dir or args.motion.parent
    report, report_path, plot_path = build_report(args.motion, args.kinematics, output_dir)
    print(f"Cycle: {int(report['frames'])} frames, {report['cycle_seconds']:.3f} s")
    print(
        "Ankle x range (left/right): "
        f"{report['left_x_range_m']:.3f} / {report['right_x_range_m']:.3f} m"
    )
    print(
        "Support-height std (left/right): "
        f"{report['left_support_height_std_m']:.6f} / "
        f"{report['right_support_height_std_m']:.6f} m"
    )
    print(f"Half-cycle symmetry RMSE: {report['left_right_phase_rmse_m']:.6f} m")
    print(f"Loop gap (left/right): {report['left_loop_gap_m']:.6f} / {report['right_loop_gap_m']:.6f} m")
    print(f"Report: {report_path}")
    print(f"Plot: {plot_path}")


if __name__ == "__main__":
    main()
