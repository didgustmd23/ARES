"""Build a physically feasible H1 lower-body reference from the CMU gait cycle."""

import argparse
import json
from pathlib import Path

import numpy as np

from retarget_cmu_h1 import (
    H1_DEFAULT_POS,
    H1_JOINT_NAMES,
    H1_LOWER_LIMITS,
    H1_UPPER_LIMITS,
    LOOP_END_FRAME,
    LOOP_START_FRAME,
    build_h1_targets,
    load_amc,
    resample_targets,
    symmetrize_sagittal_gait,
)


def parse_args() -> argparse.Namespace:
    """Read settings for the separate support-foot IK reference file."""
    parser = argparse.ArgumentParser(
        description="Create an H1 support-foot IK reference from the CMU gait cycle."
    )
    parser.add_argument("--speed", type=float, default=0.8, help="Forward speed in m/s.")
    parser.add_argument(
        "--hip_height",
        type=float,
        default=0.72,
        help="Hip-pitch joint height above the ground in metres.",
    )
    parser.add_argument("--output", type=Path, default=None, help="Output NPZ path.")
    return parser.parse_args()


def load_leg_lengths(path: Path) -> tuple[float, float]:
    """Read the hip-to-knee and knee-to-ankle lengths from the H1 USD extraction."""
    data = json.loads(path.read_text(encoding="utf-8"))
    joints = data["joints"]

    # The extracted joint origins are expressed on the parent link.
    thigh_length = abs(float(joints["left_knee"]["local_pos0"][2]))
    shank_length = abs(float(joints["left_ankle"]["local_pos0"][2]))
    if thigh_length <= 0.0 or shank_length <= 0.0:
        raise ValueError("Could not read positive H1 leg lengths from the kinematics JSON.")
    return thigh_length, shank_length


def smoothstep(value: float) -> float:
    """Return a zero-velocity interpolation for the swing-foot motion."""
    clipped = float(np.clip(value, 0.0, 1.0))
    return clipped * clipped * (3.0 - 2.0 * clipped)


def support_foot_x(phase: float, half_step: float) -> float:
    """Return ankle x relative to the hip for one alternating support cycle.

    The first half is stance: while the pelvis moves forward, the planted foot
    moves backward in hip coordinates.  The second half is swing: the foot
    returns forward smoothly for its next contact.
    """
    if phase < 0.5:
        return half_step * (1.0 - 4.0 * phase)
    return -half_step + 2.0 * half_step * smoothstep((phase - 0.5) / 0.5)


def solve_planar_leg_ik(
    foot_x: float,
    hip_height: float,
    thigh_length: float,
    shank_length: float,
) -> tuple[float, float]:
    """Solve H1 hip-pitch and knee angles for an ankle target in the sagittal plane."""
    distance_squared = foot_x * foot_x + hip_height * hip_height
    cosine_knee = (
        distance_squared - thigh_length * thigh_length - shank_length * shank_length
    ) / (2.0 * thigh_length * shank_length)
    knee = float(np.arccos(np.clip(cosine_knee, -1.0, 1.0)))
    hip = float(
        np.arctan2(-hip_height, foot_x)
        + np.pi / 2.0
        - np.arctan2(
            shank_length * np.sin(knee),
            thigh_length + shank_length * np.cos(knee),
        )
    )
    return hip, knee


def build_support_ik_targets(
    seed_targets: np.ndarray,
    speed: float,
    hip_height: float,
    thigh_length: float,
    shank_length: float,
    fps: float = 50.0,
) -> np.ndarray:
    """Replace only sagittal leg targets with an alternating, foot-fixed IK gait."""
    if speed <= 0.0:
        raise ValueError("--speed must be positive.")
    if not abs(thigh_length - shank_length) < hip_height < thigh_length + shank_length:
        raise ValueError("--hip_height is outside the reachable H1 leg workspace.")

    targets = seed_targets.copy()
    indices = {name: index for index, name in enumerate(H1_JOINT_NAMES)}
    cycle_seconds = len(targets) / fps

    # One leg returns to the same phase once per cycle.  During one stance half
    # the pelvis travels speed * cycle_seconds / 2, so the ankle uses half of it
    # on either side of the hip to keep its world position fixed.
    reachable_half_step = np.sqrt((thigh_length + shank_length - 0.02) ** 2 - hip_height**2)
    half_step = min(speed * cycle_seconds / 4.0, reachable_half_step)

    for frame_index in range(len(targets)):
        base_phase = frame_index / len(targets)
        for side, phase_offset in (("left", 0.0), ("right", 0.5)):
            phase = (base_phase + phase_offset) % 1.0
            foot_x = support_foot_x(phase, half_step)
            hip, knee = solve_planar_leg_ik(
                foot_x,
                hip_height,
                thigh_length,
                shank_length,
            )

            hip_index = indices[f"{side}_hip_pitch"]
            knee_index = indices[f"{side}_knee"]
            ankle_index = indices[f"{side}_ankle"]

            # Preserve the default foot pitch while hip and knee solve the ankle position.
            default_leg_sum = H1_DEFAULT_POS[hip_index] + H1_DEFAULT_POS[knee_index]
            targets[frame_index, hip_index] = hip
            targets[frame_index, knee_index] = knee
            targets[frame_index, ankle_index] = (
                H1_DEFAULT_POS[ankle_index] - (hip + knee - default_leg_sum)
            )

    return np.clip(targets, H1_LOWER_LIMITS, H1_UPPER_LIMITS)


def main() -> None:
    """Create a separate 50 Hz reference that can be inspected before training."""
    args = parse_args()
    project_root = Path(__file__).resolve().parents[1]
    motion_dir = project_root / "data" / "motions" / "cmu" / "subject_35"
    amc_path = motion_dir / "35_01.amc"
    kinematics_path = motion_dir / "h1_leg_kinematics.json"
    output_path = args.output or motion_dir / "h1_targets_50hz_support_ik.npz"

    frames = load_amc(amc_path)
    direct_targets = resample_targets(build_h1_targets(frames))
    cycle_targets = direct_targets[LOOP_START_FRAME : LOOP_END_FRAME + 1]

    # Keep the CMU-derived upper body and lateral posture, while removing the
    # asymmetric direct mapping only from the sagittal lower-body chain.
    symmetric_seed = symmetrize_sagittal_gait(cycle_targets)
    thigh_length, shank_length = load_leg_lengths(kinematics_path)
    targets = build_support_ik_targets(
        symmetric_seed,
        args.speed,
        args.hip_height,
        thigh_length,
        shank_length,
    )

    np.savez(
        output_path,
        joint_names=np.array(H1_JOINT_NAMES),
        joint_pos=targets.astype(np.float32),
        fps=np.float32(50.0),
        source_path=str(amc_path),
        retarget_mode=np.array("support_foot_ik"),
        speed=np.float32(args.speed),
        hip_height=np.float32(args.hip_height),
        thigh_length=np.float32(thigh_length),
        shank_length=np.float32(shank_length),
    )

    print(f"CMU input frames: {len(frames)} (120 Hz)")
    print(f"H1 cycle frames: {len(targets)} (50 Hz)")
    print(f"H1 links: thigh={thigh_length:.3f} m, shank={shank_length:.3f} m")
    print(f"Output file: {output_path}")


if __name__ == "__main__":
    main()
