"""CMU ASF/AMC 보행 모션을 Unitree H1 관절 목표각으로 변환한다."""

import argparse
from pathlib import Path

import numpy as np


# H1 정책과 같은 19개 관절 순서다.
H1_JOINT_NAMES = (
    "left_hip_yaw",
    "right_hip_yaw",
    "torso",
    "left_hip_roll",
    "right_hip_roll",
    "left_shoulder_pitch",
    "right_shoulder_pitch",
    "left_hip_pitch",
    "right_hip_pitch",
    "left_shoulder_roll",
    "right_shoulder_roll",
    "left_knee",
    "right_knee",
    "left_shoulder_yaw",
    "right_shoulder_yaw",
    "left_ankle",
    "right_ankle",
    "left_elbow",
    "right_elbow",
)

# ARES H1 환경의 기본 서 있는 자세를 사용한다.
H1_DEFAULT_POS = np.array(
    [
        0.0, 0.0, 0.0, 0.0, 0.0,
        0.28, 0.28, -0.28, -0.28,
        0.0, 0.0, 0.79, 0.79,
        0.0, 0.0, -0.52, -0.52,
        0.52, 0.52,
    ],
    dtype=np.float64,
)

# H1 관절 제한 범위를 넘어가는 목표각을 잘라 안전하게 만든다.
H1_LOWER_LIMITS = np.array(
    [
        -0.43, -0.43, -2.35, -0.43, -0.43,
        -2.87, -2.87, -1.57, -1.57,
        -0.34, -3.11, -0.26, -0.26,
        -1.30, -4.45, -0.87, -0.87,
        -1.25, -1.25,
    ],
    dtype=np.float64,
)

H1_UPPER_LIMITS = np.array(
    [
        0.43, 0.43, 2.35, 0.43, 0.43,
        2.87, 2.87, 1.57, 1.57,
        3.11, 0.34, 2.05, 2.05,
        4.45, 1.30, 0.52, 0.52,
        2.61, 2.61,
    ],
    dtype=np.float64,
)

# 50 Hz 참조 모션에서 처음·마지막 자세가 거의 같은 보행 한 주기를 사용한다.
LOOP_START_FRAME = 59
LOOP_END_FRAME = 115

# (사람 관절, AMC 회전축 번호, H1 관절, 부호, 움직임 배율)이다.
# 첫 재생에서 좌우·굽힘 방향이 반대이면 부호만 -1.0으로 바꾼다.
JOINT_MAPPINGS = (
    ("lfemur", 2, "left_hip_yaw", 1.0, 0.25),
    ("rfemur", 2, "right_hip_yaw", 1.0, 0.25),
    ("lowerback", 2, "torso", 1.0, 0.25),
    ("lfemur", 1, "left_hip_roll", -1.0, 0.35),
    ("rfemur", 1, "right_hip_roll", 1.0, 0.35),
    ("lhumerus", 0, "left_shoulder_pitch", 1.0, 0.30),
    ("rhumerus", 0, "right_shoulder_pitch", 1.0, 0.30),
    ("lfemur", 0, "left_hip_pitch", 1.0, 0.50),
    ("rfemur", 0, "right_hip_pitch", 1.0, 0.50),
    ("lhumerus", 1, "left_shoulder_roll", 1.0, 0.30),
    ("rhumerus", 1, "right_shoulder_roll", 1.0, 0.30),
    ("ltibia", 0, "left_knee", 1.0, 0.50),
    ("rtibia", 0, "right_knee", 1.0, 0.50),
    ("lhumerus", 2, "left_shoulder_yaw", 1.0, 0.30),
    ("rhumerus", 2, "right_shoulder_yaw", 1.0, 0.30),
    ("lfoot", 0, "left_ankle", 1.0, 0.50),
    ("rfoot", 0, "right_ankle", 1.0, 0.50),
    ("lradius", 0, "left_elbow", 1.0, 0.50),
    ("rradius", 0, "right_elbow", 1.0, 0.50),
)


def load_amc(path: Path) -> list[dict[str, np.ndarray]]:
    """AMC 파일을 프레임별 관절 각도 딕셔너리 목록으로 읽는다."""
    frames: list[dict[str, np.ndarray]] = []
    current_frame: dict[str, np.ndarray] | None = None

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()

        # ASF/AMC 메타데이터와 빈 줄은 무시한다.
        if not line or line.startswith("#") or line.startswith(":"):
            continue

        # 숫자만 있는 줄은 새 프레임의 시작이다.
        if line.isdigit():
            if current_frame is not None:
                frames.append(current_frame)
            current_frame = {}
            continue

        if current_frame is None:
            continue

        parts = line.split()
        current_frame[parts[0]] = np.array(parts[1:], dtype=np.float64)

    if current_frame is not None:
        frames.append(current_frame)

    if not frames:
        raise ValueError(f"AMC 프레임을 읽지 못했습니다: {path}")

    return frames


def build_h1_targets(frames: list[dict[str, np.ndarray]]) -> np.ndarray:
    """사람 모션의 첫 프레임을 H1 기본 자세에 맞춰 상대 관절 움직임만 변환한다."""
    targets = np.tile(H1_DEFAULT_POS, (len(frames), 1))
    h1_index = {name: index for index, name in enumerate(H1_JOINT_NAMES)}

    for source_joint, axis, h1_joint, sign, scale in JOINT_MAPPINGS:
        if any(source_joint not in frame for frame in frames):
            raise KeyError(f"AMC 파일에 필요한 관절이 없습니다: {source_joint}")

        source_degrees = np.array([frame[source_joint][axis] for frame in frames])

        # 첫 프레임과의 차이만 사용해 사람·H1의 기본 자세 차이를 줄인다.
        relative_radians = np.deg2rad(source_degrees - source_degrees[0])

        target_index = h1_index[h1_joint]
        targets[:, target_index] += sign * scale * relative_radians

    return np.clip(targets, H1_LOWER_LIMITS, H1_UPPER_LIMITS)


def resample_targets(
    targets: np.ndarray,
    source_fps: float = 120.0,
    target_fps: float = 50.0,
) -> np.ndarray:
    """120 Hz CMU 모션을 H1 제어 주기와 같은 50 Hz로 선형 보간한다."""
    source_time = np.arange(len(targets), dtype=np.float64) / source_fps
    target_count = int(round(source_time[-1] * target_fps)) + 1
    target_time = np.arange(target_count, dtype=np.float64) / target_fps

    return np.column_stack(
        [
            np.interp(target_time, source_time, targets[:, joint_index])
            for joint_index in range(targets.shape[1])
        ]
    )


# 좌우 sagittal 관절 파형을 반 주기만큼 이동시켜 평균내고, 한쪽 다리에 치우친 원본 보행을 대칭화한다.
def symmetrize_sagittal_gait(targets: np.ndarray) -> np.ndarray:
    symmetric_targets = targets.copy()
    joint_indices = {name: index for index, name in enumerate(H1_JOINT_NAMES)}
    sagittal_pairs = (
        ("left_hip_pitch", "right_hip_pitch"),
        ("left_knee", "right_knee"),
        ("left_ankle", "right_ankle"),
    )
    half_cycle_shift = len(targets) // 2

    for left_name, right_name in sagittal_pairs:
        left_index = joint_indices[left_name]
        right_index = joint_indices[right_name]

        # 오른쪽 파형을 왼쪽 위상으로 옮긴 뒤 평균내고, 평균 파형을 다시 반 주기 이동해 오른쪽에 배치한다.
        right_at_left_phase = np.roll(targets[:, right_index], -half_cycle_shift)
        shared_waveform = 0.5 * (targets[:, left_index] + right_at_left_phase)
        symmetric_targets[:, left_index] = shared_waveform
        symmetric_targets[:, right_index] = np.roll(shared_waveform, half_cycle_shift)

    return np.clip(symmetric_targets, H1_LOWER_LIMITS, H1_UPPER_LIMITS)


# 매 프레임에서 더 펴진 무릎을 지지 다리로 보고, 그 다리를 기본 자세 쪽으로 약하게 보정한다.
def stabilize_stance_leg_targets(targets: np.ndarray, blend: float) -> np.ndarray:
    if not 0.0 <= blend <= 1.0:
        raise ValueError("--stance_blend는 0.0과 1.0 사이여야 합니다.")

    stabilized_targets = targets.copy()
    joint_indices = {name: index for index, name in enumerate(H1_JOINT_NAMES)}
    left_leg_indices = [
        joint_indices["left_hip_pitch"],
        joint_indices["left_knee"],
        joint_indices["left_ankle"],
    ]
    right_leg_indices = [
        joint_indices["right_hip_pitch"],
        joint_indices["right_knee"],
        joint_indices["right_ankle"],
    ]
    left_knee = joint_indices["left_knee"]
    right_knee = joint_indices["right_knee"]

    # H1 무릎 각도가 더 작은 쪽을 더 펴진 지지 다리로 간주한다.
    left_is_stance = targets[:, left_knee] <= targets[:, right_knee]
    for frame_index, is_left_stance in enumerate(left_is_stance):
        stance_indices = left_leg_indices if is_left_stance else right_leg_indices
        stabilized_targets[frame_index, stance_indices] = (
            (1.0 - blend) * targets[frame_index, stance_indices]
            + blend * H1_DEFAULT_POS[stance_indices]
        )

    return np.clip(stabilized_targets, H1_LOWER_LIMITS, H1_UPPER_LIMITS)


# 기존 참조를 보존하면서 대칭화 결과를 별도 NPZ로 생성할 수 있도록 명령행 인자를 받는다.
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CMU AMC 모션을 H1 참조 NPZ로 리타게팅한다.")
    parser.add_argument("--output", type=Path, default=None, help="생성할 NPZ 경로")
    parser.add_argument(
        "--symmetrize_sagittal",
        action="store_true",
        help="좌우 hip pitch·knee·ankle 파형을 반 주기 기준으로 대칭화한다.",
    )
    # 지지 다리의 목표를 보수적으로 만들어, 독립 관절각 변환이 만드는 불안정한 지지를 줄인다.
    parser.add_argument(
        "--stabilize_stance",
        action="store_true",
        help="더 펴진 지지 다리의 hip pitch·knee·ankle을 기본 자세 쪽으로 보정한다.",
    )
    parser.add_argument(
        "--stance_blend",
        type=float,
        default=0.25,
        help="지지 다리 보정 비율(기본값: 0.25)",
    )
    return parser.parse_args()


def main() -> None:
    """AMC 입력을 읽고 50 Hz H1 관절 목표각 파일을 저장한다."""
    args = parse_args()
    project_root = Path(__file__).resolve().parents[1]
    motion_dir = project_root / "data" / "motions" / "cmu" / "subject_35"
    input_path = motion_dir / "35_01.amc"
    default_output_name = "h1_targets_50hz.npz"
    if args.symmetrize_sagittal:
        default_output_name = "h1_targets_50hz_symmetric_sagittal.npz"
    if args.stabilize_stance:
        default_output_name = "h1_targets_50hz_symmetric_stance_stable.npz"
    output_path = args.output or motion_dir / default_output_name

    frames = load_amc(input_path)
    targets_120hz = build_h1_targets(frames)
    targets_50hz = resample_targets(targets_120hz)

    # 반복 연결 때 관절 목표가 튀지 않도록 검증된 한 보행 주기만 추출한다.
    loop_targets_50hz = targets_50hz[LOOP_START_FRAME : LOOP_END_FRAME + 1]

    # 대칭화는 루프 구간에만 적용해 기존 참조 파일과 실험을 완전히 분리한다.
    if args.symmetrize_sagittal:
        loop_targets_50hz = symmetrize_sagittal_gait(loop_targets_50hz)

    # 대칭화 후 지지 다리를 보정해, 좌우 대칭과 보수적 지지 목표를 함께 유지한다.
    if args.stabilize_stance:
        loop_targets_50hz = stabilize_stance_leg_targets(
            loop_targets_50hz,
            args.stance_blend,
        )

    np.savez(
        output_path,
        joint_names=np.array(H1_JOINT_NAMES),
        joint_pos=loop_targets_50hz.astype(np.float32),
        fps=np.float32(50.0),
        source_path=str(input_path),
        sagittal_symmetrized=np.bool_(args.symmetrize_sagittal),
        stance_stabilized=np.bool_(args.stabilize_stance),
        stance_blend=np.float32(args.stance_blend),
    )

    print(f"입력 프레임: {len(frames)}개 (120 Hz)")
    print(f"출력 프레임: {len(loop_targets_50hz)}개 (50 Hz)")
    print(f"저장 파일: {output_path}")
    print("관절별 최소값:", np.round(loop_targets_50hz.min(axis=0), 3))
    print("관절별 최대값:", np.round(loop_targets_50hz.max(axis=0), 3))


if __name__ == "__main__":
    main()
