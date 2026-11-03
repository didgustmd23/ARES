"""환경 인스턴스별 H1 참조 모션과 텐서 캐시."""

from pathlib import Path

import numpy as np
import torch

# 변환된 사람 보행 참조 모션에서 다리 관절 목표각만 읽는다.
# 한 주기의 끝과 시작이 자연스럽게 이어지는 루프형 참조로, 반복 지점의 한쪽 다리 충격을 줄인다.
REFERENCE_MOTION_PATH = (
    Path(__file__).resolve().parents[4]
    / "data"
    / "motions"
    / "cmu"
    / "subject_35"
    / "h1_targets_50hz.npz"
)

# 기존 참조와 대칭 보정 참조를 별도 작업에서 안전하게 선택할 수 있도록 경로를 보관한다.
DEFAULT_REFERENCE_MOTION_PATH = REFERENCE_MOTION_PATH
SYMMETRIC_REFERENCE_MOTION_PATH = REFERENCE_MOTION_PATH.with_name(
    "h1_targets_50hz_symmetric_sagittal.npz"
)
# 지지 다리를 보수적으로 보정한 대칭 참조는 별도 작업에서만 선택한다.
STANCE_STABLE_REFERENCE_MOTION_PATH = REFERENCE_MOTION_PATH.with_name(
    "h1_targets_50hz_symmetric_stance_stable.npz"
)
# 원본 접지 후보를 좌우 대칭화한 50 Hz 위상표는 접지 보상 전용 작업에서만 사용한다.
SYMMETRIC_CONTACT_PHASE_PATH = REFERENCE_MOTION_PATH.with_name(
    "h1_contact_phase_50hz_symmetric.npz"
)

# H1 실제 링크 기하를 이용한 지지발 고정 IK 참조는 별도 작업에서만 선택한다.
SUPPORT_IK_REFERENCE_MOTION_PATH = REFERENCE_MOTION_PATH.with_name(
    "h1_targets_50hz_support_ik.npz"
)

# hip_roll을 좌우 거울 관계로 교정한 대칭 참조는 v36 실험에서만 선택한다.
MIRRORED_HIP_ROLL_REFERENCE_MOTION_PATH = REFERENCE_MOTION_PATH.with_name(
    "h1_targets_50hz_symmetric_hip_roll.npz"
)

# 다리 관절은 원본 모션의 순서를 유지해 H1 관절과 정확히 대응시킨다.
REFERENCE_LEG_JOINTS = (
    "left_hip_pitch",
    "right_hip_pitch",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
)

# 좌우 체중 이동에는 엉덩이 좌우 관절만 별도로 작은 보상으로 참조한다.
REFERENCE_HIP_ROLL_JOINTS = (
    "left_hip_roll",
    "right_hip_roll",
)

# 전체 다리 참조 배열에서 왼쪽·오른쪽 다리 관절이 차지하는 열을 지정한다.
LEFT_LEG_REFERENCE_COLUMNS = (0, 2, 4)
RIGHT_LEG_REFERENCE_COLUMNS = (1, 3, 5)

# 직진 로그에서 부족했던 왼쪽 무릎의 굽힘과 스윙을 직접 비교할 참조 열이다.
LEFT_KNEE_REFERENCE_COLUMN = REFERENCE_LEG_JOINTS.index("left_knee")
# 오른쪽 무릎의 대칭 참조 열을 별도로 지정해, 남은 한쪽 다리 불안정을 직접 교정한다.
RIGHT_KNEE_REFERENCE_COLUMN = REFERENCE_LEG_JOINTS.index("right_knee")

# 0.8 m/s에서 만든 참조 리듬을 기준으로 명령 속도에 따라 위상 진행 속도를 조절한다.
REFERENCE_NOMINAL_SPEED = 0.8
REFERENCE_COMMAND_SPEED_RANGE = (0.6, 1.0)


# 반복 모션의 양쪽 이웃을 사용해 순환 중앙 차분 속도를 계산한다.
def cyclic_reference_velocity(positions: np.ndarray, fps: float) -> np.ndarray:
    return (np.roll(positions, -1, axis=0) - np.roll(positions, 1, axis=0)).astype(np.float32) * (0.5 * fps)


# 하나의 환경이 사용하는 참조 배열과 GPU 텐서를 해당 환경 수명 동안 보관한다.
class ReferenceMotion:
    # 참조 파일은 환경별로 한 번 읽고 같은 관절 순서의 자세·속도를 준비한다.
    def __init__(self, path: Path, velocity_mode: str = "gradient"):
        self.path = path.resolve()
        with np.load(self.path, allow_pickle=False) as data:
            names = tuple(data["joint_names"].tolist())
            self.leg_positions = data["joint_pos"][:, [names.index(n) for n in REFERENCE_LEG_JOINTS]].astype(np.float32)
            self.hip_roll_positions = data["joint_pos"][:, [names.index(n) for n in REFERENCE_HIP_ROLL_JOINTS]].astype(np.float32)
            self.fps = float(data["fps"])
        if self.leg_positions.shape[0] < 2 or not np.isfinite(self.fps) or self.fps <= 0:
            raise ValueError(f"참조 모션 프레임 수 또는 fps가 잘못됐습니다: {self.path}")
        # v19 기준 차분과 기존 순환 차분 실험을 설정으로 구분한다.
        if velocity_mode == "gradient":
            self.leg_velocities = np.gradient(self.leg_positions, 1.0 / self.fps, axis=0).astype(np.float32)
        elif velocity_mode == "cyclic":
            self.leg_velocities = cyclic_reference_velocity(self.leg_positions, self.fps)
        else:
            raise ValueError(f"지원하지 않는 참조 속도 계산: {velocity_mode}")
        self.lower_body_positions = np.column_stack((
            self.hip_roll_positions[:, 0], self.leg_positions[:, 0],
            self.leg_positions[:, 2], self.leg_positions[:, 4],
            self.hip_roll_positions[:, 1], self.leg_positions[:, 1],
            self.leg_positions[:, 3], self.leg_positions[:, 5],
        )).astype(np.float32)
        self.tensors = {}
        self.phase_cache = {}
        self.contact_balance_cache = {}

    # 같은 환경 안에서 배열 종류와 장치별 텐서를 한 번만 만든다.
    def tensor(self, name: str, device) -> torch.Tensor:
        key = (name, str(device))
        if key not in self.tensors:
            self.tensors[key] = torch.tensor(getattr(self, name), device=device, dtype=torch.float32)
        return self.tensors[key]

    # 접지 위상 실험도 환경 자체의 캐시를 사용해 다른 Task와 공유하지 않는다.
    def contact_phase(self, path: Path, device) -> torch.Tensor:
        key = ("contact_phase", str(path.resolve()), str(device))
        if key not in self.tensors:
            with np.load(path, allow_pickle=False) as data:
                phase = np.stack((data["left_contact"], data["right_contact"]), axis=1)
            self.tensors[key] = torch.tensor(phase, device=device, dtype=torch.bool)
        return self.tensors[key]


# 참조 경로는 설정 객체에만 저장하고 다른 환경이나 모듈 전역 상태를 바꾸지 않는다.
def set_reference_motion(cfg, path: Path) -> None:
    cfg.reference_motion_path = str(path.resolve())


# 최초 보상·관측 호출 때 참조를 읽어 환경 인스턴스에 붙이고 이후 재사용한다.
def get_reference_motion(env) -> ReferenceMotion:
    if not hasattr(env, "_ares_reference_motion"):
        env._ares_reference_motion = ReferenceMotion(
            Path(env.cfg.reference_motion_path), env.cfg.reference_velocity_mode,
        )
    return env._ares_reference_motion
