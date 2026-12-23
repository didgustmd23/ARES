"""Sim-to-Sim(MuJoCo) 실행에 쓰는 시뮬레이터 비의존 보조 함수.

Isaac Lab·MuJoCo·torch 없이 NumPy만으로 import할 수 있어야 한다(CPU 단위 테스트용).
v52 s43(`ARES-H1-Walk-Stand-Phase-Hold-v0`) 정책이 학습 때 본 관측을 같은 식으로 다시 만든다.
값의 출처는 채택 실행 폴더의 `params/env.yaml`과 `source/ares/tasks/h1_walk/*.py`다.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np


# ---- 경로 ----

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# 채택 기준 v52 s43 실행 폴더와 내보낸 정책(TorchScript)이다.
ADOPTED_RUN_DIR = (
    PROJECT_ROOT
    / "logs"
    / "rsl_rl"
    / "ARES_h1_walk"
    / "2026-11-05_20-49-43_imitation_v52_phase_hold_seed43_1000iter"
)
ADOPTED_POLICY_PATH = ADOPTED_RUN_DIR / "exported" / "policy.pt"

# v43 이후 모든 Task가 쓰는 좌우 대칭 참조 모션이다.
REFERENCE_PATH = (
    PROJECT_ROOT
    / "data"
    / "motions"
    / "cmu"
    / "subject_35"
    / "h1_targets_50hz_symmetric_sagittal.npz"
)

# MuJoCo Menagerie unitree_h1 장면 파일이다(data/mujoco/unitree_h1/SOURCE.txt에 출처 기록).
MUJOCO_SCENE_PATH = PROJECT_ROOT / "data" / "mujoco" / "unitree_h1" / "scene.xml"


# ---- 관절 순서와 제어 설정 (params/env.yaml) ----

# Isaac Lab이 h1_minimal.usd에서 읽은 관절 순서다. 정책의 관절 관측·행동은 모두 이 순서다.
# 출처: 기록 CSV의 joint_pos_* 열 순서(record_h1_gait.py가 robot.joint_names 순서로 쓴다).
ISAAC_JOINT_ORDER = (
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
NUM_JOINTS = len(ISAAC_JOINT_ORDER)

# 관절 이름 끝부분(좌우 접두어 제외)별 기본 자세(rad)다. init_state.joint_pos.
DEFAULT_POSE_BY_SUFFIX = {
    "hip_yaw": 0.0,
    "hip_roll": 0.0,
    "hip_pitch": -0.28,
    "knee": 0.79,
    "ankle": -0.52,
    "torso": 0.0,
    "shoulder_pitch": 0.28,
    "shoulder_roll": 0.0,
    "shoulder_yaw": 0.0,
    "elbow": 0.52,
}

# 관절 이름 끝부분별 PD 게인과 토크 한계다(actuators.legs·feet·arms, ImplicitActuator).
# (강성 Nm/rad, 감쇠 Nm·s/rad, 토크 한계 Nm)
PD_BY_SUFFIX = {
    "hip_yaw": (150.0, 5.0, 300.0),
    "hip_roll": (150.0, 5.0, 300.0),
    "hip_pitch": (200.0, 5.0, 300.0),
    "knee": (200.0, 5.0, 300.0),
    "torso": (200.0, 5.0, 300.0),
    "ankle": (20.0, 4.0, 100.0),
    "shoulder_pitch": (40.0, 10.0, 300.0),
    "shoulder_roll": (40.0, 10.0, 300.0),
    "shoulder_yaw": (40.0, 10.0, 300.0),
    "elbow": (40.0, 10.0, 300.0),
}

# 행동 → 관절 목표 변환(JointPositionAction: 목표 = 기본 자세 + 0.5 × 행동, clip 없음)
ACTION_SCALE = 0.5

# 물리 0.005 s × 4 = 정책 0.02 s(50 Hz)
PHYSICS_DT = 0.005
DECIMATION = 4
POLICY_DT = PHYSICS_DT * DECIMATION

# 에피소드 시작 자세: 몸통 높이 1.05 m, 회전 없음(init_state)
INITIAL_BASE_HEIGHT = 1.05

# reset_base 이벤트의 초기 몸통 속도 무작위 범위(선속도 xyz, 각속도 roll·pitch·yaw 모두 ±0.5)
RESET_VELOCITY_RANGE = 0.5

# base_contact 종료: torso_link 접촉력이 1 N을 넘으면 실패 종료
BASE_CONTACT_THRESHOLD = 1.0


# 관절 이름에서 좌우 접두어를 뗀 끝부분을 돌려준다(torso는 그대로).
def joint_suffix(name: str) -> str:
    for prefix in ("left_", "right_"):
        if name.startswith(prefix):
            return name[len(prefix):]
    return name


# Isaac 관절 순서의 기본 자세 배열(19)을 만든다.
def default_joint_positions() -> np.ndarray:
    values = [DEFAULT_POSE_BY_SUFFIX[joint_suffix(name)] for name in ISAAC_JOINT_ORDER]
    return np.asarray(values, dtype=np.float64)


# Isaac 관절 순서의 강성·감쇠·토크 한계 배열(각 19)을 만든다.
def pd_gains() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    table = np.asarray(
        [PD_BY_SUFFIX[joint_suffix(name)] for name in ISAAC_JOINT_ORDER],
        dtype=np.float64,
    )
    return table[:, 0].copy(), table[:, 1].copy(), table[:, 2].copy()


# 정책 행동(19)을 관절 목표각으로 바꾼다.
def action_to_joint_targets(action: np.ndarray, default_pos: np.ndarray) -> np.ndarray:
    return default_pos + ACTION_SCALE * np.asarray(action, dtype=np.float64)


# 명시적 PD 토크를 계산하고 토크 한계로 자른다. 목표 관절 속도는 0이다(ImplicitActuator와 같은 식).
def pd_torque(
    target_pos: np.ndarray,
    joint_pos: np.ndarray,
    joint_vel: np.ndarray,
    stiffness: np.ndarray,
    damping: np.ndarray,
    effort_limit: np.ndarray,
) -> np.ndarray:
    torque = stiffness * (target_pos - joint_pos) - damping * joint_vel
    return np.clip(torque, -effort_limit, effort_limit)


# ---- 관절 이름 매핑 ----

# target_names 순서의 각 이름이 source_names의 몇 번째인지 찾는다.
# 누락·중복이 있으면 실행 전에 거절한다(순서를 숫자로 하드코딩하지 않기 위해).
def name_index_map(source_names, target_names) -> np.ndarray:
    source = list(source_names)

    duplicates = sorted({name for name in source if source.count(name) > 1})
    if duplicates:
        raise ValueError(f"관절 이름이 중복됐습니다: {duplicates}")

    missing = [name for name in target_names if name not in source]
    if missing:
        raise ValueError(f"모델에 없는 관절입니다: {missing}")

    return np.asarray([source.index(name) for name in target_names], dtype=np.int64)


# ---- 회전 (쿼터니언 w, x, y, z) ----

# 쿼터니언을 3×3 회전 행렬로 바꾼다(몸통 → 월드).
def quat_to_matrix(quat_wxyz) -> np.ndarray:
    w, x, y, z = np.asarray(quat_wxyz, dtype=np.float64) / np.linalg.norm(quat_wxyz)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


# 월드 좌표계 벡터를 몸통 좌표계로 옮긴다(Isaac Lab quat_apply_inverse와 같은 뜻).
def world_to_body(quat_wxyz, vector_world) -> np.ndarray:
    return quat_to_matrix(quat_wxyz).T @ np.asarray(vector_world, dtype=np.float64)


# 몸통 좌표계에서 본 중력 방향(단위 벡터)이다.
def projected_gravity(quat_wxyz) -> np.ndarray:
    return world_to_body(quat_wxyz, (0.0, 0.0, -1.0))


# 몸통 질량 중심의 선속도·각속도를 몸통 좌표계로 계산한다(Isaac Lab root_com_*_vel_b와 같은 뜻).
# origin_lin_vel_world: 몸통 원점의 월드 선속도(MuJoCo free joint qvel[0:3])
# ang_vel_body: 몸통 좌표계 각속도(MuJoCo free joint qvel[3:6])
# com_offset_world: 몸통 원점 → 질량 중심 벡터(월드 좌표계, MuJoCo xipos - xpos)
def base_com_velocity_body(
    quat_wxyz,
    origin_lin_vel_world,
    ang_vel_body,
    com_offset_world,
) -> tuple[np.ndarray, np.ndarray]:
    rotation = quat_to_matrix(quat_wxyz)
    ang_vel_body = np.asarray(ang_vel_body, dtype=np.float64)
    ang_vel_world = rotation @ ang_vel_body

    # 강체 위 다른 점의 속도: v_com = v_origin + ω × r
    com_vel_world = np.asarray(origin_lin_vel_world, dtype=np.float64) + np.cross(
        ang_vel_world, np.asarray(com_offset_world, dtype=np.float64)
    )
    return rotation.T @ com_vel_world, ang_vel_body


# ---- 참조 모션과 위상 (flat_env_cfg.ref_frame_ids, reference_motion.ReferenceMotion) ----

# 참조 다리 관절 순서(REFERENCE_LEG_JOINTS)와 엉덩이 좌우 관절(REFERENCE_HIP_ROLL_JOINTS)
REFERENCE_LEG_JOINTS = (
    "left_hip_pitch",
    "right_hip_pitch",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
)
REFERENCE_HIP_ROLL_JOINTS = ("left_hip_roll", "right_hip_roll")

# v52 위상 설정(params/env.yaml): 위상 배율, 속도 지수, 정지 중 위상 멈춤
REFERENCE_PHASE_RATE = 1.84
REFERENCE_SPEED_EXPONENT = 0.5
REFERENCE_FREEZE_WHEN_STANDING = True
REFERENCE_NOMINAL_SPEED = 0.8
REFERENCE_COMMAND_SPEED_RANGE = (0.6, 1.0)
REFERENCE_FREEZE_COMMAND_SPEED = 0.06


# 참조 파일에서 다리·엉덩이 좌우 목표와 하체 관측 8개를 ReferenceMotion과 같은 순서로 읽는다.
# 하체 관측 순서: 왼쪽 hip_roll·hip_pitch·knee·ankle, 오른쪽 hip_roll·hip_pitch·knee·ankle
def load_reference(path: Path = REFERENCE_PATH) -> dict[str, np.ndarray | float]:
    with np.load(path, allow_pickle=False) as data:
        names = tuple(data["joint_names"].tolist())
        joint_pos = data["joint_pos"]
        fps = float(data["fps"])

    leg = joint_pos[:, [names.index(n) for n in REFERENCE_LEG_JOINTS]].astype(np.float32)
    hip_roll = joint_pos[:, [names.index(n) for n in REFERENCE_HIP_ROLL_JOINTS]].astype(np.float32)

    lower_body = np.column_stack(
        (
            hip_roll[:, 0], leg[:, 0], leg[:, 2], leg[:, 4],
            hip_roll[:, 1], leg[:, 1], leg[:, 3], leg[:, 5],
        )
    ).astype(np.float32)

    if leg.shape[0] < 2 or not math.isfinite(fps) or fps <= 0:
        raise ValueError(f"참조 모션 프레임 수 또는 fps가 잘못됐습니다: {path}")

    return {"fps": fps, "leg_positions": leg, "lower_body_positions": lower_body}


# 명령 속도에 따른 참조 리듬 배율 k = (clamp(|v_xy|, 0.6, 1.0) / 0.8)^0.5
# Isaac Lab은 float32 텐서로 계산하므로 같은 정밀도로 계산한다.
def reference_speed_factor(command) -> np.float32:
    low, high = REFERENCE_COMMAND_SPEED_RANGE
    command_xy = np.asarray(command, dtype=np.float32)[:2]
    speed = np.clip(np.linalg.norm(command_xy), np.float32(low), np.float32(high))
    ratio = np.float32(speed) / np.float32(REFERENCE_NOMINAL_SPEED)
    return np.float32(ratio ** np.float32(REFERENCE_SPEED_EXPONENT))


# 한 환경의 참조 위상을 Isaac Lab과 같은 규칙으로 진행한다.
# - 에피소드 시작(reset) 위상 0, 프레임 = floor(위상) mod 프레임 수
# - 한 정책 스텝마다 위상 += step_dt × fps × k × 위상 배율 × (정지 아니면 1, 정지면 0)
# - Isaac Lab은 env.step 안에서 에피소드 스텝을 올린 뒤 관측을 계산하므로,
#   스텝 t → t+1 진행에는 스텝 t에 적용한 명령을 쓴다.
class ReferencePhase:
    def __init__(self, num_frames: int, fps: float, step_dt: float = POLICY_DT):
        self.num_frames = int(num_frames)
        self.fps = float(fps)
        self.step_dt = float(step_dt)
        self.phase = 0.0

    def reset(self) -> None:
        self.phase = 0.0

    def frame(self) -> int:
        return int(math.floor(self.phase)) % self.num_frames

    def advance(self, command) -> None:
        gate = np.float32(1.0)
        if REFERENCE_FREEZE_WHEN_STANDING:
            speed = np.linalg.norm(np.asarray(command, dtype=np.float32)[:2])
            gate = np.float32(1.0 if speed >= REFERENCE_FREEZE_COMMAND_SPEED else 0.0)

        # Isaac Lab은 float32 텐서에 왼쪽부터 차례로 곱해 누적한다(ref_frame_ids).
        # 프레임 경계에서 반올림이 달라지지 않도록 같은 순서·정밀도로 계산한다.
        increase = np.float32(1.0)
        increase = np.float32(increase * np.float32(self.step_dt))
        increase = np.float32(increase * np.float32(self.fps))
        increase = np.float32(increase * reference_speed_factor(command))
        increase = np.float32(increase * gate)
        increase = np.float32(increase * np.float32(REFERENCE_PHASE_RATE))
        self.phase = float(np.float32(np.float32(self.phase) + increase))


# ---- 정책 관측 (params/env.yaml observations.policy, 79개) ----

# 관측 항목 이름과 차원(연결 순서)이다.
OBSERVATION_LAYOUT = (
    ("base_lin_vel", 3),
    ("base_ang_vel", 3),
    ("projected_gravity", 3),
    ("velocity_commands", 3),
    ("joint_pos", NUM_JOINTS),
    ("joint_vel", NUM_JOINTS),
    ("actions", NUM_JOINTS),
    ("reference_motion_phase", 2),
    ("reference_lower_body_pose", 8),
)
OBSERVATION_DIM = sum(dim for _, dim in OBSERVATION_LAYOUT)


# 관측 항목 이름 → 79개 벡터 안의 구간(slice)
def observation_slices() -> dict[str, slice]:
    slices = {}
    start = 0
    for name, dim in OBSERVATION_LAYOUT:
        slices[name] = slice(start, start + dim)
        start += dim
    return slices


# 정책 관측 79개를 만든다. 관절 값은 모두 Isaac 관절 순서다. 관측 잡음은 넣지 않는다(재생 설정).
# joint_pos는 절대 각도를 받아 기본 자세를 뺀다(joint_pos_rel). joint_vel은 기본 속도 0이라 그대로다.
# last_action은 직전 정책 출력(clip 전)이고, 에피소드 첫 스텝은 0이다.
def build_policy_observation(
    *,
    base_lin_vel_b,
    base_ang_vel_b,
    gravity_b,
    command,
    joint_pos,
    joint_vel,
    last_action,
    default_pos,
    reference_frame: int,
    reference: dict,
) -> np.ndarray:
    lower_body = reference["lower_body_positions"]
    num_frames = lower_body.shape[0]

    # 위상은 프레임 번호로 계산한다(ref_phase_obs: 2π × frame / 프레임 수)
    phase = 2.0 * math.pi * reference_frame / num_frames
    phase_obs = (math.sin(phase), math.cos(phase))

    parts = (
        np.asarray(base_lin_vel_b, dtype=np.float64),
        np.asarray(base_ang_vel_b, dtype=np.float64),
        np.asarray(gravity_b, dtype=np.float64),
        np.asarray(command, dtype=np.float64),
        np.asarray(joint_pos, dtype=np.float64) - default_pos,
        np.asarray(joint_vel, dtype=np.float64),
        np.asarray(last_action, dtype=np.float64),
        np.asarray(phase_obs, dtype=np.float64),
        lower_body[reference_frame].astype(np.float64),
    )

    observation = np.concatenate(parts).astype(np.float32)
    if observation.shape != (OBSERVATION_DIM,):
        raise ValueError(f"관측 차원이 {OBSERVATION_DIM}이 아닙니다: {observation.shape}")
    return observation


# ---- 접지 시간 (Isaac Lab ContactSensor current_contact_time·current_air_time) ----

# 발마다 현재 접지 지속 시간과 현재 공중 지속 시간을 물리 스텝 단위로 센다.
class ContactTimer:
    def __init__(self, num_feet: int):
        self.contact_time = np.zeros(num_feet)
        self.air_time = np.zeros(num_feet)

    def reset(self) -> None:
        self.contact_time[:] = 0.0
        self.air_time[:] = 0.0

    def update(self, in_contact, dt: float) -> None:
        in_contact = np.asarray(in_contact, dtype=bool)
        self.contact_time = np.where(in_contact, self.contact_time + dt, 0.0)
        self.air_time = np.where(in_contact, 0.0, self.air_time + dt)


# ---- 추적성 ----

# 파일 SHA256(정책·참조·모델 식별용)
def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()
