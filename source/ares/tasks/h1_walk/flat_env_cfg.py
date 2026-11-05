"""ARES 전용 Unitree H1 보행 환경 설정과 보상 함수. v39까지의 환경이 여기 있고, v41·v42는 experimental_env_cfg.py에 있다(현재 기준선 v42)."""
import torch

from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from isaaclab_tasks.core.velocity import mdp
from isaaclab_tasks.core.velocity.config.h1.flat_env_cfg import H1FlatEnvCfg
from isaaclab_tasks.core.velocity.config.h1.rough_env_cfg import H1Rewards

# 참조 경로와 데이터 접근자는 환경별 상태 관리 모듈에서 가져온다.
from .reference_motion import (
    DEFAULT_REFERENCE_MOTION_PATH, SYMMETRIC_REFERENCE_MOTION_PATH,
    REFERENCE_LEG_JOINTS, REFERENCE_HIP_ROLL_JOINTS,
    LEFT_LEG_REFERENCE_COLUMNS, RIGHT_LEG_REFERENCE_COLUMNS,
    LEFT_KNEE_REFERENCE_COLUMN, RIGHT_KNEE_REFERENCE_COLUMN,
    REFERENCE_NOMINAL_SPEED, REFERENCE_COMMAND_SPEED_RANGE,
    get_reference_motion, set_reference_motion,
)


# 참조 위상 멈춤 실험(v52)에서 정지 명령으로 보는 전진·옆 명령 크기 상한(m/s)이다.
# 걷기 명령은 0.6 m/s 이상이라 겹치지 않는다.
REFERENCE_FREEZE_COMMAND_SPEED = 0.06


# 명령 속도에 따른 참조 리듬 배율 k = (속도 / 0.8)^지수다. 지수가 None인 기존 환경은 지수 1(속도에 정비례)로 계산한다.
def reference_speed_factor(env, command_name: str) -> torch.Tensor:
    command_speed = torch.linalg.norm(
        env.command_manager.get_command(command_name)[:, :2],
        dim=1,
    ).clamp(*REFERENCE_COMMAND_SPEED_RANGE)
    exponent = env.cfg.reference_speed_exponent
    return (command_speed / REFERENCE_NOMINAL_SPEED) ** (1.0 if exponent is None else exponent)


# 명령 속도에 맞춰 연속적으로 진행한 참조 모션 프레임 번호를 반환한다.
def ref_frame_ids(
    env,
    command_name: str,
    num_frames: int,
) -> torch.Tensor:
    reference = get_reference_motion(env)
    phase_caches = reference.phase_cache
    device_key = str(env.device)
    episode_steps = env.episode_length_buf

    # 새 환경 수나 새 GPU에서 시작하면 각 환경의 참조 위상을 초기화한다.
    if (
        device_key not in phase_caches
        or phase_caches[device_key]["phase"].shape != episode_steps.shape
    ):
        phase_caches[device_key] = {
            "phase": torch.zeros_like(episode_steps, dtype=torch.float32),
            # 첫 관측은 참조 모션의 0번 프레임에서 시작하도록 현재 에피소드 스텝을 기준값으로 저장한다.
            "last_episode_steps": episode_steps.clone(),
        }

    phase_cache = phase_caches[device_key]
    previous_steps = phase_cache["last_episode_steps"]
    reset_envs = episode_steps < previous_steps
    new_steps = episode_steps > previous_steps

    # 에피소드가 끝난 환경은 새 보행 주기를 참조 모션의 첫 프레임부터 시작한다.
    phase_cache["phase"][reset_envs] = 0.0

    # 명령 속도가 빠를수록 참조 모션도 빠르게, 느릴수록 천천히 진행한다.
    speed_factor = reference_speed_factor(env, command_name)
    step_increase = (episode_steps - previous_steps).clamp_min(0).float()

    # 정지 중 위상 멈춤 설정(v52)이면 정지 명령인 환경은 위상을 진행하지 않는다.
    # 다시 걷기 명령이 오면 멈췄던 위상에서 이어 간다. 기본값(False)은 기존 동작 그대로다.
    phase_gate = torch.ones_like(speed_factor)
    if env.cfg.reference_freeze_when_standing:
        command = env.command_manager.get_command(command_name)
        command_speed = torch.linalg.norm(command[:, :2], dim=1)
        phase_gate = (command_speed >= REFERENCE_FREEZE_COMMAND_SPEED).float()

    phase_cache["phase"][new_steps] += (
        step_increase[new_steps]
        * env.step_dt
        * reference.fps
        * speed_factor[new_steps]
        * phase_gate[new_steps]
        # 실험 환경이 지정한 배율만큼 참조 위상을 더 빠르게 진행한다.
        * env.cfg.reference_phase_rate
    )
    phase_cache["last_episode_steps"] = episode_steps.clone()

    return torch.remainder(torch.floor(phase_cache["phase"]).long(), num_frames)


# 정책이 현재 참조 보행 주기의 어느 시점인지 알 수 있도록 sin/cos 위상을 관측으로 제공한다.
def ref_phase_obs(
    env,
    command_name: str,
) -> torch.Tensor:
    frame_ids = ref_frame_ids(
        env,
        command_name,
        get_reference_motion(env).leg_positions.shape[0],
    )
    phase = 2.0 * torch.pi * frame_ids.float() / get_reference_motion(env).leg_positions.shape[0]
    return torch.stack((torch.sin(phase), torch.cos(phase)), dim=1)


# 정책에 현재 위상의 좌우 하체 목표 관절각을 직접 제공해, 위상에서 목표를 추측할 필요를 없앤다.
def ref_lower_body_obs(
    env,
    command_name: str,
) -> torch.Tensor:
    reference_motion = get_reference_motion(env).tensor("lower_body_positions", env.device)
    frame_ids = ref_frame_ids(
        env,
        command_name,
        reference_motion.shape[0],
    )
    return reference_motion[frame_ids]


# 현재 H1 다리 자세가 사람 보행 참조 모션의 같은 시점과 가까울수록 보상한다.
def ref_leg_pose_reward(
    env,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    std: float,
) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]

    # CPU에 저장된 참조 모션을 처음 한 번만 GPU 텐서로 옮긴다.
    reference_motion = get_reference_motion(env).tensor("leg_positions", env.device)

    # 명령 속도에 맞춰 진행한 참조 모션의 현재 프레임을 고른다.
    frame_ids = ref_frame_ids(
        env,
        command_name,
        reference_motion.shape[0],
    )
    reference_pos = reference_motion[frame_ids]

    # 현재 H1 다리 자세와 참조 자세의 평균 제곱 오차를 계산한다.
    current_pos = asset.data.joint_pos[:, asset_cfg.joint_ids]
    squared_error = torch.mean(torch.square(current_pos - reference_pos), dim=1)

    # 오차가 작을수록 1에 가까운 보상을 만들고, 이동 명령일 때만 적용한다.
    reward = torch.exp(-squared_error / (std * std))
    moving = torch.linalg.norm(env.command_manager.get_command(command_name)[:, :2], dim=1) > 0.1
    return reward * moving


# 왼쪽 무릎 하나를 참조 위상에 맞춰 추종시켜, 좌우 지지 시간과 무릎 진폭의 비대칭을 교정한다.
def ref_left_knee_pose_reward(
    env,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    std: float,
) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]

    # 기존 다리 자세 보상과 동일한 GPU 참조 텐서를 공유한다.
    reference_motion = get_reference_motion(env).tensor("leg_positions", env.device)
    frame_ids = ref_frame_ids(
        env,
        command_name,
        reference_motion.shape[0],
    )
    target_position = reference_motion[frame_ids, LEFT_KNEE_REFERENCE_COLUMN]
    current_position = asset.data.joint_pos[:, asset_cfg.joint_ids].squeeze(-1)
    squared_error = torch.square(current_position - target_position)

    reward = torch.exp(-squared_error / (std * std))
    moving = torch.linalg.norm(env.command_manager.get_command(command_name)[:, :2], dim=1) > 0.1
    return reward * moving


# 오른쪽 무릎의 참조 자세 오차를 별도로 줄여 과도한 굽힘과 남은 절뚝임을 교정한다.
def ref_right_knee_pose_reward(
    env,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    std: float,
) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]

    reference_motion = get_reference_motion(env).tensor("leg_positions", env.device)
    frame_ids = ref_frame_ids(
        env,
        command_name,
        reference_motion.shape[0],
    )
    target_position = reference_motion[frame_ids, RIGHT_KNEE_REFERENCE_COLUMN]
    current_position = asset.data.joint_pos[:, asset_cfg.joint_ids].squeeze(-1)
    squared_error = torch.square(current_position - target_position)

    reward = torch.exp(-squared_error / (std * std))
    moving = torch.linalg.norm(env.command_manager.get_command(command_name)[:, :2], dim=1) > 0.1
    return reward * moving


# 직진 중 왼발과 오른발의 지지 비율이 50:50에 가까워지도록 보상한다.
def straight_contact_balance_reward(
    env,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    window_time: float,
    std: float,
    yaw_threshold: float,
    lateral_threshold: float,
) -> torch.Tensor:
    contact_sensor = env.scene.sensors[sensor_cfg.name]
    in_contact = contact_sensor.data.current_contact_time.torch[:, sensor_cfg.body_ids] > 0.0
    episode_steps = env.episode_length_buf
    device_key = str(env.device)

    # 환경 자체의 캐시에서 최근 접지 비율과 마지막 스텝을 관리한다.
    balance_caches = get_reference_motion(env).contact_balance_cache

    # 각 환경의 접지 비율과 마지막 스텝을 한 번만 만들고, 에피소드 재시작 시 중립값으로 초기화한다.
    if (
        device_key not in balance_caches
        or balance_caches[device_key]["left"].shape != episode_steps.shape
    ):
        balance_caches[device_key] = {
            "left": torch.full_like(episode_steps, 0.5, dtype=torch.float32),
            "right": torch.full_like(episode_steps, 0.5, dtype=torch.float32),
            "last_episode_steps": torch.full_like(episode_steps, -1),
        }

    cache = balance_caches[device_key]
    reset_envs = episode_steps < cache["last_episode_steps"]
    if torch.any(reset_envs):
        cache["left"][reset_envs] = 0.5
        cache["right"][reset_envs] = 0.5

    # 1초 지수 이동 평균으로 최근 지지 시간을 계산한다.
    alpha = min(env.step_dt / window_time, 1.0)
    cache["left"] = (1.0 - alpha) * cache["left"] + alpha * in_contact[:, 0].float()
    cache["right"] = (1.0 - alpha) * cache["right"] + alpha * in_contact[:, 1].float()
    cache["last_episode_steps"] = episode_steps.clone()

    # 두 비율이 같을수록 높은 보상을 준다. 최근 접지 비율 자체를 사용하므로
    # 학습 초기의 짧은 양발 지지·공중 구간도 보상 신호를 완전히 차단하지 않는다.
    contact_difference = torch.abs(cache["left"] - cache["right"])
    balance_reward = torch.exp(-torch.square(contact_difference) / (std * std))

    # 회전·횡이동 보행은 자연스러운 비대칭이 있으므로, 직진 명령에서만 이 보상을 적용한다.
    command = env.command_manager.get_command(command_name)
    moving_straight = (
        (command[:, 0] > 0.1)
        & (torch.abs(command[:, 1]) <= lateral_threshold)
        & (torch.abs(command[:, 2]) <= yaw_threshold)
    )
    return balance_reward * moving_straight


# 좌우 중 참조 오차가 더 큰 다리의 자세도 추종하도록 보상한다.
def ref_worst_leg_pose_reward(
    env,
    command_name: str,
    left_asset_cfg: SceneEntityCfg,
    right_asset_cfg: SceneEntityCfg,
    std: float,
) -> torch.Tensor:
    robot = env.scene[left_asset_cfg.name]

    # 기존 자세 보상과 같은 GPU 참조 텐서를 재사용한다.
    reference_motion = get_reference_motion(env).tensor("leg_positions", env.device)

    # 자세 보상과 같은 누적 위상을 사용해 두 보상이 서로 충돌하지 않게 한다.
    frame_ids = ref_frame_ids(
        env,
        command_name,
        reference_motion.shape[0],
    )

    # 왼쪽과 오른쪽 다리의 참조 오차를 각각 계산한다.
    left_target = reference_motion[frame_ids][:, LEFT_LEG_REFERENCE_COLUMNS]
    right_target = reference_motion[frame_ids][:, RIGHT_LEG_REFERENCE_COLUMNS]
    left_current = robot.data.joint_pos[:, left_asset_cfg.joint_ids]
    right_current = robot.data.joint_pos[:, right_asset_cfg.joint_ids]
    left_error = torch.mean(torch.square(left_current - left_target), dim=1)
    right_error = torch.mean(torch.square(right_current - right_target), dim=1)

    # 더 큰 쪽 오차를 사용해 한쪽 다리의 부정확한 동작이 가려지지 않게 한다.
    worst_side_error = torch.maximum(left_error, right_error)
    reward = torch.exp(-worst_side_error / (std * std))
    moving = torch.linalg.norm(env.command_manager.get_command(command_name)[:, :2], dim=1) > 0.1
    return reward * moving


# 현재 엉덩이 좌우 자세가 사람 보행의 체중 이동 리듬과 가까울수록 보상한다.
def ref_hip_roll_pose_reward(
    env,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    std: float,
) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]

    # CPU에 저장된 참조 엉덩이 좌우 자세를 처음 한 번만 GPU 텐서로 옮긴다.
    reference_motion = get_reference_motion(env).tensor("hip_roll_positions", env.device)

    # 다리 보상과 같은 명령 연동 위상을 사용해 체중 이동과 발 스윙을 맞춘다.
    frame_ids = ref_frame_ids(
        env,
        command_name,
        reference_motion.shape[0],
    )
    reference_pos = reference_motion[frame_ids]

    # 현재 엉덩이 좌우 관절과 참조 자세의 평균 제곱 오차를 계산한다.
    current_pos = asset.data.joint_pos[:, asset_cfg.joint_ids]
    squared_error = torch.mean(torch.square(current_pos - reference_pos), dim=1)

    # 체중 이동은 안정성을 해치지 않도록 작은 보상으로만 적용한다.
    reward = torch.exp(-squared_error / (std * std))
    moving = torch.linalg.norm(env.command_manager.get_command(command_name)[:, :2], dim=1) > 0.1
    return reward * moving


# 현재 H1 다리 속도가 사람 보행 참조 모션의 같은 시점과 가까울수록 보상한다.
def ref_leg_velocity_reward(
    env,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    std: float,
    reference_columns: list[int] | None = None,
) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]

    # CPU에 저장된 참조 속도를 처음 한 번만 GPU 텐서로 옮긴다.
    reference_velocity = get_reference_motion(env).tensor("leg_velocities", env.device)

    # 자세 보상과 같은 누적 위상을 사용해 두 보상이 서로 충돌하지 않게 한다.
    frame_ids = ref_frame_ids(
        env,
        command_name,
        reference_velocity.shape[0],
    )
    # 위상을 빠르게 진행한 만큼 같은 자세 변화에 필요한 관절 속도도 커진다.
    target_velocity = reference_velocity[frame_ids] * env.cfg.reference_phase_rate
    # 속도 리듬 규칙을 쓰는 환경은 위상이 k배로 진행하므로 목표 관절 속도도 k배로 맞춘다.
    if env.cfg.reference_speed_exponent is not None:
        target_velocity = target_velocity * reference_speed_factor(env, command_name).unsqueeze(1)

    # 오른쪽 무릎처럼 일부 관절만 보상할 때 동일한 참조 열만 선택해 차원을 맞춘다.
    if reference_columns is not None:
        target_velocity = target_velocity[:, reference_columns]

    # 현재 다리 관절 속도와 참조 속도의 평균 제곱 오차를 계산한다.
    current_velocity = asset.data.joint_vel[:, asset_cfg.joint_ids]
    squared_error = torch.mean(torch.square(current_velocity - target_velocity), dim=1)

    # 속도 보상은 약하게 적용하고, 이동 명령일 때만 보상한다.
    reward = torch.exp(-squared_error / (std * std))
    moving = torch.linalg.norm(env.command_manager.get_command(command_name)[:, :2], dim=1) > 0.1
    return reward * moving

# 채택된 v19 보상 구성은 기준 파일에 고정하고 실험 항목을 추가하지 않는다.
@configclass
class AresH1V19Rewards(H1Rewards):
    """채택된 v19 기준 보상 집합. 실험 보상은 별도 파일에서 추가한다."""

    # 다리의 앞뒤 스윙 관절이 기본 자세에서 과도하게 멀어지면 감점한다.
    # -0.03은 보행 자체를 막지 않도록 작은 값으로 시작하는 실험값이다.
    leg_swing_deviation = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.03,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=[".*_hip_pitch", ".*_knee", ".*_ankle"],
            )
        },
    )

    # 균형 정책은 유지하면서 사람 보행 참조 모션의 다리 리듬에 가까워지도록 유도한다.
    reference_leg_pose = RewTerm(
        func=ref_leg_pose_reward,
        weight=0.10,
        params={
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=list(REFERENCE_LEG_JOINTS),
                preserve_order=True,
            ),
            "std": 0.35,
        },
    )

    # 좌·우 중 더 불규칙한 다리도 참조 궤적을 따르도록 약하게 추가 보상한다.
    reference_leg_worst_side_pose = RewTerm(
        func=ref_worst_leg_pose_reward,
        weight=0.03,
        params={
            "command_name": "base_velocity",
            "left_asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=["left_hip_pitch", "left_knee", "left_ankle"],
                preserve_order=True,
            ),
            "right_asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=["right_hip_pitch", "right_knee", "right_ankle"],
                preserve_order=True,
            ),
            "std": 0.35,
        },
    )

    # 직진 로그에서 진폭이 작았던 왼쪽 무릎을 별도로 참조해, 한쪽만 짧게 디디는 절뚝임을 줄인다.
    reference_left_knee_pose = RewTerm(
        func=ref_left_knee_pose_reward,
        weight=0.03,
        params={
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=["left_knee"],
                preserve_order=True,
            ),
            "std": 0.20,
        },
    )

    # 로그에서 큰 참조 오차와 과도한 가동 범위를 보인 오른쪽 무릎을 별도로 추종시킨다.
    reference_right_knee_pose = RewTerm(
        func=ref_right_knee_pose_reward,
        weight=0.04,
        params={
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=["right_knee"],
                preserve_order=True,
            ),
            "std": 0.25,
        },
    )

    # 직진 시 최근 1초의 좌우 지지 비율을 50:50으로 유도해, 왼발이 짧게 닿는 절뚝임을 줄인다.
    straight_foot_contact_balance = RewTerm(
        func=straight_contact_balance_reward,
        weight=0.05,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=["left_ankle_link", "right_ankle_link"],
                preserve_order=True,
            ),
            "window_time": 1.0,
            # 초기 접지 차이가 큰 정책에도 학습 신호가 남도록 완만한 허용 범위로 시작한다.
            "std": 0.50,
            "yaw_threshold": 0.10,
            "lateral_threshold": 0.10,
        },
    )

    # 발을 번갈아 들기 전 좌우로 체중을 옮기는 엉덩이 움직임을 약하게 유도한다.
    reference_hip_roll_pose = RewTerm(
        func=ref_hip_roll_pose_reward,
        weight=0.03,
        params={
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=list(REFERENCE_HIP_ROLL_JOINTS),
                preserve_order=True,
            ),
            "std": 0.15,
        },
    )

    # 참조 자세를 향해 급히 꺾이지 않도록 다리 관절의 움직임 속도도 약하게 유도한다.
    reference_leg_velocity = RewTerm(
        func=ref_leg_velocity_reward,
        weight=0.02,
        params={
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=list(REFERENCE_LEG_JOINTS),
                preserve_order=True,
            ),
            "std": 2.0,
        },
    )

    # 오른쪽 무릎이 참조보다 급하게 꺾이는 현상을 줄이기 위해 속도도 단일 관절로 제한한다.
    reference_right_knee_velocity = RewTerm(
        func=ref_leg_velocity_reward,
        weight=0.015,
        params={
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=["right_knee"],
                preserve_order=True,
            ),
            "std": 1.5,
            "reference_columns": [RIGHT_KNEE_REFERENCE_COLUMN],
        },
    )


# 이전 설정 파일의 보상 클래스 이름도 계속 읽을 수 있게 별칭을 유지한다.
AresH1Rewards = AresH1V19Rewards



@configclass
class AresH1WalkFlatEnvCfg(H1FlatEnvCfg):
    """기본 H1 평지 환경을 상속하는 ARES의 출발점."""

    # 기본 H1 보상 전체를 유지하면서 ARES 전용 항목을 추가한다.
    rewards: AresH1V19Rewards = AresH1V19Rewards()

    # 참조 경로와 계산 방법은 각 환경 설정에 저장한다.
    reference_motion_path: str = str(DEFAULT_REFERENCE_MOTION_PATH)
    reference_velocity_mode: str = "gradient"

    # 참조 위상 진행 배율이다. 기준 환경은 1.0이며 리듬 실험에서만 바꾼다.
    reference_phase_rate: float = 1.0

    # 속도 리듬 규칙 C의 지수다. None이면 기존 동작(위상만 속도에 정비례, 관절 속도·지지 시간 목표는 고정)을 유지한다.
    reference_speed_exponent: float | None = None

    # 정지 명령 동안 참조 위상을 멈출지 여부다(v52 실험). False면 기존처럼 정지 중에도 위상이 진행한다.
    reference_freeze_when_standing: bool = False

    def __post_init__(self):
        super().__post_init__()

        # 0.8 m/s 리듬을 중심으로 속도에 따라 참조 위상을 조절하는 전진 명령 범위다.
        self.commands.base_velocity.ranges.lin_vel_x = (0.6, 1.0)

        # 옆걸음은 아직 학습하지 않는다.
        self.commands.base_velocity.ranges.lin_vel_y = (-0.1, 0.1)

        # 완만한 좌·우 회전 명령을 추가한다.
        self.commands.base_velocity.ranges.ang_vel_z = (-0.4, 0.4)

        # 발-지면 접촉 조건을 매 시작마다 조금씩 바꾼다.
        # dynamic friction이 static friction보다 커지지 않도록 범위를 설정한다.
        self.events.physics_material.params["static_friction_range"] = (0.7, 1.0)
        self.events.physics_material.params["dynamic_friction_range"] = (0.5, 0.7)


        # 10~15초 간격으로 가해지는 속도 교란을 조금 강화한다.
        # 로봇이 작은 밀림 이후에도 보행을 회복하도록 학습한다.
        self.events.push_robot.params["velocity_range"] = {
            "x": (-0.6, 0.6),
            "y": (-0.6, 0.6),
        }


@configclass
class AresH1WalkStraightEnvCfg(AresH1WalkFlatEnvCfg):
    """0.8 m/s 직진 보행의 좌우 지지 균형만 교정하는 전용 환경이다."""

    def __post_init__(self):
        super().__post_init__()

        # 기본 작업은 원래 루프형 참조를 명시적으로 선택해 이전 모델 재생을 유지한다.
        set_reference_motion(self, DEFAULT_REFERENCE_MOTION_PATH)

        # 일반 보행 환경은 그대로 두고, 이 전용 환경에서만 직진 명령을 고정한다.
        self.commands.base_velocity.ranges.lin_vel_x = (0.8, 0.8)
        self.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
        self.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)


@configclass
class AresH1WalkStraightPhaseEnvCfg(AresH1WalkStraightEnvCfg):
    """참조 보행 위상을 정책에 알려 주는 0.8 m/s 직진 교정 환경이다."""

    def __post_init__(self):
        super().__post_init__()

        # 기존 69개 관측 끝에 참조 위상의 sin·cos 두 값을 추가해 정책 입력을 71개로 만든다.
        self.observations.policy.reference_motion_phase = ObsTerm(
            func=ref_phase_obs,
            params={"command_name": "base_velocity"},
        )


@configclass
class AresH1WalkRefEnvCfg(AresH1WalkStraightPhaseEnvCfg):
    """위상과 현재 참조 하체 자세를 모두 정책에 제공하는 직진 교정 환경이다."""

    def __post_init__(self):
        super().__post_init__()

        # 위상 뒤에 하체 목표 8개를 추가해 정책이 현재 목표 자세를 직접 사용할 수 있게 한다.
        self.observations.policy.reference_lower_body_pose = ObsTerm(
            func=ref_lower_body_obs,
            params={"command_name": "base_velocity"},
        )


@configclass
class AresH1WalkSymRefEnvCfg(AresH1WalkRefEnvCfg):
    """좌우 sagittal 대칭 참조를 사용하는 0.8 m/s 직진 교정 환경이다."""

    def __post_init__(self):
        super().__post_init__()

        # 이 작업에서만 새 대칭 참조를 선택해 기존 참조 기반 모델과 실험을 분리한다.
        set_reference_motion(self, SYMMETRIC_REFERENCE_MOTION_PATH)


# 기존 대칭 Task를 채택된 v19 구성에 명시적으로 연결한다.
@configclass
class AresH1WalkV19EnvCfg(AresH1WalkSymRefEnvCfg):
    """이전 기준 v19: 0.8 m/s 직진, 대칭 참조, 79개 정책 관측."""

    rewards: AresH1V19Rewards = AresH1V19Rewards()


# 완료된 좌우 지지 시간만 비교하며, 첫 접지와 리셋 경계의 불완전한 구간은 제외한다.
def stance_time_balance_reward(
    env,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    std: float = 0.08,
    max_age: float = 1.0,
    min_stance: float = 0.08,
    target_stance_sum: float | None = None,
    stance_sum_std: float = 0.10,
) -> torch.Tensor:
    if std <= 0.0 or max_age <= 0.0 or min_stance < 0.0:
        raise ValueError("접지 시간 보상의 std/max_age는 양수, min_stance는 0 이상이어야 합니다.")
    # 지지 시간 합의 목표를 주면 너무 빠르거나 느린 교대도 함께 제한한다.
    if target_stance_sum is not None and (target_stance_sum <= 0.0 or stance_sum_std <= 0.0):
        raise ValueError("지지 시간 합의 목표와 std는 양수여야 합니다.")
    data = env.scene.sensors[sensor_cfg.name].data
    if data.current_contact_time is None or data.last_contact_time is None:
        raise ValueError("접지 시간 보상에는 contact sensor의 track_air_time=True가 필요합니다.")
    current = data.current_contact_time.torch[:, sensor_cfg.body_ids]
    completed = data.last_contact_time.torch[:, sensor_cfg.body_ids]
    if current.shape[1] != 2:
        raise ValueError("접지 시간 보상은 왼발, 오른발 순서의 센서 두 개가 필요합니다.")
    contact = current > 0.0
    steps = env.episode_length_buf

    # 캐시는 환경 인스턴스에만 보관하며 초기 접지를 정상적인 한 걸음으로 세지 않는다.
    if not hasattr(env, "_ares_stance_time_state"):
        env._ares_stance_time_state = {
            "steps": steps.clone(),
            "contact": contact.clone(),
            "armed": torch.zeros_like(contact),
            "valid": torch.zeros_like(contact),
            "duration": torch.zeros_like(current),
            "finished_step": torch.zeros_like(current),
        }
    state = env._ares_stance_time_state
    reset = steps < state["steps"]
    advanced = steps != state["steps"]

    # 에피소드가 바뀐 환경만 비워 다른 환경의 정상적인 지지 기록을 유지한다.
    state["armed"][reset] = False
    state["valid"][reset] = False
    state["contact"][reset] = contact[reset]
    active = (advanced & ~reset).unsqueeze(1)
    touchdown = active & contact & ~state["contact"]
    liftoff = active & ~contact & state["contact"]
    state["armed"] |= touchdown
    finished = liftoff & state["armed"]

    # 센서가 저장한 실제 종료 시간을 사용하고 짧은 접촉 잡음은 유효 기록에서 제외한다.
    state["duration"] = torch.where(finished, completed, state["duration"])
    state["finished_step"] = torch.where(
        finished, steps.unsqueeze(1).float(), state["finished_step"]
    )
    state["valid"] = torch.where(finished, completed >= min_stance, state["valid"])
    state["armed"] &= ~liftoff
    state["contact"].copy_(contact)
    state["steps"].copy_(steps)

    # 최근 완료된 두 지지를 연속 비교하되, 오래된 기록으로 정지 보상을 얻지 못하게 한다.
    age = (steps.unsqueeze(1) - state["finished_step"]) * env.step_dt
    ready = (state["valid"] & (age <= max_age)).all(dim=1)
    command = env.command_manager.get_command(command_name)
    straight = (command[:, 0] > 0.1) & (command[:, 1].abs() <= 0.1) & (command[:, 2].abs() <= 0.1)
    difference = state["duration"][:, 0] - state["duration"][:, 1]
    reward = torch.exp(-torch.square(difference / std))
    # 지지 시간 합은 실제 주기의 근사값이며, 너무 느리거나 빠른 교대도 완만하게 제한한다.
    if target_stance_sum is not None:
        stance_sum = state["duration"].sum(dim=1)
        # 속도 리듬 규칙을 쓰는 환경은 빠를수록 짧게(0.60 / k), 느릴수록 길게 지지 시간 목표를 바꾼다.
        target = target_stance_sum
        if env.cfg.reference_speed_exponent is not None:
            target = target_stance_sum / reference_speed_factor(env, command_name)
        reward *= torch.exp(-torch.square((stance_sum - target) / stance_sum_std))
    return reward * ready * straight


# v34와 v39가 함께 쓰는 지지 시간 보상 항목이다. 좌우 차이와 약 0.60초의 지지 시간 합을 유도한다.
def stance_rhythm_reward_term() -> RewTerm:
    return RewTerm(
        func=stance_time_balance_reward,
        weight=0.04,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=["left_ankle_link", "right_ankle_link"],
                preserve_order=True,
            ),
            "std": 0.08,
            "max_age": 1.0,
            "min_stance": 0.08,
            "target_stance_sum": 0.60,
            "stance_sum_std": 0.10,
        },
    )


# 좌우 발목 action 크기를 같은 가중치로 감점해, 한쪽 발목으로 계속 토크를 거는 습관을 막는다.
def ankle_action_l2(env) -> torch.Tensor:
    if not hasattr(env, "_ares_ankle_action_indices"):
        manager = env.action_manager
        term = manager.get_term("joint_pos")
        # Isaac Lab JointAction이 해석한 실제 관절 순서에서 두 발목 위치를 찾는다.
        names = list(term._joint_names)
        offset = 0
        for name in manager.active_terms:
            if name == "joint_pos":
                break
            offset += manager.get_term(name).action_dim
        indices = [offset + names.index(joint) for joint in ("left_ankle", "right_ankle")]
        env._ares_ankle_action_indices = torch.tensor(indices, device=env.device)
    actions = env.action_manager.action[:, env._ares_ankle_action_indices]
    return torch.sum(torch.square(actions), dim=1)


# 현재 기준선 v39다. 처음부터 학습하며 리듬 정렬, 좌우 대칭 보상, 발목 action 감점을 적용한다.
@configclass
class AresH1WalkV39EnvCfg(AresH1WalkV19EnvCfg):
    """현재 기준 v39: 0.8 m/s 직진, 참조 리듬 1.84배, 좌우 대칭 보상, 발목 action 감점."""

    def __post_init__(self):
        super().__post_init__()
        # 참조 리듬을 실제 보행 주기(약 0.62초)에 맞춘다.
        self.reference_phase_rate = 1.84
        # 한쪽 무릎에만 있던 보상을 제거해 좌우 보상을 대칭으로 맞춘다.
        self.rewards.reference_left_knee_pose = None
        self.rewards.reference_right_knee_pose = None
        self.rewards.reference_right_knee_velocity = None
        # 좌우 지지 시간 차이와 지지 시간 합을 함께 유도한다.
        self.rewards.stance_time_balance = stance_rhythm_reward_term()
        # 좌우 발목에 같은 크기의 action 감점을 준다.
        self.rewards.ankle_action_l2 = RewTerm(func=ankle_action_l2, weight=-0.005)
