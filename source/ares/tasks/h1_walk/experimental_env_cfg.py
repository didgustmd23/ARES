"""기각·보류된 보행 실험 환경. v19 기준과 별도로 유지한다."""

import torch
from isaaclab.managers import RewardTermCfg as RewTerm, SceneEntityCfg
from isaaclab.utils import configclass

from .flat_env_cfg import AresH1WalkV19EnvCfg, ref_frame_ids
from .reference_motion import (
    SUPPORT_IK_REFERENCE_MOTION_PATH, STANCE_STABLE_REFERENCE_MOTION_PATH,
    SYMMETRIC_CONTACT_PHASE_PATH, get_reference_motion, set_reference_motion,
)

from .reference_motion import (
    MIRRORED_HIP_ROLL_REFERENCE_MOTION_PATH,
    SUPPORT_IK_REFERENCE_MOTION_PATH, STANCE_STABLE_REFERENCE_MOTION_PATH,
    SYMMETRIC_CONTACT_PHASE_PATH, get_reference_motion, set_reference_motion,
)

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
    # 기존 실험에서는 끄고, v34에서만 지지 시간 합의 목표와 허용 폭을 검증한다.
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
        reward *= torch.exp(-torch.square((stance_sum - target_stance_sum) / stance_sum_std))
    return reward * ready * straight


# v19의 참조·관측·기존 보상은 그대로 두고 지지 시간 보상 하나만 추가한다.
@configclass
class AresH1WalkStanceTimeEnvCfg(AresH1WalkV19EnvCfg):
    """완료된 좌우 접지 시간을 비교하는 0.8 m/s 직진 실험 환경."""

    # 보상 가중치만 작게 추가해 기존 기준 정책과 독립적으로 비교한다.
    def __post_init__(self):
        super().__post_init__()
        self.rewards.stance_time_balance = RewTerm(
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
            },
        )


# v33 설정을 보존하고 같은 보상 항목에 지지 시간 합 조건만 추가하는 전용 환경이다.
@configclass
class AresH1WalkStanceRhythmEnvCfg(AresH1WalkStanceTimeEnvCfg):
    """좌우 균형과 약 0.60초의 지지 시간 합을 함께 유도하는 v34 실험."""

    # 가중치·참조·관측은 유지하며 지지 시간 합의 목표와 완만한 허용 폭만 지정한다.
    def __post_init__(self):
        super().__post_init__()
        self.rewards.stance_time_balance.params.update(
            target_stance_sum=0.60,
            stance_sum_std=0.10,
        )


# v34는 보존하고 지지 시간 차이의 허용 폭만 좁히는 v35 실험 환경이다.
@configclass
class AresH1WalkStanceTightEnvCfg(AresH1WalkStanceRhythmEnvCfg):
    """지지 시간 차이의 std를 0.06초로 줄인 직진 보행 실험."""

    # 가중치와 지지 시간 합 조건을 유지하고 좌우 시간 차이의 std만 변경한다.
    def __post_init__(self):
        super().__post_init__()
        self.rewards.stance_time_balance.params["std"] = 0.06

# v34 기준의 보상과 관측은 유지하고 hip_roll 참조 파일만 교체하는 v36 실험 환경이다.
@configclass
class AresH1WalkMirroredHipRollEnvCfg(AresH1WalkStanceRhythmEnvCfg):
    """hip_roll 참조를 좌우 거울 관계로 교정한 직진 보행 실험."""

    def __post_init__(self):
        super().__post_init__()
        set_reference_motion(self, MIRRORED_HIP_ROLL_REFERENCE_MOTION_PATH)

# v34 설정에서 참조 위상 속도만 실제 보행 주기(약 0.62초)에 맞춘 v38 실험 환경이다.
@configclass
class AresH1WalkRefRhythmEnvCfg(AresH1WalkStanceRhythmEnvCfg):
    """참조 리듬을 실제 보행 주기에 맞춘 직진 보행 실험."""

    def __post_init__(self):
        super().__post_init__()
        self.reference_phase_rate = 1.84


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


# 처음부터 다시 학습하는 v39 환경이다. 리듬 정렬, 좌우 대칭 보상, 발목 action 감점을 함께 적용한다.
@configclass
class AresH1WalkSymmetricScratchEnvCfg(AresH1WalkStanceRhythmEnvCfg):
    """좌우 대칭 보상과 발목 action 제한을 갖춘 처음부터 학습용 직진 보행 환경."""

    def __post_init__(self):
        super().__post_init__()
        # 참조 리듬을 실제 보행 주기(약 0.62초)에 맞춘다.
        self.reference_phase_rate = 1.84
        # 한쪽 무릎에만 있던 보상을 제거해 좌우 보상을 대칭으로 맞춘다.
        self.rewards.reference_left_knee_pose = None
        self.rewards.reference_right_knee_pose = None
        self.rewards.reference_right_knee_velocity = None
        # 좌우 발목에 같은 크기의 action 감점을 준다.
        self.rewards.ankle_action_l2 = RewTerm(func=ankle_action_l2, weight=-0.005)


# 실제 action 관절 순서에서 오른쪽 무릎을 찾아 환경별로 한 번만 저장한다.
def right_knee_action_rate_l2(env) -> torch.Tensor:
    if not hasattr(env, "_ares_right_knee_action_index"):
        manager = env.action_manager
        term = manager.get_term("joint_pos")
        # Isaac Lab JointAction이 해석한 실제 관절 순서를 사용한다.
        names = list(term._joint_names)
        if names.count("right_knee") != 1:
            raise ValueError("joint_pos action에 right_knee가 정확히 하나 있어야 합니다.")
        offset = 0
        for name in manager.active_terms:
            if name == "joint_pos":
                break
            offset += manager.get_term(name).action_dim
        env._ares_right_knee_action_index = offset + names.index("right_knee")
    index = env._ares_right_knee_action_index
    delta = env.action_manager.action[:, index] - env.action_manager.prev_action[:, index]
    return torch.square(delta)


# 대칭 접지 위상표에서 확실한 지지 구간일 때만 목표 발의 접촉을 보상한다.
def ref_contact_phase_reward(
    env,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
) -> torch.Tensor:
    contact_sensor = env.scene.sensors[sensor_cfg.name]
    in_contact = contact_sensor.data.current_contact_time.torch[:, sensor_cfg.body_ids] > 0.0
    contact_phase = get_reference_motion(env).contact_phase(SYMMETRIC_CONTACT_PHASE_PATH, env.device)
    frame_ids = ref_frame_ids(env, command_name, contact_phase.shape[0])
    target_contact = contact_phase[frame_ids]
    target_count = target_contact.sum(dim=1)

    # 지지 구간이 정의되지 않은 공중·전환 위상에서는 접지를 강요하지 않는다.
    expected_support = (in_contact & target_contact).sum(dim=1).float()
    reward = torch.where(
        target_count > 0,
        expected_support / target_count.float(),
        torch.zeros_like(expected_support),
    )
    moving = torch.linalg.norm(env.command_manager.get_command(command_name)[:, :2], dim=1) > 0.1
    return reward * moving

@configclass
class AresH1WalkRightKneeSmoothEnvCfg(AresH1WalkV19EnvCfg):
    """오른쪽 무릎의 급격한 목표 변화만 줄이는 직진 보행 환경이다."""

    def __post_init__(self):
        super().__post_init__()

        # 기존 전신 부드러움 보상과 별도로 오른쪽 무릎만 약하게 안정화한다.
        self.rewards.right_knee_action_rate = RewTerm(
            func=right_knee_action_rate_l2,
            weight=-0.005,
        )

@configclass
class AresH1WalkSupportIkEnvCfg(AresH1WalkV19EnvCfg):
    """지지발 고정 IK 참조를 사용하는 0.8 m/s 직진 보행 환경이다."""

    def __post_init__(self):
        super().__post_init__()

        # 보상·관측은 v19와 같게 유지하고 참조 모션만 IK 파일로 교체한다.
        set_reference_motion(self, SUPPORT_IK_REFERENCE_MOTION_PATH)


@configclass
class AresH1WalkStanceRefEnvCfg(
    AresH1WalkV19EnvCfg
):
    """지지 다리를 보수적으로 보정한 대칭 참조를 사용하는 직진 보행 환경이다."""

    def __post_init__(self):
        super().__post_init__()

        # 이 작업에서만 지지 다리 보정 참조를 선택해 기존 대칭 참조와 실험을 분리한다.
        set_reference_motion(self, STANCE_STABLE_REFERENCE_MOTION_PATH)


@configclass
class AresH1WalkContactEnvCfg(AresH1WalkV19EnvCfg):
    """대칭 참조의 확실한 지지 위상에서만 발 접촉을 유도하는 직진 보행 환경이다."""

    def __post_init__(self):
        super().__post_init__()

        # 원본의 비대칭이 제거된 접지 위상표를 약하게 적용해 지지발 교대 리듬을 유도한다.
        self.rewards.reference_contact_phase = RewTerm(
            func=ref_contact_phase_reward,
            weight=0.03,
            params={
                "command_name": "base_velocity",
                "sensor_cfg": SceneEntityCfg(
                    "contact_forces",
                    body_names=["left_ankle_link", "right_ankle_link"],
                    preserve_order=True,
                ),
            },
        )
