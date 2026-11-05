"""v39 이후 실험 환경(v41 방향 유지, 현재 기준선 v42 속도 범위)과 비교용 v34 환경. 새 실험 환경도 이 파일에 추가한다."""

import math

import torch

from isaaclab.envs import mdp
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab_tasks.core.velocity import mdp as velocity_mdp

from .flat_env_cfg import AresH1WalkV19EnvCfg, AresH1WalkV39EnvCfg, stance_rhythm_reward_term
from .reference_motion import SYMMETRIC_REFERENCE_MOTION_PATH, set_reference_motion


# 이전 기준선 v34다. v19 보상에 좌우 지지 시간 보상만 더한 설정이며, v37 대조군도 이 설정을 쓴다.
@configclass
class AresH1WalkStanceRhythmEnvCfg(AresH1WalkV19EnvCfg):
    """이전 기준 v34: 좌우 지지 시간 균형과 약 0.60초의 지지 시간 합을 유도하는 직진 보행."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.stance_time_balance = stance_rhythm_reward_term()


# v41 방향 유지 실험이다. v40 설정(v39와 동일)에 처음 바라본 방향을 유지하는 작은 회전 명령만 추가한다.
@configclass
class AresH1WalkHeadingHoldEnvCfg(AresH1WalkV39EnvCfg):
    """시작 방향을 목표로 삼아, 틀어진 만큼 최대 ±0.08 rad/s의 회전 명령을 주는 직진 보행."""

    def __post_init__(self):
        super().__post_init__()
        # 시작 방향과 목표 방향을 모두 0으로 고정해, 목표가 '처음 바라본 방향 유지'가 되게 한다.
        self.events.reset_base.params["pose_range"]["yaw"] = (0.0, 0.0)
        self.commands.base_velocity.ranges.heading = (0.0, 0.0)
        # 회전 명령 = 0.5 × 방향 오차를 ±0.08로 자른다. 직진 대칭 보상 조건(|회전 명령| ≤ 0.1)이 계속 켜져 있도록 0.1보다 작게 둔다.
        self.commands.base_velocity.ranges.ang_vel_z = (-0.08, 0.08)


# v42 속도 범위 실험이다. v41 설정에서 전진 속도를 0.6~1.0 m/s로 넓히고 리듬 규칙 C(지수 0.5)를 적용한다.
@configclass
class AresH1WalkSpeedRangeEnvCfg(AresH1WalkHeadingHoldEnvCfg):
    """0.6~1.0 m/s 전진. 참조 위상·관절 속도 목표는 k배, 지지 시간 합 목표는 0.60/k (k = (속도/0.8)^0.5)."""

    def __post_init__(self):
        super().__post_init__()
        # 전진 명령만 넓히고 옆걸음·방향 유지 설정은 v41 그대로 둔다.
        self.commands.base_velocity.ranges.lin_vel_x = (0.6, 1.0)
        # 빨라질 때 걸음 빈도는 √배, 나머지는 보폭으로 늘리도록 리듬을 정한다.
        self.reference_speed_exponent = 0.5


# v43 회전 실험이다. v42 설정에서 목표 방향을 무작위로 바꿔, 목표까지 최대 ±0.4 rad/s로 돌아선 뒤 직진하게 한다.
@configclass
class AresH1WalkTurnEnvCfg(AresH1WalkSpeedRangeEnvCfg):
    """10초마다 -180~180도 중 새 목표 방향을 받고, 회전 명령 = clip(0.5 × 방향 오차, ±0.4)로 돌아서는 보행."""

    def __post_init__(self):
        super().__post_init__()
        # 목표 방향만 무작위로 바꾼다. 돌아선 뒤 오차가 작아지면 회전 명령이 0.1 아래로 내려가 직진 대칭 보상이 다시 켜진다.
        self.commands.base_velocity.ranges.heading = (-math.pi, math.pi)
        self.commands.base_velocity.ranges.ang_vel_z = (-0.4, 0.4)


# v44 hip_roll 참조 수정 실험이다. v43 설정에서 참조 파일만 hip_roll 축을 바로잡은 파일로 바꾼다.
# 기존 hip_roll 목표는 허벅지 비틀기(ry)였고 좌우 대칭이 아니었다. 다른 관절·프레임 구성은 같다.
HIP_ROLL_FIXED_REFERENCE_MOTION_PATH = SYMMETRIC_REFERENCE_MOTION_PATH.with_name(
    "h1_targets_50hz_symmetric_hip_roll_fixed.npz"
)


@configclass
class AresH1WalkHipRollFixedEnvCfg(AresH1WalkTurnEnvCfg):
    """v43과 같고, hip_roll 참조만 벌리기(rz) 축·좌우 거울 대칭으로 바꾼 보행."""

    def __post_init__(self):
        super().__post_init__()
        set_reference_motion(self, HIP_ROLL_FIXED_REFERENCE_MOTION_PATH)


# v45 짝수 루프 실험이다. v43 설정에서 참조를 끝 프레임을 뺀 56프레임 대칭 참조로 바꾼다.
# 57프레임 참조는 대칭화 반 주기가 28프레임으로 잘려 좌우 박자가 1프레임 달랐다. 매핑·0점·hip_roll은 기존과 같다.
EVEN_LOOP_REFERENCE_MOTION_PATH = SYMMETRIC_REFERENCE_MOTION_PATH.with_name(
    "h1_targets_50hz_symmetric_sagittal_even.npz"
)


@configclass
class AresH1WalkEvenLoopEnvCfg(AresH1WalkTurnEnvCfg):
    """v43과 같고, 참조만 56프레임 짝수 루프로 바꾸고 위상 배율을 맞춰 보폭 주기(약 0.62초)를 유지한 보행."""

    def __post_init__(self):
        super().__post_init__()
        set_reference_motion(self, EVEN_LOOP_REFERENCE_MOTION_PATH)
        # 프레임 수가 57 → 56으로 줄어든 만큼 위상 배율을 낮춰 한 주기 시간을 v43과 같게 둔다.
        self.reference_phase_rate = 1.84 * 56 / 57


# v46 깨끗한 참조 실험이다. v43 설정에서 참조를 retarget_cmu_clip_h1.py로 만든 35_01 참조로 바꾼다.
# 짝수 56프레임(시작 51), 한 주기 평균 0점, hip_roll 축 수정, hip_roll·hip_yaw까지 좌우 대칭이다.
CLEAN_REFERENCE_MOTION_PATH = SYMMETRIC_REFERENCE_MOTION_PATH.with_name("h1_targets_50hz_35_01.npz")


@configclass
class AresH1WalkCleanReferenceEnvCfg(AresH1WalkTurnEnvCfg):
    """v43과 같고, 참조만 새 전처리로 만든 35_01 참조(56프레임)로 바꾸고 위상 배율로 보폭 주기를 유지한 보행."""

    def __post_init__(self):
        super().__post_init__()
        set_reference_motion(self, CLEAN_REFERENCE_MOTION_PATH)
        # 56프레임이므로 v45와 같은 배율로 한 주기 시간(약 0.62초)을 v43과 같게 둔다.
        self.reference_phase_rate = 1.84 * 56 / 57


# v49 질량 중심 무작위화 실험이다. v43 설정에서 몸통 질량 중심을 환경마다 설계값(y = +2.8 mm) 기준 x·y ±1 cm 안에서 무작위로 옮긴다.
# 실제 로봇의 질량 중심은 배터리·케이블·장착물 때문에 설계값과 다르므로, 특정 값에 맞추지 않고 범위 전체에 견디는 정책을 만든다.
@configclass
class AresH1WalkComRandomEnvCfg(AresH1WalkTurnEnvCfg):
    """v43과 같고, 시작할 때 환경마다 몸통 질량 중심을 x·y ±1 cm 무작위로 옮긴 보행."""

    def __post_init__(self):
        super().__post_init__()
        # Isaac Lab 기본 보행 설정의 base_com 이벤트(H1에서는 꺼져 있음)를 몸통에 켠다. 높이(z)는 바꾸지 않는다.
        self.events.base_com = EventTerm(
            func=mdp.randomize_rigid_body_com,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names="torso_link"),
                "com_range": {"x": (-0.01, 0.01), "y": (-0.01, 0.01), "z": (0.0, 0.0)},
            },
        )


# 평가 전용 이벤트다. 지정한 몸체의 질량 중심 옆(y) 위치에 y_scale을 곱한다(-1이면 좌우 반전, 0이면 가운데).
# 시작할 때 한 번만 적용하며, 바뀌기 전·후 값을 출력해 확인할 수 있게 한다.
def scale_body_com_y(env, env_ids, asset_cfg: SceneEntityCfg, y_scale: float):
    asset = env.scene[asset_cfg.name]

    # 적용할 환경과 몸체 번호를 정한다. 시작 이벤트는 env_ids 없이 불릴 수 있다.
    if env_ids is None:
        env_ids = torch.arange(env.scene.num_envs, device=asset.device)
    env_ids = env_ids.to(asset.device)
    body_ids = torch.tensor(asset_cfg.body_ids, dtype=torch.int, device=asset.device)

    # 현재 질량 중심(위치 + 방향)을 복사해 y 위치만 바꾼다.
    coms = asset.data.body_com_pose_b.torch.clone()
    before = coms[0, body_ids, 1].tolist()
    coms[:, body_ids, 1] *= y_scale

    # 물리 엔진에 적용하고, 바뀐 값을 다시 읽어 출력한다.
    asset.set_coms_index(
        coms=coms[env_ids[:, None], body_ids],
        body_ids=body_ids,
        env_ids=env_ids,
    )
    after = asset.data.body_com_pose_b.torch[0, body_ids, 1].tolist()
    print(f"[ARES] {asset_cfg.body_names} 질량 중심 y: {before} -> {after}")


# 환경 설정에 몸통 질량 중심 y 반전 이벤트를 붙인다. 몸통 질량 중심은 y = +2.8 mm(왼쪽)로 H1에서 유일한 좌우 비대칭이다.
def add_torso_com_mirror(cfg) -> None:
    cfg.events.torso_com_mirror = EventTerm(
        func=scale_body_com_y,
        mode="startup",
        params={"asset_cfg": SceneEntityCfg("robot", body_names="torso_link"), "y_scale": -1.0},
    )


# 왼발 치우침 원인 확인용(학습 없이 기록만): v43 환경에서 몸통 질량 중심만 좌우로 뒤집는다.
@configclass
class AresH1WalkTurnComMirrorEnvCfg(AresH1WalkTurnEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        add_torso_com_mirror(self)


# 왼발 치우침 원인 확인용(학습 없이 기록만): v48 환경(v46과 같음)에서 몸통 질량 중심만 좌우로 뒤집는다.
@configclass
class AresH1WalkCleanComMirrorEnvCfg(AresH1WalkCleanReferenceEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        add_torso_com_mirror(self)


# ---- v50 정지 ----

# 정지 명령으로 보는 전진·옆 속도 크기 상한이다. 걷기 명령은 0.6 m/s 이상이라 겹치지 않는다.
STAND_COMMAND_THRESHOLD = 0.06

# H1 다리 관절 이름 패턴(엉덩이 3개, 무릎, 발목)이다.
LEG_JOINT_PATTERNS = [".*_hip_yaw", ".*_hip_roll", ".*_hip_pitch", ".*_knee", ".*_ankle"]


# 정지 명령일 때 두 발이 모두 땅에 닿아 있으면 1, 아니면 0을 준다. 제자리걸음 대신 두 발로 서게 한다.
def stand_both_feet_contact_reward(
    env,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    command_threshold: float,
) -> torch.Tensor:
    # 두 발의 현재 접촉 여부
    contact_sensor = env.scene.sensors[sensor_cfg.name]
    contact_time = contact_sensor.data.current_contact_time.torch[:, sensor_cfg.body_ids]
    both_feet = torch.all(contact_time > 0.0, dim=1)

    # 정지 명령인 환경만 보상한다.
    command = env.command_manager.get_command(command_name)
    standing = torch.linalg.norm(command[:, :2], dim=1) < command_threshold

    return (both_feet & standing).float()


# v50 정지 실험이다. v43 설정에서 정지 명령 비율을 2% → 20%로 늘리고, 정지 중 서 있기 보상 2개를 더한다.
# 참조 위상·참조 목표 관측은 바꾸지 않는다(정지 중 참조 처리는 v51에서 따로 본다).
@configclass
class AresH1WalkStandEnvCfg(AresH1WalkTurnEnvCfg):
    """v43과 같고, 20%의 명령이 정지(속도·회전 0)이며 정지 중 기본 다리 자세와 두 발 지지를 보상하는 보행."""

    def __post_init__(self):
        super().__post_init__()

        # 명령은 10초마다 다시 뽑으므로, 걷기→정지·정지→걷기 전환이 학습 중 자연스럽게 생긴다.
        self.commands.base_velocity.rel_standing_envs = 0.2

        # 정지 중 다리 관절이 기본 자세에서 벗어난 만큼 감점한다(Isaac Lab Digit 설정과 같은 가중치).
        self.rewards.stand_still_leg_pose = RewTerm(
            func=velocity_mdp.stand_still_joint_deviation_l1,
            weight=-0.4,
            params={
                "command_name": "base_velocity",
                "command_threshold": STAND_COMMAND_THRESHOLD,
                "asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINT_PATTERNS),
            },
        )

        # 정지 중 두 발이 모두 땅에 닿아 있으면 보상한다.
        self.rewards.stand_both_feet_contact = RewTerm(
            func=stand_both_feet_contact_reward,
            weight=0.5,
            params={
                "command_name": "base_velocity",
                "sensor_cfg": SceneEntityCfg(
                    "contact_forces",
                    body_names=["left_ankle_link", "right_ankle_link"],
                    preserve_order=True,
                ),
                "command_threshold": STAND_COMMAND_THRESHOLD,
            },
        )


# ---- v51 정지 비율 10% ----


# v51 실험이다. v50 설정에서 정지 명령 비율만 20% → 10%로 줄인다.
# v50은 정지에 성공했지만 걷기 회귀가 생겼으므로, 걷기 학습 시간을 되돌려 회귀가 줄어드는지 본다.
@configclass
class AresH1WalkStandTenEnvCfg(AresH1WalkStandEnvCfg):
    """v50과 같고, 정지 명령 비율만 10%인 보행."""

    def __post_init__(self):
        super().__post_init__()

        self.commands.base_velocity.rel_standing_envs = 0.1


# ---- v52 정지 중 참조 위상 멈춤 ----


# v52 실험이다. v50 설정(정지 명령 20%, 서 있기 보상 2개)에서 정지 명령 동안 참조 위상만 멈춘다.
# 다시 걷기 명령이 오면 멈췄던 위상에서 이어 가므로, 출발할 때 참조가 가리키는 다리 동작이 멈추기 직전과 이어진다.
@configclass
class AresH1WalkStandPhaseHoldEnvCfg(AresH1WalkStandEnvCfg):
    """v50과 같고, 정지 명령 동안 참조 위상이 멈추는 보행."""

    def __post_init__(self):
        super().__post_init__()

        self.reference_freeze_when_standing = True
