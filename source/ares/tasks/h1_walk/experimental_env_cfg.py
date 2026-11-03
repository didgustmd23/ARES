"""v39 이후 실험 환경(v41 방향 유지, 현재 기준선 v42 속도 범위)과 비교용 v34 환경. 새 실험 환경도 이 파일에 추가한다."""

import math

from isaaclab.utils import configclass

from .flat_env_cfg import AresH1WalkV19EnvCfg, AresH1WalkV39EnvCfg, stance_rhythm_reward_term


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
