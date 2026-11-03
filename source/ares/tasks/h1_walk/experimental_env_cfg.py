"""비교용으로 보존하는 이전 기준선 v34 환경. 새 실험 환경도 이 파일에 추가한다."""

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
