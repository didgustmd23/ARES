"""비교용으로 보존하는 이전 기준선 v34 환경. 새 실험 환경도 이 파일에 추가한다."""

from isaaclab.utils import configclass

from .flat_env_cfg import AresH1WalkV19EnvCfg, stance_rhythm_reward_term


# 이전 기준선 v34다. v19 보상에 좌우 지지 시간 보상만 더한 설정이며, v37 대조군도 이 설정을 쓴다.
@configclass
class AresH1WalkStanceRhythmEnvCfg(AresH1WalkV19EnvCfg):
    """이전 기준 v34: 좌우 지지 시간 균형과 약 0.60초의 지지 시간 합을 유도하는 직진 보행."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.stance_time_balance = stance_rhythm_reward_term()
