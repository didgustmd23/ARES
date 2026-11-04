"""ARES 전용 RSL-RL 학습 설정. 기본은 Isaac Lab H1 Flat PPO 설정이고, 여기에는 바꾼 설정만 둔다."""

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlSymmetryCfg
from isaaclab_tasks.core.velocity.config.h1.agents.rsl_rl_ppo_cfg import H1FlatPPORunnerCfg

from .symmetry import compute_symmetric_states


# v47 좌우 대칭 학습 설정이다. 원래 샘플과 좌우 거울 샘플을 함께 학습해 정책이 한쪽으로 치우치지 않게 한다.
@configclass
class H1SymmetricPPORunnerCfg(H1FlatPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        # 데이터 증강만 켠다. mirror loss는 끄되, 대칭 오차는 학습 로그(Loss/symmetry)에 기록된다.
        self.algorithm.symmetry_cfg = RslRlSymmetryCfg(
            use_data_augmentation=True,
            use_mirror_loss=False,
            data_augmentation_func=compute_symmetric_states,
        )
