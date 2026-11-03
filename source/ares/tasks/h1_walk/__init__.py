"""ARES의 Unitree H1 보행 환경 등록."""

import gymnasium as gym


# 모든 ARES Task는 같은 Isaac Lab 환경 엔진과 기본 H1 Flat PPO 설정을 쓰고, 환경 설정만 다르다.
def _register(task_id: str, env_cfg_entry_point: str) -> None:
    gym.register(
        id=task_id,
        # reset(), step(), 보상 계산 등을 수행하는 Isaac Lab 환경 엔진
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        # Isaac Lab 관리형 환경과 Gym 검사 방식의 차이로 인한 경고를 막는다.
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.{env_cfg_entry_point}",
            # 검증된 기본 H1 Flat용 PPO 신경망·학습 설정을 재사용한다.
            "rsl_rl_cfg_entry_point": (
                "isaaclab_tasks.core.velocity.config.h1.agents."
                "rsl_rl_ppo_cfg:H1FlatPPORunnerCfg"
            ),
            "default_agent": "rsl_rl",
        },
    )


# 현재 기준선 v39: 좌우 대칭 설정으로 처음부터 학습한 0.8 m/s 직진 보행
_register("ARES-H1-Walk-Symmetric-Scratch-v0", "flat_env_cfg:AresH1WalkV39EnvCfg")

# v41 실험: v40 설정에 시작 방향 유지 회전 명령만 추가
_register("ARES-H1-Walk-Heading-Hold-v0", "experimental_env_cfg:AresH1WalkHeadingHoldEnvCfg")

# v42 실험: v41 설정에서 전진 속도 0.6~1.0 m/s와 리듬 규칙 C(지수 0.5) 적용
_register("ARES-H1-Walk-Speed-Range-v0", "experimental_env_cfg:AresH1WalkSpeedRangeEnvCfg")

# v43 실험: v42 설정에서 목표 방향을 무작위로 바꿔 최대 ±0.4 rad/s로 돌아서는 보행
_register("ARES-H1-Walk-Turn-v0", "experimental_env_cfg:AresH1WalkTurnEnvCfg")

# 이전 기준선 v34 (v37 대조군 포함). 비교용 재생·기록에 쓴다.
_register("ARES-H1-Walk-Stance-Rhythm-v0", "experimental_env_cfg:AresH1WalkStanceRhythmEnvCfg")

# 이전 기준선 v19: 대칭 참조와 79개 정책 관측을 쓰는 직진 보행
_register("ARES-H1-Walk-Straight-Phase-Reference-Symmetric-v0", "flat_env_cfg:AresH1WalkV19EnvCfg")

# 속도·회전 명령을 받는 일반 평지 보행 (예: --task ARES-H1-Walk-Flat-v0)
_register("ARES-H1-Walk-Flat-v0", "flat_env_cfg:AresH1WalkFlatEnvCfg")

# v19에 이르는 중간 단계 직진 보행 환경. 관측 구성이 달라 해당 시기 모델 재생에 필요하다.
_register("ARES-H1-Walk-Straight-v0", "flat_env_cfg:AresH1WalkStraightEnvCfg")
_register("ARES-H1-Walk-Straight-Phase-v0", "flat_env_cfg:AresH1WalkStraightPhaseEnvCfg")
_register("ARES-H1-Walk-Straight-Phase-Reference-v0", "flat_env_cfg:AresH1WalkRefEnvCfg")
