"""ARES의 Unitree H1 보행 환경 등록."""

import gymnasium as gym


# 모든 ARES Task는 같은 Isaac Lab 환경 엔진과 기본 H1 Flat PPO 설정을 쓰고, 환경 설정만 다르다.
def _register(task_id: str, env_cfg_entry_point: str, rsl_rl_cfg_entry_point: str | None = None) -> None:
    gym.register(
        id=task_id,
        # reset(), step(), 보상 계산 등을 수행하는 Isaac Lab 환경 엔진
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        # Isaac Lab 관리형 환경과 Gym 검사 방식의 차이로 인한 경고를 막는다.
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.{env_cfg_entry_point}",
            # 따로 지정하지 않으면 Isaac Lab 기본 H1 Flat PPO 설정을 쓴다.
            "rsl_rl_cfg_entry_point": (
                f"{__name__}.{rsl_rl_cfg_entry_point}"
                if rsl_rl_cfg_entry_point
                else "isaaclab_tasks.core.velocity.config.h1.agents.rsl_rl_ppo_cfg:H1FlatPPORunnerCfg"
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

# v44 실험: v43 설정에서 hip_roll 축을 바로잡은 참조 파일만 사용
_register("ARES-H1-Walk-Hip-Roll-Fixed-v0", "experimental_env_cfg:AresH1WalkHipRollFixedEnvCfg")

# v45 실험: v43 설정에서 참조를 56프레임 짝수 루프로 바꾸고 위상 배율을 맞춤
_register("ARES-H1-Walk-Even-Loop-v0", "experimental_env_cfg:AresH1WalkEvenLoopEnvCfg")

# v46 실험: v43 설정에서 참조를 새 전처리로 만든 35_01 참조(56프레임)로 바꿈
_register("ARES-H1-Walk-Clean-Reference-v0", "experimental_env_cfg:AresH1WalkCleanReferenceEnvCfg")

# v47 실험: v43 환경 그대로, 좌우 거울 샘플을 함께 학습하는 대칭 PPO 설정
_register(
    "ARES-H1-Walk-Turn-Symmetric-v0",
    "experimental_env_cfg:AresH1WalkTurnEnvCfg",
    "agents_cfg:H1SymmetricPPORunnerCfg",
)

# v48 실험: 깨끗한 대칭 참조(v46 환경) + 대칭 PPO로 처음부터 학습
_register(
    "ARES-H1-Walk-Clean-Symmetric-v0",
    "experimental_env_cfg:AresH1WalkCleanReferenceEnvCfg",
    "agents_cfg:H1SymmetricPPORunnerCfg",
)

# v49 실험: v43 설정에서 몸통 질량 중심을 환경마다 x·y ±1 cm 무작위로 옮김
_register("ARES-H1-Walk-Com-Random-v0", "experimental_env_cfg:AresH1WalkComRandomEnvCfg")

# v50 실험: v43 설정에서 정지 명령 20%와 정지 중 서 있기 보상(기본 다리 자세, 두 발 지지)
_register("ARES-H1-Walk-Stand-v0", "experimental_env_cfg:AresH1WalkStandEnvCfg")

# v51 실험: v50 설정에서 정지 명령 비율만 20% → 10%
_register("ARES-H1-Walk-Stand-Ten-v0", "experimental_env_cfg:AresH1WalkStandTenEnvCfg")

# v52 실험: v50 설정에서 정지 명령 동안 참조 위상을 멈춤
_register("ARES-H1-Walk-Stand-Phase-Hold-v0", "experimental_env_cfg:AresH1WalkStandPhaseHoldEnvCfg")

# 평가 전용: 몸통 질량 중심 y를 좌우로 뒤집어 왼발 치우침 원인을 확인한다(v43 환경, v48 환경).
_register("ARES-H1-Walk-Turn-Com-Mirror-v0", "experimental_env_cfg:AresH1WalkTurnComMirrorEnvCfg")
_register(
    "ARES-H1-Walk-Clean-Com-Mirror-v0",
    "experimental_env_cfg:AresH1WalkCleanComMirrorEnvCfg",
    "agents_cfg:H1SymmetricPPORunnerCfg",
)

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
