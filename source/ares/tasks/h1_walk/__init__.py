"""ARES의 Unitree H1 보행 환경 등록."""

import gymnasium as gym

# 좌우 대칭 보상과 발목 action 감점으로 처음부터 학습하는 v39 실험을 등록한다.
gym.register(
    id="ARES-H1-Walk-Symmetric-Scratch-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.experimental_env_cfg:AresH1WalkSymmetricScratchEnvCfg",
        "rsl_rl_cfg_entry_point": (
            "isaaclab_tasks.core.velocity.config.h1.agents."
            "rsl_rl_ppo_cfg:H1FlatPPORunnerCfg"
        ),
        "default_agent": "rsl_rl",
    },
)

# v34 기준에서 참조 위상 속도만 실제 보행 주기에 맞춘 v38 실험을 등록한다.
gym.register(
    id="ARES-H1-Walk-Ref-Rhythm-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.experimental_env_cfg:AresH1WalkRefRhythmEnvCfg",
        "rsl_rl_cfg_entry_point": (
            "isaaclab_tasks.core.velocity.config.h1.agents."
            "rsl_rl_ppo_cfg:H1FlatPPORunnerCfg"
        ),
        "default_agent": "rsl_rl",
    },
)

# v34 기준에서 hip_roll 참조 파일만 교체한 v36 실험을 등록한다.
gym.register(
    id="ARES-H1-Walk-Mirrored-Hip-Roll-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.experimental_env_cfg:AresH1WalkMirroredHipRollEnvCfg",
        "rsl_rl_cfg_entry_point": (
            "isaaclab_tasks.core.velocity.config.h1.agents."
            "rsl_rl_ppo_cfg:H1FlatPPORunnerCfg"
        ),
        "default_agent": "rsl_rl",
    },
)

# v34와 별도로 좌우 지지 시간 차이의 허용 폭만 좁힌 v35 실험을 등록한다.
gym.register(
    id="ARES-H1-Walk-Stance-Tight-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.experimental_env_cfg:AresH1WalkStanceTightEnvCfg",
        "rsl_rl_cfg_entry_point": (
            "isaaclab_tasks.core.velocity.config.h1.agents."
            "rsl_rl_ppo_cfg:H1FlatPPORunnerCfg"
        ),
        "default_agent": "rsl_rl",
    },
)


# 기존 v33 Task를 바꾸지 않고 지지 시간 합 조건을 추가한 v34 실험을 등록한다.
gym.register(
    id="ARES-H1-Walk-Stance-Rhythm-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.experimental_env_cfg:AresH1WalkStanceRhythmEnvCfg",
        "rsl_rl_cfg_entry_point": (
            "isaaclab_tasks.core.velocity.config.h1.agents."
            "rsl_rl_ppo_cfg:H1FlatPPORunnerCfg"
        ),
        "default_agent": "rsl_rl",
    },
)


# v19 기준에 완료된 좌우 지지 시간 보상 하나만 추가하는 독립 실험을 등록한다.
gym.register(
    id="ARES-H1-Walk-Stance-Time-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.experimental_env_cfg:AresH1WalkStanceTimeEnvCfg",
        "rsl_rl_cfg_entry_point": (
            "isaaclab_tasks.core.velocity.config.h1.agents."
            "rsl_rl_ppo_cfg:H1FlatPPORunnerCfg"
        ),
        "default_agent": "rsl_rl",
    },
)


gym.register(
    # 학습·재생 명령에서 사용할 ARES 고유 환경 이름
    # 예: --task ARES-H1-Walk-Flat-v0
    id="ARES-H1-Walk-Flat-v0",

    # reset(), step(), 보상 계산 등을 수행하는 Isaac Lab 환경 엔진
    entry_point="isaaclab.envs:ManagerBasedRLEnv",

    # Isaac Lab 관리형 환경과 Gym 검사 방식의 차이로 인한 경고를 막는다.
    disable_env_checker=True,

    # 환경과 학습 설정의 연결표
    kwargs={
        # ARES 평지 H1 환경 설계도
        "env_cfg_entry_point": f"{__name__}.flat_env_cfg:AresH1WalkFlatEnvCfg",

        # 검증된 기본 H1 Flat용 PPO 신경망·학습 설정을 재사용한다.
        "rsl_rl_cfg_entry_point": (
            "isaaclab_tasks.core.velocity.config.h1.agents."
            "rsl_rl_ppo_cfg:H1FlatPPORunnerCfg"
        ),

        # 별도 지정이 없을 때 사용할 기본 학습 백엔드
        "default_agent": "rsl_rl",
    },
)


# 일반 보행 작업을 바꾸지 않고, 0.8 m/s 직진 보행 교정에만 쓰는 별도 작업을 등록한다.
gym.register(
    id="ARES-H1-Walk-Straight-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.flat_env_cfg:AresH1WalkStraightEnvCfg",
        "rsl_rl_cfg_entry_point": (
            "isaaclab_tasks.core.velocity.config.h1.agents."
            "rsl_rl_ppo_cfg:H1FlatPPORunnerCfg"
        ),
        "default_agent": "rsl_rl",
    },
)


# 참조 모션의 현재 위상을 정책 입력으로 제공하는 직진 보행 교정 작업을 별도로 등록한다.
gym.register(
    id="ARES-H1-Walk-Straight-Phase-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.flat_env_cfg:AresH1WalkStraightPhaseEnvCfg",
        "rsl_rl_cfg_entry_point": (
            "isaaclab_tasks.core.velocity.config.h1.agents."
            "rsl_rl_ppo_cfg:H1FlatPPORunnerCfg"
        ),
        "default_agent": "rsl_rl",
    },
)


# 위상과 참조 하체 목표 관절각을 함께 정책에 제공하는 직진 보행 교정 작업을 등록한다.
gym.register(
    id="ARES-H1-Walk-Straight-Phase-Reference-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.flat_env_cfg:AresH1WalkRefEnvCfg",
        "rsl_rl_cfg_entry_point": (
            "isaaclab_tasks.core.velocity.config.h1.agents."
            "rsl_rl_ppo_cfg:H1FlatPPORunnerCfg"
        ),
        "default_agent": "rsl_rl",
    },
)


# 좌우 sagittal 대칭 참조를 사용하는 직진 보행 교정 작업을 별도로 등록한다.
gym.register(
    id="ARES-H1-Walk-Straight-Phase-Reference-Symmetric-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.flat_env_cfg:AresH1WalkV19EnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            "isaaclab_tasks.core.velocity.config.h1.agents."
            "rsl_rl_ppo_cfg:H1FlatPPORunnerCfg"
        ),
        "default_agent": "rsl_rl",
    },
)


# 보수적으로 지지 다리를 보정한 대칭 참조를 검증하기 위한 별도 작업을 등록한다.
gym.register(
    id="ARES-H1-Walk-Straight-Phase-Reference-Stance-Stable-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.experimental_env_cfg:AresH1WalkStanceRefEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            "isaaclab_tasks.core.velocity.config.h1.agents."
            "rsl_rl_ppo_cfg:H1FlatPPORunnerCfg"
        ),
        "default_agent": "rsl_rl",
    },
)


# 대칭 참조의 접지 위상표를 별도 보상으로 검증하는 작업을 등록한다.
gym.register(
    id="ARES-H1-Walk-Straight-Phase-Reference-Contact-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.experimental_env_cfg:AresH1WalkContactEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            "isaaclab_tasks.core.velocity.config.h1.agents."
            "rsl_rl_ppo_cfg:H1FlatPPORunnerCfg"
        ),
        "default_agent": "rsl_rl",
    },
)

gym.register(
    id="ARES-H1-Walk-Straight-Phase-Reference-Support-IK-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.experimental_env_cfg:AresH1WalkSupportIkEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            "isaaclab_tasks.core.velocity.config.h1.agents."
            "rsl_rl_ppo_cfg:H1FlatPPORunnerCfg"
        ),
        "default_agent": "rsl_rl",
    },
)

gym.register(
    id="ARES-H1-Walk-Straight-Phase-Reference-Right-Knee-Smooth-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.experimental_env_cfg:AresH1WalkRightKneeSmoothEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            "isaaclab_tasks.core.velocity.config.h1.agents."
            "rsl_rl_ppo_cfg:H1FlatPPORunnerCfg"
        ),
        "default_agent": "rsl_rl",
    },
)
