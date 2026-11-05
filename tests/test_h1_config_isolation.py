"""시뮬레이션 실행 없이 참조 상태와 보행 설정의 분리를 검증한다."""

import importlib
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np
import torch

# 저장소의 ARES 모듈을 테스트에서도 동일한 경로로 불러온다.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source"))
import ares  # noqa: F401, E402
import gymnasium as gym  # noqa: E402
from ares.tasks.h1_walk import flat_env_cfg as baseline  # noqa: E402
from ares.tasks.h1_walk import experimental_env_cfg as experiments  # noqa: E402
from ares.tasks.h1_walk import symmetry as mirror  # noqa: E402
from ares.tasks.h1_walk.reference_motion import get_reference_motion  # noqa: E402

# 등록된 Task와 연결돼야 하는 설정 클래스 (정리 후 남긴 Task 전체)
EXPECTED_TASKS = {
    "ARES-H1-Walk-Symmetric-Scratch-v0": "flat_env_cfg:AresH1WalkV39EnvCfg",
    "ARES-H1-Walk-Stance-Rhythm-v0": "experimental_env_cfg:AresH1WalkStanceRhythmEnvCfg",
    "ARES-H1-Walk-Heading-Hold-v0": "experimental_env_cfg:AresH1WalkHeadingHoldEnvCfg",
    "ARES-H1-Walk-Speed-Range-v0": "experimental_env_cfg:AresH1WalkSpeedRangeEnvCfg",
    "ARES-H1-Walk-Turn-v0": "experimental_env_cfg:AresH1WalkTurnEnvCfg",
    "ARES-H1-Walk-Hip-Roll-Fixed-v0": "experimental_env_cfg:AresH1WalkHipRollFixedEnvCfg",
    "ARES-H1-Walk-Even-Loop-v0": "experimental_env_cfg:AresH1WalkEvenLoopEnvCfg",
    "ARES-H1-Walk-Clean-Reference-v0": "experimental_env_cfg:AresH1WalkCleanReferenceEnvCfg",
    "ARES-H1-Walk-Turn-Symmetric-v0": "experimental_env_cfg:AresH1WalkTurnEnvCfg",
    "ARES-H1-Walk-Clean-Symmetric-v0": "experimental_env_cfg:AresH1WalkCleanReferenceEnvCfg",
    "ARES-H1-Walk-Com-Random-v0": "experimental_env_cfg:AresH1WalkComRandomEnvCfg",
    "ARES-H1-Walk-Stand-v0": "experimental_env_cfg:AresH1WalkStandEnvCfg",
    "ARES-H1-Walk-Stand-Ten-v0": "experimental_env_cfg:AresH1WalkStandTenEnvCfg",
    "ARES-H1-Walk-Stand-Phase-Hold-v0": "experimental_env_cfg:AresH1WalkStandPhaseHoldEnvCfg",
    "ARES-H1-Walk-Turn-Com-Mirror-v0":"experimental_env_cfg:AresH1WalkTurnComMirrorEnvCfg",
    "ARES-H1-Walk-Clean-Com-Mirror-v0": "experimental_env_cfg:AresH1WalkCleanComMirrorEnvCfg",
    "ARES-H1-Walk-Straight-Phase-Reference-Symmetric-v0": "flat_env_cfg:AresH1WalkV19EnvCfg",
    "ARES-H1-Walk-Flat-v0": "flat_env_cfg:AresH1WalkFlatEnvCfg",
    "ARES-H1-Walk-Straight-v0": "flat_env_cfg:AresH1WalkStraightEnvCfg",
    "ARES-H1-Walk-Straight-Phase-v0": "flat_env_cfg:AresH1WalkStraightPhaseEnvCfg",
    "ARES-H1-Walk-Straight-Phase-Reference-v0": "flat_env_cfg:AresH1WalkRefEnvCfg",
}

# v19 보상 집합의 참조 보상 가중치
V19_REFERENCE_WEIGHTS = {
    "reference_leg_pose": 0.10, "reference_leg_worst_side_pose": 0.03,
    "reference_left_knee_pose": 0.03, "reference_right_knee_pose": 0.04,
    "straight_foot_contact_balance": 0.05, "reference_hip_roll_pose": 0.03,
    "reference_leg_velocity": 0.02, "reference_right_knee_velocity": 0.015,
}
ONE_SIDED_KNEE_REWARDS = (
    "reference_left_knee_pose", "reference_right_knee_pose", "reference_right_knee_velocity",
)


# 보상·관측에 필요한 최소 상태만 가진 CPU 환경을 만들어 GPU/시뮬레이터 없이 검증한다.
def make_env(cfg, speed=0.8):
    command = torch.tensor([[speed, 0.0, 0.0]])
    return SimpleNamespace(
        cfg=cfg, device="cpu", step_dt=0.02,
        episode_length_buf=torch.zeros(1, dtype=torch.long),
        command_manager=SimpleNamespace(get_command=lambda name: command),
    )


# 앞에 다른 action term이 있는 가짜 action manager를 만든다.
def make_action_env(joint_names, action):
    terms = {
        "other": SimpleNamespace(action_dim=2),
        "joint_pos": SimpleNamespace(action_dim=len(joint_names), _joint_names=joint_names),
    }
    return SimpleNamespace(device="cpu", action_manager=SimpleNamespace(
        active_terms=list(terms), get_term=terms.__getitem__, action=action,
    ))


# 서로 다른 Task와 관절 순서가 기준 환경에 영향을 주지 않는지 검증한다.
class H1ConfigIsolationTests(unittest.TestCase):
    # 남긴 Task가 의도한 클래스에 연결되고 참조 파일이 존재해야 한다.
    def test_task_registrations(self):
        for task, target in EXPECTED_TASKS.items():
            entry = gym.spec(task).kwargs["env_cfg_entry_point"]
            self.assertEqual(entry, f"ares.tasks.h1_walk.{target}")
            module, name = entry.split(":")
            cfg = getattr(importlib.import_module(module), name)()
            self.assertTrue(Path(cfg.reference_motion_path).is_file())

    # v39는 v19 대비 무릎 전용 보상 제거, 지지 시간 보상, 발목 감점, 위상 배율만 다르다.
    def test_v39_config(self):
        v19 = baseline.AresH1WalkV19EnvCfg()
        v39 = baseline.AresH1WalkV39EnvCfg()
        self.assertEqual(v39.reference_phase_rate, 1.84)
        self.assertEqual(v19.reference_phase_rate, 1.0)
        self.assertEqual(v39.reference_motion_path, v19.reference_motion_path)
        for name in ONE_SIDED_KNEE_REWARDS:
            self.assertIsNone(getattr(v39.rewards, name))
        self.assertEqual(v39.rewards.ankle_action_l2.weight, -0.005)
        stance = v39.rewards.stance_time_balance
        self.assertEqual(stance.weight, 0.04)
        self.assertEqual(stance.params["target_stance_sum"], 0.60)
        for name, weight in V19_REFERENCE_WEIGHTS.items():
            if name not in ONE_SIDED_KNEE_REWARDS:
                self.assertEqual(getattr(v39.rewards, name).weight, weight)

    # v34는 v19 보상을 모두 유지하고 지지 시간 보상만 추가한다.
    def test_v34_config(self):
        v34 = experiments.AresH1WalkStanceRhythmEnvCfg()
        self.assertEqual(v34.reference_phase_rate, 1.0)
        self.assertFalse(hasattr(v34.rewards, "ankle_action_l2"))
        for name, weight in V19_REFERENCE_WEIGHTS.items():
            self.assertEqual(getattr(v34.rewards, name).weight, weight)
        stance = v34.rewards.stance_time_balance
        self.assertEqual(stance.weight, 0.04)
        self.assertEqual(stance.params["std"], 0.08)
        self.assertEqual(stance.params["target_stance_sum"], 0.60)
        self.assertEqual(stance.params["stance_sum_std"], 0.10)

    # v41은 v39 설정에서 시작 방향, 목표 방향, 회전 명령 범위만 바꾸고 v39에는 영향을 주지 않아야 한다.
    def test_v41_heading_hold_config(self):
        v41 = experiments.AresH1WalkHeadingHoldEnvCfg()
        v39 = baseline.AresH1WalkV39EnvCfg()
        command, base_command = v41.commands.base_velocity, v39.commands.base_velocity
        self.assertTrue(command.heading_command)
        self.assertEqual(command.ranges.heading, (0.0, 0.0))
        self.assertEqual(command.ranges.ang_vel_z, (-0.08, 0.08))
        self.assertLess(max(abs(v) for v in command.ranges.ang_vel_z), 0.1)
        self.assertEqual(v41.events.reset_base.params["pose_range"]["yaw"], (0.0, 0.0))
        # v39 기준 설정은 그대로여야 한다.
        self.assertEqual(base_command.ranges.ang_vel_z, (0.0, 0.0))
        self.assertNotEqual(v39.events.reset_base.params["pose_range"]["yaw"], (0.0, 0.0))
        self.assertNotEqual(base_command.ranges.heading, (0.0, 0.0))
        # 보상과 위상 배율은 v39와 같아야 한다.
        self.assertEqual(v41.reference_phase_rate, v39.reference_phase_rate)
        self.assertEqual(v41.rewards.to_dict(), v39.rewards.to_dict())

    # v42는 v41에서 전진 속도 범위와 리듬 지수만 바꾸고, v41에는 영향을 주지 않아야 한다.
    def test_v42_speed_range_config(self):
        v42 = experiments.AresH1WalkSpeedRangeEnvCfg()
        v41 = experiments.AresH1WalkHeadingHoldEnvCfg()
        self.assertEqual(v42.commands.base_velocity.ranges.lin_vel_x, (0.6, 1.0))
        self.assertEqual(v42.reference_speed_exponent, 0.5)
        self.assertEqual(v41.commands.base_velocity.ranges.lin_vel_x, (0.8, 0.8))
        self.assertIsNone(v41.reference_speed_exponent)
        self.assertIsNone(baseline.AresH1WalkV39EnvCfg().reference_speed_exponent)
        self.assertEqual(v42.rewards.to_dict(), v41.rewards.to_dict())
        self.assertEqual(v42.reference_phase_rate, v41.reference_phase_rate)
        self.assertEqual(v42.reference_motion_path, v41.reference_motion_path)
        self.assertEqual(v42.commands.base_velocity.ranges.ang_vel_z, (-0.08, 0.08))
        self.assertEqual(v42.commands.base_velocity.ranges.lin_vel_y, v41.commands.base_velocity.ranges.lin_vel_y)

    # v43은 v42에서 목표 방향 범위와 회전 명령 상한만 바꾸고, v42에는 영향을 주지 않아야 한다.
    def test_v43_turn_config(self):
        v43 = experiments.AresH1WalkTurnEnvCfg()
        v42 = experiments.AresH1WalkSpeedRangeEnvCfg()
        command, base = v43.commands.base_velocity, v42.commands.base_velocity
        self.assertEqual(command.ranges.heading, (-np.pi, np.pi))
        self.assertEqual(command.ranges.ang_vel_z, (-0.4, 0.4))
        self.assertTrue(command.heading_command)
        self.assertEqual(command.heading_control_stiffness, base.heading_control_stiffness)
        self.assertEqual(command.ranges.lin_vel_x, base.ranges.lin_vel_x)
        self.assertEqual(base.ranges.heading, (0.0, 0.0))
        self.assertEqual(base.ranges.ang_vel_z, (-0.08, 0.08))
        self.assertEqual(v43.reference_speed_exponent, v42.reference_speed_exponent)
        self.assertEqual(v43.rewards.to_dict(), v42.rewards.to_dict())
        self.assertEqual(v43.events.reset_base.params["pose_range"]["yaw"], (0.0, 0.0))

    # v44는 v43에서 참조 파일만 다르고, 새 참조는 hip_roll 두 열만 바뀌고 좌우 거울 대칭이어야 한다.
    def test_v44_hip_roll_fixed_reference(self):
        v44 = experiments.AresH1WalkHipRollFixedEnvCfg()
        v43 = experiments.AresH1WalkTurnEnvCfg()
        self.assertNotEqual(v44.reference_motion_path, v43.reference_motion_path)
        self.assertEqual(v43.reference_motion_path, str(baseline.SYMMETRIC_REFERENCE_MOTION_PATH.resolve()))
        self.assertEqual(v44.rewards.to_dict(), v43.rewards.to_dict())
        self.assertEqual(v44.commands.to_dict(), v43.commands.to_dict())
        self.assertEqual(v44.reference_speed_exponent, v43.reference_speed_exponent)
        old, new = get_reference_motion(make_env(v43)), get_reference_motion(make_env(v44))
        np.testing.assert_array_equal(old.leg_positions, new.leg_positions)
        self.assertFalse(np.allclose(old.hip_roll_positions, new.hip_roll_positions))
        left, right = new.hip_roll_positions[:, 0], new.hip_roll_positions[:, 1]
        self.assertAlmostEqual(float(left.mean()), 0.0, places=4)
        self.assertLess(np.corrcoef(left, np.roll(right, -(len(right) // 2)))[0, 1], -0.95)

    # v45는 v43에서 참조(56프레임)와 위상 배율만 다르고, 한 주기 시간과 좌우 반 주기 관계가 맞아야 한다.
    def test_v45_even_loop_reference(self):
        v45 = experiments.AresH1WalkEvenLoopEnvCfg()
        v43 = experiments.AresH1WalkTurnEnvCfg()
        self.assertEqual(v45.rewards.to_dict(), v43.rewards.to_dict())
        self.assertEqual(v45.commands.to_dict(), v43.commands.to_dict())
        old, new = get_reference_motion(make_env(v43)), get_reference_motion(make_env(v45))
        self.assertEqual(len(old.leg_positions), 57)
        self.assertEqual(len(new.leg_positions), 56)
        # 한 주기 시간 = 프레임 수 / (fps × 위상 배율)이 같아야 한다.
        self.assertAlmostEqual(56 / (50 * v45.reference_phase_rate), 57 / (50 * v43.reference_phase_rate), places=6)
        # 오른쪽 sagittal 관절은 왼쪽을 정확히 반 주기(28프레임) 민 파형이다.
        np.testing.assert_allclose(new.leg_positions[:, 1::2], np.roll(new.leg_positions[:, 0::2], 28, axis=0), atol=1e-6)
        # hip_roll은 기존 참조의 앞 56프레임 그대로다.
        np.testing.assert_array_equal(new.hip_roll_positions, old.hip_roll_positions[:56])

    # v46은 v43에서 참조와 위상 배율만 다르고, 새 참조는 56프레임·좌우 대칭(hip_roll 거울 포함)이어야 한다.
    def test_v46_clean_reference(self):
        v46 = experiments.AresH1WalkCleanReferenceEnvCfg()
        v43 = experiments.AresH1WalkTurnEnvCfg()
        self.assertEqual(v46.rewards.to_dict(), v43.rewards.to_dict())
        self.assertEqual(v46.commands.to_dict(), v43.commands.to_dict())
        self.assertAlmostEqual(56 / (50 * v46.reference_phase_rate), 57 / (50 * v43.reference_phase_rate), places=6)
        ref = get_reference_motion(make_env(v46))
        self.assertEqual(len(ref.leg_positions), 56)
        np.testing.assert_allclose(ref.leg_positions[:, 1::2], np.roll(ref.leg_positions[:, 0::2], 28, axis=0), atol=1e-6)
        np.testing.assert_allclose(ref.hip_roll_positions[:, 1], -np.roll(ref.hip_roll_positions[:, 0], 28), atol=1e-6)

    # v49는 v43과 base_com 이벤트(몸통 질량 중심 x·y ±1 cm, 시작 시 한 번)만 다르다.
    def test_v49_com_random_config(self):
        v49 = experiments.AresH1WalkComRandomEnvCfg()
        v43 = experiments.AresH1WalkTurnEnvCfg()
        self.assertEqual(v49.rewards.to_dict(), v43.rewards.to_dict())
        self.assertEqual(v49.commands.to_dict(), v43.commands.to_dict())
        self.assertEqual(v49.reference_motion_path, v43.reference_motion_path)
        events = v49.events.to_dict()
        term = events.pop("base_com")
        original = v43.events.to_dict()
        self.assertIsNone(original.pop("base_com"))
        self.assertEqual(events, original)
        self.assertEqual(term["mode"], "startup")
        self.assertEqual(term["params"]["asset_cfg"]["body_names"], "torso_link")
        self.assertEqual(term["params"]["com_range"], {"x": (-0.01, 0.01), "y": (-0.01, 0.01), "z": (0.0, 0.0)})

    # v50은 v43과 정지 명령 비율, 서 있기 보상 2개만 다르다.
    def test_v50_stand_config(self):
        v50 = experiments.AresH1WalkStandEnvCfg()
        v43 = experiments.AresH1WalkTurnEnvCfg()

        # 명령: 정지 비율만 다르다.
        self.assertEqual(v43.commands.base_velocity.rel_standing_envs, 0.02)
        self.assertEqual(v50.commands.base_velocity.rel_standing_envs, 0.2)
        v50_commands = v50.commands.to_dict()
        v43_commands = v43.commands.to_dict()
        v50_commands["base_velocity"].pop("rel_standing_envs")
        v43_commands["base_velocity"].pop("rel_standing_envs")
        self.assertEqual(v50_commands, v43_commands)

        # 보상: 서 있기 보상 2개만 추가됐다.
        rewards = v50.rewards.to_dict()
        stand_pose = rewards.pop("stand_still_leg_pose")
        stand_feet = rewards.pop("stand_both_feet_contact")
        self.assertEqual(rewards, v43.rewards.to_dict())
        self.assertEqual(stand_pose["weight"], -0.4)
        self.assertEqual(stand_feet["weight"], 0.5)

        # 참조와 이벤트는 그대로다.
        self.assertEqual(v50.reference_motion_path, v43.reference_motion_path)
        self.assertEqual(v50.events.to_dict(), v43.events.to_dict())

    # v51은 v50과 정지 명령 비율(0.2 → 0.1)만 다르다.
    def test_v51_stand_ten_config(self):
        v51 = experiments.AresH1WalkStandTenEnvCfg()
        v50 = experiments.AresH1WalkStandEnvCfg()

        self.assertEqual(v51.commands.base_velocity.rel_standing_envs, 0.1)

        v51_commands = v51.commands.to_dict()
        v50_commands = v50.commands.to_dict()
        v51_commands["base_velocity"].pop("rel_standing_envs")
        v50_commands["base_velocity"].pop("rel_standing_envs")
        self.assertEqual(v51_commands, v50_commands)

        self.assertEqual(v51.rewards.to_dict(), v50.rewards.to_dict())
        self.assertEqual(v51.events.to_dict(), v50.events.to_dict())
        self.assertEqual(v51.reference_motion_path, v50.reference_motion_path)

    # v52는 v50과 참조 위상 멈춤 설정 하나만 다르다. 기존 환경은 모두 꺼져 있다.
    def test_v52_phase_hold_config(self):
        v52 = experiments.AresH1WalkStandPhaseHoldEnvCfg()
        v50 = experiments.AresH1WalkStandEnvCfg()

        self.assertTrue(v52.reference_freeze_when_standing)
        self.assertFalse(v50.reference_freeze_when_standing)
        self.assertFalse(experiments.AresH1WalkTurnEnvCfg().reference_freeze_when_standing)

        v52_dict = v52.to_dict()
        v50_dict = v50.to_dict()
        v52_dict.pop("reference_freeze_when_standing")
        v50_dict.pop("reference_freeze_when_standing")
        self.assertEqual(v52_dict, v50_dict)

    # 위상 멈춤: 켜진 환경은 정지 명령 동안 위상이 그대로이고, 걷기 명령이 오면 이어 간다.
    # 꺼진 환경(v50)은 정지 명령에도 기존처럼 최소 속도 배율로 진행한다.
    def test_v52_phase_freezes_while_standing(self):
        phase = lambda env: get_reference_motion(env).phase_cache["cpu"]["phase"].item()

        for cfg, frozen in (
            (experiments.AresH1WalkStandPhaseHoldEnvCfg(), True),
            (experiments.AresH1WalkStandEnvCfg(), False),
        ):
            command = torch.tensor([[0.8, 0.0, 0.0]])
            env = make_env(cfg)
            env.command_manager = SimpleNamespace(get_command=lambda name: command)

            # 걷기 10스텝
            baseline.ref_frame_ids(env, "base_velocity", 57)
            env.episode_length_buf += 10
            baseline.ref_frame_ids(env, "base_velocity", 57)
            walked = phase(env)
            self.assertAlmostEqual(walked, 18.4, places=3)

            # 정지 10스텝
            command[0, 0] = 0.0
            env.episode_length_buf += 10
            baseline.ref_frame_ids(env, "base_velocity", 57)
            if frozen:
                self.assertAlmostEqual(phase(env), walked, places=5)
            else:
                self.assertAlmostEqual(phase(env), walked + 18.4 * 0.75 ** 0.5, places=3)

            # 다시 걷기 10스텝: 멈춘 위상에서 이어 간다.
            held = phase(env)
            command[0, 0] = 0.8
            env.episode_length_buf += 10
            baseline.ref_frame_ids(env, "base_velocity", 57)
            self.assertAlmostEqual(phase(env), held + 18.4, places=3)

    # 질량 중심 반전 평가 환경은 원래 환경과 이벤트 하나(torso_com_mirror)만 다르다.
    def test_com_mirror_eval_config(self):
        pairs = (
            (experiments.AresH1WalkTurnComMirrorEnvCfg(), experiments.AresH1WalkTurnEnvCfg()),
            (experiments.AresH1WalkCleanComMirrorEnvCfg(), experiments.AresH1WalkCleanReferenceEnvCfg()),
        )
        for mirrored, original in pairs:
            self.assertEqual(mirrored.rewards.to_dict(), original.rewards.to_dict())
            self.assertEqual(mirrored.commands.to_dict(), original.commands.to_dict())
            self.assertEqual(mirrored.reference_motion_path, original.reference_motion_path)
            events = mirrored.events.to_dict()
            term = events.pop("torso_com_mirror")
            self.assertEqual(events, original.events.to_dict())
            self.assertEqual(term["mode"], "startup")
            self.assertEqual(term["params"]["y_scale"], -1.0)
            self.assertEqual(term["params"]["asset_cfg"]["body_names"], "torso_link")

    # v47만 대칭 PPO 설정을 쓰고, 다른 Task는 기본 H1 Flat PPO 설정을 그대로 쓴다.
    def test_v47_symmetric_agent(self):
        from ares.tasks.h1_walk.agents_cfg import H1SymmetricPPORunnerCfg
        for task in ("ARES-H1-Walk-Turn-Symmetric-v0", "ARES-H1-Walk-Clean-Symmetric-v0"):
            self.assertEqual(gym.spec(task).kwargs["rsl_rl_cfg_entry_point"],
                             "ares.tasks.h1_walk.agents_cfg:H1SymmetricPPORunnerCfg")
        self.assertTrue(gym.spec("ARES-H1-Walk-Turn-v0").kwargs["rsl_rl_cfg_entry_point"].endswith(":H1FlatPPORunnerCfg"))
        symmetry = H1SymmetricPPORunnerCfg().algorithm.symmetry_cfg
        self.assertTrue(symmetry.use_data_augmentation)
        self.assertFalse(symmetry.use_mirror_loss)
        self.assertIs(symmetry.data_augmentation_func, mirror.compute_symmetric_states)

    # 거울 변환: 관절 좌우 교환·부호, 두 번 적용하면 원래대로, 대칭 참조에서는 반 주기 뒤 목표와 같아야 한다.
    def test_mirror_transform(self):
        names = ["left_hip_yaw", "right_hip_yaw", "torso", "left_hip_roll", "right_hip_roll",
                 "left_shoulder_pitch", "right_shoulder_pitch", "left_hip_pitch", "right_hip_pitch",
                 "left_shoulder_roll", "right_shoulder_roll", "left_knee", "right_knee",
                 "left_shoulder_yaw", "right_shoulder_yaw", "left_ankle", "right_ankle", "left_elbow", "right_elbow"]
        source, sign = mirror.joint_mirror_map(names)
        self.assertEqual((source[0], sign[0]), (1, -1.0))   # left_hip_yaw <- right_hip_yaw, 부호 반전
        self.assertEqual((source[2], sign[2]), (2, -1.0))   # torso는 자기 자신, 부호 반전
        self.assertEqual((source[7], sign[7]), (8, 1.0))    # left_hip_pitch <- right_hip_pitch
        self.assertEqual((source[11], sign[11]), (12, 1.0)) # left_knee <- right_knee
        src, sgn = torch.tensor(source), torch.tensor(sign)
        obs = torch.randn(5, 79)
        once = mirror.mirror_policy_obs(obs, src, sgn, src, sgn)
        torch.testing.assert_close(mirror.mirror_policy_obs(once, src, sgn, src, sgn), obs)
        # 명령 vy·wz, 몸통 각속도 x·z, 위상 부호가 뒤집힌다.
        torch.testing.assert_close(once[:, 9:12], obs[:, 9:12] * torch.tensor([1.0, -1.0, -1.0]))
        torch.testing.assert_close(once[:, 69:71], -obs[:, 69:71])
        # 깨끗한 대칭 참조(56프레임)에서 거울 목표 = 반 주기(28프레임) 뒤 목표.
        ref = get_reference_motion(make_env(experiments.AresH1WalkCleanReferenceEnvCfg())).lower_body_positions
        obs = torch.zeros(len(ref), 79)
        obs[:, 71:79] = torch.tensor(ref)
        mirrored = mirror.mirror_policy_obs(obs, src, sgn, src, sgn)[:, 71:79]
        torch.testing.assert_close(mirrored, torch.tensor(np.roll(ref, -28, axis=0)), atol=1e-5, rtol=0)

    # 위상 진행: 기존 환경은 속도에 정비례, v42는 √(속도/0.8)배이고, 0.8 m/s에서는 둘이 같아야 한다.
    def test_speed_factor_phase(self):
        phase = lambda env: get_reference_motion(env).phase_cache["cpu"]["phase"].item()
        expected = {
            (0.6, False): 18.4 * 0.75, (0.6, True): 18.4 * 0.75 ** 0.5,
            (0.8, False): 18.4, (0.8, True): 18.4,
            (1.0, False): 18.4 * 1.25, (1.0, True): 18.4 * 1.25 ** 0.5,
        }
        for (speed, v42), value in expected.items():
            cfg = experiments.AresH1WalkSpeedRangeEnvCfg() if v42 else experiments.AresH1WalkHeadingHoldEnvCfg()
            env = make_env(cfg, speed)
            baseline.ref_frame_ids(env, "base_velocity", 57)
            env.episode_length_buf += 10
            baseline.ref_frame_ids(env, "base_velocity", 57)
            self.assertAlmostEqual(phase(env), value, places=3)

    # 관절 속도 목표: v42는 참조 속도 × 위상 배율 × k, 기존 환경은 k를 곱하지 않는다.
    def test_speed_factor_velocity_target(self):
        for v42, speed in ((True, 0.6), (True, 1.0), (False, 0.6)):
            cfg = experiments.AresH1WalkSpeedRangeEnvCfg() if v42 else experiments.AresH1WalkHeadingHoldEnvCfg()
            env = make_env(cfg, speed)
            reference = get_reference_motion(env).tensor("leg_velocities", "cpu")
            k = (speed / 0.8) ** 0.5 if v42 else 1.0
            joint_vel = (reference[0] * cfg.reference_phase_rate * k).unsqueeze(0)
            env.scene = {"robot": SimpleNamespace(data=SimpleNamespace(joint_vel=joint_vel))}
            asset = SimpleNamespace(name="robot", joint_ids=list(range(joint_vel.shape[1])))
            reward = baseline.ref_leg_velocity_reward(env, "base_velocity", asset, std=1.0).item()
            self.assertAlmostEqual(reward, 1.0, places=5)

    # 지지 시간 합 목표: v42는 0.60 / k, 기존 환경은 속도와 관계없이 0.60이다.
    def test_speed_factor_stance_target(self):
        sensor = SimpleNamespace(name="contact_forces", body_ids=[0, 1])
        params = {"target_stance_sum": 0.60, "stance_sum_std": 0.10}
        for v42, speed in ((True, 0.6), (True, 1.0), (False, 1.0)):
            cfg = experiments.AresH1WalkSpeedRangeEnvCfg() if v42 else experiments.AresH1WalkHeadingHoldEnvCfg()
            env = make_env(cfg, speed)
            data = SimpleNamespace(
                current_contact_time=SimpleNamespace(torch=torch.zeros(1, 2)),
                last_contact_time=SimpleNamespace(torch=torch.zeros(1, 2)),
            )
            env.scene = SimpleNamespace(sensors={"contact_forces": SimpleNamespace(data=data)})
            baseline.stance_time_balance_reward(env, "base_velocity", sensor, **params)
            env._ares_stance_time_state["valid"].fill_(True)
            half = 0.30 / ((speed / 0.8) ** 0.5 if v42 else 1.0)
            env._ares_stance_time_state["duration"].copy_(torch.tensor([[half, half]]))
            reward = baseline.stance_time_balance_reward(env, "base_velocity", sensor, **params).item()
            self.assertAlmostEqual(reward, 1.0, places=5)

    # v39·v34 설정을 만들거나 바꿔도 v19 기준 보상 집합은 바뀌지 않아야 한다.
    def test_derived_configs_do_not_change_v19(self):
        v19 = baseline.AresH1WalkV19EnvCfg()
        v39 = baseline.AresH1WalkV39EnvCfg()
        experiments.AresH1WalkStanceRhythmEnvCfg()
        self.assertIsInstance(v19.rewards, baseline.AresH1V19Rewards)
        self.assertFalse(hasattr(v19.rewards, "stance_time_balance"))
        self.assertFalse(hasattr(v19.rewards, "ankle_action_l2"))
        for name, weight in V19_REFERENCE_WEIGHTS.items():
            self.assertEqual(getattr(v19.rewards, name).weight, weight)
        v39.rewards.reference_leg_pose.weight = 9.0
        self.assertEqual(v19.rewards.reference_leg_pose.weight, 0.10)
        self.assertEqual(baseline.AresH1WalkV19EnvCfg().rewards.reference_leg_pose.weight, 0.10)

    # 좌우 차이가 같아도 지지 시간 합이 목표에서 벗어나면 보상이 감소해야 한다.
    def test_stance_rhythm_reward(self):
        env = make_env(baseline.AresH1WalkV19EnvCfg())
        data = SimpleNamespace(
            current_contact_time=SimpleNamespace(torch=torch.zeros(1, 2)),
            last_contact_time=SimpleNamespace(torch=torch.zeros(1, 2)),
        )
        env.scene = SimpleNamespace(sensors={"contact_forces": SimpleNamespace(data=data)})
        sensor = SimpleNamespace(name="contact_forces", body_ids=[0, 1])
        baseline.stance_time_balance_reward(env, "base_velocity", sensor)
        env._ares_stance_time_state["valid"].fill_(True)

        # 유효한 최근 종료 기록으로 보상 수식만 분리해 검사한다.
        def reward(left, right, **kwargs):
            env._ares_stance_time_state["duration"].copy_(torch.tensor([[left, right]]))
            return baseline.stance_time_balance_reward(
                env, "base_velocity", sensor, **kwargs
            ).item()

        self.assertAlmostEqual(reward(0.30, 0.30), reward(0.35, 0.35))
        params = {"target_stance_sum": 0.60, "stance_sum_std": 0.10}
        self.assertAlmostEqual(reward(0.30, 0.30, **params), 1.0)
        self.assertAlmostEqual(reward(0.35, 0.35, **params), np.exp(-1), places=5)
        self.assertAlmostEqual(reward(0.25, 0.25, **params), np.exp(-1), places=5)
        self.assertLess(reward(0.265, 0.335, **params), reward(0.30, 0.30, **params))
        with self.assertRaises(ValueError):
            reward(0.30, 0.30, target_stance_sum=0.60, stance_sum_std=0.0)

    # 완료된 지지 시간, 초기 구간 제외, 리셋, 오래된 기록 만료를 CPU에서 확인한다.
    def test_completed_stance_time_reward(self):
        env = make_env(baseline.AresH1WalkV19EnvCfg())
        current = torch.zeros(1, 2)
        completed = torch.zeros(1, 2)
        env.scene = SimpleNamespace(sensors={"contact_forces": SimpleNamespace(
            data=SimpleNamespace(current_contact_time=SimpleNamespace(torch=current),
                                 last_contact_time=SimpleNamespace(torch=completed))
        )})
        sensor = SimpleNamespace(name="contact_forces", body_ids=[0, 1])

        # 센서의 접지 시작·종료를 흉내 내되 실제 종료 시간은 별도 값으로 전달한다.
        def sample(step, left, right, durations=(0.0, 0.0)):
            env.episode_length_buf.fill_(step)
            current.copy_(torch.tensor([[left, right]]))
            completed.copy_(torch.tensor([durations]))
            return baseline.stance_time_balance_reward(env, "base_velocity", sensor).item()

        self.assertEqual(sample(0, 0.10, 0.0), 0.0)
        self.assertEqual(sample(1, 0.0, 0.02, (0.24, 0.0)), 0.0)
        self.assertEqual(sample(18, 0.02, 0.0, (0.24, 0.34)), 0.0)
        unequal = sample(30, 0.0, 0.02, (0.24, 0.34))
        self.assertGreater(unequal, 0.0)
        self.assertLess(unequal, 0.3)
        equal = sample(42, 0.02, 0.0, (0.24, 0.24))
        self.assertAlmostEqual(equal, 1.0)
        self.assertAlmostEqual(sample(42, 0.02, 0.0, (0.24, 0.24)), equal)
        self.assertEqual(sample(100, 0.50, 0.0, (0.24, 0.24)), 0.0)
        self.assertEqual(sample(0, 0.02, 0.0), 0.0)
        self.assertFalse(env._ares_stance_time_state["valid"].any().item())

    # 발목이 다른 열에 있거나 앞에 다른 action term이 있어도 두 발목 열만 감점한다.
    def test_ankle_action_uses_actual_action_order(self):
        for names in (["left_ankle", "knee", "right_ankle"], ["right_ankle", "left_ankle", "knee"]):
            action = torch.zeros(1, 2 + len(names))
            action[0, :2] = 5.0
            action[0, 2 + names.index("left_ankle")] = 1.0
            action[0, 2 + names.index("right_ankle")] = 2.0
            action[0, 2 + names.index("knee")] = 7.0
            env = make_action_env(names, action)
            self.assertEqual(baseline.ankle_action_l2(env).item(), 5.0)

    # 같은 장치·환경 개수에서도 참조 경로, 텐서, 위상이 별개여야 한다.
    def test_reference_and_phase_are_environment_owned(self):
        first = make_env(baseline.AresH1WalkSymRefEnvCfg())
        second = make_env(baseline.AresH1WalkStraightEnvCfg())
        ref_first, ref_second = get_reference_motion(first), get_reference_motion(second)
        self.assertNotEqual(ref_first.path, ref_second.path)
        snapshot = ref_first.tensor("leg_positions", "cpu").clone()
        ref_second.tensor("leg_positions", "cpu")
        torch.testing.assert_close(ref_first.tensor("leg_positions", "cpu"), snapshot)
        self.assertEqual(baseline.ref_frame_ids(first, "base_velocity", 57).item(), 0)
        self.assertEqual(baseline.ref_frame_ids(second, "base_velocity", 57).item(), 0)
        first.episode_length_buf += 3
        self.assertEqual(baseline.ref_frame_ids(first, "base_velocity", 57).item(), 3)
        self.assertEqual(baseline.ref_frame_ids(second, "base_velocity", 57).item(), 0)
        first.episode_length_buf.zero_()
        self.assertEqual(baseline.ref_frame_ids(first, "base_velocity", 57).item(), 0)

    # v39의 위상 배율이 참조 프레임 진행 속도에 반영되어야 한다.
    def test_v39_phase_rate(self):
        v19 = make_env(baseline.AresH1WalkV19EnvCfg())
        v39 = make_env(baseline.AresH1WalkV39EnvCfg())
        for env in (v19, v39):
            baseline.ref_frame_ids(env, "base_velocity", 57)
            env.episode_length_buf += 10
            baseline.ref_frame_ids(env, "base_velocity", 57)
        # 프레임 번호는 float32 내림 오차가 있어 누적 위상 값을 직접 비교한다.
        phase = lambda env: get_reference_motion(env).phase_cache["cpu"]["phase"].item()
        self.assertAlmostEqual(phase(v19), 10.0, places=4)
        self.assertAlmostEqual(phase(v39), 18.4, places=4)

    # 같은 파일을 읽어도 텐서와 가변 캐시를 공유하지 않는다.
    def test_same_reference_file_has_separate_caches(self):
        first = get_reference_motion(make_env(baseline.AresH1WalkSymRefEnvCfg()))
        second = get_reference_motion(make_env(baseline.AresH1WalkSymRefEnvCfg()))
        self.assertNotEqual(first.tensor("leg_positions", "cpu").data_ptr(),
                            second.tensor("leg_positions", "cpu").data_ptr())
        self.assertIsNot(first.contact_balance_cache, second.contact_balance_cache)
        self.assertIsNot(first.phase_cache, second.phase_cache)

    # v19 참조 배열, 속도 단위, 하체 목표 관측의 순서를 보존한다.
    def test_baseline_reference_values(self):
        env = make_env(baseline.AresH1WalkSymRefEnvCfg())
        ref = get_reference_motion(env)
        with np.load(ref.path, allow_pickle=False) as data:
            names = data["joint_names"].tolist()
            positions = data["joint_pos"][:, [names.index(n) for n in baseline.REFERENCE_LEG_JOINTS]]
        np.testing.assert_array_equal(ref.leg_positions, positions)
        np.testing.assert_allclose(ref.leg_velocities,
                                   np.gradient(positions, 1.0 / ref.fps, axis=0))
        self.assertEqual(baseline.ref_phase_obs(env, "base_velocity").shape, (1, 2))
        self.assertEqual(baseline.ref_lower_body_obs(env, "base_velocity").shape, (1, 8))


# Isaac Sim Python에서 직접 실행할 수 있도록 unittest 진입점을 제공한다.
if __name__ == "__main__":
    unittest.main()
