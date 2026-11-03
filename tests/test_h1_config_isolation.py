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
from ares.tasks.h1_walk.reference_motion import get_reference_motion  # noqa: E402

# 등록된 Task와 연결돼야 하는 설정 클래스 (정리 후 남긴 Task 전체)
EXPECTED_TASKS = {
    "ARES-H1-Walk-Symmetric-Scratch-v0": "flat_env_cfg:AresH1WalkV39EnvCfg",
    "ARES-H1-Walk-Stance-Rhythm-v0": "experimental_env_cfg:AresH1WalkStanceRhythmEnvCfg",
    "ARES-H1-Walk-Heading-Hold-v0": "experimental_env_cfg:AresH1WalkHeadingHoldEnvCfg",
    "ARES-H1-Walk-Speed-Range-v0": "experimental_env_cfg:AresH1WalkSpeedRangeEnvCfg",
    "ARES-H1-Walk-Turn-v0": "experimental_env_cfg:AresH1WalkTurnEnvCfg",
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
