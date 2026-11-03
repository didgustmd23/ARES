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


# 보상·관측에 필요한 최소 상태만 가진 CPU 환경을 만들어 GPU/시뮬레이터 없이 검증한다.
def make_env(cfg):
    command = torch.tensor([[0.8, 0.0, 0.0]])
    return SimpleNamespace(
        cfg=cfg, device="cpu", step_dt=0.02,
        episode_length_buf=torch.zeros(1, dtype=torch.long),
        command_manager=SimpleNamespace(get_command=lambda name: command),
    )


# 서로 다른 Task와 관절 순서가 기준 환경에 영향을 주지 않는지 검증한다.
class H1ConfigIsolationTests(unittest.TestCase):
    # v35는 std 하나만 바꾸며 v34의 기존 파라미터와 가중치를 보존해야 한다.
    def test_stance_tight_task_changes_only_std(self):
        previous = experiments.AresH1WalkStanceRhythmEnvCfg()
        current = experiments.AresH1WalkStanceTightEnvCfg()
        before = previous.rewards.stance_time_balance
        after = current.rewards.stance_time_balance
        self.assertEqual(before.params["std"], 0.08)
        self.assertEqual(after.params["std"], 0.06)
        self.assertEqual(before.weight, after.weight)
        self.assertIs(before.func, after.func)
        self.assertEqual(previous.reference_motion_path, current.reference_motion_path)
        for key in ("command_name", "target_stance_sum", "stance_sum_std", "max_age", "min_stance"):
            self.assertEqual(before.params[key], after.params[key])
        entry = gym.spec("ARES-H1-Walk-Stance-Tight-v0").kwargs["env_cfg_entry_point"]
        self.assertEqual(entry, "ares.tasks.h1_walk.experimental_env_cfg:AresH1WalkStanceTightEnvCfg")

    # 좌우 차이가 같아도 지지 시간 합이 목표에서 벗어나면 v34 보상만 감소해야 한다.
    def test_stance_rhythm_reward(self):
        env = make_env(baseline.AresH1WalkV19EnvCfg())
        data = SimpleNamespace(
            current_contact_time=SimpleNamespace(torch=torch.zeros(1, 2)),
            last_contact_time=SimpleNamespace(torch=torch.zeros(1, 2)),
        )
        env.scene = SimpleNamespace(sensors={"contact_forces": SimpleNamespace(data=data)})
        sensor = SimpleNamespace(name="contact_forces", body_ids=[0, 1])
        experiments.stance_time_balance_reward(env, "base_velocity", sensor)
        env._ares_stance_time_state["valid"].fill_(True)

        # 유효한 최근 종료 기록으로 보상 수식만 분리해 검사한다.
        def reward(left, right, **kwargs):
            env._ares_stance_time_state["duration"].copy_(torch.tensor([[left, right]]))
            return experiments.stance_time_balance_reward(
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

    # v34의 추가 파라미터가 v33과 v19에 전파되지 않는지 확인한다.
    def test_stance_rhythm_task_is_isolated(self):
        previous = experiments.AresH1WalkStanceTimeEnvCfg()
        current = experiments.AresH1WalkStanceRhythmEnvCfg()
        self.assertNotIn("target_stance_sum", previous.rewards.stance_time_balance.params)
        self.assertEqual(current.rewards.stance_time_balance.params["target_stance_sum"], 0.60)
        self.assertEqual(current.rewards.stance_time_balance.weight, 0.04)
        self.assertEqual(current.reference_motion_path, previous.reference_motion_path)
        entry = gym.spec("ARES-H1-Walk-Stance-Rhythm-v0").kwargs["env_cfg_entry_point"]
        self.assertEqual(entry, "ares.tasks.h1_walk.experimental_env_cfg:AresH1WalkStanceRhythmEnvCfg")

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
            return experiments.stance_time_balance_reward(env, "base_velocity", sensor).item()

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

    # 새 보상만 별도 Task에 추가되고 기존 기준에는 생기지 않아야 한다.
    def test_stance_time_task_is_isolated(self):
        cfg = baseline.AresH1WalkV19EnvCfg()
        experiment = experiments.AresH1WalkStanceTimeEnvCfg()
        self.assertFalse(hasattr(cfg.rewards, "stance_time_balance"))
        self.assertEqual(experiment.rewards.stance_time_balance.weight, 0.04)
        self.assertEqual(cfg.reference_motion_path, experiment.reference_motion_path)
        self.assertEqual(gym.spec("ARES-H1-Walk-Stance-Time-v0").kwargs["env_cfg_entry_point"],
                         "ares.tasks.h1_walk.experimental_env_cfg:AresH1WalkStanceTimeEnvCfg")

    # 같은 장치·환경 개수에서도 참조 경로, 텐서, 위상이 별개여야 한다.
    def test_reference_and_phase_are_environment_owned(self):
        first = make_env(baseline.AresH1WalkSymRefEnvCfg())
        second = make_env(experiments.AresH1WalkSupportIkEnvCfg())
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

    # 실험 설정 생성·수정이 이미 만든 기준 보상 집합을 바꾸지 않는다.
    def test_experiment_rewards_do_not_change_baseline(self):
        cfg = baseline.AresH1WalkSymRefEnvCfg()
        experiment = experiments.AresH1WalkRightKneeSmoothEnvCfg()
        experiments.AresH1WalkContactEnvCfg()
        self.assertIsInstance(cfg.rewards, baseline.AresH1V19Rewards)
        self.assertFalse(hasattr(cfg.rewards, "right_knee_action_rate"))
        self.assertIsNone(cfg.rewards.reference_contact_phase)
        expected = {
            "reference_leg_pose": 0.10, "reference_leg_worst_side_pose": 0.03,
            "reference_left_knee_pose": 0.03, "reference_right_knee_pose": 0.04,
            "straight_foot_contact_balance": 0.05, "reference_hip_roll_pose": 0.03,
            "reference_leg_velocity": 0.02, "reference_right_knee_velocity": 0.015,
        }
        for name, weight in expected.items():
            self.assertEqual(getattr(cfg.rewards, name).weight, weight)
        experiment.rewards.reference_leg_pose.weight = 9.0
        self.assertEqual(cfg.rewards.reference_leg_pose.weight, 0.10)

    # 오른쪽 무릎이 다른 열로 이동하거나 앞에 다른 action term이 있어도 정확한 열을 고른다.
    def test_right_knee_uses_actual_action_order(self):
        for names in (["right_knee", "left_knee"], ["left_knee", "right_knee"]):
            terms = {
                "other": SimpleNamespace(action_dim=2),
                "joint_pos": SimpleNamespace(action_dim=2, _joint_names=names),
            }
            index = 2 + names.index("right_knee")
            action = torch.zeros(1, 4)
            action[0, index] = 3.0
            env = SimpleNamespace(action_manager=SimpleNamespace(
                active_terms=list(terms), get_term=terms.__getitem__,
                action=action, prev_action=torch.zeros_like(action),
            ))
            self.assertEqual(experiments.right_knee_action_rate_l2(env).item(), 9.0)
            self.assertEqual(env._ares_right_knee_action_index, index)

    # 기존 Task ID가 분리한 파일의 실제 클래스에 계속 연결되는지 확인한다.
    def test_existing_task_registrations(self):
        suffixes = ("Symmetric", "Stance-Stable", "Contact", "Support-IK", "Right-Knee-Smooth")
        for suffix in suffixes:
            task = f"ARES-H1-Walk-Straight-Phase-Reference-{suffix}-v0"
            entry = gym.spec(task).kwargs["env_cfg_entry_point"]
            module, name = entry.split(":")
            cfg = getattr(importlib.import_module(module), name)()
            self.assertTrue(Path(cfg.reference_motion_path).is_file())


# Isaac Sim Python에서 직접 실행할 수 있도록 unittest 진입점을 제공한다.
if __name__ == "__main__":
    unittest.main()
