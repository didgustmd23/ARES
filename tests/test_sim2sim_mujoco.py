"""MuJoCo Sim-to-Sim 보조 함수와 실행기 구성의 CPU 전용 테스트.

시뮬레이션(물리 스텝)은 실행하지 않는다. MuJoCo 모델은 관절 매핑 확인을 위해 읽기만 한다.
채택 실행 폴더의 PhysX 기록·정책 파일이 없으면 해당 테스트는 건너뛴다.
실행: C:\\isaacsim\\python.bat -m unittest tests.test_sim2sim_mujoco -v
"""

import csv
import math
import re
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ElementTree
from pathlib import Path

import numpy as np
import torch


# scripts·source 폴더의 모듈을 import할 수 있게 경로를 더한다.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
for folder in (PROJECT_ROOT / "scripts", PROJECT_ROOT / "source"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import compare_gait_records as compare  # noqa: E402
import sim2sim_common as common  # noqa: E402


# ---- 채택 실행 폴더의 PhysX 기록 ----

RUN_DIR = common.ADOPTED_RUN_DIR
ENV_YAML = RUN_DIR / "params" / "env.yaml"
PHYSX_RECORDS = sorted(RUN_DIR.glob("gait_*_physx*.csv"))
MJCF_PATH = common.MUJOCO_SCENE_PATH.parent / "h1.xml"


# PhysX 기록 CSV를 행 목록으로 읽는다.
def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


# 기록 행에서 (명령, 관절 위치, 관절 속도, 행동)을 Isaac 관절 순서로 꺼낸다.
def row_values(row: dict[str, str]):
    command = [float(row[f"command_{key}"]) for key in ("lin_vel_x", "lin_vel_y", "ang_vel_z")]
    joint_pos = [float(row[f"joint_pos_{name}"]) for name in common.ISAAC_JOINT_ORDER]
    joint_vel = [float(row[f"joint_vel_{name}"]) for name in common.ISAAC_JOINT_ORDER]
    action = np.array([float(row[f"action_{name}"]) for name in common.ISAAC_JOINT_ORDER])
    return command, joint_pos, joint_vel, action


# ---- 참조 위상 ----

@unittest.skipUnless(PHYSX_RECORDS, "채택 실행 폴더의 PhysX 기록이 없습니다.")
class ReferencePhaseMatchesPhysxRecords(unittest.TestCase):
    # 직진·회전·걷기/정지 반복 기록의 reference_frame 열을 모든 행에서 재현한다.
    def test_reference_frame_matches_every_row(self):
        reference = common.load_reference()
        num_frames = reference["lower_body_positions"].shape[0]

        for path in PHYSX_RECORDS:
            with self.subTest(record=path.name):
                rows = read_rows(path)
                phase = common.ReferencePhase(num_frames, reference["fps"])
                previous_command = None
                mismatches = []

                for index, row in enumerate(rows):
                    command = row_values(row)[0]

                    # 이전 행에서 에피소드가 끝났으면 위상을 0으로, 아니면 이전 명령으로 진행한다.
                    if index > 0:
                        if int(rows[index - 1]["episode_done"]) == 1:
                            phase.reset()
                        else:
                            phase.advance(previous_command)

                    if phase.frame() != int(row["reference_frame"]):
                        mismatches.append(index)
                    previous_command = command

                self.assertEqual(mismatches, [], f"불일치 행(처음 5개): {mismatches[:5]}")

    # 정지 기록에 실제로 정지 구간(위상 멈춤)이 들어 있어 위 검사가 멈춤 규칙도 확인함을 보장한다.
    def test_stand_records_contain_frozen_phase(self):
        stand_records = [path for path in PHYSX_RECORDS if "stand" in path.name]
        self.assertTrue(stand_records)
        rows = read_rows(stand_records[0])
        frames = [int(row["reference_frame"]) for row in rows]
        standing = [float(row["command_lin_vel_x"]) == 0.0 for row in rows]
        frozen = sum(
            1 for index in range(1, len(rows))
            if standing[index - 1] and frames[index] == frames[index - 1]
        )
        self.assertGreater(frozen, 100)


class ReferencePhaseRules(unittest.TestCase):
    # 0.8 m/s에서 한 스텝에 1.84프레임 진행한다(0, 1, 3, 5, 7, 9 …).
    def test_nominal_speed_sequence(self):
        phase = common.ReferencePhase(56, 50.0)
        frames = []
        for _ in range(6):
            frames.append(phase.frame())
            phase.advance((0.8, 0.0, 0.0))
        self.assertEqual(frames, [0, 1, 3, 5, 7, 9])

    # 정지 명령(0.06 m/s 미만)에서는 위상이 멈추고, 회전 명령만으로는 진행하지 않는다.
    def test_standing_freezes_phase(self):
        phase = common.ReferencePhase(56, 50.0)
        phase.advance((0.8, 0.0, 0.0))
        before = phase.phase
        phase.advance((0.0, 0.0, 0.0))
        phase.advance((0.05, 0.0, 0.3))
        self.assertEqual(phase.phase, before)

    # 속도 배율은 0.6~1.0으로 자른 뒤 (v / 0.8)^0.5이다.
    def test_speed_factor_clamps(self):
        self.assertAlmostEqual(float(common.reference_speed_factor((0.8, 0, 0))), 1.0, places=6)
        self.assertAlmostEqual(
            float(common.reference_speed_factor((2.0, 0, 0))), math.sqrt(1.0 / 0.8), places=6
        )
        self.assertAlmostEqual(
            float(common.reference_speed_factor((0.1, 0, 0))), math.sqrt(0.6 / 0.8), places=6
        )

    # 프레임 번호는 프레임 수로 나눈 나머지다.
    def test_frame_wraps(self):
        phase = common.ReferencePhase(10, 50.0)
        phase.phase = 23.5
        self.assertEqual(phase.frame(), 3)


class ReferenceLoaderMatchesTrainingModule(unittest.TestCase):
    # 학습 환경의 ReferenceMotion과 같은 다리 목표·하체 관측 배열을 만든다.
    def test_same_arrays_as_reference_motion(self):
        from ares.tasks.h1_walk.reference_motion import ReferenceMotion

        training = ReferenceMotion(common.REFERENCE_PATH)
        ours = common.load_reference()
        np.testing.assert_array_equal(ours["leg_positions"], training.leg_positions)
        np.testing.assert_array_equal(ours["lower_body_positions"], training.lower_body_positions)
        self.assertEqual(ours["fps"], training.fps)


# ---- 관측 구성 ----

@unittest.skipUnless(ENV_YAML.is_file(), "채택 실행 폴더의 params/env.yaml이 없습니다.")
class ObservationLayoutMatchesEnvYaml(unittest.TestCase):
    # env.yaml observations.policy의 켜진 항목 순서와 이름이 OBSERVATION_LAYOUT과 같다.
    def test_term_order(self):
        lines = ENV_YAML.read_text(encoding="utf-8").splitlines()
        start = lines.index("observations:") + 1
        self.assertEqual(lines[start], "  policy:")

        terms = []
        for line in lines[start + 1:]:
            if not line.startswith("    "):
                break
            match = re.match(r"^    ([a-z_]+):(.*)$", line)
            if match and match.group(2).strip() != "null" and match.group(2).strip() == "":
                terms.append(match.group(1))

        expected = [name for name, _ in common.OBSERVATION_LAYOUT]
        self.assertEqual(terms, expected)
        self.assertEqual(common.OBSERVATION_DIM, 79)

    # 행동 배율 0.5, 기본 자세 오프셋 사용, 물리 0.005 s × 4
    def test_control_constants(self):
        text = ENV_YAML.read_text(encoding="utf-8")
        self.assertIn("    scale: 0.5\n", text)
        self.assertIn("    use_default_offset: true\n", text)
        self.assertIn("  dt: 0.005\n", text)
        self.assertIn("decimation: 4\n", text)
        self.assertEqual(common.ACTION_SCALE, 0.5)
        self.assertAlmostEqual(common.POLICY_DT, 0.02)


class ObservationBuilder(unittest.TestCase):
    # 항목별 구간에 입력값이 그대로(관절 위치는 기본 자세를 뺀 값으로) 들어간다.
    def test_slices_hold_inputs(self):
        reference = common.load_reference()
        default = common.default_joint_positions()
        joint_pos = default + 0.1
        observation = common.build_policy_observation(
            base_lin_vel_b=(1, 2, 3),
            base_ang_vel_b=(4, 5, 6),
            gravity_b=(0, 0, -1),
            command=(0.8, 0, 0.3),
            joint_pos=joint_pos,
            joint_vel=np.full(19, 0.2),
            last_action=np.full(19, 0.3),
            default_pos=default,
            reference_frame=7,
            reference=reference,
        )
        slices = common.observation_slices()
        num_frames = reference["lower_body_positions"].shape[0]
        phase = 2 * math.pi * 7 / num_frames

        np.testing.assert_allclose(observation[slices["base_lin_vel"]], (1, 2, 3))
        np.testing.assert_allclose(observation[slices["velocity_commands"]], (0.8, 0, 0.3), rtol=1e-6)
        np.testing.assert_allclose(observation[slices["joint_pos"]], np.full(19, 0.1), atol=1e-6)
        np.testing.assert_allclose(observation[slices["actions"]], np.full(19, 0.3), rtol=1e-6)
        np.testing.assert_allclose(
            observation[slices["reference_motion_phase"]], (math.sin(phase), math.cos(phase)), atol=1e-6
        )
        np.testing.assert_allclose(
            observation[slices["reference_lower_body_pose"]],
            reference["lower_body_positions"][7],
            atol=1e-6,
        )


@unittest.skipUnless(PHYSX_RECORDS, "채택 실행 폴더의 PhysX 기록이 없습니다.")
class DefaultPoseMatchesPhysxRecord(unittest.TestCase):
    # 리셋 직후 첫 행의 관절 위치가 기본 자세와 같다(관절 순서·기본 자세 확인).
    def test_first_row_is_default_pose(self):
        rows = read_rows(RUN_DIR / "gait_fixed_0p8_physx.csv")
        joint_pos = row_values(rows[0])[1]
        np.testing.assert_allclose(joint_pos, common.default_joint_positions(), atol=1e-6)


@unittest.skipUnless(
    PHYSX_RECORDS and common.ADOPTED_POLICY_PATH.is_file(),
    "채택 정책 또는 PhysX 기록이 없습니다.",
)
class PolicyReplayMatchesPhysxActions(unittest.TestCase):
    # 기록에서 관측을 다시 만들고, 기록에 없는 중력 방향만 행마다 추정하면 기록된 행동이 그대로 나온다.
    # 관절 순서·관측 배치·위상·정책 파일이 학습 때와 같다는 뜻이다.
    # 대조군: MJCF 관절 순서(틀린 순서)로 만들면 행동 오차가 크게 남는다.
    ROWS = 150

    @classmethod
    def setUpClass(cls):
        cls.policy = torch.jit.load(str(common.ADOPTED_POLICY_PATH), map_location="cpu").eval()
        cls.reference = common.load_reference()
        cls.rows = read_rows(RUN_DIR / "gait_fixed_0p8_physx_seed43.csv")[: cls.ROWS]

    def build(self, joint_order):
        default = common.default_joint_positions()
        observations, actions = [], []
        last_action = np.zeros(19)

        for row in self.rows:
            command = row_values(row)[0]
            action = np.array([float(row[f"action_{name}"]) for name in joint_order])
            observations.append(
                common.build_policy_observation(
                    base_lin_vel_b=[float(row[f"base_lin_vel_{a}"]) for a in "xyz"],
                    base_ang_vel_b=[float(row[f"base_ang_vel_{a}"]) for a in "xyz"],
                    gravity_b=(0, 0, -1),
                    command=command,
                    joint_pos=[float(row[f"joint_pos_{name}"]) for name in joint_order],
                    joint_vel=[float(row[f"joint_vel_{name}"]) for name in joint_order],
                    last_action=last_action,
                    default_pos=default,
                    reference_frame=int(row["reference_frame"]),
                    reference=self.reference,
                )
            )
            actions.append(action)
            last_action = action

        return (
            torch.tensor(np.stack(observations)),
            torch.tensor(np.stack(actions), dtype=torch.float32),
        )

    # 행마다 중력 방향(단위 벡터)을 경사하강으로 맞춘 뒤 남는 행동 오차를 돌려준다.
    def fitted_error(self, observations, actions) -> float:
        gravity_slice = common.observation_slices()["projected_gravity"]
        tilt = torch.zeros(observations.shape[0], 2, requires_grad=True)
        optimizer = torch.optim.Adam([tilt], lr=0.01)

        def with_gravity():
            z = -torch.sqrt(torch.clamp(1 - (tilt ** 2).sum(1, keepdim=True), min=1e-6))
            filled = observations.clone()
            filled[:, gravity_slice] = torch.cat([tilt, z], dim=1)
            return filled

        for _ in range(400):
            loss = ((self.policy(with_gravity()) - actions) ** 2).mean(1).sum()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            return float((self.policy(with_gravity()) - actions).abs().max())

    def test_actions_reproduced(self):
        observations, actions = self.build(common.ISAAC_JOINT_ORDER)
        self.assertLess(self.fitted_error(observations, actions), 1e-3)

    def test_wrong_joint_order_fails(self):
        mjcf_order = [
            "left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
            "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle",
            "torso", "left_shoulder_pitch", "left_shoulder_roll", "left_shoulder_yaw",
            "left_elbow", "right_shoulder_pitch", "right_shoulder_roll", "right_shoulder_yaw",
            "right_elbow",
        ]
        observations, actions = self.build(mjcf_order)
        self.assertGreater(self.fitted_error(observations, actions), 0.1)


# ---- 회전·속도 ----

class Rotations(unittest.TestCase):
    # 회전이 없으면 중력은 (0, 0, -1)이다.
    def test_gravity_identity(self):
        np.testing.assert_allclose(common.projected_gravity((1, 0, 0, 0)), (0, 0, -1))

    # 앞으로 90도 숙이면(pitch +90도) 몸통 좌표계에서 중력이 +x(앞)를 향한다.
    def test_gravity_pitched_forward(self):
        half = math.radians(90) / 2
        quat = (math.cos(half), 0.0, math.sin(half), 0.0)
        np.testing.assert_allclose(common.projected_gravity(quat), (1, 0, 0), atol=1e-9)

    # 왼쪽으로 90도 돈 몸통에서 월드 +x 벡터는 몸통 -y다.
    def test_world_to_body_yaw(self):
        half = math.radians(90) / 2
        quat = (math.cos(half), 0.0, 0.0, math.sin(half))
        np.testing.assert_allclose(common.world_to_body(quat, (1, 0, 0)), (0, -1, 0), atol=1e-9)

    # 원점이 멈춰 있고 z축으로 1 rad/s 돌면, x로 1 m 떨어진 질량 중심은 +y로 1 m/s 움직인다.
    def test_com_velocity_includes_rotation(self):
        lin, ang = common.base_com_velocity_body((1, 0, 0, 0), (0, 0, 0), (0, 0, 1), (1, 0, 0))
        np.testing.assert_allclose(lin, (0, 1, 0), atol=1e-12)
        np.testing.assert_allclose(ang, (0, 0, 1))


# ---- 제어·접지 ----

class Control(unittest.TestCase):
    # 강성·감쇠·토크 한계가 env.yaml 액추에이터 값과 같다(대표 관절).
    def test_pd_gains(self):
        stiffness, damping, limit = common.pd_gains()
        order = common.ISAAC_JOINT_ORDER
        self.assertEqual(stiffness[order.index("left_knee")], 200.0)
        self.assertEqual(stiffness[order.index("left_hip_yaw")], 150.0)
        self.assertEqual(stiffness[order.index("right_ankle")], 20.0)
        self.assertEqual(damping[order.index("right_ankle")], 4.0)
        self.assertEqual(damping[order.index("left_elbow")], 10.0)
        self.assertEqual(limit[order.index("left_ankle")], 100.0)

    # PD 토크는 한계에서 잘린다.
    def test_pd_torque_clips(self):
        torque = common.pd_torque(
            np.array([1.0, -1.0, 0.0]),
            np.zeros(3),
            np.array([0.0, 0.0, 2.0]),
            np.array([500.0, 500.0, 10.0]),
            np.array([1.0, 1.0, 1.0]),
            np.array([300.0, 300.0, 300.0]),
        )
        np.testing.assert_allclose(torque, (300.0, -300.0, -2.0))

    # 목표 = 기본 자세 + 0.5 × 행동
    def test_action_to_targets(self):
        default = common.default_joint_positions()
        targets = common.action_to_joint_targets(np.ones(19), default)
        np.testing.assert_allclose(targets, default + 0.5)


class ContactTimes(unittest.TestCase):
    # 닿아 있는 동안 접지 시간이, 떠 있는 동안 공중 시간이 늘고 반대쪽은 0이 된다.
    def test_contact_and_air_time(self):
        timer = common.ContactTimer(2)
        for _ in range(3):
            timer.update((True, False), 0.005)
        np.testing.assert_allclose(timer.contact_time, (0.015, 0.0))
        np.testing.assert_allclose(timer.air_time, (0.0, 0.015))

        timer.update((False, True), 0.005)
        np.testing.assert_allclose(timer.contact_time, (0.0, 0.005))
        np.testing.assert_allclose(timer.air_time, (0.005, 0.0))


# ---- 관절 이름 매핑과 MuJoCo 모델 ----

class NameMapping(unittest.TestCase):
    def test_maps_by_name(self):
        indices = common.name_index_map(["b", "a", "c"], ["a", "c"])
        np.testing.assert_array_equal(indices, (1, 2))

    def test_rejects_missing(self):
        with self.assertRaises(ValueError):
            common.name_index_map(["a", "b"], ["a", "z"])

    def test_rejects_duplicates(self):
        with self.assertRaises(ValueError):
            common.name_index_map(["a", "a", "b"], ["a"])


@unittest.skipUnless(MJCF_PATH.is_file(), "MuJoCo H1 모델(data/mujoco/unitree_h1)이 없습니다.")
class MujocoModelMapping(unittest.TestCase):
    # MJCF에 정책의 19관절이 모두 있고 관절마다 motor가 하나씩 있다(XML만 읽음).
    def test_mjcf_has_all_joints_and_motors(self):
        root = ElementTree.parse(MJCF_PATH).getroot()
        joints = [node.get("name") for node in root.iter("joint") if node.get("name")]
        motors = [node.get("joint") for node in root.iter("motor")]
        common.name_index_map(joints, common.ISAAC_JOINT_ORDER)
        for name in common.ISAAC_JOINT_ORDER:
            self.assertEqual(motors.count(name), 1, name)

    # 모델을 읽어(물리 스텝 없이) 관절 주소·구동기·토크 범위를 이름으로 찾는다.
    def test_runner_resolves_model(self):
        import sim2sim_mujoco as runner

        robot = runner.MujocoH1(common.MUJOCO_SCENE_PATH)
        order = common.ISAAC_JOINT_ORDER
        self.assertEqual(len(set(robot.actuator_ids.tolist())), 19)
        self.assertEqual(robot.ctrl_limit[order.index("left_knee")], 300.0)
        self.assertEqual(robot.ctrl_limit[order.index("left_ankle")], 40.0)
        self.assertEqual(robot.model.opt.timestep, common.PHYSICS_DT)


# ---- 기록 형식 ----

@unittest.skipUnless(PHYSX_RECORDS, "채택 실행 폴더의 PhysX 기록이 없습니다.")
class RecordFormat(unittest.TestCase):
    # MuJoCo 기록 열 이름·순서가 PhysX 기록(형식 2)과 같다.
    def test_fieldnames_match_physx_header(self):
        import sim2sim_mujoco as runner

        with (RUN_DIR / "gait_fixed_0p8_physx.csv").open(newline="", encoding="utf-8-sig") as handle:
            header = next(csv.reader(handle))
        self.assertEqual(runner.create_fieldnames(), header)

    # 실행기 열 이름으로 쓴 형식 2 CSV를 비교 도구가 오류 없이 읽는다.
    def test_compare_tool_reads_runner_format(self):
        import sim2sim_mujoco as runner

        source_rows = read_rows(RUN_DIR / "gait_fixed_0p8_physx.csv")[:300]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "gait_fixed_0p8_physx.csv"
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=runner.create_fieldnames())
                writer.writeheader()
                writer.writerows(source_rows)
            record, issue = compare.read_record(path)

        self.assertIsNone(issue)
        self.assertEqual(int(record["record_schema"][0]), 2)


class RunnerArguments(unittest.TestCase):
    # 정지 일정의 정지 구간은 명령이 모두 0이다.
    def test_stand_cycle_command(self):
        import sim2sim_mujoco as runner

        args = runner.parse_args(["--fixed_lin_vel_x", "0.8", "--stand_cycle", "5", "5"])
        np.testing.assert_allclose(runner.command_at(0, args), (0.8, 0.0, 0.0))
        np.testing.assert_allclose(runner.command_at(250, args), (0.0, 0.0, 0.0))
        np.testing.assert_allclose(runner.command_at(500, args), (0.8, 0.0, 0.0))

    # 기록용 에피소드 길이 규칙은 record_h1_gait.py와 같다.
    def test_episode_length_rules(self):
        import sim2sim_mujoco as runner

        self.assertEqual(runner.resolve_episode_length(runner.parse_args([])), 20.0)
        with self.assertRaises(ValueError):
            runner.resolve_episode_length(runner.parse_args(["--episode_length_s", "70"]))
        with self.assertRaises(ValueError):
            runner.resolve_episode_length(
                runner.parse_args(
                    ["--stand_cycle", "5", "5", "--max_steps", "3000", "--episode_length_s", "20"]
                )
            )
        args = runner.parse_args(
            ["--stand_cycle", "5", "5", "--max_steps", "3000", "--episode_length_s", "70"]
        )
        self.assertEqual(runner.resolve_episode_length(args), 70.0)


if __name__ == "__main__":
    unittest.main()
