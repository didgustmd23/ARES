"""ARES H1 정책을 MuJoCo(Menagerie unitree_h1)에서 실행하고 보행 기록 CSV(형식 2)를 남긴다.

PhysX 기록(record_h1_gait.py)과 같은 열·같은 명령 인자를 써서 compare_gait_records.py로 비교한다.
정책은 다시 학습하지 않는다. 관측·위상·행동 변환은 sim2sim_common.py에 있다.

사용 예(C:\\ARES에서, 사용자 실행):
    C:\\isaacsim\\python.bat scripts\\sim2sim_mujoco.py --fixed_lin_vel_x 0.8 --viewer
    C:\\isaacsim\\python.bat scripts\\sim2sim_mujoco.py --fixed_lin_vel_x 0.8 --output <csv>
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import mujoco
import numpy as np
import torch

# 같은 scripts 폴더의 순수 보조 함수
sys.path.insert(0, str(Path(__file__).resolve().parent))

import sim2sim_common as common  # noqa: E402
from gait_recording_utils import (  # noqa: E402
    RECORD_SCHEMA,
    max_episode_steps,
    stand_cycle_is_standing,
    time_out_scheduled,
)


# ---- 기록 열 (record_h1_gait.create_fieldnames와 같은 순서) ----

FOOT_BODIES = ("left_ankle_link", "right_ankle_link")
TORSO_BODY = "torso_link"
BASE_BODY = "pelvis"
FLOOR_GEOM = "floor"

# 기록기 기본 에피소드 길이(학습 설정 episode_length_s)
DEFAULT_EPISODE_LENGTH_S = 20.0


# record_h1_gait.py와 같은 CSV 열 이름을 만든다(비교 도구가 같은 이름을 읽는다).
def create_fieldnames() -> list[str]:
    fields = [
        "record_schema",
        "episode_length_s",
        "step",
        "sim_time_s",
        "command_lin_vel_x",
        "command_lin_vel_y",
        "command_ang_vel_z",
        "base_lin_vel_x",
        "base_lin_vel_y",
        "base_lin_vel_z",
        "base_ang_vel_x",
        "base_ang_vel_y",
        "base_ang_vel_z",
        "reference_frame",
        "episode_done",
        "episode_terminated",
        "episode_time_out",
        "episode_end_terms",
    ]
    fields += [f"joint_pos_{name}" for name in common.ISAAC_JOINT_ORDER]
    fields += [f"joint_vel_{name}" for name in common.ISAAC_JOINT_ORDER]
    fields += [f"action_{name}" for name in common.ISAAC_JOINT_ORDER]
    fields += [f"reference_pos_{name}" for name in common.REFERENCE_LEG_JOINTS]
    fields += [f"reference_error_{name}" for name in common.REFERENCE_LEG_JOINTS]
    for name in FOOT_BODIES:
        fields += [f"contact_{name}", f"contact_time_{name}", f"air_time_{name}"]
    return fields


# ---- 인자 ----

def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ARES H1 MuJoCo Sim-to-Sim 실행기")
    parser.add_argument("--policy", type=Path, default=common.ADOPTED_POLICY_PATH)
    parser.add_argument("--reference", type=Path, default=common.REFERENCE_PATH)
    parser.add_argument("--scene", type=Path, default=common.MUJOCO_SCENE_PATH)
    parser.add_argument("--max_steps", type=int, default=1000)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)

    # record_h1_gait.py와 같은 이름의 고정 명령 인자(주지 않은 축은 0)
    parser.add_argument("--fixed_lin_vel_x", type=float, default=0.8)
    parser.add_argument("--fixed_lin_vel_y", type=float, default=0.0)
    parser.add_argument("--fixed_ang_vel_z", type=float, default=0.0)

    # 걷기 WALK_S초 → 정지 STAND_S초 반복 일정(record_h1_gait.py와 같음)
    parser.add_argument(
        "--stand_cycle",
        type=float,
        nargs=2,
        default=None,
        metavar=("WALK_S", "STAND_S"),
    )
    parser.add_argument("--episode_length_s", type=float, default=None)

    # 화면으로 보기. --real-time이면 실제 시간 속도로 재생한다.
    parser.add_argument("--viewer", action="store_true")
    parser.add_argument("--real-time", dest="real_time", action="store_true")
    return parser.parse_args(argv)


# 기록 조건을 시뮬레이션 전에 검사하고 실제로 쓸 에피소드 길이를 돌려준다.
# 규칙은 gait_recording_utils.apply_record_episode_length와 같다.
def resolve_episode_length(args: argparse.Namespace) -> float:
    if args.max_steps <= 0:
        raise ValueError("--max_steps는 1 이상이어야 합니다.")

    if args.episode_length_s is None:
        return DEFAULT_EPISODE_LENGTH_S

    if args.stand_cycle is None:
        raise ValueError("--episode_length_s는 --stand_cycle 기록에만 쓸 수 있습니다.")
    if args.episode_length_s <= 0:
        raise ValueError("--episode_length_s는 0보다 커야 합니다.")
    if time_out_scheduled(args.episode_length_s, common.POLICY_DT, args.max_steps):
        raise ValueError(
            f"--episode_length_s {args.episode_length_s:g}: 기록 중 시간 초과 리셋이 예정됩니다."
        )
    return float(args.episode_length_s)


# 스텝 번호에 맞는 속도 명령(전진, 옆, 회전)을 돌려준다. 정지 구간은 모두 0이다.
def command_at(step: int, args: argparse.Namespace) -> np.ndarray:
    walk = np.array(
        [args.fixed_lin_vel_x, args.fixed_lin_vel_y, args.fixed_ang_vel_z],
        dtype=np.float64,
    )
    if args.stand_cycle is None:
        return walk

    if stand_cycle_is_standing(step, common.POLICY_DT, args.stand_cycle):
        return np.zeros(3)
    return walk


# ---- MuJoCo 모델 연결 ----

# MuJoCo 모델에서 Isaac 관절 순서의 주소·구동기·토크 범위를 찾는다.
class MujocoH1:
    def __init__(self, scene_path: Path):
        self.model = mujoco.MjModel.from_xml_path(str(scene_path))
        self.data = mujoco.MjData(self.model)

        # Isaac과 같은 물리 스텝(0.005 s)을 쓴다. Menagerie 기본값은 0.002 s다.
        self.menagerie_timestep = float(self.model.opt.timestep)
        self.model.opt.timestep = common.PHYSICS_DT

        # ---- 관절 이름 매핑 (이름 기준, 누락·중복이면 거절) ----
        joint_names = [
            mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, index)
            for index in range(self.model.njnt)
        ]
        joint_ids = common.name_index_map(joint_names, common.ISAAC_JOINT_ORDER)
        self.qpos_adr = self.model.jnt_qposadr[joint_ids].copy()
        self.dof_adr = self.model.jnt_dofadr[joint_ids].copy()

        # 관절마다 그 관절을 움직이는 구동기(motor)를 찾는다.
        actuator_joint = list(self.model.actuator_trnid[:, 0])
        missing = [
            name for name, jid in zip(common.ISAAC_JOINT_ORDER, joint_ids)
            if actuator_joint.count(jid) != 1
        ]
        if missing:
            raise ValueError(f"구동기가 없거나 둘 이상인 관절입니다: {missing}")
        self.actuator_ids = np.asarray(
            [actuator_joint.index(jid) for jid in joint_ids], dtype=np.int64
        )

        # Menagerie 토크 범위(실제 H1 사양에 가까움). Isaac 학습 한계와 다를 수 있다.
        ctrl_range = self.model.actuator_ctrlrange[self.actuator_ids]
        self.ctrl_limit = np.minimum(np.abs(ctrl_range[:, 0]), np.abs(ctrl_range[:, 1]))

        # ---- 몸통·발·바닥 ----
        self.base_body = self._body_id(BASE_BODY)
        self.torso_body = self._body_id(TORSO_BODY)
        self.foot_bodies = [self._body_id(name) for name in FOOT_BODIES]
        self.floor_geom = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, FLOOR_GEOM)
        if self.floor_geom < 0:
            raise ValueError(f"바닥 geom이 없습니다: {FLOOR_GEOM}")

        # 몸통 free joint의 qpos·qvel 시작 주소
        free_joint = self.model.body_jntadr[self.base_body]
        if self.model.jnt_type[free_joint] != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError("pelvis의 첫 관절이 free joint가 아닙니다.")
        self.base_qpos = self.model.jnt_qposadr[free_joint]
        self.base_qvel = self.model.jnt_dofadr[free_joint]

    def _body_id(self, name: str) -> int:
        body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
        if body_id < 0:
            raise ValueError(f"모델에 없는 body입니다: {name}")
        return body_id

    # ---- 상태 읽기 ----

    def joint_pos(self) -> np.ndarray:
        return self.data.qpos[self.qpos_adr].copy()

    def joint_vel(self) -> np.ndarray:
        return self.data.qvel[self.dof_adr].copy()

    def base_quat(self) -> np.ndarray:
        return self.data.qpos[self.base_qpos + 3: self.base_qpos + 7].copy()

    # 몸통 질량 중심 선속도·각속도(몸통 좌표계)
    def base_velocity_body(self) -> tuple[np.ndarray, np.ndarray]:
        origin_lin_vel = self.data.qvel[self.base_qvel: self.base_qvel + 3]
        ang_vel_body = self.data.qvel[self.base_qvel + 3: self.base_qvel + 6]
        com_offset = self.data.xipos[self.base_body] - self.data.xpos[self.base_body]
        return common.base_com_velocity_body(
            self.base_quat(), origin_lin_vel, ang_vel_body, com_offset
        )

    # 바닥과 각 body 사이 법선 접촉력 합(N)
    def floor_contact_force(self, body_ids) -> np.ndarray:
        forces = np.zeros(len(body_ids))
        wrench = np.zeros(6)
        for index in range(self.data.ncon):
            contact = self.data.contact[index]
            geoms = (contact.geom1, contact.geom2)
            if self.floor_geom not in geoms:
                continue
            other = geoms[1] if geoms[0] == self.floor_geom else geoms[0]
            body = self.model.geom_bodyid[other]
            if body in body_ids:
                mujoco.mj_contactForce(self.model, self.data, index, wrench)
                forces[body_ids.index(body)] += abs(wrench[0])
        return forces

    # ---- 리셋 ----

    # Isaac reset 이벤트와 같은 조건으로 시작한다: 높이 1.05 m, 회전 없음, 기본 자세,
    # 관절 속도 0, 몸통 질량 중심 속도 각 축 ±0.5 무작위(reset_root_state_uniform).
    def reset(self, default_pos: np.ndarray, rng: np.random.Generator) -> None:
        mujoco.mj_resetData(self.model, self.data)

        self.data.qpos[self.base_qpos: self.base_qpos + 3] = (0.0, 0.0, common.INITIAL_BASE_HEIGHT)
        self.data.qpos[self.base_qpos + 3: self.base_qpos + 7] = (1.0, 0.0, 0.0, 0.0)
        self.data.qpos[self.qpos_adr] = default_pos
        mujoco.mj_forward(self.model, self.data)

        limit = common.RESET_VELOCITY_RANGE
        com_lin_vel_world = rng.uniform(-limit, limit, size=3)
        ang_vel = rng.uniform(-limit, limit, size=3)

        # 회전이 없으므로 몸통·월드 좌표계가 같다. free joint는 원점 속도를 받으므로 ω × r을 뺀다.
        com_offset = self.data.xipos[self.base_body] - self.data.xpos[self.base_body]
        origin_lin_vel = com_lin_vel_world - np.cross(ang_vel, com_offset)
        self.data.qvel[:] = 0.0
        self.data.qvel[self.base_qvel: self.base_qvel + 3] = origin_lin_vel
        self.data.qvel[self.base_qvel + 3: self.base_qvel + 6] = ang_vel
        mujoco.mj_forward(self.model, self.data)


# ---- 정책 ----

# 내보낸 TorchScript 정책(관측 79 → 행동 19)을 CPU에서 결정적으로 실행한다.
class Policy:
    def __init__(self, path: Path):
        if not path.is_file():
            raise FileNotFoundError(f"정책 파일이 없습니다: {path}")
        self.module = torch.jit.load(str(path), map_location="cpu").eval()

    def __call__(self, observation: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            batch = torch.from_numpy(observation).unsqueeze(0)
            return self.module(batch)[0].numpy().astype(np.float64)


# ---- 실행 ----

def run(args: argparse.Namespace) -> dict:
    episode_length_s = resolve_episode_length(args)
    max_episode = max_episode_steps(episode_length_s, common.POLICY_DT)

    reference = common.load_reference(args.reference)
    num_frames = reference["lower_body_positions"].shape[0]
    leg_columns = [common.ISAAC_JOINT_ORDER.index(n) for n in common.REFERENCE_LEG_JOINTS]

    policy = Policy(args.policy)
    robot = MujocoH1(args.scene)
    default_pos = common.default_joint_positions()
    stiffness, damping, effort_limit = common.pd_gains()
    rng = np.random.default_rng(args.seed)

    phase = common.ReferencePhase(num_frames, reference["fps"])
    contacts = common.ContactTimer(len(FOOT_BODIES))
    last_action = np.zeros(common.NUM_JOINTS)
    episode_step = 0
    robot.reset(default_pos, rng)

    # 토크 포화 집계: Isaac 학습 한계로 자른 PD 토크가 Menagerie 토크 범위를 넘은 물리 스텝 수
    saturation_steps = np.zeros(common.NUM_JOINTS, dtype=np.int64)
    physics_steps = 0
    failures = 0

    writer = None
    output_handle = None
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        output_handle = open(args.output, "w", newline="", encoding="utf-8")
        writer = csv.DictWriter(output_handle, fieldnames=create_fieldnames())
        writer.writeheader()

    viewer = None
    if args.viewer:
        # 함수 안에서 `import mujoco.viewer`를 쓰면 mujoco가 지역 이름이 되므로 별칭으로 가져온다.
        from mujoco import viewer as mujoco_viewer

        viewer = mujoco_viewer.launch_passive(robot.model, robot.data)

    try:
        for step in range(args.max_steps):
            if viewer is not None and not viewer.is_running():
                break
            wall_start = time.perf_counter()

            # ---- 관측 → 행동 ----
            command = command_at(step, args)
            joint_pos = robot.joint_pos()
            joint_vel = robot.joint_vel()
            lin_vel_b, ang_vel_b = robot.base_velocity_body()
            frame = phase.frame()

            observation = common.build_policy_observation(
                base_lin_vel_b=lin_vel_b,
                base_ang_vel_b=ang_vel_b,
                gravity_b=common.projected_gravity(robot.base_quat()),
                command=command,
                joint_pos=joint_pos,
                joint_vel=joint_vel,
                last_action=last_action,
                default_pos=default_pos,
                reference_frame=frame,
                reference=reference,
            )
            action = policy(observation)

            # ---- 이 스텝의 상태 행(행동 전 상태, 이 행의 행동) ----
            reference_leg = reference["leg_positions"][frame].astype(np.float64)
            row = {
                "record_schema": RECORD_SCHEMA,
                "episode_length_s": episode_length_s,
                "step": step,
                "sim_time_s": step * common.POLICY_DT,
                "command_lin_vel_x": command[0],
                "command_lin_vel_y": command[1],
                "command_ang_vel_z": command[2],
                "base_lin_vel_x": lin_vel_b[0],
                "base_lin_vel_y": lin_vel_b[1],
                "base_lin_vel_z": lin_vel_b[2],
                "base_ang_vel_x": ang_vel_b[0],
                "base_ang_vel_y": ang_vel_b[1],
                "base_ang_vel_z": ang_vel_b[2],
                "reference_frame": frame,
            }
            for index, name in enumerate(common.ISAAC_JOINT_ORDER):
                row[f"joint_pos_{name}"] = joint_pos[index]
                row[f"joint_vel_{name}"] = joint_vel[index]
                row[f"action_{name}"] = action[index]
            for column, name in enumerate(common.REFERENCE_LEG_JOINTS):
                row[f"reference_pos_{name}"] = reference_leg[column]
                row[f"reference_error_{name}"] = joint_pos[leg_columns[column]] - reference_leg[column]
            for index, name in enumerate(FOOT_BODIES):
                row[f"contact_{name}"] = int(contacts.contact_time[index] > 0.0)
                row[f"contact_time_{name}"] = contacts.contact_time[index]
                row[f"air_time_{name}"] = contacts.air_time[index]

            # ---- 물리 4스텝 (명시적 PD, 0.005 s) ----
            targets = common.action_to_joint_targets(action, default_pos)
            torso_contact = False
            for _ in range(common.DECIMATION):
                torque = common.pd_torque(
                    targets,
                    robot.joint_pos(),
                    robot.joint_vel(),
                    stiffness,
                    damping,
                    effort_limit,
                )
                saturation_steps += np.abs(torque) > robot.ctrl_limit
                robot.data.ctrl[robot.actuator_ids] = torque
                mujoco.mj_step(robot.model, robot.data)
                physics_steps += 1

                foot_force = robot.floor_contact_force(robot.foot_bodies)
                contacts.update(foot_force > common.BASE_CONTACT_THRESHOLD, common.PHYSICS_DT)
                torso_force = robot.floor_contact_force([robot.torso_body])[0]
                torso_contact |= torso_force > common.BASE_CONTACT_THRESHOLD

            # ---- 에피소드 진행·종료 (Isaac: 스텝 증가 → 종료 판정 → 위상은 이 스텝 명령으로 진행) ----
            episode_step += 1
            phase.advance(command)
            time_out = episode_step >= max_episode
            terminated = bool(torso_contact)
            done = terminated or time_out

            terms = []
            if time_out:
                terms.append("time_out")
            if terminated:
                terms.append("base_contact")
                failures += 1
            row.update(
                {
                    "episode_done": int(done),
                    "episode_terminated": int(terminated),
                    "episode_time_out": int(time_out),
                    "episode_end_terms": "|".join(terms),
                }
            )
            if writer is not None:
                writer.writerow(row)

            last_action = action
            if done:
                robot.reset(default_pos, rng)
                phase.reset()
                contacts.reset()
                last_action = np.zeros(common.NUM_JOINTS)
                episode_step = 0

            # ---- 화면 ----
            if viewer is not None:
                viewer.sync()
                if args.real_time:
                    remaining = common.POLICY_DT - (time.perf_counter() - wall_start)
                    if remaining > 0:
                        time.sleep(remaining)
    finally:
        if output_handle is not None:
            output_handle.close()
        if viewer is not None:
            viewer.close()

    return {
        "failures": failures,
        "physics_steps": physics_steps,
        "saturation_steps": saturation_steps,
        "ctrl_limit": robot.ctrl_limit,
        "menagerie_timestep": robot.menagerie_timestep,
        "episode_length_s": episode_length_s,
    }


# 기록 옆에 실행 조건·파일 해시·토크 포화 통계를 남긴다(CSV에는 정책 식별 정보가 없으므로).
def write_metadata(args: argparse.Namespace, result: dict) -> Path:
    h1_xml = args.scene.parent / "h1.xml"
    physics_steps = max(result["physics_steps"], 1)
    saturation = {
        name: {
            "menagerie_limit_nm": float(limit),
            "isaac_limit_nm": float(common.PD_BY_SUFFIX[common.joint_suffix(name)][2]),
            "saturated_fraction": float(count) / physics_steps,
        }
        for name, limit, count in zip(
            common.ISAAC_JOINT_ORDER, result["ctrl_limit"], result["saturation_steps"]
        )
    }
    metadata = {
        "engine": "mujoco",
        "mujoco_version": mujoco.__version__,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "physics_dt": common.PHYSICS_DT,
        "decimation": common.DECIMATION,
        "menagerie_default_timestep": result["menagerie_timestep"],
        "episode_length_s": result["episode_length_s"],
        "args": {
            key: (str(value) if isinstance(value, Path) else value)
            for key, value in vars(args).items()
        },
        "policy_sha256": common.file_sha256(args.policy),
        "reference_sha256": common.file_sha256(args.reference),
        "model_h1_xml_sha256": common.file_sha256(h1_xml) if h1_xml.is_file() else None,
        "failures_base_contact": result["failures"],
        "torque_saturation": saturation,
    }
    path = args.output.with_suffix(".meta.json")
    path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def main() -> None:
    args = parse_args()
    print(f"[INFO] 정책: {args.policy}")
    print(f"[INFO] 정책 SHA256: {common.file_sha256(args.policy)}")
    print(f"[INFO] 모델: {args.scene}")

    result = run(args)
    print(f"[INFO] 실패 종료(base_contact): {result['failures']}")

    # 토크가 Menagerie 범위를 넘은 관절(실제 H1 사양에서 부족할 수 있는 토크)
    fractions = result["saturation_steps"] / max(result["physics_steps"], 1)
    for name, fraction in zip(common.ISAAC_JOINT_ORDER, fractions):
        if fraction > 0:
            print(f"[INFO] 토크 포화 {name}: {100 * fraction:.1f}% 물리 스텝")

    if args.output is not None:
        meta_path = write_metadata(args, result)
        print(f"[INFO] 기록: {args.output}")
        print(f"[INFO] 메타: {meta_path}")


if __name__ == "__main__":
    main()
