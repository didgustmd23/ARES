"""학습된 ARES H1 정책의 한 환경 보행 시계열을 CSV로 기록한다."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
from pathlib import Path
import sys
import time

import torch

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab_tasks.utils import resolve_task_config
from isaaclab_rl.rsl_rl import (
    RslRlVecEnvWrapper,
    check_rsl_rl_version,
    create_rsl_rl_runner,
    handle_deprecated_rsl_rl_cfg,
)


# C:\ARES\source를 Python 모듈 검색 경로에 추가한다.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = PROJECT_ROOT / "source"

if str(SOURCE_DIR) not in sys.path:
    sys.path.insert(0, str(SOURCE_DIR))

# 시뮬레이터 없이 테스트하는 순수 보조 함수(같은 scripts 폴더)
from gait_recording_utils import (  # noqa: E402
    RECORD_SCHEMA,
    apply_record_episode_length,
    apply_stand_cycle,
    fired_termination_terms,
    observation_recompute_issues,
    recompute_policy_observations,
    stand_cycle_is_standing,
    transition_end_flags,
    validate_record_every,
)


# Isaac Lab ProxyArray와 일반 torch.Tensor를 같은 방식으로 읽는다.
def as_tensor(value) -> torch.Tensor:
    return value.torch if hasattr(value, "torch") else value


# 명령줄 인자와 Hydra 환경 재정의 인자를 함께 읽는다.
def parse_args() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(description="ARES H1 보행 CSV 기록기")
    parser.add_argument("--task", default="ARES-H1-Walk-Flat-v0")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--num_envs", type=int, default=1)
    parser.add_argument("--max_steps", type=int, default=1000)
    parser.add_argument("--record_every", type=int, default=1)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    # 지정한 축의 명령 범위를 하나의 값으로 고정해, 동일 조건의 보행을 비교한다.
    parser.add_argument("--fixed_lin_vel_x", type=float, default=None)
    parser.add_argument("--fixed_lin_vel_y", type=float, default=None)
    parser.add_argument("--fixed_ang_vel_z", type=float, default=None)

    # 걷기 WALK_S초 → 정지 STAND_S초를 반복하는 명령 일정이다. 걷기 구간은 위의 고정 명령을 쓴다.
    parser.add_argument(
        "--stand_cycle",
        type=float,
        nargs=2,
        default=None,
        metavar=("WALK_S", "STAND_S"),
    )

    # 정지 일정 기록에서만 쓰는 기록용 에피소드 길이(초)다. 기록 도중 시간 초과 리셋을 막는다.
    # 학습 설정은 바꾸지 않고 이번 기록 실행에만 적용한다.
    parser.add_argument("--episode_length_s", type=float, default=None)

    parser.add_argument("--real-time", action="store_true")
    add_launcher_args(parser)
    return parser.parse_known_args()


# 접지 센서에서 왼발과 오른발 발목 링크의 인덱스와 이름을 찾는다.
def resolve_ankle_contacts(contact_sensor) -> tuple[list[int], list[str]]:
    return contact_sensor.find_sensors(
        ["left_ankle_link", "right_ankle_link"],
        preserve_order=True,
    )


# 기록할 CSV 열을 관절·접지 센서 이름에 맞춰 동적으로 만든다.
def create_fieldnames(
    joint_names: list[str],
    contact_names: list[str],
    reference_joint_names: list[str],
) -> list[str]:
    fields = [
        # 기록 형식 번호(gait_recording_utils.RECORD_SCHEMA). 비교 도구가 종료 정보 유무를 이것으로 판단한다.
        "record_schema",
        # 이번 기록에 실제로 쓴 에피소드 길이(초)다. 시간 초과 조건을 기록마다 추적한다.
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
        # 현재 정책이 비교하는 리타게팅 참조 모션의 프레임 번호를 남긴다.
        "reference_frame",
        # 이 행의 상태에서 이 행의 action으로 진행한 transition(t → t+1)의 종료 정보다(record_every = 1 전용).
        # episode_done: 종료·리셋 여부(0/1). 1이면 다음 행은 리셋된 새 에피소드의 첫 상태다.
        # episode_terminated: time_out이 아닌 종료(Isaac Lab reset_terminated). 넘어짐과 같은 뜻은 아니다.
        # episode_time_out: 에피소드 시간 초과 여부. 읽지 못하면 -1이다.
        # episode_end_terms: 켜진 종료 항목 이름(예: base_contact, time_out, "|"로 연결). 모르면 unknown.
        "episode_done",
        "episode_terminated",
        "episode_time_out",
        "episode_end_terms",
    ]
    fields += [f"joint_pos_{name}" for name in joint_names]
    fields += [f"joint_vel_{name}" for name in joint_names]
    fields += [f"action_{name}" for name in joint_names]
    # 참조 목표와 실제 관절각의 차이를 함께 저장해 관절별 비대칭 원인을 찾는다.
    fields += [f"reference_pos_{name}" for name in reference_joint_names]
    fields += [f"reference_error_{name}" for name in reference_joint_names]
    for name in contact_names:
        fields += [
            f"contact_{name}",
            f"contact_time_{name}",
            f"air_time_{name}",
        ]
    return fields


# 현재 한 스텝의 로봇 상태와 정책 행동을 CSV 행으로 변환한다.
def create_row(
    *,
    step: int,
    step_dt: float,
    robot,
    contact_sensor,
    contact_ids: list[int],
    contact_names: list[str],
    command: torch.Tensor,
    action: torch.Tensor,
    joint_names: list[str],
    reference_frame: int,
    reference_joint_names: list[str],
    reference_joint_ids: list[int],
    reference_positions: torch.Tensor,
) -> dict[str, float | int]:
    joint_pos = as_tensor(robot.data.joint_pos)[0].detach().cpu().tolist()
    joint_vel = as_tensor(robot.data.joint_vel)[0].detach().cpu().tolist()
    base_lin_vel = as_tensor(robot.data.root_lin_vel_b)[0].detach().cpu().tolist()
    base_ang_vel = as_tensor(robot.data.root_ang_vel_b)[0].detach().cpu().tolist()
    action_values = action[0].detach().cpu().tolist()
    # 현재 프레임의 참조 목표를 CPU 값으로 옮겨 CSV 행에 기록한다.
    reference_values = reference_positions.detach().cpu().tolist()
    contact_time = as_tensor(contact_sensor.data.current_contact_time)[0, contact_ids].detach().cpu().tolist()
    air_time = as_tensor(contact_sensor.data.current_air_time)[0, contact_ids].detach().cpu().tolist()

    row: dict[str, float | int | str] = {
        "record_schema": RECORD_SCHEMA,
        "step": step,
        # 기록 시작부터의 시간이다. 에피소드가 리셋돼도 줄지 않으므로 리셋 판별에는 episode_done을 쓴다.
        "sim_time_s": step * step_dt,
        "command_lin_vel_x": float(command[0]),
        "command_lin_vel_y": float(command[1]),
        "command_ang_vel_z": float(command[2]),
        "base_lin_vel_x": float(base_lin_vel[0]),
        "base_lin_vel_y": float(base_lin_vel[1]),
        "base_lin_vel_z": float(base_lin_vel[2]),
        "base_ang_vel_x": float(base_ang_vel[0]),
        "base_ang_vel_y": float(base_ang_vel[1]),
        "base_ang_vel_z": float(base_ang_vel[2]),
        "reference_frame": reference_frame,
        # 종료 정보는 env.step 뒤에 episode_end_flags 결과로 채운다.
        "episode_done": 0,
        "episode_terminated": 0,
        "episode_time_out": 0,
        "episode_end_terms": "",
    }
    row.update({f"joint_pos_{name}": float(value) for name, value in zip(joint_names, joint_pos, strict=True)})
    row.update({f"joint_vel_{name}": float(value) for name, value in zip(joint_names, joint_vel, strict=True)})
    row.update({f"action_{name}": float(value) for name, value in zip(joint_names, action_values, strict=True)})
    # 각 다리 관절의 실제값 - 참조값 오차를 같은 행에 기록한다.
    for name, joint_id, reference_value in zip(
        reference_joint_names,
        reference_joint_ids,
        reference_values,
        strict=True,
    ):
        current_value = joint_pos[joint_id]
        row[f"reference_pos_{name}"] = float(reference_value)
        row[f"reference_error_{name}"] = float(current_value - reference_value)
    for name, current_contact, current_air in zip(contact_names, contact_time, air_time, strict=True):
        row[f"contact_{name}"] = int(current_contact > 0.0)
        row[f"contact_time_{name}"] = float(current_contact)
        row[f"air_time_{name}"] = float(current_air)
    return row


# 방금 진행한 env.step 한 번의 종료 정보를 읽는다(첫 번째 환경).
# Isaac Lab 관리형 환경은 step 안에서 종료 조건을 계산해 reset_terminated·reset_time_outs와
# 종료 관리자의 항목별 값에 남긴 뒤 리셋한다. 이 값들은 다음 step의 종료 계산 전까지 유지되므로
# step 직후에 읽으면 이번 transition의 종료 원인이다. 읽지 못한 값은 -1(unknown)로 남긴다.
def episode_end_flags(base_env, dones) -> dict[str, int | str]:
    termination_manager = getattr(base_env, "termination_manager", None)
    return transition_end_flags(
        done=dones,
        terminated=getattr(base_env, "reset_terminated", None),
        time_out=getattr(base_env, "reset_time_outs", None),
        fired_terms=fired_termination_terms(termination_manager),
    )


def main() -> None:
    args, hydra_overrides = parse_args()
    if args.num_envs != 1:
        raise ValueError("보행 분석 CSV는 한 환경만 기록합니다. --num_envs 1을 사용하세요.")
    if args.max_steps <= 0 or args.record_every <= 0:
        raise ValueError("--max_steps와 --record_every는 1 이상의 정수여야 합니다.")
    # 종료 횟수를 정확히 남기기 위해 모든 transition을 기록한다(출력 파일·시뮬레이션 시작 전에 확인).
    validate_record_every(args.record_every)
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"체크포인트를 찾을 수 없습니다: {args.checkpoint}")

    # import 순간 ARES-H1-Walk-Flat-v0 환경이 Gym에 등록된다.
    import ares  # noqa: F401
    # 환경 보상과 동일한 참조 프레임·관절 순서를 사용해 오차를 정확히 비교한다.
    from ares.tasks.h1_walk import flat_env_cfg as walking_cfg

    env_cfg, agent_cfg = resolve_task_config(
        args.task,
        "rsl_rl_cfg_entry_point",
        play_mode=True,
        overrides=hydra_overrides,
    )
    env_cfg.scene.num_envs = 1
    env_cfg.seed = args.seed
    agent_cfg.seed = args.seed
    agent_cfg.device = args.device

    # 고정값이 주어진 축만 (최솟값, 최댓값)을 동일하게 설정한다.
    # 학습 설정 파일은 바꾸지 않고, 이번 기록 실행에만 적용된다.
    command_ranges = env_cfg.commands.base_velocity.ranges
    if args.fixed_lin_vel_x is not None:
        command_ranges.lin_vel_x = (args.fixed_lin_vel_x, args.fixed_lin_vel_x)
    if args.fixed_lin_vel_y is not None:
        command_ranges.lin_vel_y = (args.fixed_lin_vel_y, args.fixed_lin_vel_y)
    if args.fixed_ang_vel_z is not None:
        command_ranges.ang_vel_z = (args.fixed_ang_vel_z, args.fixed_ang_vel_z)

    # 기록 중에는 명령이 무작위로 정지로 바뀌지 않게 한다. 정지는 --stand_cycle 일정으로만 준다.
    # (v50부터 학습 설정의 정지 비율이 20%라, 그대로 두면 고정 명령 기록에도 정지가 섞인다.)
    env_cfg.commands.base_velocity.rel_standing_envs = 0.0

    if args.stand_cycle is not None and args.fixed_lin_vel_x is None:
        raise ValueError("--stand_cycle은 걷기 구간 속도를 위해 --fixed_lin_vel_x와 함께 써야 합니다.")

    # 기록용 에피소드 길이: 정지 일정 기록에만 적용하고, 기록 중 시간 초과가 예정되면 거절한다.
    step_dt = env_cfg.sim.dt * env_cfg.decimation
    episode_length_s = apply_record_episode_length(
        env_cfg,
        args.episode_length_s,
        args.stand_cycle,
        args.max_steps,
        step_dt,
    )

    # 정지 일정은 명령을 바꾼 뒤 관측을 다시 계산한다. 잡음·이력·지연이 있으면 안전하지 않아 거절한다.
    if args.stand_cycle is not None:
        issues = observation_recompute_issues(env_cfg.observations.to_dict())
        if issues:
            raise ValueError(
                "--stand_cycle 관측 재계산이 안전하지 않은 설정입니다: " + ", ".join(issues)
            )

    # 출력 경로를 지정하지 않으면 실행 시각이 포함된 기본 CSV 파일을 만든다.
    output_path = args.output
    if output_path is None:
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        output_path = PROJECT_ROOT / "logs" / "gait_records" / f"h1_gait_{timestamp}.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # 표준 RSL-RL 재생과 같은 환경·정책 로드 과정을 사용한다.
    with launch_simulation(env_cfg, args):
        import gymnasium as gym

        env = gym.make(args.task, cfg=env_cfg)
        env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
        runner = create_rsl_rl_runner(env, agent_cfg)
        runner.load(str(args.checkpoint))
        policy = runner.get_inference_policy(device=env.unwrapped.device)

        robot = env.unwrapped.scene["robot"]
        contact_sensor = env.unwrapped.scene.sensors["contact_forces"]
        contact_ids, contact_names = resolve_ankle_contacts(contact_sensor)
        joint_names = list(robot.joint_names)
        # 참조 다리 관절의 실제 로봇 관절 인덱스와 GPU 참조 모션을 한 번만 준비한다.
        reference_joint_names = list(walking_cfg.REFERENCE_LEG_JOINTS)
        reference_joint_ids = [joint_names.index(name) for name in reference_joint_names]
        # 기록 대상 환경이 실제 사용하는 참조 모션을 가져온다.
        reference_motion = walking_cfg.get_reference_motion(env.unwrapped).tensor(
            "leg_positions", env.unwrapped.device,
        )
        fieldnames = create_fieldnames(joint_names, contact_names, reference_joint_names)
        obs = env.get_observations()

        print(f"[INFO] 체크포인트: {args.checkpoint}")
        print(f"[INFO] 기록 스텝: {args.max_steps}개, 간격: {args.record_every}스텝")
        record_s = args.max_steps * env.unwrapped.step_dt
        print(f"[INFO] 기록 시간: {record_s:g} s, 에피소드 길이: {episode_length_s:g} s")
        print(f"[INFO] CSV 저장 위치: {output_path}")

        try:
            with output_path.open("w", newline="", encoding="utf-8") as csv_file:
                writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
                writer.writeheader()

                command_term = env.unwrapped.command_manager.get_term("base_velocity")
                walk_command = (args.fixed_lin_vel_x, args.fixed_lin_vel_y or 0.0)

                for step in range(args.max_steps):
                    start_time = time.perf_counter()

                    # 정지 일정이 있으면 이번 스텝의 명령을 정하고, 정책이 그 명령을 보도록 관측을 다시 만든다.
                    if args.stand_cycle is not None:
                        standing = stand_cycle_is_standing(step, env.unwrapped.step_dt, args.stand_cycle)
                        with torch.inference_mode():
                            apply_stand_cycle(command_term, standing, walk_command)
                            obs = recompute_policy_observations(env.unwrapped, env)

                    with torch.inference_mode():
                        action = policy(obs)

                    # 환경을 진행하기 전에 현재 상태와 그 상태에서 계산한 행동을 같은 시점으로 기록한다.
                    command = env.unwrapped.command_manager.get_command("base_velocity")[0]
                    # 보상 계산과 같은 위상의 참조 프레임을 구해 실제 자세와 나란히 저장한다.
                    # 환경 보상이 만든 추론 모드 캐시를 같은 모드에서 읽어 안전하게 갱신한다.
                    with torch.inference_mode():
                        reference_frame_ids = walking_cfg.ref_frame_ids(
                            env.unwrapped,
                            "base_velocity",
                            reference_motion.shape[0],
                        )
                    reference_frame = int(reference_frame_ids[0].item())
                    row = create_row(
                        step=step,
                        step_dt=env.unwrapped.step_dt,
                        robot=robot,
                        contact_sensor=contact_sensor,
                        contact_ids=contact_ids,
                        contact_names=contact_names,
                        command=command,
                        action=action,
                        joint_names=joint_names,
                        reference_frame=reference_frame,
                        reference_joint_names=reference_joint_names,
                        reference_joint_ids=reference_joint_ids,
                        reference_positions=reference_motion[reference_frame],
                    )
                    row["episode_length_s"] = episode_length_s

                    # 기록한 행동으로 다음 상태를 만든 뒤, 종료된 환경의 정책 상태를 초기화한다.
                    with torch.inference_mode():
                        obs, _, dones, _ = env.step(action)
                    policy.reset(dones)

                    # 이번 transition의 종료 정보를 step 전 행에 붙여 쓴다. 마지막 transition도 빠지지 않는다.
                    row.update(episode_end_flags(env.unwrapped, dones))
                    writer.writerow(row)

                    if args.real_time:
                        remaining = env.unwrapped.step_dt - (time.perf_counter() - start_time)
                        if remaining > 0.0:
                            time.sleep(remaining)

        finally:
            env.close()

    print(f"[INFO] 보행 CSV 기록 완료: {output_path}")


if __name__ == "__main__":
    main()
