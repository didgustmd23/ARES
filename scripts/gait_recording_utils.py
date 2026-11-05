"""보행 기록기(record_h1_gait.py)의 순수 보조 함수.

Isaac Lab·시뮬레이터 없이 import할 수 있어야 한다(CPU 단위 테스트용).
torch 텐서, Isaac Lab ProxyArray, NumPy 배열, bool을 모두 같은 방식으로 읽는다.
"""

from __future__ import annotations

import math


# ---- 기록 형식 ----

# 기록 CSV 형식 번호다. 2부터 행마다 transition 종료 정보(episode_*)가 있다.
# 행 t의 상태·명령·행동은 env.step 전 값이고, episode_* 는 그 행동으로 진행한 transition(t → t+1)의 결과다.
RECORD_SCHEMA = 2

# 종료 원인을 알 수 없을 때 쓰는 값이다(0/1과 구분한다).
UNKNOWN = -1

# 종료가 일어났지만 어떤 종료 항목이 켜졌는지 알 수 없을 때 episode_end_terms에 쓰는 이름이다.
UNKNOWN_TERMS = "unknown"


# ---- 값 읽기 ----

# 첫 번째 환경의 값을 bool로 읽는다. 값이 없으면 None이다.
def first_env_flag(value) -> bool | None:
    if value is None:
        return None

    # Isaac Lab ProxyArray는 .torch로 실제 텐서를 꺼낸다.
    if hasattr(value, "torch"):
        value = value.torch

    # 텐서·배열은 첫 번째 환경 값을 쓴다. 0차원이면 그 값 자체다.
    if hasattr(value, "shape") and len(value.shape) > 0:
        value = value[0]

    if hasattr(value, "item"):
        value = value.item()

    return bool(value)


# ---- 종료 정보 ----

# transition 한 번의 종료 정보를 CSV 열 값으로 만든다.
# done: 이번 transition에서 에피소드가 끝났는지(래퍼의 dones).
# terminated, time_out: Isaac Lab의 reset_terminated, reset_time_outs. 모르면 None.
# fired_terms: 이번 transition에서 켜진 종료 항목 이름 목록. 모르면 None.
def transition_end_flags(
    done,
    terminated=None,
    time_out=None,
    fired_terms: list[str] | None = None,
) -> dict[str, int | str]:
    done_flag = first_env_flag(done)
    if done_flag is None:
        raise ValueError("done 값이 없으면 종료 정보를 만들 수 없습니다.")

    # 종료가 없으면 모두 0이다.
    if not done_flag:
        return {
            "episode_done": 0,
            "episode_terminated": 0,
            "episode_time_out": 0,
            "episode_end_terms": "",
        }

    # 종료가 있으면 원인 플래그를 그대로 옮긴다. 읽지 못한 값은 UNKNOWN이다.
    terminated_flag = first_env_flag(terminated)
    time_out_flag = first_env_flag(time_out)

    if fired_terms:
        terms = "|".join(fired_terms)
    else:
        # 종료 항목이 하나도 켜지지 않았는데 끝났다면(예: 화면에서 수동 리셋) 원인을 모른다.
        terms = UNKNOWN_TERMS

    return {
        "episode_done": 1,
        "episode_terminated": UNKNOWN if terminated_flag is None else int(terminated_flag),
        "episode_time_out": UNKNOWN if time_out_flag is None else int(time_out_flag),
        "episode_end_terms": terms,
    }


# 종료 관리자에서 첫 번째 환경에 켜진 종료 항목 이름을 모은다. 관리자가 없으면 None이다.
def fired_termination_terms(termination_manager) -> list[str] | None:
    if termination_manager is None:
        return None

    fired = []
    for name in termination_manager.active_terms:
        if first_env_flag(termination_manager.get_term(name)):
            fired.append(name)
    return fired


# ---- 실행 인자 검사 ----

# 정확한 종료 횟수를 남기려면 모든 transition을 한 행씩 기록해야 한다.
# 간격이 1보다 크면 한 행에 여러 transition이 겹쳐 종료 횟수를 잃으므로 시작 전에 거절한다.
def validate_record_every(record_every: int) -> None:
    if record_every != 1:
        raise ValueError(
            f"--record_every {record_every}: 종료 정보를 정확히 남기려면 1만 지원합니다."
        )


# ---- 걷기·정지 반복 명령 ----

# step 번째 스텝이 정지 구간인지 계산한다. 일정은 (걷기 초, 정지 초)를 반복한다.
def stand_cycle_is_standing(step: int, step_dt: float, cycle) -> bool:
    walk_s, stand_s = cycle
    time_in_cycle = (step * step_dt) % (walk_s + stand_s)
    return time_in_cycle >= walk_s


# 첫 번째 환경의 속도 명령을 일정에 맞게 바꾼다.
# 정지 구간은 Isaac Lab의 정지 환경 표시(is_standing_env)를 켜서 속도·회전을 모두 0으로 만든다.
# 걷기 구간은 전진·옆 속도를 다시 넣는다. 그 뒤 명령 후처리(_update_command)를 불러,
# 학습 때처럼 목표 방향에서 회전 명령을 다시 계산하고 정지 환경은 0으로 맞춘다.
# 후처리는 명령 재추첨·타이머를 건드리지 않는다.
def apply_stand_cycle(command_term, standing: bool, walk_command: tuple[float, float]) -> None:
    command_term.is_standing_env[0] = standing

    if standing:
        command_term.vel_command_b[0, :] = 0.0
    else:
        command_term.vel_command_b[0, 0] = walk_command[0]
        command_term.vel_command_b[0, 1] = walk_command[1]

    command_term._update_command()


# ---- 관측 다시 계산 ----

# 명령을 바꾼 뒤 정책 관측을 다시 계산해도 되는지 환경 설정(to_dict 결과)으로 확인한다.
# 관측 잡음이 켜져 있으면 다시 계산할 때 잡음이 새로 뽑히고,
# 관측 이력·지연이 있으면 update_history=False로는 새 명령이 이력에 들어가지 않는다.
# 문제가 되는 항목 설명 목록을 돌려준다(빈 목록이면 안전).
def observation_recompute_issues(observations_cfg: dict) -> list[str]:
    issues = []

    for group_name, group in observations_cfg.items():
        if not isinstance(group, dict):
            continue

        corruption = bool(group.get("enable_corruption", False))
        if group.get("history_length"):
            issues.append(f"{group_name}: 그룹 관측 이력")

        for term_name, term in group.items():
            # 관측 항목은 func 키가 있는 사전이다.
            if not isinstance(term, dict) or "func" not in term:
                continue

            label = f"{group_name}.{term_name}"
            if corruption and term.get("noise") is not None:
                issues.append(f"{label}: 관측 잡음")
            if term.get("history_length"):
                issues.append(f"{label}: 관측 이력")
            if term.get("delay_max_lag"):
                issues.append(f"{label}: 관측 지연")

    return issues


# 명령을 바꾼 직후 정책 관측을 다시 계산한다.
# Isaac Lab은 env.step 끝에서 명령 갱신 뒤 관측을 계산하므로, step 밖에서 명령을 바꾸면
# 그 스텝 정책은 이전 명령을 본다. 여기서 같은 관측을 다시 만들어 정책·CSV가 같은 명령을 보게 한다.
# update_history=False라 이력 버퍼는 건드리지 않는다. 참조 위상은 에피소드 스텝이 늘었을 때만
# 진행하므로 다시 계산해도 한 스텝 더 진행하지 않는다.
def recompute_policy_observations(base_env, wrapped_env):
    base_env.obs_buf = base_env.observation_manager.compute(update_history=False)
    return wrapped_env.get_observations()


# ---- 기록용 에피소드 길이 ----

# Isaac Lab과 같은 방식으로 최대 에피소드 스텝 수를 계산한다(ceil(길이 / step_dt)).
# 시간 초과 종료는 episode_length_buf >= 이 값일 때 켜진다.
def max_episode_steps(episode_length_s: float, step_dt: float) -> int:
    return math.ceil(episode_length_s / step_dt)


# max_steps 스텝을 기록하는 동안 시간 초과 종료가 예정되는지 계산한다(리셋 없이 시작한다고 가정).
# k번째 step 뒤 episode_length_buf = k이므로, max_steps >= 최대 스텝 수면 기록 중에 시간 초과가 난다.
def time_out_scheduled(episode_length_s: float, step_dt: float, max_steps: int) -> bool:
    return max_steps >= max_episode_steps(episode_length_s, step_dt)


# 정지 일정 기록에만 기록용 에피소드 길이를 적용하고, 실제로 쓸 길이(초)를 돌려준다.
# - 길이를 주지 않으면 환경 설정을 바꾸지 않는다(일반 직진·회전 기록 조건 보존).
# - 정지 일정 없이 길이만 주면 거절한다(일반 기록 조건을 바꾸지 않기 위해).
# - 정지 일정 기록인데 주어진 길이로도 기록 중 시간 초과가 예정되면 거절한다.
# 종료 조건(time_out, base_contact 등) 자체는 건드리지 않는다. 바뀌는 것은 episode_length_s 하나다.
def apply_record_episode_length(
    env_cfg,
    episode_length_s: float | None,
    stand_cycle,
    max_steps: int,
    step_dt: float,
) -> float:
    if episode_length_s is None:
        return float(env_cfg.episode_length_s)

    if stand_cycle is None:
        raise ValueError("--episode_length_s는 --stand_cycle 기록에만 쓸 수 있습니다.")
    if episode_length_s <= 0:
        raise ValueError("--episode_length_s는 0보다 커야 합니다.")
    if time_out_scheduled(episode_length_s, step_dt, max_steps):
        record_s = max_steps * step_dt
        raise ValueError(
            f"--episode_length_s {episode_length_s:g}: 기록 {record_s:g} s 동안 시간 초과 리셋이 예정됩니다."
        )

    env_cfg.episode_length_s = float(episode_length_s)
    return float(env_cfg.episode_length_s)
