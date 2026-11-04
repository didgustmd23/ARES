"""여러 학습 실행의 보행 기록 CSV를 같은 지표로 비교하고 Phase 6 회귀 기준을 판정한다.

사용법:
    C:\\isaacsim\\python.bat scripts\\compare_gait_records.py v42=<실행 폴더> v43=<실행 폴더> ...

실행 폴더는 절대 경로이거나 logs/rsl_rl/ARES_h1_walk 아래 폴더 이름이다.
폴더 안에 있는 표준 이름의 기록만 비교한다(없는 기록은 건너뛴다).
첫 번째 실행을 기준선으로 보고, 나머지 실행에 조기 경보(기준 안이지만 치우침이 커지는 신호)를 함께 출력한다.
"""

import csv
import sys
from pathlib import Path

import numpy as np


# ---- 경로와 기록 설정 ----

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUN_ROOT = PROJECT_ROOT / "logs" / "rsl_rl" / "ARES_h1_walk"

# 기록 한 스텝의 시간(50 Hz)과, 출발 구간이라 지표에서 빼는 앞부분 스텝 수(4초)
DT = 0.02
SKIP_STEPS = 200

# 표준 기록 파일 이름이다. record_gait_suite.ps1이 이 이름으로 저장한다.
STRAIGHT_RECORDS = (
    ("0.8 s42", "gait_fixed_0p8_physx.csv"),
    ("0.8 s43", "gait_fixed_0p8_physx_seed43.csv"),
    ("0.6", "gait_fixed_0p6_physx.csv"),
    ("1.0", "gait_fixed_1p0_physx.csv"),
)
TURN_RECORDS = (
    ("turn L", "gait_turn_left_0p3_physx.csv"),
    ("turn R", "gait_turn_right_0p3_physx.csv"),
)
# 걷기 5초 → 정지 5초 반복 기록이다(record_gait_suite.ps1 -Stand).
STAND_RECORDS = (
    ("stand s42", "gait_stand_cycle_0p8_physx.csv"),
    ("stand s43", "gait_stand_cycle_0p8_physx_seed43.csv"),
)


# ---- 판정 기준 ----

# Phase 6 회귀 기준이다. 하나라도 넘으면 기각한다.
GATES = {
    "resets": 0,
    "mae": 0.05,
    "stance_diff": 0.025,
    "gap_pp": 5.0,
    "step_sd": 0.025,
    "ankle_diff": 0.5,
}
YAW_RATE_TOLERANCE = 0.05
MIRROR_TOLERANCE = 0.025

# 조기 경보 기준이다. 판정(채택·기각)에는 쓰지 않고, 기준을 넘기 전에 절뚝임 징후를 알린다.
# 1) 직진 4종 평균 지지 시간 차이가 기준선(첫 번째 실행)보다 이만큼 이상 커지면 경보한다.
EARLY_WARNING_INCREASE = 0.01

# 2) 좌우 균형 지표가 회귀 기준의 이 비율 이상이면 '기준 근접'으로 경보한다.
NEAR_LIMIT_RATIO = 0.8
NEAR_LIMIT_KEYS = ("stance_diff", "gap_pp", "step_sd")

# 정지 기준(v50에서 처음 쓰는 잠정값)이다. 정지 명령 후 STAND_SETTLE_S초가 지난 '안정 구간'을 본다.
STAND_SETTLE_S = 1.5
STAND_GATES = {
    "resets": 0,             # 넘어짐 0
    "stop_time": 1.5,        # 정지 명령 후 마지막 착지까지 걸린 시간(s) 평균
    "settled_liftoffs": 0.5, # 안정 구간의 발 떼기 횟수(정지 1번당 평균)
    "settled_both_pct": 90,  # 안정 구간에서 두 발이 모두 닿아 있는 비율(%) — 이 값 이상이어야 통과
    "settled_speed": 0.05,   # 안정 구간의 평균 수평 속도 크기(m/s)
}


# ---- 기록 읽기와 보행 지표 계산 ----

# CSV를 열 이름별 배열로 읽는다.
def load(path: Path) -> dict[str, np.ndarray]:
    with path.open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))

    columns = {}
    for key in rows[0]:
        columns[key] = np.array([float(row[key]) for row in rows])
    return columns


# 접촉 배열에서 완료된 지지 시간 목록과 착지 시점을 구한다.
def stance_times(contact: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # 접촉 값이 0→1로 바뀌는 곳이 착지, 1→0으로 바뀌는 곳이 발 떼기다.
    change = np.diff(contact.astype(int))
    onsets = np.where(change == 1)[0] + 1
    offsets = np.where(change == -1)[0] + 1

    # 착지마다 다음 발 떼기까지의 시간을 잰다. 기록 끝까지 발을 떼지 않은 마지막 지지는 뺀다.
    durations = []
    for onset in onsets:
        later_offsets = offsets[offsets > onset]
        if len(later_offsets) > 0:
            durations.append((later_offsets[0] - onset) * DT)

    return np.array(durations), onsets


# 한 발 착지 시점마다 다음 반대 발 착지까지 걸린 시간을 모은다.
def intervals_to_next(from_onsets: np.ndarray, to_onsets: np.ndarray) -> list[float]:
    intervals = []
    for onset in from_onsets:
        later = to_onsets[to_onsets > onset]
        if len(later) > 0:
            intervals.append((later[0] - onset) * DT)
    return intervals


# 왼발 착지 후 오른발 착지까지와 오른발 착지 후 왼발 착지까지의 평균 간격 차이를 구한다.
def step_interval_asymmetry(left_on: np.ndarray, right_on: np.ndarray) -> float:
    left_to_right = intervals_to_next(left_on, right_on)
    right_to_left = intervals_to_next(right_on, left_on)
    return float(np.mean(left_to_right) - np.mean(right_to_left))


# 기록 하나의 보행 지표를 계산한다. 처음 200스텝(4초)은 출발 구간이라 제외한다.
def gait_metrics(record: dict[str, np.ndarray]) -> dict[str, float]:
    window = slice(SKIP_STEPS, None)

    # 발 접촉과 지지 시간
    left = record["contact_left_ankle_link"][window] > 0.5
    right = record["contact_right_ankle_link"][window] > 0.5
    left_stance, left_on = stance_times(left)
    right_stance, right_on = stance_times(right)

    # 속도 명령과 실제 속도
    command_vx = record["command_lin_vel_x"][window]
    actual_vx = record["base_lin_vel_x"][window]

    # 양발 착지를 시간순으로 합친 걸음 간격
    all_onsets = np.sort(np.r_[left_on, right_on])
    step_intervals = np.diff(all_onsets) * DT

    # 좌우 발목 행동의 평균 차이
    left_ankle_action = record["action_left_ankle"][window].mean()
    right_ankle_action = record["action_right_ankle"][window].mean()

    return {
        "resets": float((np.diff(record["sim_time_s"]) < 0).sum()),
        "cmd_vx": command_vx.mean(),
        "mae": np.abs(actual_vx - command_vx).mean(),
        "cmd_wz": record["command_ang_vel_z"][window].mean(),
        "wz": record["base_ang_vel_z"][window].mean(),
        "stance_L": left_stance.mean(),
        "stance_R": right_stance.mean(),
        "stance_diff": abs(left_stance.mean() - right_stance.mean()),
        "stance_sum": left_stance.mean() + right_stance.mean(),
        "gap_pp": abs(left.mean() - right.mean()) * 100,
        "step_sd": step_intervals.std(),
        # 왼발 착지→오른발 착지 간격에서 오른발 착지→왼발 착지 간격을 뺀 값이다(+면 왼발로 오래 선다).
        "step_LR_RL": step_interval_asymmetry(left_on, right_on),
        "stride": (np.diff(left_on).mean() + np.diff(right_on).mean()) / 2 * DT,
        "ankle_diff": abs(left_ankle_action - right_ankle_action),
        "roll_sd": record["base_ang_vel_x"][window].std(),
    }


# ---- hip_roll 참조 추종 (참고 지표, 판정에는 쓰지 않음) ----

# 실행 폴더의 저장 설정(params/env.yaml)에서 학습에 쓴 참조 파일 경로를 읽는다.
def reference_path(folder: Path) -> Path | None:
    env_yaml = folder / "params" / "env.yaml"
    if not env_yaml.is_file():
        return None

    for line in env_yaml.read_text(encoding="utf-8").splitlines():
        if line.startswith("reference_motion_path:"):
            path = Path(line.split(":", 1)[1].strip())
            return path if path.is_file() else None
    return None


# 실제 hip_roll이 참조 hip_roll을 얼마나 따라가는지 좌우 평균 상관과 폭 비율로 계산한다.
def hip_roll_tracking(record: dict[str, np.ndarray], reference: Path) -> dict[str, float]:
    # 참조 파일에서 좌우 hip_roll 열만 꺼낸다.
    with np.load(reference, allow_pickle=False) as data:
        names = data["joint_names"].tolist()
        roll_columns = [names.index("left_hip_roll"), names.index("right_hip_roll")]
        roll = data["joint_pos"][:, roll_columns]

    # 기록의 참조 프레임 번호로 각 스텝의 목표 hip_roll을 찾는다.
    window = slice(SKIP_STEPS, None)
    frames = record["reference_frame"][window].astype(int) % len(roll)

    result = {}
    for column, side in enumerate(("left", "right")):
        actual = record[f"joint_pos_{side}_hip_roll"][window]
        target = roll[frames, column]
        letter = side[0].upper()

        result[f"roll_corr_{letter}"] = float(np.corrcoef(actual, target)[0, 1])
        result[f"roll_range_{letter}"] = float(np.ptp(actual))

    result["roll_ref_range"] = float(np.ptp(roll))
    return result


# ---- 판정과 조기 경보 ----

# 직진 기록의 회귀 기준 위반 항목 이름을 돌려준다.
def gate_failures(metrics: dict[str, float]) -> list[str]:
    failures = []
    for name, limit in GATES.items():
        if metrics[name] > limit:
            failures.append(name)
    return failures


# 기준 근접 항목을 '이름 값/기준' 문자열로 돌려준다(이미 기준을 넘은 항목은 판정에서 보이므로 뺀다).
def near_limit_items(metrics: dict[str, float]) -> list[str]:
    items = []
    for key in NEAR_LIMIT_KEYS:
        lower = NEAR_LIMIT_RATIO * GATES[key]
        upper = GATES[key]
        if lower <= metrics[key] <= upper:
            items.append(f"{key} {metrics[key]:.3f}/{upper}")
    return items


# 실행별 조기 경보를 출력한다.
# straight는 (실행 이름, 기록 이름, 지표) 목록이고, baseline은 첫 번째 실행 이름이다.
def print_early_warnings(straight: list[tuple[str, str, dict[str, float]]], baseline: str) -> None:
    print(
        f"\n=== 조기 경보 (기준선 {baseline}: "
        f"직진 평균 지지 시간 차이 +{EARLY_WARNING_INCREASE} s 이상 증가, "
        f"또는 좌우 균형 지표가 기준의 {NEAR_LIMIT_RATIO:.0%} 이상) ==="
    )

    # 실행마다 직진 기록들의 지지 시간 차이를 평균한다(입력 순서 유지).
    run_names = list(dict.fromkeys(name for name, _, _ in straight))
    mean_diff = {}
    for run in run_names:
        diffs = [metrics["stance_diff"] for name, _, metrics in straight if name == run]
        mean_diff[run] = float(np.mean(diffs))

    for run, value in mean_diff.items():
        warnings = []

        # 1) 기준선보다 평균 지지 시간 차이가 커졌는지
        if run != baseline and baseline in mean_diff:
            increase = value - mean_diff[baseline]
            if increase >= EARLY_WARNING_INCREASE:
                warnings.append(f"평균 지지 시간 차이 {mean_diff[baseline]:.3f} → {value:.3f} s")

        # 2) 기록별로 기준에 가까워진 지표가 있는지
        for name, label, metrics in straight:
            if name != run:
                continue
            items = near_limit_items(metrics)
            if items:
                warnings.append(f"{label} 기준 근접: {', '.join(items)}")

        status = "주의: " + " / ".join(warnings) if warnings else "이상 없음"
        print(f"{run:12} 평균 지지 시간 차이 {value:.3f} s  {status}")


# ---- 정지 기록 분석 ----

# 값이 True인 구간을 (시작, 끝) 스텝 목록으로 돌려준다. 끝은 포함하지 않는다.
def true_segments(mask: np.ndarray) -> list[tuple[int, int]]:
    edges = np.diff(np.r_[0, mask.astype(int), 0])
    starts = np.where(edges == 1)[0]
    ends = np.where(edges == -1)[0]
    return list(zip(starts, ends))


# 발 접촉 배열에서 발을 뗀 스텝과 착지한 스텝을 구한다.
def liftoffs_and_touchdowns(contact: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    change = np.diff(contact.astype(int))
    liftoffs = np.where(change == -1)[0] + 1
    touchdowns = np.where(change == 1)[0] + 1
    return liftoffs, touchdowns


# 걷기·정지 반복 기록 하나를 분석한다. 정지 구간마다 멈추는 과정과, 다시 걷기 시작할 때의 첫 발을 본다.
def stand_metrics(record: dict[str, np.ndarray]) -> dict[str, float]:
    contacts = {
        "L": record["contact_left_ankle_link"] > 0.5,
        "R": record["contact_right_ankle_link"] > 0.5,
    }
    events = {side: liftoffs_and_touchdowns(contact) for side, contact in contacts.items()}

    command_speed = np.hypot(record["command_lin_vel_x"], record["command_lin_vel_y"])
    base_speed = np.hypot(record["base_lin_vel_x"], record["base_lin_vel_y"])
    standing = command_speed < 0.06

    # 기록 첫 구간이 정지로 시작하거나, 기록 끝에서 정지 중에 잘린 구간은 뺀다.
    segments = [(start, end) for start, end in true_segments(standing) if start > 0 and end < len(standing)]
    settle_steps = int(STAND_SETTLE_S / DT)

    stop_times = []
    settled_liftoffs = []
    settled_both = []
    settled_speed = []
    last_foot = {"L": 0, "R": 0}
    first_foot = {"L": 0, "R": 0}

    for start, end in segments:
        settled = slice(start + settle_steps, end)

        # 1) 정지 명령 후 마지막 착지 시점: 그 뒤로는 두 발이 계속 땅에 있다고 본다.
        last_touchdowns = {}
        for side, (_, touchdowns) in events.items():
            inside = touchdowns[(touchdowns >= start) & (touchdowns < end)]
            if len(inside) > 0:
                last_touchdowns[side] = inside[-1]

        if last_touchdowns:
            final_side = max(last_touchdowns, key=last_touchdowns.get)
            last_foot[final_side] += 1
            stop_times.append((last_touchdowns[final_side] - start) * DT)
        else:
            stop_times.append(0.0)

        # 2) 안정 구간: 발 떼기 횟수, 두 발 지지 비율, 미끄러짐 속도
        liftoff_count = 0
        for liftoffs, _ in events.values():
            liftoff_count += int(((liftoffs >= settled.start) & (liftoffs < end)).sum())
        settled_liftoffs.append(liftoff_count)

        both = contacts["L"][settled] & contacts["R"][settled]
        settled_both.append(both.mean() * 100)
        settled_speed.append(base_speed[settled].mean())

        # 3) 다시 걷기 시작할 때 먼저 뗀 발
        first_liftoffs = {}
        for side, (liftoffs, _) in events.items():
            after = liftoffs[liftoffs >= end]
            if len(after) > 0:
                first_liftoffs[side] = after[0]
        if first_liftoffs:
            first_side = min(first_liftoffs, key=first_liftoffs.get)
            first_foot[first_side] += 1

    return {
        "resets": float((np.diff(record["sim_time_s"]) < 0).sum()),
        "stops": float(len(segments)),
        "stop_time": float(np.mean(stop_times)),
        "settled_liftoffs": float(np.mean(settled_liftoffs)),
        "settled_both_pct": float(np.mean(settled_both)),
        "settled_speed": float(np.mean(settled_speed)),
        "last_foot_L": float(last_foot["L"]),
        "last_foot_R": float(last_foot["R"]),
        "first_foot_L": float(first_foot["L"]),
        "first_foot_R": float(first_foot["R"]),
    }


# 정지 기준 위반 항목 이름을 돌려준다. 두 발 지지 비율만 '이상'이어야 통과다.
def stand_gate_failures(metrics: dict[str, float]) -> list[str]:
    failures = []
    for name, limit in STAND_GATES.items():
        if name == "settled_both_pct":
            failed = metrics[name] < limit
        else:
            failed = metrics[name] > limit
        if failed:
            failures.append(name)
    return failures


# 정지 기록이 있는 실행마다 정지 지표 표, 정지 기준 판정, 마지막 발·첫 발 좌우 횟수를 출력한다.
def report_stand(runs: dict[str, Path]) -> None:
    columns = []
    for label, file_name in STAND_RECORDS:
        for name, folder in runs.items():
            path = folder / file_name
            if path.is_file():
                columns.append((f"{name}@{label}", stand_metrics(load(path))))
    if not columns:
        return

    print("\n=== 정지 기록 (걷기 0.8 m/s 5초 → 정지 5초 반복) ===")
    print_table(columns, list(columns[0][1]))

    print(
        f"\n=== 정지 기준 (넘어짐 0, 멈추는 시간 ≤{STAND_GATES['stop_time']} s, "
        f"안정 구간 발 떼기 ≤{STAND_GATES['settled_liftoffs']}회, "
        f"두 발 지지 ≥{STAND_GATES['settled_both_pct']}%, 미끄러짐 ≤{STAND_GATES['settled_speed']} m/s) ==="
    )
    for title, metrics in columns:
        failures = stand_gate_failures(metrics)
        verdict = "통과" if not failures else "미달: " + ", ".join(failures)
        print(f"{title:22} {verdict}")

    # 마지막으로 딛는 발과 다시 출발하는 첫 발이 한쪽으로 몰리는지 실행별로 합쳐 본다.
    print("\n=== 정지·출발 발 좌우 횟수 (실행별 합계) ===")
    for name in runs:
        rows = [metrics for title, metrics in columns if title.startswith(f"{name}@")]
        if not rows:
            continue
        last_l = sum(m["last_foot_L"] for m in rows)
        last_r = sum(m["last_foot_R"] for m in rows)
        first_l = sum(m["first_foot_L"] for m in rows)
        first_r = sum(m["first_foot_R"] for m in rows)
        print(f"{name:12} 마지막 착지 L {last_l:.0f} : R {last_r:.0f}   출발 첫 발 L {first_l:.0f} : R {first_r:.0f}")


# ---- 입력 해석과 출력 ----

# 실행 이름=폴더 인자를 해석한다.
def parse_runs(arguments: list[str]) -> dict[str, Path]:
    runs = {}
    for argument in arguments:
        name, _, folder = argument.partition("=")
        if not folder:
            raise SystemExit(f"'이름=폴더' 형식이어야 합니다: {argument}")

        path = Path(folder)
        runs[name] = path if path.is_absolute() else RUN_ROOT / folder
        if not runs[name].is_dir():
            raise SystemExit(f"실행 폴더가 없습니다: {runs[name]}")
    return runs


# 열 제목과 지표 행을 고정 폭 표로 출력한다.
def print_table(columns: list[tuple[str, dict[str, float]]], keys: list[str]) -> None:
    header = "".join(f"{title:>14}" for title, _ in columns)
    print(f"{'지표':12}" + header)

    for key in keys:
        values = "".join(f"{metrics[key]:14.4f}" for _, metrics in columns)
        print(f"{key:12}" + values)


# 직진 기록을 모두 읽어 (실행 이름, 기록 이름, 지표) 목록으로 돌려준다.
def collect_straight_records(runs: dict[str, Path]) -> list[tuple[str, str, dict[str, float]]]:
    straight = []
    for label, file_name in STRAIGHT_RECORDS:
        for name, folder in runs.items():
            path = folder / file_name
            if not path.is_file():
                continue

            record = load(path)
            metrics = gait_metrics(record)

            # 참조 파일을 찾으면 hip_roll 추종 지표를 덧붙인다(판정에는 쓰지 않는다).
            reference = reference_path(folder)
            if reference is not None:
                metrics.update(hip_roll_tracking(record, reference))

            straight.append((name, label, metrics))
    return straight


# 직진 기록의 표, 회귀 기준 판정, 조기 경보를 출력한다.
def report_straight(runs: dict[str, Path]) -> None:
    straight = collect_straight_records(runs)
    if not straight:
        return

    # 지표 표: 모든 기록에 있는 지표만 행으로 쓴다.
    columns = [(f"{name}@{label}", metrics) for name, label, metrics in straight]
    keys = [key for key in columns[0][1] if all(key in metrics for _, metrics in columns)]
    print("=== 직진 기록 ===")
    print_table(columns, keys)

    # 회귀 기준 판정
    print(
        "\n=== 회귀 기준 (지지 시간 차이 ≤0.025 s, 접지 차이 ≤5%p, 걸음 간격 SD ≤0.025 s, "
        "발목 차이 ≤0.5, MAE ≤0.05, 넘어짐 0) ==="
    )
    for title, metrics in columns:
        failures = gate_failures(metrics)
        verdict = "통과" if not failures else "미달: " + ", ".join(failures)
        print(f"{title:22} {verdict}")

    # 판정과 별도로, 기준 안에서 치우침이 커지는 신호를 알린다.
    baseline = next(iter(runs))
    print_early_warnings(straight, baseline)


# 회전 기록이 있는 실행마다 회전 속도 추종과 좌·우회전 거울 대칭을 출력한다.
def report_turns(runs: dict[str, Path]) -> None:
    for name, folder in runs.items():
        paths = [folder / file_name for _, file_name in TURN_RECORDS]
        if not all(path.is_file() for path in paths):
            continue

        left_turn = gait_metrics(load(paths[0]))
        right_turn = gait_metrics(load(paths[1]))

        print(f"\n=== 회전 기록: {name} ===")
        print_table([("turn L", left_turn), ("turn R", right_turn)], list(left_turn))

        # 왼쪽 회전의 안쪽 발(왼발)과 오른쪽 회전의 안쪽 발(오른발)을 비교한다. 바깥쪽도 같다.
        inner = abs(left_turn["stance_L"] - right_turn["stance_R"])
        outer = abs(left_turn["stance_R"] - right_turn["stance_L"])
        tracking = [abs(m["wz"] - m["cmd_wz"]) for m in (left_turn, right_turn)]

        checks = {
            "넘어짐 0":
                left_turn["resets"] + right_turn["resets"] == 0,
            f"회전 속도 오차 ≤{YAW_RATE_TOLERANCE} ({tracking[0]:.3f}/{tracking[1]:.3f})":
                max(tracking) <= YAW_RATE_TOLERANCE,
            f"안쪽 발 거울 차이 ≤{MIRROR_TOLERANCE} ({inner:.3f} s)":
                inner <= MIRROR_TOLERANCE,
            f"바깥쪽 발 거울 차이 ≤{MIRROR_TOLERANCE} ({outer:.3f} s)":
                outer <= MIRROR_TOLERANCE,
        }
        for check, passed in checks.items():
            print(f"  {'통과' if passed else '미달'}  {check}")

        # 회전 거울 차이도 기준의 80% 이상이면 조기 경보를 낸다.
        for side, value in (("안쪽", inner), ("바깥쪽", outer)):
            if NEAR_LIMIT_RATIO * MIRROR_TOLERANCE <= value <= MIRROR_TOLERANCE:
                print(f"  주의  {side} 발 거울 차이 기준 근접 ({value:.3f}/{MIRROR_TOLERANCE} s)")


def main() -> None:
    runs = parse_runs(sys.argv[1:])
    if not runs:
        raise SystemExit(__doc__)

    # 1) 직진 기록: 지표 표, 회귀 기준 판정, 조기 경보
    report_straight(runs)

    # 2) 회전 기록: 회전 속도 추종과 좌·우회전 거울 대칭
    report_turns(runs)

    # 3) 정지 기록: 멈추는 과정, 서 있는 동안의 안정성, 정지·출발 발 좌우
    report_stand(runs)


if __name__ == "__main__":
    main()
