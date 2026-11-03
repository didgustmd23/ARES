"""여러 학습 실행의 보행 기록 CSV를 같은 지표로 비교하고 Phase 6 회귀 기준을 판정한다.

사용법:
    C:\\isaacsim\\python.bat scripts\\compare_gait_records.py v42=<실행 폴더> v43=<실행 폴더> ...

실행 폴더는 절대 경로이거나 logs/rsl_rl/ARES_h1_walk 아래 폴더 이름이다.
폴더 안에 있는 표준 이름의 기록만 비교한다(없는 기록은 건너뛴다).
"""

import csv
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUN_ROOT = PROJECT_ROOT / "logs" / "rsl_rl" / "ARES_h1_walk"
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


# CSV를 열 이름별 배열로 읽는다.
def load(path: Path) -> dict[str, np.ndarray]:
    with path.open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    return {key: np.array([float(row[key]) for row in rows]) for key in rows[0]}


# 접촉 배열에서 완료된 지지 시간 목록과 착지 시점을 구한다.
def stance_times(contact: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    change = np.diff(contact.astype(int))
    onsets = np.where(change == 1)[0] + 1
    offsets = np.where(change == -1)[0] + 1
    durations = [(offsets[offsets > t][0] - t) * DT for t in onsets if (offsets > t).any()]
    return np.array(durations), onsets


# 기록 하나의 보행 지표를 계산한다. 처음 200스텝(4초)은 출발 구간이라 제외한다.
def gait_metrics(record: dict[str, np.ndarray]) -> dict[str, float]:
    window = slice(SKIP_STEPS, None)
    left = record["contact_left_ankle_link"][window] > 0.5
    right = record["contact_right_ankle_link"][window] > 0.5
    left_stance, left_on = stance_times(left)
    right_stance, right_on = stance_times(right)
    return {
        "resets": float((np.diff(record["sim_time_s"]) < 0).sum()),
        "cmd_vx": record["command_lin_vel_x"][window].mean(),
        "mae": np.abs(record["base_lin_vel_x"][window] - record["command_lin_vel_x"][window]).mean(),
        "cmd_wz": record["command_ang_vel_z"][window].mean(),
        "wz": record["base_ang_vel_z"][window].mean(),
        "stance_L": left_stance.mean(),
        "stance_R": right_stance.mean(),
        "stance_diff": abs(left_stance.mean() - right_stance.mean()),
        "stance_sum": left_stance.mean() + right_stance.mean(),
        "gap_pp": abs(left.mean() - right.mean()) * 100,
        "step_sd": np.diff(np.sort(np.r_[left_on, right_on])).std() * DT,
        "stride": (np.diff(left_on).mean() + np.diff(right_on).mean()) / 2 * DT,
        "ankle_diff": abs(record["action_left_ankle"][window].mean() - record["action_right_ankle"][window].mean()),
        "roll_sd": record["base_ang_vel_x"][window].std(),
    }


# 직진 기록의 회귀 기준 위반 항목 이름을 돌려준다.
def gate_failures(metrics: dict[str, float]) -> list[str]:
    return [name for name, limit in GATES.items() if metrics[name] > limit]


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
    print(f"{'지표':12}" + "".join(f"{title:>14}" for title, _ in columns))
    for key in keys:
        print(f"{key:12}" + "".join(f"{metrics[key]:14.4f}" for _, metrics in columns))


def main() -> None:
    runs = parse_runs(sys.argv[1:])
    if not runs:
        raise SystemExit(__doc__)

    # 1) 직진 기록: 지표 표와 회귀 기준 판정
    straight = []
    for label, file_name in STRAIGHT_RECORDS:
        for name, folder in runs.items():
            path = folder / file_name
            if path.is_file():
                straight.append((f"{name}@{label}", gait_metrics(load(path))))
    if straight:
        print("=== 직진 기록 ===")
        print_table(straight, list(straight[0][1]))
        print("\n=== 회귀 기준 (지지 시간 차이 ≤0.025 s, 접지 차이 ≤5%p, 걸음 간격 SD ≤0.025 s, "
              "발목 차이 ≤0.5, MAE ≤0.05, 넘어짐 0) ===")
        for title, metrics in straight:
            failures = gate_failures(metrics)
            print(f"{title:22} {'통과' if not failures else '미달: ' + ', '.join(failures)}")

    # 2) 회전 기록: 회전 속도 추종과 좌·우회전 거울 대칭
    for name, folder in runs.items():
        paths = [folder / file_name for _, file_name in TURN_RECORDS]
        if not all(path.is_file() for path in paths):
            continue
        left_turn, right_turn = (gait_metrics(load(path)) for path in paths)
        print(f"\n=== 회전 기록: {name} ===")
        print_table([("turn L", left_turn), ("turn R", right_turn)], list(left_turn))
        inner = abs(left_turn["stance_L"] - right_turn["stance_R"])
        outer = abs(left_turn["stance_R"] - right_turn["stance_L"])
        tracking = [abs(m["wz"] - m["cmd_wz"]) for m in (left_turn, right_turn)]
        checks = {
            "넘어짐 0": left_turn["resets"] + right_turn["resets"] == 0,
            f"회전 속도 오차 ≤{YAW_RATE_TOLERANCE} ({tracking[0]:.3f}/{tracking[1]:.3f})":
                max(tracking) <= YAW_RATE_TOLERANCE,
            f"안쪽 발 거울 차이 ≤{MIRROR_TOLERANCE} ({inner:.3f} s)": inner <= MIRROR_TOLERANCE,
            f"바깥쪽 발 거울 차이 ≤{MIRROR_TOLERANCE} ({outer:.3f} s)": outer <= MIRROR_TOLERANCE,
        }
        for check, passed in checks.items():
            print(f"  {'통과' if passed else '미달'}  {check}")


if __name__ == "__main__":
    main()
