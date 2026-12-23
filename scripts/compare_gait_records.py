"""여러 학습 실행의 보행 기록 CSV를 같은 지표로 비교하고 Phase 6 회귀 기준을 판정한다.

사용법:
    C:\\isaacsim\\python.bat scripts\\compare_gait_records.py v42=<실행 폴더> v43=<실행 폴더> ...

실행 폴더는 절대 경로이거나 logs/rsl_rl/ARES_h1_walk 아래 폴더 이름이다.
폴더 안에 있는 표준 이름의 기록만 비교한다(없는 기록은 건너뛴다).
첫 번째 실행을 기준선으로 보고, 나머지 실행에 조기 경보(기준 안이지만 치우침이 커지는 신호)를 함께 출력한다.

기록 형식:
    - 형식 2(record_schema = 2): 행마다 그 행 행동으로 진행한 transition의 종료 정보(episode_*)가 있다.
      에피소드 경계에서 통계를 끊고, 실패 종료 수를 센다.
    - 구형(종료 정보 없음): 보행 통계는 계산하지만 실패 종료 여부는 '측정 불가'다. 통과로 보지 않는다.
판정은 통과 / 미달 / 측정 불가로 나눈다. 측정 불가 항목이 하나라도 있으면 최종 통과가 아니다.
"""

import csv
import sys
from pathlib import Path

import numpy as np


# ---- 경로와 기록 설정 ----

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUN_ROOT = PROJECT_ROOT / "logs" / "rsl_rl" / "ARES_h1_walk"

# 기록 한 스텝의 시간(50 Hz)과, 에피소드 시작 뒤 출발 구간이라 지표에서 빼는 스텝 수(4초)
DT = 0.02
SKIP_STEPS = 200

# 기록 간격 검사 허용 오차(초)
CADENCE_TOLERANCE = 1e-6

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

# 지표 계산에 꼭 필요한 숫자 열이다. 없거나 숫자가 아니거나 NaN이면 그 파일은 확인 불가다.
REQUIRED_COLUMNS = (
    "sim_time_s",
    "command_lin_vel_x",
    "command_lin_vel_y",
    "command_ang_vel_z",
    "base_lin_vel_x",
    "base_lin_vel_y",
    "base_ang_vel_x",
    "base_ang_vel_z",
    "action_left_ankle",
    "action_right_ankle",
    "contact_left_ankle_link",
    "contact_right_ankle_link",
)

# 형식 2의 종료 정보 열이다. 모두 없으면 구형 기록, 일부만 있으면 손상된 기록으로 본다.
EVENT_COLUMNS = ("episode_done", "episode_terminated", "episode_time_out")
SCHEMA_COLUMNS = ("record_schema", "episode_end_terms") + EVENT_COLUMNS

# 비교 도구가 읽을 수 있는 기록 형식 번호
SUPPORTED_SCHEMAS = (2,)


# ---- 판정 기준 ----

# Phase 6 회귀 기준이다. 하나라도 넘으면 기각한다. failures는 실패 종료(time_out이 아닌 종료) 수다.
GATES = {
    "failures": 0,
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
STAND_COMMAND_THRESHOLD = 0.06
STAND_SETTLE_S = 1.5
STAND_GATES = {
    "failures": 0,                # 실패 종료 0
    "last_touchdown_delay": 1.5,  # 정지 명령 후 마지막 착지까지 걸린 시간(s) 평균. 속도 안정화 시간이 아니다.
    "settled_liftoffs": 0.5,      # 안정 구간의 발 떼기 횟수(정지 1번당 평균)
    "settled_both_pct": 90,       # 안정 구간에서 두 발이 모두 닿아 있는 비율(%) — 이 값 이상이어야 통과
    "settled_base_speed": 0.05,   # 안정 구간의 몸통 잔류 수평 속도 평균(m/s). 발 미끄러짐 측정이 아니다.
}
# '이상'이어야 통과하는 정지 기준
STAND_MIN_GATES = ("settled_both_pct",)


# ---- 기록 읽기와 상태 확인 ----

# 기록 파일을 지표 계산에 쓸 수 없을 때 이유와 함께 낸다.
class RecordError(Exception):
    pass


# CSV를 열 이름별 배열로 읽는다. 숫자로 읽히지 않는 열(예: episode_end_terms)은 문자열 배열로 둔다.
def load(path: Path) -> dict[str, np.ndarray]:
    with path.open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))

    if not rows:
        raise RecordError("빈 기록(데이터 행 없음)")

    columns = {}
    for key in rows[0]:
        values = [row[key] for row in rows]
        try:
            columns[key] = np.array([float(value) for value in values])
        except (TypeError, ValueError):
            texts = ["" if value is None else value for value in values]
            columns[key] = np.array(texts, dtype=object)

    # 필수 열이 모두 숫자이고 NaN이 없는지 확인한다.
    for key in REQUIRED_COLUMNS:
        if key not in columns:
            raise RecordError(f"필수 열 없음: {key}")
        if columns[key].dtype.kind != "f":
            raise RecordError(f"숫자가 아닌 값: {key}")
        if not np.all(np.isfinite(columns[key])):
            raise RecordError(f"NaN/무한대 값: {key}")

    return columns


# 기록 간격이 1스텝(DT)인지 확인한다. 아니면 이유 문자열을 돌려준다.
# record_every > 1로 만든 구형 기록을 DT = 0.02로 잘못 계산하지 않기 위해서다.
def cadence_issue(record: dict[str, np.ndarray]) -> str | None:
    if "step" in record and record["step"].dtype.kind == "f":
        step_change = np.diff(record["step"])
        if len(step_change) > 0 and not np.all(step_change == 1):
            return "step 간격이 1이 아님(record_every > 1 기록은 지원하지 않음)"

    time_change = np.diff(record["sim_time_s"])
    if len(time_change) > 0 and not np.allclose(time_change, DT, atol=CADENCE_TOLERANCE):
        return f"sim_time_s 간격이 {DT} s가 아님"

    return None


# 파일을 읽어 (기록, 문제) 를 돌려준다. 쓸 수 없으면 기록은 None이다.
def read_record(path: Path) -> tuple[dict[str, np.ndarray] | None, str | None]:
    try:
        record = load(path)
    except RecordError as error:
        return None, str(error)

    issue = cadence_issue(record)
    if issue is not None:
        return None, issue
    return record, None


# 종료 정보가 없거나 쓸 수 없을 때의 결과다. issue가 있으면 손상, 없으면 구형 기록이다.
def unknown_events(schema: str, issue: str | None) -> dict:
    return {
        "schema": schema,
        "issue": issue,
        "known": False,
        "ends": None,
        "failures": None,
        "time_outs": None,
        "unknown": None,
        "invalid_rows": None,
        "terms": {},
        "end_rows": np.array([], dtype=int),
    }


# 형식 열(record_schema)을 검사한다. 모든 행이 지원하는 같은 번호여야 한다. 문제가 있으면 이유를 돌려준다.
def schema_issue(record: dict[str, np.ndarray]) -> str | None:
    schema = record["record_schema"]
    if schema.dtype.kind != "f" or not np.all(np.isfinite(schema)):
        return "record_schema 값이 숫자가 아니거나 NaN"
    if not np.all(schema == schema[0]):
        return "record_schema가 행마다 다름"
    if int(schema[0]) not in SUPPORTED_SCHEMAS or schema[0] != int(schema[0]):
        return f"지원하지 않는 record_schema {schema[0]:g}"
    return None


# 기록 전체의 종료 정보를 정리한다.
# known이 False면 실패 종료가 없었다고 말할 수 없다(구형·손상 기록이거나 원인 미상 종료가 있음).
# 손상된 행이 있어도, 값이 온전한 행에서 확인된 실패 종료는 숨기지 않고 센다.
def record_events(record: dict[str, np.ndarray]) -> dict:
    present = [key for key in SCHEMA_COLUMNS if key in record]

    # 형식 2 열이 하나도 없으면 구형 기록이다(종료 정보 없음).
    if not present:
        return unknown_events("구형", None)

    # 일부만 있으면 구형도 형식 2도 아닌 손상 기록이다.
    missing = [key for key in SCHEMA_COLUMNS if key not in record]
    if missing:
        return unknown_events("손상", "형식 2 열 일부 누락: " + ", ".join(missing))

    issue = schema_issue(record)
    if issue is not None:
        return unknown_events("손상", issue)

    for key in EVENT_COLUMNS:
        if record[key].dtype.kind != "f":
            return unknown_events("손상", f"{key} 값이 숫자가 아님")

    done = record["episode_done"]
    terminated = record["episode_terminated"]
    time_out = record["episode_time_out"]

    # 행마다 값이 허용 범위인지, 종료 여부와 원인이 서로 맞는지 확인한다.
    # done은 0/1, 원인은 -1/0/1이고, 종료가 없는 행의 원인은 0이어야 한다. NaN은 어느 값과도 같지 않다.
    valid_done = np.isin(done, (0.0, 1.0))
    valid_cause = np.isin(terminated, (-1.0, 0.0, 1.0)) & np.isin(time_out, (-1.0, 0.0, 1.0))
    consistent = (done == 1) | ((terminated == 0) & (time_out == 0))
    valid = valid_done & valid_cause & consistent
    invalid_rows = int(np.sum(~valid))

    ended = valid & (done == 1)

    # 종료됐는데 원인 값이 -1이거나, 원인이 둘 다 0이면 원인 미상이다.
    unknown_cause = (terminated == -1) | (time_out == -1)
    no_cause = (terminated == 0) & (time_out == 0)
    unknown = int(np.sum(ended & (unknown_cause | no_cause)))

    # 종료 항목 이름별 횟수
    terms = {}
    for value in record["episode_end_terms"][ended]:
        for name in str(value).split("|"):
            if name:
                terms[name] = terms.get(name, 0) + 1

    issue = None
    if invalid_rows > 0:
        issue = f"종료 정보 손상 {invalid_rows}행(범위 밖·NaN·종료 없음인데 원인 표시)"

    return {
        "schema": f"형식 {int(record['record_schema'][0])}",
        "issue": issue,
        "known": unknown == 0 and invalid_rows == 0,
        "ends": int(np.sum(ended)),
        "failures": int(np.sum(ended & (terminated == 1))),
        "time_outs": int(np.sum(ended & (time_out == 1))),
        "unknown": unknown,
        "invalid_rows": invalid_rows,
        "terms": terms,
        "end_rows": np.where(ended)[0],
    }


# 실패 종료 수 판정값이다. 확인된 실패가 있으면 그 수, 없지만 확인할 수 없으면 None(측정 불가)이다.
def failure_gate_value(events: dict) -> float | None:
    failures = events["failures"]
    if failures is not None and failures > 0:
        return float(failures)
    if not events["known"]:
        return None
    return 0.0


# 에피소드 구간 (시작, 끝) 목록이다. 끝은 포함하지 않는다.
# 행 t의 transition이 에피소드를 끝냈다면 행 t까지가 그 에피소드이고, 행 t+1부터 새 에피소드다.
# 구형 기록은 경계를 알 수 없어 기록 전체를 한 구간으로 본다.
def episode_segments(record: dict[str, np.ndarray], events: dict) -> list[tuple[int, int]]:
    length = len(record["sim_time_s"])
    cuts = [0]
    for row in events["end_rows"]:
        if row + 1 < length:
            cuts.append(int(row) + 1)
    cuts.append(length)

    segments = []
    for start, end in zip(cuts[:-1], cuts[1:]):
        if end > start:
            segments.append((start, end))
    return segments


# 통계 계산 구간이다. 에피소드마다 처음 SKIP_STEPS 스텝(출발 구간)을 뺀다.
def statistics_windows(segments: list[tuple[int, int]]) -> list[tuple[int, int]]:
    windows = []
    for start, end in segments:
        window_start = start + SKIP_STEPS
        if end - window_start > 1:
            windows.append((window_start, end))
    return windows


# ---- 보행 지표 계산 ----

# 값이 없으면 NaN, 있으면 평균이다(빈 결과를 0이나 통과로 만들지 않는다).
def mean_or_nan(values) -> float:
    values = np.asarray(values, dtype=float)
    return float(values.mean()) if values.size > 0 else float("nan")


# 접촉 배열에서 완료된 지지 시간 목록과 착지 시점을 구한다.
def stance_times(contact: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # 접촉 값이 0→1로 바뀌는 곳이 착지, 1→0으로 바뀌는 곳이 발 떼기다.
    change = np.diff(contact.astype(int))
    onsets = np.where(change == 1)[0] + 1
    offsets = np.where(change == -1)[0] + 1

    # 착지마다 다음 발 떼기까지의 시간을 잰다. 구간 끝까지 발을 떼지 않은 마지막 지지는 뺀다.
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


# 구간 하나(에피소드 하나의 통계 구간)의 접촉 사건을 모은다. 구간 밖과 섞지 않는다.
def window_contact_stats(record: dict[str, np.ndarray], window: tuple[int, int]) -> dict:
    piece = slice(*window)
    left = record["contact_left_ankle_link"][piece] > 0.5
    right = record["contact_right_ankle_link"][piece] > 0.5

    left_stance, left_on = stance_times(left)
    right_stance, right_on = stance_times(right)
    all_onsets = np.sort(np.r_[left_on, right_on])

    return {
        "left": left,
        "right": right,
        "left_stance": left_stance,
        "right_stance": right_stance,
        "step_intervals": np.diff(all_onsets) * DT,
        "left_to_right": intervals_to_next(left_on, right_on),
        "right_to_left": intervals_to_next(right_on, left_on),
        "left_strides": np.diff(left_on) * DT,
        "right_strides": np.diff(right_on) * DT,
    }


# 여러 구간의 같은 열을 이어 붙인다.
def concat_windows(record: dict[str, np.ndarray], key: str, windows: list[tuple[int, int]]) -> np.ndarray:
    pieces = [record[key][start:end] for start, end in windows]
    return np.concatenate(pieces) if pieces else np.array([])


# 기록 하나의 보행 지표를 계산한다. 에피소드 경계를 넘는 지지·걸음은 만들지 않는다.
def gait_metrics(record: dict[str, np.ndarray]) -> dict[str, float | None]:
    events = record_events(record)
    windows = statistics_windows(episode_segments(record, events))
    stats = [window_contact_stats(record, window) for window in windows]

    # 구간별 결과를 이어 붙인다.
    def joined(key: str) -> np.ndarray:
        parts = [np.asarray(item[key], dtype=float) for item in stats]
        return np.concatenate(parts) if parts else np.array([])

    left_stance = joined("left_stance")
    right_stance = joined("right_stance")
    left_contact = joined("left")
    right_contact = joined("right")

    # 속도 명령과 실제 속도, 발목 행동
    command_vx = concat_windows(record, "command_lin_vel_x", windows)
    actual_vx = concat_windows(record, "base_lin_vel_x", windows)
    left_ankle = concat_windows(record, "action_left_ankle", windows)
    right_ankle = concat_windows(record, "action_right_ankle", windows)

    stance_l = mean_or_nan(left_stance)
    stance_r = mean_or_nan(right_stance)
    step_intervals = joined("step_intervals")
    stride_l = mean_or_nan(joined("left_strides"))
    stride_r = mean_or_nan(joined("right_strides"))

    return {
        "failures": failure_gate_value(events),
        "time_outs": None if events["time_outs"] is None else float(events["time_outs"]),
        "stat_rows": float(len(command_vx)),
        "cmd_vx": mean_or_nan(command_vx),
        "mae": mean_or_nan(np.abs(actual_vx - command_vx)),
        "cmd_wz": mean_or_nan(concat_windows(record, "command_ang_vel_z", windows)),
        "wz": mean_or_nan(concat_windows(record, "base_ang_vel_z", windows)),
        "stance_L": stance_l,
        "stance_R": stance_r,
        "stance_diff": abs(stance_l - stance_r),
        "stance_sum": stance_l + stance_r,
        "gap_pp": abs(mean_or_nan(left_contact) - mean_or_nan(right_contact)) * 100,
        "step_sd": float(step_intervals.std()) if step_intervals.size > 0 else float("nan"),
        # 왼발 착지→오른발 착지 간격에서 오른발 착지→왼발 착지 간격을 뺀 값이다(+면 왼발로 오래 선다).
        "step_LR_RL": mean_or_nan(joined("left_to_right")) - mean_or_nan(joined("right_to_left")),
        "stride": (stride_l + stride_r) / 2,
        "ankle_diff": abs(mean_or_nan(left_ankle) - mean_or_nan(right_ankle)),
        "roll_sd": float(np.std(concat_windows(record, "base_ang_vel_x", windows)))
        if windows else float("nan"),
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

    # 보행 지표와 같은 통계 구간에서, 기록의 참조 프레임 번호로 각 스텝의 목표 hip_roll을 찾는다.
    windows = statistics_windows(episode_segments(record, record_events(record)))
    if "reference_frame" not in record or not windows:
        return {}
    frames = concat_windows(record, "reference_frame", windows).astype(int) % len(roll)

    result = {}
    for column, side in enumerate(("left", "right")):
        actual = concat_windows(record, f"joint_pos_{side}_hip_roll", windows)
        target = roll[frames, column]
        letter = side[0].upper()

        result[f"roll_corr_{letter}"] = float(np.corrcoef(actual, target)[0, 1])
        result[f"roll_range_{letter}"] = float(np.ptp(actual))

    result["roll_ref_range"] = float(np.ptp(roll))
    return result


# ---- 판정과 조기 경보 ----

# 값이 없거나 NaN이면 측정 불가다.
def is_measured(value) -> bool:
    return value is not None and bool(np.isfinite(value))


# 기준 판정: (미달 항목, 측정 불가 항목)을 돌려준다. minimum_keys는 '이상'이어야 통과하는 항목이다.
def check_gates(
    metrics: dict[str, float | None],
    gates: dict[str, float],
    minimum_keys: tuple[str, ...] = (),
) -> tuple[list[str], list[str]]:
    failures = []
    unmeasurable = []

    for name, limit in gates.items():
        value = metrics.get(name)
        if not is_measured(value):
            unmeasurable.append(name)
        elif name in minimum_keys and value < limit:
            failures.append(name)
        elif name not in minimum_keys and value > limit:
            failures.append(name)

    return failures, unmeasurable


# 직진 기록의 회귀 기준 판정이다.
def gate_failures(metrics: dict[str, float | None]) -> tuple[list[str], list[str]]:
    return check_gates(metrics, GATES)


# 판정 문구다. 측정 불가가 있으면 통과라고 쓰지 않는다. 확인된 미달은 함께 남긴다.
def verdict_text(failures: list[str], unmeasurable: list[str]) -> str:
    parts = []
    if failures:
        parts.append("미달: " + ", ".join(failures))
    if unmeasurable:
        parts.append("측정 불가: " + ", ".join(unmeasurable))
    return " / ".join(parts) if parts else "통과"


# 세 가지 판정 상태를 글자로 바꾼다. None은 측정 불가다.
def status_text(passed: bool | None) -> str:
    if passed is None:
        return "측정 불가"
    return "통과" if passed else "미달"


# 기준 근접 항목을 '이름 값/기준' 문자열로 돌려준다(이미 기준을 넘은 항목은 판정에서 보이므로 뺀다).
def near_limit_items(metrics: dict[str, float | None]) -> list[str]:
    items = []
    for key in NEAR_LIMIT_KEYS:
        value = metrics.get(key)
        if not is_measured(value):
            continue
        lower = NEAR_LIMIT_RATIO * GATES[key]
        upper = GATES[key]
        if lower <= value <= upper:
            items.append(f"{key} {value:.3f}/{upper}")
    return items


# 실행별 조기 경보를 출력한다.
# straight는 (실행 이름, 기록 이름, 지표) 목록이고, baseline은 첫 번째 실행 이름이다.
def print_early_warnings(straight: list[tuple[str, str, dict]], baseline: str) -> None:
    print(
        f"\n=== 조기 경보 (기준선 {baseline}: "
        f"직진 평균 지지 시간 차이 +{EARLY_WARNING_INCREASE} s 이상 증가, "
        f"또는 좌우 균형 지표가 기준의 {NEAR_LIMIT_RATIO:.0%} 이상) ==="
    )

    # 실행마다 직진 기록들의 지지 시간 차이를 평균한다(입력 순서 유지). 하나라도 NaN이면 측정 불가다.
    run_names = list(dict.fromkeys(name for name, _, _ in straight))
    mean_diff = {}
    for run in run_names:
        diffs = [metrics["stance_diff"] for name, _, metrics in straight if name == run]
        measured = all(is_measured(value) for value in diffs)
        mean_diff[run] = float(np.mean(diffs)) if measured else None

    for run, value in mean_diff.items():
        if value is None:
            print(f"{run:12} 평균 지지 시간 차이 측정 불가")
            continue

        warnings = []

        # 1) 기준선보다 평균 지지 시간 차이가 커졌는지
        base_value = mean_diff.get(baseline)
        if run != baseline and base_value is not None:
            increase = value - base_value
            if increase >= EARLY_WARNING_INCREASE:
                warnings.append(f"평균 지지 시간 차이 {base_value:.3f} → {value:.3f} s")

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


# 좌우 발 사건 시점 중 기준(가장 늦은 / 가장 이른) 쪽을 고른다.
# 같은 행이면 'both', 사건이 없으면 'none'이다(한쪽으로 몰아 세지 않는다).
def pick_side(times: dict[str, int], latest: bool) -> tuple[str, int | None]:
    if not times:
        return "none", None

    target = max(times.values()) if latest else min(times.values())
    sides = [side for side, value in times.items() if value == target]
    side = sides[0] if len(sides) == 1 else "both"
    return side, target


# 걷기·정지 반복 기록 하나를 분석한다. 정지 구간마다 멈추는 과정과, 다시 걷기 시작할 때의 첫 발을 본다.
# 에피소드 경계를 넘는 사건은 섞지 않는다. 에피소드 시작에서 시작했거나 경계·기록 끝에서 잘린 정지는 뺀다.
def stand_metrics(record: dict[str, np.ndarray]) -> dict[str, float | None]:
    events = record_events(record)
    segments = episode_segments(record, events)

    left_all = record["contact_left_ankle_link"] > 0.5
    right_all = record["contact_right_ankle_link"] > 0.5
    command_speed = np.hypot(record["command_lin_vel_x"], record["command_lin_vel_y"])
    base_speed = np.hypot(record["base_lin_vel_x"], record["base_lin_vel_y"])
    standing_all = command_speed < STAND_COMMAND_THRESHOLD
    settle_steps = int(round(STAND_SETTLE_S / DT))

    delays = []
    no_touchdown = 0
    short_stops = 0
    cut_stops = 0
    settled_liftoffs = []
    settled_both = []
    settled_speed = []
    last_foot = {"L": 0, "R": 0, "both": 0, "none": 0}
    first_foot = {"L": 0, "R": 0, "both": 0, "none": 0}

    for episode_start, episode_end in segments:
        piece = slice(episode_start, episode_end)
        contacts = {"L": left_all[piece], "R": right_all[piece]}
        foot_events = {side: liftoffs_and_touchdowns(c) for side, c in contacts.items()}
        standing = standing_all[piece]
        length = episode_end - episode_start

        stops = true_segments(standing)
        stand_starts = [start for start, _ in stops]

        for start, end in stops:
            # 에피소드 시작부터 정지였거나, 에피소드(또는 기록) 끝에서 잘린 정지는 빼고 그 수를 남긴다.
            if start == 0 or end >= length:
                cut_stops += 1
                continue

            # 1) 정지 명령 후 마지막 착지. 착지가 없으면 지연을 0으로 두지 않고 '착지 없음'으로 센다.
            last_touchdowns = {}
            for side, (_, touchdowns) in foot_events.items():
                inside = touchdowns[(touchdowns >= start) & (touchdowns < end)]
                if len(inside) > 0:
                    last_touchdowns[side] = int(inside[-1])

            side, touchdown = pick_side(last_touchdowns, latest=True)
            last_foot[side] += 1
            if touchdown is None:
                no_touchdown += 1
            else:
                delays.append((touchdown - start) * DT)

            # 2) 안정 구간: 발 떼기 횟수, 두 발 지지 비율, 몸통 잔류 수평 속도
            settled_start = start + settle_steps
            if settled_start < end:
                liftoff_count = 0
                for liftoffs, _ in foot_events.values():
                    liftoff_count += int(((liftoffs >= settled_start) & (liftoffs < end)).sum())
                settled_liftoffs.append(liftoff_count)

                both = contacts["L"][settled_start:end] & contacts["R"][settled_start:end]
                settled_both.append(both.mean() * 100)
                speed_piece = base_speed[episode_start + settled_start:episode_start + end]
                settled_speed.append(speed_piece.mean())
            else:
                # 정지가 STAND_SETTLE_S보다 짧아 안정 구간이 없다.
                short_stops += 1

            # 3) 다시 걷기 시작할 때 먼저 뗀 발. 다음 정지 시작(또는 에피소드 끝) 전까지만 찾는다.
            later_stops = [s for s in stand_starts if s > end]
            walk_end = later_stops[0] if later_stops else length
            first_liftoffs = {}
            for side_name, (liftoffs, _) in foot_events.items():
                after = liftoffs[(liftoffs >= end) & (liftoffs < walk_end)]
                if len(after) > 0:
                    first_liftoffs[side_name] = int(after[0])

            first_side, _ = pick_side(first_liftoffs, latest=False)
            first_foot[first_side] += 1

    stop_count = sum(last_foot.values())

    # 분석한 정지 전부에서 관측된 값만 판정에 쓴다. 일부 정지에서 관측할 수 없으면
    # 나머지 평균만으로 통과시키지 않고 측정 불가(None)로 둔다. 유효 수·제외 수는 따로 남긴다.
    def complete_mean(values: list[float]) -> float | None:
        if stop_count == 0 or len(values) < stop_count:
            return None
        return mean_or_nan(values)

    return {
        "failures": failure_gate_value(events),
        "time_outs": None if events["time_outs"] is None else float(events["time_outs"]),
        "stops": float(stop_count),
        "cut_stops": float(cut_stops),
        "delay_valid_stops": float(len(delays)),
        "no_touchdown_stops": float(no_touchdown),
        "settled_valid_stops": float(len(settled_both)),
        "short_stops": float(short_stops),
        "last_touchdown_delay": complete_mean(delays),
        "settled_liftoffs": complete_mean(settled_liftoffs),
        "settled_both_pct": complete_mean(settled_both),
        "settled_base_speed": complete_mean(settled_speed),
        "last_foot_L": float(last_foot["L"]),
        "last_foot_R": float(last_foot["R"]),
        "last_foot_both": float(last_foot["both"]),
        "last_foot_none": float(last_foot["none"]),
        "first_foot_L": float(first_foot["L"]),
        "first_foot_R": float(first_foot["R"]),
        "first_foot_both": float(first_foot["both"]),
        "first_foot_none": float(first_foot["none"]),
    }


# 정지 기준 판정: (미달 항목, 측정 불가 항목)
def stand_gate_failures(metrics: dict[str, float | None]) -> tuple[list[str], list[str]]:
    return check_gates(metrics, STAND_GATES, STAND_MIN_GATES)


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


# 표 칸 하나의 글자다. 측정 불가(None)는 n/a로 쓴다.
def format_cell(value) -> str:
    if value is None:
        return f"{'n/a':>14}"
    return f"{value:14.4f}"


# 열 제목과 지표 행을 고정 폭 표로 출력한다.
def print_table(columns: list[tuple[str, dict]], keys: list[str]) -> None:
    header = "".join(f"{title:>14}" for title, _ in columns)
    print(f"{'지표':12}" + header)

    for key in keys:
        values = "".join(format_cell(metrics.get(key)) for _, metrics in columns)
        print(f"{key:12}" + values)


# 실행 폴더의 표준 기록 파일 (기록 이름, 경로) 목록이다.
def standard_records(folder: Path) -> list[tuple[str, Path]]:
    records = []
    for label, file_name in STRAIGHT_RECORDS + TURN_RECORDS + STAND_RECORDS:
        path = folder / file_name
        if path.is_file():
            records.append((label, path))
    return records


# 파일마다 형식, 행 수, 에피소드 종료 정보, 쓸 수 없는 이유를 출력한다.
def report_record_status(runs: dict[str, Path]) -> None:
    print("=== 기록 상태 (종료 정보와 파일 확인) ===")

    for name, folder in runs.items():
        for label, path in standard_records(folder):
            title = f"{name}@{label}"
            record, issue = read_record(path)
            if record is None:
                print(f"{title:22} 확인 불가: {issue}")
                continue

            events = record_events(record)
            rows = len(record["sim_time_s"])
            if events["ends"] is None:
                reason = events["issue"] or "종료 정보 없음"
                print(f"{title:22} {events['schema']}, {rows}행: {reason} → 실패 종료 측정 불가")
                continue

            terms = ", ".join(f"{key} {count}" for key, count in sorted(events["terms"].items()))
            notes = []
            if events["issue"]:
                notes.append(events["issue"])
            if events["unknown"]:
                notes.append("원인 미상 종료 있음")
            note = f" ({'; '.join(notes)} → 실패 0 보장 불가)" if notes else ""
            print(
                f"{title:22} {events['schema']}, {rows}행: 종료 {events['ends']}회 "
                f"(실패 {events['failures']}, 시간 초과 {events['time_outs']}, "
                f"원인 미상 {events['unknown']}){' [' + terms + ']' if terms else ''}{note}"
            )


# 직진 기록을 모두 읽어 (실행 이름, 기록 이름, 지표) 목록으로 돌려준다. 쓸 수 없는 파일은 뺀다.
def collect_straight_records(runs: dict[str, Path]) -> list[tuple[str, str, dict]]:
    straight = []
    for label, file_name in STRAIGHT_RECORDS:
        for name, folder in runs.items():
            path = folder / file_name
            if not path.is_file():
                continue

            record, _ = read_record(path)
            if record is None:
                continue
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
    print("\n=== 직진 기록 ===")
    print_table(columns, keys)

    # 회귀 기준 판정
    print(
        "\n=== 회귀 기준 (지지 시간 차이 ≤0.025 s, 접지 차이 ≤5%p, 걸음 간격 SD ≤0.025 s, "
        "발목 차이 ≤0.5, MAE ≤0.05, 실패 종료 0) ==="
    )
    for title, metrics in columns:
        print(f"{title:22} {verdict_text(*gate_failures(metrics))}")

    # 판정과 별도로, 기준 안에서 치우침이 커지는 신호를 알린다.
    baseline = next(iter(runs))
    print_early_warnings(straight, baseline)


# 회전 두 기록의 판정 항목을 {설명: 통과 여부(None=측정 불가)}로 만든다.
def turn_checks(left_turn: dict, right_turn: dict) -> dict[str, bool | None]:
    failure_values = [left_turn["failures"], right_turn["failures"]]
    if any(is_measured(value) and value > 0 for value in failure_values):
        no_failure = False
    elif all(is_measured(value) for value in failure_values):
        no_failure = True
    else:
        no_failure = None

    # 왼쪽 회전의 안쪽 발(왼발)과 오른쪽 회전의 안쪽 발(오른발)을 비교한다. 바깥쪽도 같다.
    inner = abs(left_turn["stance_L"] - right_turn["stance_R"])
    outer = abs(left_turn["stance_R"] - right_turn["stance_L"])
    tracking = [abs(m["wz"] - m["cmd_wz"]) for m in (left_turn, right_turn)]

    def within(value: float, limit: float) -> bool | None:
        return value <= limit if is_measured(value) else None

    worst_tracking = max(tracking) if all(is_measured(v) for v in tracking) else float("nan")

    return {
        "실패 종료 0": no_failure,
        f"회전 속도 오차 ≤{YAW_RATE_TOLERANCE} ({tracking[0]:.3f}/{tracking[1]:.3f})":
            within(worst_tracking, YAW_RATE_TOLERANCE),
        f"안쪽 발 거울 차이 ≤{MIRROR_TOLERANCE} ({inner:.3f} s)": within(inner, MIRROR_TOLERANCE),
        f"바깥쪽 발 거울 차이 ≤{MIRROR_TOLERANCE} ({outer:.3f} s)": within(outer, MIRROR_TOLERANCE),
    }


# 회전 리듬 참고 출력에 빌려 쓰는 직진 회귀 기준 항목이다(판정에는 쓰지 않는다).
TURN_RHYTHM_REFERENCE_KEYS = ("gap_pp", "step_sd")


# 회전 기록 하나의 리듬 참고 항목을 '이름 값/차용값 상태' 문자열 목록으로 만든다.
# 상태는 차용값 이하면 '이하', 넘으면 '차용값 초과', 값이 없거나 NaN이면 '측정 불가'다.
# 회전에서는 안쪽·바깥쪽 발 궤적이 달라 정상 회전도 차용값을 넘을 수 있으므로 절뚝임 판정이 아니다.
def turn_rhythm_reference(metrics: dict) -> list[str]:
    items = []
    for key in TURN_RHYTHM_REFERENCE_KEYS:
        value = metrics.get(key)
        limit = GATES[key]

        if not is_measured(value):
            items.append(f"{key} 측정 불가")
        elif value > limit:
            items.append(f"{key} {value:.3f}/{limit} 차용값 초과")
        else:
            items.append(f"{key} {value:.3f}/{limit} 이하")
    return items


# 회전 기록이 있는 실행마다 회전 속도 추종과 좌·우회전 거울 대칭을 출력한다.
def report_turns(runs: dict[str, Path]) -> None:
    for name, folder in runs.items():
        paths = [folder / file_name for _, file_name in TURN_RECORDS]
        if not all(path.is_file() for path in paths):
            continue

        left_record, left_issue = read_record(paths[0])
        right_record, right_issue = read_record(paths[1])
        print(f"\n=== 회전 기록: {name} ===")
        if left_record is None or right_record is None:
            print(f"  측정 불가  기록 확인 불가 ({left_issue or right_issue})")
            continue

        left_turn = gait_metrics(left_record)
        right_turn = gait_metrics(right_record)
        print_table([("turn L", left_turn), ("turn R", right_turn)], list(left_turn))

        for check, passed in turn_checks(left_turn, right_turn).items():
            print(f"  {status_text(passed)}  {check}")

        # 회전 거울 차이도 기준의 80% 이상이면 조기 경보를 낸다.
        inner = abs(left_turn["stance_L"] - right_turn["stance_R"])
        outer = abs(left_turn["stance_R"] - right_turn["stance_L"])
        for side, value in (("안쪽", inner), ("바깥쪽", outer)):
            if is_measured(value) and NEAR_LIMIT_RATIO * MIRROR_TOLERANCE <= value <= MIRROR_TOLERANCE:
                print(f"  주의  {side} 발 거울 차이 기준 근접 ({value:.3f}/{MIRROR_TOLERANCE} s)")

        # 판정·경보와 별도인 탐색용 참고 출력이다. 위의 통과/미달 결과에는 영향이 없다.
        notice = "정상 회전도 초과할 수 있음, 절뚝임 판정 아님, 기존 판정 영향 없음"
        print(f"  -- 회전 리듬 참고: 직진 기준 차용 ({notice})")
        for label, metrics in (("turn L", left_turn), ("turn R", right_turn)):
            print(f"  참고  {label}: {', '.join(turn_rhythm_reference(metrics))}")


# 정지 기록이 있는 실행마다 정지 지표 표, 정지 기준 판정, 마지막 발·첫 발 좌우 횟수를 출력한다.
def report_stand(runs: dict[str, Path]) -> None:
    columns = []
    for label, file_name in STAND_RECORDS:
        for name, folder in runs.items():
            path = folder / file_name
            if not path.is_file():
                continue
            record, _ = read_record(path)
            if record is not None:
                columns.append((f"{name}@{label}", stand_metrics(record)))
    if not columns:
        return

    print("\n=== 정지 기록 (걷기 0.8 m/s 5초 → 정지 5초 반복) ===")
    print_table(columns, list(columns[0][1]))

    print(
        f"\n=== 정지 기준 (실패 종료 0, 마지막 착지 지연 ≤{STAND_GATES['last_touchdown_delay']} s, "
        f"안정 구간 발 떼기 ≤{STAND_GATES['settled_liftoffs']}회, "
        f"두 발 지지 ≥{STAND_GATES['settled_both_pct']}%, "
        f"몸통 잔류 수평 속도 ≤{STAND_GATES['settled_base_speed']} m/s) ==="
    )
    for title, metrics in columns:
        print(f"{title:22} {verdict_text(*stand_gate_failures(metrics))}")

    # 마지막으로 딛는 발과 다시 출발하는 첫 발이 한쪽으로 몰리는지 실행별로 합쳐 본다.
    print("\n=== 정지·출발 발 좌우 횟수 (실행별 합계, 동시 = 같은 행, 없음 = 사건 없음) ===")
    for name in runs:
        rows = [metrics for title, metrics in columns if title.startswith(f"{name}@")]
        if not rows:
            continue

        def total(key: str) -> int:
            return int(sum(m[key] for m in rows))

        print(
            f"{name:12} 마지막 착지 L {total('last_foot_L')} : R {total('last_foot_R')} "
            f"(동시 {total('last_foot_both')}, 없음 {total('last_foot_none')})   "
            f"출발 첫 발 L {total('first_foot_L')} : R {total('first_foot_R')} "
            f"(동시 {total('first_foot_both')}, 없음 {total('first_foot_none')})"
        )


def main() -> None:
    runs = parse_runs(sys.argv[1:])
    if not runs:
        raise SystemExit(__doc__)

    # 0) 기록 상태: 형식, 종료 정보, 쓸 수 없는 파일
    report_record_status(runs)

    # 1) 직진 기록: 지표 표, 회귀 기준 판정, 조기 경보
    report_straight(runs)

    # 2) 회전 기록: 회전 속도 추종과 좌·우회전 거울 대칭
    report_turns(runs)

    # 3) 정지 기록: 멈추는 과정, 서 있는 동안의 안정성, 정지·출발 발 좌우
    report_stand(runs)


if __name__ == "__main__":
    main()
