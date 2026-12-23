"""보행 기록기 종료 정보와 비교 도구의 CPU 전용 합성 테스트.

시뮬레이터·Isaac Lab을 import하지 않는다.
실행: C:\\isaacsim\\python.bat -m unittest discover -s tests -p test_gait_recording.py -v
"""

import ast
import csv
import math
import sys
import tempfile
import unittest
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import torch


# scripts 폴더의 순수 모듈을 import할 수 있게 경로를 더한다.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import compare_gait_records as compare  # noqa: E402
import gait_recording_utils as utils  # noqa: E402


# ---- 합성 기록 ----

# 30행 주기로 좌우가 번갈아 18행씩 땅에 닿는 대칭 보행 접촉이다.
def walking_contacts(length: int) -> tuple[np.ndarray, np.ndarray]:
    rows = np.arange(length)
    left = (rows % 30) < 18
    right = ((rows + 15) % 30) < 18
    return left.astype(float), right.astype(float)


# 비교 도구가 읽는 열을 가진 합성 기록을 만든다. events가 False면 구형 기록(종료 정보 없음)이다.
def make_record(length: int = 1000, events: bool = True, speed: float = 0.8) -> dict[str, np.ndarray]:
    left, right = walking_contacts(length)
    record = {
        "step": np.arange(length, dtype=float),
        "sim_time_s": np.arange(length) * compare.DT,
        "command_lin_vel_x": np.full(length, speed),
        "command_lin_vel_y": np.zeros(length),
        "command_ang_vel_z": np.zeros(length),
        "base_lin_vel_x": np.full(length, speed),
        "base_lin_vel_y": np.zeros(length),
        "base_ang_vel_x": np.zeros(length),
        "base_ang_vel_z": np.zeros(length),
        "action_left_ankle": np.zeros(length),
        "action_right_ankle": np.zeros(length),
        "contact_left_ankle_link": left,
        "contact_right_ankle_link": right,
    }
    if events:
        record["record_schema"] = np.full(length, 2.0)
        record["episode_done"] = np.zeros(length)
        record["episode_terminated"] = np.zeros(length)
        record["episode_time_out"] = np.zeros(length)
        # 길이 제한 없는 문자열 배열(object)이어야 긴 종료 항목 이름이 잘리지 않는다.
        record["episode_end_terms"] = np.array([""] * length, dtype=object)
    return record


# 행 row의 transition에 종료를 표시한다.
def mark_end(record: dict, row: int, terminated: int, time_out: int, terms: str) -> None:
    record["episode_done"][row] = 1
    record["episode_terminated"][row] = terminated
    record["episode_time_out"][row] = time_out
    record["episode_end_terms"][row] = terms


# 합성 기록을 CSV로 쓴다.
def write_csv(path: Path, record: dict) -> None:
    keys = list(record)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(keys)
        for index in range(len(record[keys[0]])):
            writer.writerow([record[key][index] for key in keys])


# ---- 기록기 보조 함수 ----

# Isaac Lab ProxyArray처럼 .torch로 텐서를 꺼내는 가짜 객체
class FakeProxy:
    def __init__(self, tensor):
        self.torch = tensor


# 종료 관리자처럼 active_terms와 get_term을 가진 가짜 객체
class FakeTerminationManager:
    def __init__(self, fired: dict[str, bool]):
        self._fired = fired
        self.active_terms = list(fired)

    def get_term(self, name):
        return torch.tensor([self._fired[name]])


class TransitionEndFlagsTest(unittest.TestCase):
    def test_no_end_is_all_zero(self):
        flags = utils.transition_end_flags(
            torch.tensor([0]),
            torch.tensor([False]),
            torch.tensor([False]),
            [],
        )
        self.assertEqual(
            flags,
            {"episode_done": 0, "episode_terminated": 0, "episode_time_out": 0, "episode_end_terms": ""},
        )

    def test_failure(self):
        flags = utils.transition_end_flags(1, True, False, ["base_contact"])
        self.assertEqual(flags["episode_done"], 1)
        self.assertEqual(flags["episode_terminated"], 1)
        self.assertEqual(flags["episode_time_out"], 0)
        self.assertEqual(flags["episode_end_terms"], "base_contact")

    def test_time_out(self):
        flags = utils.transition_end_flags(1, False, True, ["time_out"])
        self.assertEqual((flags["episode_terminated"], flags["episode_time_out"]), (0, 1))

    # 두 조건이 같은 transition에서 켜져도 종료는 한 번이다.
    def test_both_conditions_one_event(self):
        flags = utils.transition_end_flags(1, True, True, ["time_out", "base_contact"])
        self.assertEqual(flags["episode_done"], 1)
        self.assertEqual((flags["episode_terminated"], flags["episode_time_out"]), (1, 1))
        self.assertEqual(flags["episode_end_terms"], "time_out|base_contact")

    def test_unknown_cause(self):
        flags = utils.transition_end_flags(1, None, None, None)
        self.assertEqual((flags["episode_terminated"], flags["episode_time_out"]), (-1, -1))
        self.assertEqual(flags["episode_end_terms"], utils.UNKNOWN_TERMS)

    # 종료 항목이 하나도 켜지지 않은 종료(예: 수동 리셋)는 원인 미상 이름을 쓴다.
    def test_no_fired_terms_is_unknown_terms(self):
        flags = utils.transition_end_flags(1, True, False, [])
        self.assertEqual(flags["episode_end_terms"], utils.UNKNOWN_TERMS)

    def test_value_types(self):
        for done in (True, 1, np.array([1]), torch.tensor([1]), FakeProxy(torch.tensor([True]))):
            self.assertEqual(utils.transition_end_flags(done, True, False, ["x"])["episode_done"], 1)
        self.assertTrue(utils.first_env_flag(torch.tensor(True)))
        self.assertIsNone(utils.first_env_flag(None))
        with self.assertRaises(ValueError):
            utils.transition_end_flags(None)

    def test_fired_termination_terms(self):
        manager = FakeTerminationManager({"time_out": False, "base_contact": True})
        self.assertEqual(utils.fired_termination_terms(manager), ["base_contact"])
        self.assertIsNone(utils.fired_termination_terms(None))


class RecordEveryTest(unittest.TestCase):
    def test_only_one_allowed(self):
        utils.validate_record_every(1)
        for value in (2, 0, -1):
            with self.assertRaises(ValueError):
                utils.validate_record_every(value)

    # 기록기 main이 시뮬레이션 시작·출력 파일 열기 전에 간격을 검사하는지 소스 순서로 확인한다.
    def test_recorder_checks_before_launch(self):
        source = (SCRIPTS_DIR / "record_h1_gait.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        main = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main")
        main_source = ast.get_source_segment(source, main)

        validate_at = main_source.index("validate_record_every(args.record_every)")
        self.assertLess(validate_at, main_source.index("launch_simulation("))
        self.assertLess(validate_at, main_source.index("output_path.open("))
        self.assertNotIn("merge_episode_flags", source)


# ---- 정지 일정과 명령·관측 동기화 ----

# 속도 명령 항목 흉내: 정지 환경은 후처리에서 0이 된다.
class FakeCommandTerm:
    def __init__(self):
        self.vel_command_b = np.array([[0.8, 0.0, 0.1]])
        self.is_standing_env = np.array([False])
        self.update_calls = 0

    def _update_command(self):
        self.update_calls += 1
        if self.is_standing_env[0]:
            self.vel_command_b[0, :] = 0.0


# 관측 관리자 흉내: 관측은 계산 시점의 명령 복사본이다. 이력 갱신 요청과 호출 수를 기록한다.
class FakeObservationManager:
    def __init__(self, term):
        self.term = term
        self.history_requests = []

    def compute(self, update_history=False):
        self.history_requests.append(update_history)
        return {"policy": self.term.vel_command_b.copy()}


class FakeEnv:
    def __init__(self, term):
        self.observation_manager = FakeObservationManager(term)
        self.obs_buf = self.observation_manager.compute(update_history=True)

    def get_observations(self):
        return self.obs_buf


class StandCycleTest(unittest.TestCase):
    def test_schedule(self):
        cycle = (5.0, 5.0)
        self.assertFalse(utils.stand_cycle_is_standing(0, 0.02, cycle))
        self.assertFalse(utils.stand_cycle_is_standing(249, 0.02, cycle))
        self.assertTrue(utils.stand_cycle_is_standing(250, 0.02, cycle))
        self.assertFalse(utils.stand_cycle_is_standing(500, 0.02, cycle))

    # 기존 방식(명령만 바꾸고 관측은 그대로)은 정책이 이전 명령을 본다. 새 방식은 같은 명령을 본다.
    def test_command_observation_sync(self):
        term = FakeCommandTerm()
        env = FakeEnv(term)

        # 기존 방식 재현: 명령을 정지로 바꿔도 관측은 걷기 명령이다(1스텝 지연).
        utils.apply_stand_cycle(term, standing=True, walk_command=(0.8, 0.0))
        stale = env.get_observations()["policy"]
        self.assertFalse(np.allclose(stale, term.vel_command_b))

        # 새 방식: 관측을 다시 계산하면 정책 관측과 CSV 명령이 같다. 이력은 갱신하지 않는다.
        fresh = utils.recompute_policy_observations(env, env)["policy"]
        np.testing.assert_allclose(fresh, term.vel_command_b)
        np.testing.assert_allclose(fresh, 0.0)
        self.assertEqual(env.observation_manager.history_requests[-1], False)

        # 걷기로 돌아오면 전진 속도를 다시 넣고 후처리를 부른다.
        utils.apply_stand_cycle(term, standing=False, walk_command=(0.8, 0.0))
        self.assertEqual(term.vel_command_b[0, 0], 0.8)
        self.assertEqual(term.update_calls, 2)

    def test_observation_recompute_issues(self):
        clean = {"policy": {"enable_corruption": False, "a": {"func": "f", "noise": {"n": 1}}}}
        self.assertEqual(utils.observation_recompute_issues(clean), [])

        noisy = {"policy": {"enable_corruption": True, "a": {"func": "f", "noise": {"n": 1}}}}
        history = {"policy": {"a": {"func": "f", "history_length": 3}}}
        delay = {"policy": {"a": {"func": "f", "delay_max_lag": 2}}}
        for cfg in (noisy, history, delay):
            self.assertEqual(len(utils.observation_recompute_issues(cfg)), 1)


# ---- 기록용 에피소드 길이 ----

STEP_DT = 0.02


class RecordEpisodeLengthTest(unittest.TestCase):
    # 학습 길이 20 s로 1000스텝을 기록하면 마지막 스텝에 시간 초과가 난다(v43 새 형식 기록에서 관찰한 1회와 같다).
    def test_time_out_schedule(self):
        self.assertEqual(utils.max_episode_steps(20.0, STEP_DT), 1000)
        self.assertTrue(utils.time_out_scheduled(20.0, STEP_DT, 1000))
        self.assertTrue(utils.time_out_scheduled(20.0, STEP_DT, 3000))
        self.assertTrue(utils.time_out_scheduled(60.0, STEP_DT, 3000))
        self.assertFalse(utils.time_out_scheduled(70.0, STEP_DT, 3000))

    def test_stand_record_gets_override(self):
        cfg = SimpleNamespace(episode_length_s=20.0)
        used = utils.apply_record_episode_length(cfg, 70.0, (5.0, 5.0), 3000, STEP_DT)
        self.assertEqual(used, 70.0)
        self.assertEqual(cfg.episode_length_s, 70.0)

    # 길이를 주지 않으면 일반 기록 조건을 바꾸지 않는다.
    def test_general_record_unchanged(self):
        cfg = SimpleNamespace(episode_length_s=20.0)
        self.assertEqual(utils.apply_record_episode_length(cfg, None, None, 1000, STEP_DT), 20.0)
        self.assertEqual(cfg.episode_length_s, 20.0)

    def test_rejected_cases(self):
        cases = (
            (70.0, None, 1000),        # 정지 일정 없이 길이만 줌
            (60.0, (5.0, 5.0), 3000),  # 기록 중 시간 초과 예정
            (0.0, (5.0, 5.0), 3000),   # 0 이하
        )
        for length, cycle, steps in cases:
            cfg = SimpleNamespace(episode_length_s=20.0)
            with self.assertRaises(ValueError):
                utils.apply_record_episode_length(cfg, length, cycle, steps, STEP_DT)
            self.assertEqual(cfg.episode_length_s, 20.0)

    # 실제 ARES 정지 환경 설정에서 바뀌는 것은 episode_length_s 하나이고 종료 조건은 그대로다.
    def test_real_config_only_length_changes(self):
        try:
            sys.path.insert(0, str(PROJECT_ROOT / "source"))
            from ares.tasks.h1_walk import experimental_env_cfg as experiments
        except Exception as error:  # Isaac Lab 설정을 import할 수 없는 환경이면 건너뛴다.
            self.skipTest(f"ARES 설정 import 불가: {error}")

        original = experiments.AresH1WalkStandEnvCfg()
        changed = experiments.AresH1WalkStandEnvCfg()
        step_dt = changed.sim.dt * changed.decimation
        utils.apply_record_episode_length(changed, 70.0, (5.0, 5.0), 3000, step_dt)

        self.assertEqual(original.episode_length_s, 20.0)
        self.assertEqual(changed.episode_length_s, 70.0)
        self.assertFalse(utils.time_out_scheduled(changed.episode_length_s, step_dt, 3000))

        # 종료 조건(time_out, base_contact)은 그대로 남는다.
        terminations = changed.terminations.to_dict()
        self.assertEqual(terminations, original.terminations.to_dict())
        self.assertIn("time_out", terminations)
        self.assertIn("base_contact", terminations)

        # episode_length_s 말고는 같은 설정이다.
        original_dict = original.to_dict()
        changed_dict = changed.to_dict()
        original_dict.pop("episode_length_s")
        changed_dict.pop("episode_length_s")
        self.assertEqual(original_dict, changed_dict)

        # 길이를 주지 않으면 설정 전체가 그대로다.
        untouched = experiments.AresH1WalkStandEnvCfg()
        utils.apply_record_episode_length(untouched, None, None, 1000, step_dt)
        self.assertEqual(untouched.to_dict(), original.to_dict())

    # 기록기는 시뮬레이션 시작 전에 길이를 적용하고, CSV에 실제 길이를 남긴다.
    def test_recorder_wiring(self):
        source = (SCRIPTS_DIR / "record_h1_gait.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        main = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main")
        main_source = ast.get_source_segment(source, main)
        self.assertLess(
            main_source.index("apply_record_episode_length("),
            main_source.index("launch_simulation("),
        )
        self.assertIn('"episode_length_s",', source)
        self.assertIn('row["episode_length_s"] = episode_length_s', source)

    # 표준 기록 묶음: 정지 기록에만 70 s를 주고 직진·회전 기록에는 주지 않는다.
    def test_suite_only_stand_records(self):
        suite = (SCRIPTS_DIR / "record_gait_suite.ps1").read_text(encoding="utf-8-sig")
        # 기록 명령의 인자 줄: 정지 기록은 --stand_cycle, 직진·회전 기록은 --seed $c[2]가 있는 줄이다.
        command_lines = []
        for line in suite.splitlines():
            if "--stand_cycle" in line or "--seed $c[2]" in line:
                command_lines.append(line)
        stand_lines = [line for line in command_lines if "--stand_cycle" in line]
        other_lines = [line for line in command_lines if "--stand_cycle" not in line]

        self.assertEqual(len(stand_lines), 1)
        self.assertIn("--episode_length_s 70", stand_lines[0])
        self.assertTrue(other_lines)
        self.assertEqual(suite.count("--episode_length_s"), 1)


# ---- 비교 도구: 종료 정보와 판정 ----

class CompareEventsTest(unittest.TestCase):
    # 구형 기록은 실패 0이나 통과가 아니다.
    def test_old_record_is_unmeasurable(self):
        metrics = compare.gait_metrics(make_record(events=False))
        self.assertIsNone(metrics["failures"])
        failures, unmeasurable = compare.gate_failures(metrics)
        self.assertEqual(failures, [])
        self.assertIn("failures", unmeasurable)
        self.assertNotEqual(compare.verdict_text(failures, unmeasurable), "통과")

    def test_clean_new_record_passes(self):
        metrics = compare.gait_metrics(make_record())
        self.assertEqual(metrics["failures"], 0.0)
        self.assertEqual(compare.verdict_text(*compare.gate_failures(metrics)), "통과")

    # 시간이 계속 늘어도 중간의 실패 종료를 센다(시간 역행에 기대지 않는다).
    def test_failure_with_monotonic_time(self):
        record = make_record()
        mark_end(record, 500, 1, 0, "base_contact")
        self.assertTrue(np.all(np.diff(record["sim_time_s"]) > 0))

        metrics = compare.gait_metrics(record)
        self.assertEqual(metrics["failures"], 1.0)
        self.assertIn("failures", compare.gate_failures(metrics)[0])

        events = compare.record_events(record)
        self.assertEqual(events["terms"], {"base_contact": 1})
        self.assertEqual(compare.episode_segments(record, events), [(0, 501), (501, 1000)])

    # 마지막 행 transition의 종료도 빠지지 않는다.
    def test_failure_on_last_row(self):
        record = make_record()
        mark_end(record, 999, 1, 0, "base_contact")
        self.assertEqual(compare.gait_metrics(record)["failures"], 1.0)

    def test_time_out_only_is_not_failure(self):
        record = make_record()
        mark_end(record, 600, 0, 1, "time_out")
        metrics = compare.gait_metrics(record)
        self.assertEqual(metrics["failures"], 0.0)
        self.assertEqual(metrics["time_outs"], 1.0)
        self.assertNotIn("failures", compare.gate_failures(metrics)[0])

    def test_both_flags(self):
        record = make_record()
        mark_end(record, 600, 1, 1, "time_out|base_contact")
        events = compare.record_events(record)
        self.assertEqual((events["ends"], events["failures"], events["time_outs"]), (1, 1, 1))

    # 원인 미상 종료만 있으면 실패 0을 보장하지 않는다. 확인된 실패가 함께 있으면 그 실패는 남긴다.
    def test_unknown_cause(self):
        record = make_record()
        mark_end(record, 600, -1, -1, "unknown")
        self.assertIsNone(compare.gait_metrics(record)["failures"])

        mark_end(record, 300, 1, 0, "base_contact")
        self.assertEqual(compare.gait_metrics(record)["failures"], 1.0)

    # 종료됐는데 두 원인이 모두 0이면 원인 미상이다.
    def test_end_without_cause_is_unknown(self):
        record = make_record()
        mark_end(record, 600, 0, 0, "")
        self.assertFalse(compare.record_events(record)["known"])


# 종료 정보 열이 손상된 기록은 통과시키지 않는다(리뷰 재현 사례).
class CompareDamagedEventsTest(unittest.TestCase):
    def assert_not_pass(self, record):
        events = compare.record_events(record)
        self.assertFalse(events["known"])
        metrics = compare.gait_metrics(record)
        self.assertNotEqual(compare.verdict_text(*compare.gate_failures(metrics)), "통과")
        return events

    def test_done_nan(self):
        record = make_record()
        record["episode_done"][300] = np.nan
        events = self.assert_not_pass(record)
        self.assertEqual(events["invalid_rows"], 1)

    def test_cause_nan_on_end(self):
        record = make_record()
        record["episode_done"][300] = 1
        record["episode_terminated"][300] = np.nan
        self.assert_not_pass(record)

    def test_cause_without_end(self):
        record = make_record()
        record["episode_terminated"][300] = 1
        self.assert_not_pass(record)

    def test_out_of_range(self):
        record = make_record()
        record["episode_done"][300] = 2
        self.assert_not_pass(record)

    def test_schema_values(self):
        for bad in (np.nan, 3.0):
            record = make_record()
            record["record_schema"][:] = bad
            self.assertEqual(self.assert_not_pass(record)["schema"], "손상")

        record = make_record()
        record["record_schema"][500:] = 3.0
        self.assertIn("행마다 다름", self.assert_not_pass(record)["issue"])

    # 일부 열만 있으면 구형이 아니라 손상 기록이다.
    def test_partial_columns(self):
        record = make_record()
        del record["episode_time_out"]
        events = self.assert_not_pass(record)
        self.assertEqual(events["schema"], "손상")
        self.assertIn("episode_time_out", events["issue"])

        legacy = compare.record_events(make_record(events=False))
        self.assertEqual(legacy["schema"], "구형")
        self.assertIsNone(legacy["issue"])

    # 손상 행이 있어도 온전한 행의 확인된 실패는 숨기지 않는다.
    def test_confirmed_failure_kept(self):
        record = make_record()
        record["episode_done"][300] = np.nan
        mark_end(record, 600, 1, 0, "base_contact")
        metrics = compare.gait_metrics(record)
        self.assertEqual(metrics["failures"], 1.0)
        self.assertIn("failures", compare.gate_failures(metrics)[0])


class CompareBoundaryTest(unittest.TestCase):
    # 경계 앞뒤가 모두 접촉이어도 두 에피소드를 한 지지로 잇지 않는다.
    def test_stance_not_joined_across_boundary(self):
        record = make_record()
        record["contact_left_ankle_link"][450:560] = 1.0
        mark_end(record, 499, 1, 0, "base_contact")

        events = compare.record_events(record)
        segments = compare.episode_segments(record, events)
        stats = [compare.window_contact_stats(record, segment) for segment in segments]
        longest = max(max(item["left_stance"], default=0.0) for item in stats)

        # 경계를 무시하면 110행(2.2 s) 지지가 생긴다. 구간을 나누면 경계 앞 지지는 끝나지 않아 빠진다.
        self.assertLess(longest, 110 * compare.DT)

    # 새 에피소드도 처음 SKIP_STEPS행을 통계에서 뺀다.
    def test_windows_skip_each_episode_start(self):
        record = make_record()
        mark_end(record, 499, 1, 0, "base_contact")
        events = compare.record_events(record)
        windows = compare.statistics_windows(compare.episode_segments(record, events))
        self.assertEqual(windows, [(200, 500), (700, 1000)])

    # 통계 구간이 비면 NaN이고, 판정은 측정 불가다(통과가 아니다).
    def test_empty_windows_are_unmeasurable(self):
        metrics = compare.gait_metrics(make_record(length=150))
        self.assertTrue(math.isnan(metrics["stance_diff"]))
        failures, unmeasurable = compare.gate_failures(metrics)
        self.assertIn("stance_diff", unmeasurable)
        self.assertNotEqual(compare.verdict_text(failures, unmeasurable), "통과")


class CompareFileTest(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.path = Path(self.folder.name) / "record.csv"

    def tearDown(self):
        self.folder.cleanup()

    def test_round_trip(self):
        record = make_record()
        mark_end(record, 500, 1, 0, "base_contact")
        write_csv(self.path, record)

        loaded, issue = compare.read_record(self.path)
        self.assertIsNone(issue)
        self.assertEqual(compare.record_events(loaded)["failures"], 1)
        self.assertEqual(loaded["episode_end_terms"][500], "base_contact")

    def test_empty_file(self):
        self.path.write_text("step,sim_time_s\n", encoding="utf-8")
        record, issue = compare.read_record(self.path)
        self.assertIsNone(record)
        self.assertIn("빈 기록", issue)

    def test_missing_column(self):
        record = make_record()
        del record["action_left_ankle"]
        write_csv(self.path, record)
        self.assertIn("필수 열 없음", compare.read_record(self.path)[1])

    def test_nan_value(self):
        record = make_record()
        record["base_lin_vel_x"][10] = np.nan
        write_csv(self.path, record)
        self.assertIn("NaN", compare.read_record(self.path)[1])

    # 2스텝 간격 구형 기록을 DT = 0.02로 잘못 계산하지 않는다.
    def test_cadence(self):
        record = make_record(events=False)
        record["step"] = np.arange(1000) * 2.0
        record["sim_time_s"] = np.arange(1000) * 2 * compare.DT
        write_csv(self.path, record)
        record_read, issue = compare.read_record(self.path)
        self.assertIsNone(record_read)
        self.assertIn("step 간격", issue)


# ---- 비교 도구: 회전 리듬 참고 출력 ----

class TurnRhythmReferenceTest(unittest.TestCase):
    # 차용값 아래·같음은 '이하', 넘으면 '차용값 초과'다(접지 차이·걸음 간격 SD 각각).
    def test_below_equal_above(self):
        gap_limit = compare.GATES["gap_pp"]
        sd_limit = compare.GATES["step_sd"]
        cases = (
            (gap_limit - 1.0, sd_limit - 0.005, ("이하", "이하")),
            (gap_limit, sd_limit, ("이하", "이하")),
            (gap_limit + 1.0, sd_limit + 0.005, ("차용값 초과", "차용값 초과")),
            (gap_limit + 1.0, sd_limit - 0.005, ("차용값 초과", "이하")),
        )
        for gap, sd, expected in cases:
            items = compare.turn_rhythm_reference({"gap_pp": gap, "step_sd": sd})
            self.assertEqual(len(items), 2)
            for item, word in zip(items, expected):
                self.assertTrue(item.endswith(word), item)

    # 값이 없거나 NaN이면 초과·이하가 아니라 측정 불가다.
    def test_missing_is_unmeasurable(self):
        for metrics in ({"gap_pp": float("nan"), "step_sd": 0.01}, {"step_sd": None}):
            items = compare.turn_rhythm_reference(metrics)
            self.assertEqual(items[0], "gap_pp 측정 불가")
            self.assertNotIn("초과", items[0])
            self.assertNotIn("이하", items[0])

    # 차용값을 넘는 거울 대칭 회전(정상 예시)에서도 기존 회전 판정은 그대로 통과다.
    def test_turn_checks_unchanged_when_reference_exceeded(self):
        left_turn = {
            "failures": 0.0, "cmd_wz": 0.3, "wz": 0.31,
            "stance_L": 0.30, "stance_R": 0.34, "gap_pp": 7.0, "step_sd": 0.03,
        }
        right_turn = {
            "failures": 0.0, "cmd_wz": -0.3, "wz": -0.31,
            "stance_L": 0.34, "stance_R": 0.30, "gap_pp": 7.0, "step_sd": 0.03,
        }
        for metrics in (left_turn, right_turn):
            self.assertTrue(all("차용값 초과" in item for item in compare.turn_rhythm_reference(metrics)))
        self.assertTrue(all(compare.turn_checks(left_turn, right_turn).values()))


# ---- 비교 도구: 정지 분석 ----

# 걷기·정지 반복 합성 기록이다. stand_rows 목록의 (시작, 끝) 구간이 정지 명령이다.
# 정지 구간은 두 발 모두 접촉, 몸통 속도 0으로 둔다.
def make_stand_record(length: int, stand_rows: list[tuple[int, int]], events: bool = True) -> dict:
    record = make_record(length=length, events=events)
    for start, end in stand_rows:
        record["command_lin_vel_x"][start:end] = 0.0
        record["base_lin_vel_x"][start:end] = 0.0
        record["contact_left_ankle_link"][start:end] = 1.0
        record["contact_right_ankle_link"][start:end] = 1.0
    return record


class StandMetricsTest(unittest.TestCase):
    def test_basic_stop(self):
        metrics = compare.stand_metrics(make_stand_record(600, [(250, 500)]))
        self.assertEqual(metrics["stops"], 1.0)
        self.assertEqual(metrics["settled_liftoffs"], 0.0)
        self.assertEqual(metrics["settled_both_pct"], 100.0)
        self.assertEqual(metrics["failures"], 0.0)
        self.assertEqual(compare.verdict_text(*compare.stand_gate_failures(metrics)), "통과")

    def test_old_record_stand_unmeasurable(self):
        metrics = compare.stand_metrics(make_stand_record(600, [(250, 500)], events=False))
        self.assertIn("failures", compare.stand_gate_failures(metrics)[1])

    # 양발이 같은 행에 착지하면 동시로 센다(왼발로 몰지 않는다).
    def test_simultaneous_touchdown(self):
        record = make_stand_record(600, [(250, 500)])
        record["contact_left_ankle_link"][245:260] = 0.0
        record["contact_right_ankle_link"][245:260] = 0.0
        metrics = compare.stand_metrics(record)
        self.assertEqual(metrics["last_foot_both"], 1.0)
        self.assertEqual(metrics["last_foot_L"], 0.0)

    # 출발 첫 발이 같은 행이면 동시다.
    def test_simultaneous_first_liftoff(self):
        record = make_stand_record(600, [(250, 500)])
        record["contact_left_ankle_link"][500:520] = 0.0
        record["contact_right_ankle_link"][500:520] = 0.0
        record["contact_left_ankle_link"][520:] = 1.0
        record["contact_right_ankle_link"][520:] = 1.0
        metrics = compare.stand_metrics(record)
        self.assertEqual(metrics["first_foot_both"], 1.0)

    # 첫 발은 다음 정지 시작 전까지만 찾는다. 걷기 구간에 발 떼기가 없으면 '없음'이다.
    def test_first_liftoff_limited_to_walk_segment(self):
        record = make_stand_record(1200, [(250, 500), (600, 900)])
        record["contact_left_ankle_link"][500:600] = 1.0
        record["contact_right_ankle_link"][500:600] = 1.0
        metrics = compare.stand_metrics(record)
        self.assertEqual(metrics["first_foot_none"], 1.0)

    # 정지 구간에 착지가 없으면 지연을 0으로 쓰지 않는다(몸통이 계속 움직여도 '정지 0초'가 아니다).
    def test_no_touchdown_is_not_zero(self):
        record = make_stand_record(600, [(250, 500)])
        record["contact_left_ankle_link"][240:500] = 1.0
        record["contact_right_ankle_link"][240:500] = 1.0
        record["base_lin_vel_x"][250:500] = 0.3
        metrics = compare.stand_metrics(record)
        self.assertEqual(metrics["no_touchdown_stops"], 1.0)
        self.assertEqual(metrics["last_foot_none"], 1.0)
        self.assertIsNone(metrics["last_touchdown_delay"])
        failures, unmeasurable = compare.stand_gate_failures(metrics)
        self.assertIn("settled_base_speed", failures)
        self.assertIn("last_touchdown_delay", unmeasurable)

    # 정지 두 번 중 한 번만 착지가 없으면, 나머지 한 번의 평균으로 통과시키지 않는다.
    def test_mixed_no_touchdown_is_not_pass(self):
        record = make_stand_record(1200, [(250, 500), (750, 1000)])
        record["contact_left_ankle_link"][740:1000] = 1.0
        record["contact_right_ankle_link"][740:1000] = 1.0
        metrics = compare.stand_metrics(record)

        self.assertEqual(metrics["stops"], 2.0)
        self.assertEqual(metrics["delay_valid_stops"], 1.0)
        self.assertEqual(metrics["no_touchdown_stops"], 1.0)
        self.assertIsNone(metrics["last_touchdown_delay"])
        failures, unmeasurable = compare.stand_gate_failures(metrics)
        self.assertIn("last_touchdown_delay", unmeasurable)
        self.assertNotEqual(compare.verdict_text(failures, unmeasurable), "통과")

    # 안정 구간보다 짧은 정지가 섞이면 안정 구간 지표는 측정 불가다.
    def test_short_stop_is_not_pass(self):
        record = make_stand_record(1200, [(250, 500), (750, 800)])
        metrics = compare.stand_metrics(record)

        self.assertEqual(metrics["stops"], 2.0)
        self.assertEqual(metrics["short_stops"], 1.0)
        self.assertEqual(metrics["settled_valid_stops"], 1.0)
        unmeasurable = compare.stand_gate_failures(metrics)[1]
        for key in ("settled_liftoffs", "settled_both_pct", "settled_base_speed"):
            self.assertIn(key, unmeasurable)

    # 에피소드 경계에서 잘린 정지 구간은 뺀다.
    def test_stop_cut_by_episode_end_is_excluded(self):
        record = make_stand_record(1000, [(250, 500), (650, 850)])
        mark_end(record, 699, 1, 0, "base_contact")
        metrics = compare.stand_metrics(record)
        self.assertEqual(metrics["stops"], 1.0)
        # 경계가 정지 하나를 앞 에피소드 끝 조각과 새 에피소드 시작 조각으로 나눠, 제외 조각은 2개다.
        self.assertEqual(metrics["cut_stops"], 2.0)
        self.assertEqual(metrics["failures"], 1.0)

    # 정지 구간이 하나도 없으면 지표는 NaN이고 판정은 측정 불가다.
    def test_no_stops_is_unmeasurable(self):
        metrics = compare.stand_metrics(make_record(length=600))
        self.assertEqual(metrics["stops"], 0.0)
        self.assertIn("settled_both_pct", compare.stand_gate_failures(metrics)[1])


if __name__ == "__main__":
    unittest.main()
