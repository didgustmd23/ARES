---
name: ares-gait-eval
description: ARES H1 보행 실험의 학습 완료 후 절차 — 학습 곡선 확인, 표준 보행 기록 명령 안내, compare_gait_records.py 비교, Phase 6 회귀 기준 판정, 실험 로그 작성, 채택 시 문서 갱신·커밋. 사용자가 "학습 완료", "기록 완료", "채택", "기각", 실험 비교·판정을 말할 때 사용한다.
---

# ARES 실험 기록·비교·판정

ARES 실험 흐름의 후반부다: **학습 완료 → 학습 곡선 → 기록 → 비교·판정 → 재생 → 채택/기각 → 문서 → 커밋**.
사용자는 초보자다. 존댓말로, 한 단계씩, 숫자의 의미를 설명한다. 학습·기록·재생 명령은 사용자가 실행한다.

## 0. 실험 단위 원칙
- 한 실험은 설정 **한 가지**만 바꾼다. 대조군은 "같은 시작 모델 + 기존 설정으로 같은 횟수 이어 학습"이다.
- 이어 학습 실험은 **학습 seed 42·43 두 번** 돌린다(v42에서 seed 하나만 기준 미달이 나온 적이 있다). 대조군은 seed 42 하나로 충분하다.
- 비교는 항상 PhysX(`physics=isaacsim_physx`) 기록으로 한다.

## 1. 학습 완료 → 학습 곡선
- 실행 폴더: `logs/rsl_rl/ARES_h1_walk/<날짜>_<run_name>/`. 마지막 `model_*.pt` 번호를 확인한다.
- TensorBoard 이벤트에서 마지막 100회 평균을 본다: `Train/mean_reward`, `Metrics/base_velocity/error_vel_xy`·`error_vel_yaw`, `Episode_Termination/base_contact`, `Episode_Reward/stance_time_balance`·`straight_foot_contact_balance`·`reference_leg_pose`·`ankle_action_l2`·`action_rate_l2`.
  - 읽기: `from tensorboard.backend.event_processing.event_accumulator import EventAccumulator` (Isaac Sim Python).
- 학습 곡선은 참고용이다. 대칭 판단은 기록으로 한다(설정마다 보상 목표가 달라 직접 비교가 안 되는 경우가 있다).

## 2. 기록 명령 안내
`scripts/record_gait_suite.ps1`을 안내한다 (C:\ARES에서 실행).

```powershell
.\scripts\record_gait_suite.ps1 -Task <Task> -RunDir <실행 폴더 이름> [-Turn]
```

- 직진 4종: 0.8 m/s 기록 seed 42·43, 0.6 m/s, 1.0 m/s (회전 0).
- `-Turn`: 0.8 m/s에서 회전 +0.3(왼쪽)·−0.3(오른쪽) rad/s 기록 2종 추가. 회전을 학습한 모델(v43 이후)과 그 대조군에 쓴다.
- `-Task`는 **그 모델을 학습한 Task**를 쓴다(위상·리듬 규칙이 Task 설정에 있다).
- 실행 폴더 여러 개면 한 줄씩 차례로 안내한다. 기록 1개당 1000스텝(20초 분량).
- 주의: 사용자가 여러 줄 명령을 붙여 넣다 첫 줄(변수 선언)이 빠진 적이 있다. 변수 없이 한 블록으로 끝나는 명령을 준다.

## 3. 비교·판정
```powershell
C:\isaacsim\python.bat scripts\compare_gait_records.py <이름>=<실행 폴더> <이름>=<실행 폴더> ...
```
- 직진 표 + 기록별 회귀 기준 판정, 회전 기록이 있으면 회전 추종·거울 대칭 판정을 출력한다.
- **첫 번째 인자를 현재 기준선으로 둔다.** 조기 경보가 첫 번째 실행을 기준으로 계산된다.
- **조기 경보(판정과 별개):** 직진 4종 평균 지지 시간 차이가 기준선보다 +0.01 s 이상 커지거나, 지지 시간 차이·접지 차이·걸음 간격 SD·회전 거울 차이가 기준의 80% 이상이면 "주의"를 출력한다. 회귀 기준을 통과해도 주의가 뜨면 채택 전에 사용자에게 알리고, 재생에서 절뚝임을 특히 확인한다. (v49 s43: 기준 통과였지만 평균 0.010 → 0.021 s로 경보.)
- **Phase 6 회귀 기준(하나라도 넘으면 기각):** 좌우 지지 시간 차이 ≤ 0.025 s, 좌우 접지 차이 ≤ 5%p, 걸음 간격 표준편차 ≤ 0.025 s, 발목 action 평균 좌우 차이 ≤ 0.5, 전진 MAE ≤ 0.05 m/s, 넘어짐 0.
- **회전 기준:** 회전 속도 평균 오차 ≤ 0.05 rad/s, 좌·우회전 거울 대칭(왼쪽 회전의 안쪽 발 = 오른쪽 회전의 안쪽 발, 바깥쪽도 같음) 지지 시간 차이 ≤ 0.025 s.
- 리듬 목표(v42 이후, k = (속도/0.8)^0.5): 보폭 주기 0.72 / 0.62 / 0.55 s (0.6 / 0.8 / 1.0 m/s), 지지 시간 합 목표 0.69 / 0.60 / 0.54 s(실제는 약 0.03~0.04 s 길게 나오는 것이 기존 수준).
- 해석할 때 볼 것:
  - 지지 시간 좌/우 값의 **방향이 기록마다 일정한지**(일정하면 모델 습관, 들쭉날쭉하면 기록 잡음).
  - 대조군과 비교해 변화가 설정 때문인지 학습량 때문인지.
  - seed 두 개가 갈리면 설정 문제로 단정하지 않는다.
- `phase_match` 지표는 쓰지 않는다(옛 접촉표 `h1_contact_phase_50hz_symmetric.npz`가 걷기와 맞지 않음).

## 4. 실험 로그
`PROJECT_EXPERIMENT_LOG.md` 끝에 추가한다(.md는 Claude가 직접 편집). 형식:
- `# vNN 결과 (날짜)` — 학습 경로·모델, 기록 조건, 지표 표(기준 열 포함), 해석(불릿), 판정.
- 판정 문구: "회귀 기준 통과. 재생 확인 후 채택 여부를 결정한다" / "회귀 기준 미달로 채택 보류(또는 기각)".
- 재생 후 최종 판정 줄을 덧붙인다.

## 5. 재생 안내
```powershell
C:\isaacsim\python.bat -u .\scripts\play_h1_ares.py `
  --rl_library rsl_rl --task <Task> --checkpoint <모델.pt> `
  --num_envs 1 --device cuda:0 --visualizer kit --max_visible_envs 1 --real-time `
  physics=isaacsim_physx
```
- 카메라는 세계 (7.5, 7.5, 7.5)에 고정이다. 시작 방향이 고정된 Task(v41 이후)는 화면에서 왼쪽 앞으로 걷는 것처럼 보인다.
- 0.03 s 수준의 지지 시간 차이는 영상으로 잘 안 보인다고 미리 말한다.

## 6. 채택 시
1. `PROJECT_HANDOFF.md` 맨 위(장기 계획 섹션 다음)에 `# 날짜 vNN 채택 — 가장 최신 기준` 섹션 추가: 기준선 경로, Task, 바꾼 설정, 지표, 주의, 다음 단계. 이전 섹션 제목은 "— vNN의 출발점"으로 바꾼다.
2. `README.md` 현재 상태 표(기준 모델·Task·보행 범위·주요 지표·이전 기준·남은 문제)와 Phase 표 진행 상황.
3. 테스트: `C:\isaacsim\python.bat -m unittest tests.test_h1_config_isolation`
4. 커밋: 작성자 YHS <didgustmd23@naver.com>. **Co-Authored-By 등 Claude·Anthropic 흔적을 넣지 않는다.** push는 요청이 있을 때만. `logs/`, `*.npz`, `*.amc`, `*.asf`는 git 제외 대상이다.
