ARES 프로젝트를 이어서 진행합니다.

- 작업 폴더: C:\ARES
- 문서: README.md, PROJECT_PLAN.md, PROJECT_STUDY.md를 먼저 참고
- 로봇/환경: Isaac Lab Unitree H1, PhysX, RSL-RL PPO
- 사용자 스타일: 초보자라 개념을 설명해 주고, 한 번에 한 단계만 진행.
  실행 위치가 바뀔 때만 Set-Location 명령을 제공.
  존댓말 사용.
- 작업 분담: Markdown(`.md`) 문서는 별도 지시가 없어도 직접 수정해 기록한다.
  소스 코드(`.py` 등)는 사용자가 직접 수정하며, 변경할 위치와 내용을 안내만 한다.

현재 채택 기준 정책:
C:\ARES\logs\rsl_rl\ARES_h1_walk\2026-10-01_21-58-00_push_0p6_v1_finetune_500iter\model_3992.pt

기준 정책 능력:
- 전진 0.2~0.6 m/s
- 좌우 이동 -0.1~0.1 m/s
- 회전 -0.4~0.4 rad/s
- 마찰 랜덤화와 ±0.6 m/s 속도 외란에 적응

현재 진행 중인 실험:
- flat_env_cfg.py에서 전진 속도를 0.2~0.8 m/s로 확장
- smoke test 통과
- speed_0p8_v1_finetune_500iter 학습 완료
- 최종 지표: error_vel_xy 0.1100, error_vel_yaw 0.1555,
  time_out 0.9985, base_contact 0.0015
- 아직 최종 model_*.pt 경로를 확인하고 재생·기록해야 함

다음 할 일:
1. speed_0p8 학습 체크포인트 경로 확인
2. 재생으로 동작 확인
3. PROJECT_STUDY.md에 안정적 평면 보행 v3 기록
# 2026-11-03 소급 정정 — 이 아래 내용보다 우선

- 세부 내용: `PROJECT_EXPERIMENT_LOG.md`의 "2026-11-03 소급 기록".
- **측정 주의:** 재생·기록 명령에는 반드시 `physics=isaacsim_physx`를 붙인다. 학습은 PhysX인데 Isaac Lab 기본값은 `newton_mjwarp`다.
- **진단 정정:** 아래의 "오른쪽 무릎 변동이 왼쪽의 2배"는 PhysX 로그에서 재현되지 않는다(v19 1.542 / 1.566 rad/s). PhysX에서 확인된 문제는 오른발 접지가 더 긴 비대칭이다(v19 좌/우 41.1% / 59.3%, 차이 18.1%p).
- **현재 기준선(2026-11-03 채택):** `logs/rsl_rl/ARES_h1_walk/2026-10-05_16-34-13_imitation_v34_stance_rhythm_finetune_500iter/model_13090.pt` (Task `ARES-H1-Walk-Stance-Rhythm-v0`, 접지 차이 seed 42/43 `9.6 / 7.3%p`). 아래 문서의 v19 기준선 설명은 이전 기준이다.
- **비교 절차:** 앞으로 고정 0.8 m/s 비교는 v34를 기준으로, `physics=isaacsim_physx`, seed 42·43으로 수행한다.
- **소스 검토 항목 상태:** 전역 참조 상태, 기준·실험 코드 분리, 오른쪽 무릎 인덱스, 기록 시점은 코드에 반영됐다. 순환 참조 속도는 `reference_velocity_mode`로 선택할 수 있으나 기준 설정은 `gradient`다.
- **PhysX 비교 완료:** 접지 차이 seed 42/43은 v19 `18.1 / 15.8%p`, v34 `9.6 / 7.3%p`다. 평균 16.9%p에서 8.4%p로 약 절반이 됐다.
- **재생 판정:** PhysX 재생에서 사용자가 절뚝임 감소를 확인했다. 발 교대 리듬과 떨림은 따로 평가를 받지 않았고 이상 보고도 없었다.
- **다음 할 일:**
  1. v34 설정이 아직 `experimental_env_cfg.py`("기각·보류된 실험")에 있으므로, 기준 설정으로 옮기거나 파일 설명을 바꾼다. 소스 수정은 사용자가 직접 한다.
  2. 남은 오른발 접지 비대칭을 다음 개선 대상으로 삼고, 한 번에 한 항목만 변경한다.
- **v37 대조군(2026-11-03):** v34 설정 그대로 500회 추가 학습. 지지 시간 차이 `0.046 → 0.054 s`로 추가 학습만으로도 나빠진다. v34 기반 실험은 v37과 비교한다.
- **v36 hip_roll 거울 대칭 참조(2026-11-03): 기각.** v37 대조군보다도 나빴다(지지 시간 차이 `0.062` 대 `0.054 s`). 정책은 hip roll 참조를 거의 따르지 않는다(상관 약 0). v34에서 시작하는 다음 실험부터는 "같은 설정 + 500회" 대조군과 비교한다.
- **장기 목표(2026-11-03 추가):** Cosmos 3 Edge를 H1의 상위 판단 에이전트로 올린다. 구조는 `Edge Reasoner → 명령 변환기 → ARES 보행 정책 → 안전 감독기 → H1`이다. 관절 제어는 ARES 정책이 맡는다. 현재 v34는 0.8 m/s 직진 전용이고, 기존 범용 범위도 전진 0.6~1.0 m/s라 정지 명령이 학습돼 있지 않다. 따라서 정지와 저속을 포함한 범용 보행 정책이 선행 조건이다. 실제 로봇 적용은 시뮬레이션 검증 후 Phase 6 안전 절차를 따른다.
- 실험 번호는 v27부터 문서와 학습 폴더가 다르다. 대응표는 실험 로그에 있고, 앞으로는 학습 폴더 번호를 쓴다.

# 2026-10-05 인수인계 업데이트 — 보행 개선 실험 현황

## 현재 기준선

- **유지할 기준 모델:** `logs/rsl_rl/ARES_h1_walk/2026-10-04_23-14-54_imitation_v19_right_knee_stability_finetune_500iter/model_12092.pt`
- **재생/기록에 사용할 Task:** `ARES-H1-Walk-Straight-Phase-Reference-Symmetric-v0`
- 기준 조건은 고정 직진 명령 `lin_vel_x=0.8`, `lin_vel_y=0.0`, `ang_vel_z=0.0`, seed 42, 1,000스텝이며, 처음 200스텝을 제외한 800스텝으로 로그를 비교한다.

## 핵심 진단 결과

- v19 기준선은 안정적으로 걷지만 오른쪽 무릎의 움직임이 왼쪽보다 과하다.
  - 오른쪽/왼쪽 무릎 속도 표준편차: `8.549 / 3.997 rad/s`
  - 오른쪽/왼쪽 무릎 action 표준편차: `0.927 / 0.535`
  - 고정 0.8 m/s 전진 속도 MAE: `0.908`, 양발 비접지: `34.1%`, 좌우 접지 차이: `4.0%p`.
- 즉, 현재 남은 절뚝임의 직접 관찰 대상은 **오른쪽 무릎의 과도한 제어 변동**이다. 참조 포즈 보상을 계속 추가하는 방식은 효과가 작았다.

## 모션 데이터·리타게팅 작업

- CMU subject 35 원본(ASF/AMC)에서 접지 후보를 분석했다.
  - 원본 접지 후보 비율은 좌/우 `35.5% / 23.2%`로 비대칭이었다.
  - 출력: `data/motions/cmu/subject_35/cmu_foot_contacts_120hz.npz`
- 대칭 접지 위상을 만들었다.
  - 57프레임, 50 Hz, 좌/우 접지 비율 `38.6% / 38.6%`
  - 출력: `data/motions/cmu/subject_35/h1_contact_phase_50hz_symmetric.npz`
- H1 USD에서 실제 좌/우 hip pitch, knee, ankle의 축·원점을 추출했다.
  - 각 허벅지·정강이 링크 길이: `0.400 m / 0.400 m`
  - 출력: `data/motions/cmu/subject_35/h1_leg_kinematics.json`
- 지지발 고정형 IK 참조를 생성했다.
  - 출력: `data/motions/cmu/subject_35/h1_targets_50hz_support_ik.npz`
  - 기하 검사 결과: 발 앞뒤 이동폭 좌/우 `0.456 m`, 지지 중 높이 표준편차 `0 m`, 반주기 대칭 RMSE `5.9 mm`.
  - 관련 스크립트: `inspect_h1_kinematics.py`, `retarget_cmu_h1_support_ik.py`, `inspect_h1_support_ik_reference.py`.

## 최근 실험 판정

| 실험 | 결과 | 판정 |
|---|---|---|
| v26 대칭 접지 위상 보상 | 영상 차이 미미, 접지·무릎 개선 없음 | 기각 |
| v27 Support-foot IK 참조 | 접지 차이는 줄었지만 전진 MAE `0.975`, 양발 비접지 `39.5%`로 악화 | 기각 |
| v28 오른쪽 무릎 action-rate `-0.01` | 오른쪽 무릎 action/속도 변동은 약 4%/3% 감소했지만 전진 MAE `0.968`로 악화 | 보류 |
| v29 오른쪽 무릎 action-rate `-0.005` | xy/yaw 오차 `0.1087/0.1538`, 전신 action-rate와 base-contact 종료도 악화 | 기각 |

`AresH1WalkSupportIkEnvCfg`, `AresH1WalkRightKneeSmoothEnvCfg` 및 해당 task 등록은 실험 재현용으로 남아 있다. 현재 기준선 재생·학습에는 사용하지 않는다. `AresH1WalkRightKneeSmoothEnvCfg`의 현재 action-rate 가중치는 `-0.005`다.

## 로그 도구

- 기록: `scripts/record_h1_gait.py`
- 요약: `scripts/summarize_h1_gait_log.py --input <CSV> --skip_steps 200`
- 요약기는 전진/횡/요속도, 접지 비율·양발 비접지, 무릎 위치·속도·action·참조 오차를 출력한다.
- v19 비교 로그:
  `logs/rsl_rl/ARES_h1_walk/2026-10-04_23-14-54_imitation_v19_right_knee_stability_finetune_500iter/gait_fixed_0p8_v19.csv`

## 다음 권장 작업

1. 먼저 `source/ares`와 `scripts` 전체 코드 리뷰를 수행한다. 특히 전역 `set_reference_motion()` 상태, 누적 보상 항목, 하드코딩된 `RIGHT_KNEE_ACTION_INDEX = 12`, 실험 Task 등록을 점검한다.
2. 리뷰 후 실험 코드와 기준선 코드를 분리하고, 기각된 보상이 기본 환경에 섞이지 않았는지 확인한다.
3. 다음 보행 개선 실험은 새 참조 포즈를 더 추가하기보다, 오른쪽 무릎 변동의 원인을 발 접촉·몸통/골반 움직임과 함께 계측한 뒤 하나의 항목만 변경한다.

## 작업 원칙

- 사용자가 학습·재생·스모크 명령을 직접 실행한다.
- 사용자가 소스 코드를 직접 수정한다. 새 소스 코드에는 바로 위에 한국어 주석을 둔다.
- Markdown 문서는 별도 지시 없이 Codex가 직접 갱신할 수 있다.
- 실험마다 `스모크 → 500회 미세조정 → 재생 → 고정 0.8 m/s 로그 → v19 비교 → 채택/기각` 순서를 유지한다.

## 소스 검토 결론 (2026-10-05)

다음 학습 실험을 시작하기 전에, 새 보상 항목을 더하기보다 아래 구조 문제를 우선 정리한다. 이번 검토에서는 소스 코드를 바꾸지 않았다.

1. `flat_env_cfg.py`의 `set_reference_motion()`은 모듈 전역 참조 배열과 GPU 캐시를 바꾼다. 한 Python 프로세스에서 서로 다른 Task를 만들면 마지막에 선택된 참조 모션이 다른 환경에도 섞일 수 있다. 참조 모션 경로·배열·캐시를 환경 설정별로 보유하고, 캐시는 `(참조 파일 경로, device)` 단위로 분리하는 것이 최우선이다.
2. 루프형 참조의 속도는 현재 `np.gradient()`로 계산된다. 첫/마지막 프레임에서 순환 경계가 아닌 한쪽 차분을 사용하므로, 반복 재생 시 속도 목표가 경계에서 불연속일 수 있다. `np.roll()`을 이용한 순환 중앙 차분으로 바꾸어야 한다.
3. 현재 기본 보상 집합은 v19까지 채택된 보상과 여러 실험용 클래스가 한 파일에 누적되어 있다. v19 채택 보상 집합을 이름 있는 기준 클래스/Task로 고정하고, 기각된 v26~v29 보상·Task는 별도 실험 파일 또는 명시적 실험 subclass로 분리한다.
4. 오른쪽 무릎 action-rate 실험은 action 배열의 `12`번 인덱스를 하드코딩한다. 현재 관절 순서에서는 맞지만 action 관절 순서가 바뀌면 조용히 다른 관절에 적용된다. action manager의 관절 이름에서 인덱스를 찾거나 실행 시 검증을 추가해야 한다.
5. `record_h1_gait.py`는 정책 action을 계산한 뒤 환경을 한 step 진행하고, 진행 후 상태와 진행 전 action을 한 행에 저장한다. 현재처럼 분포 통계에는 쓸 수 있지만 step별 원인 분석에는 시점이 한 칸 어긋난다. 상태를 step 전 기록하거나 action 열을 `previous_action`으로 명시해야 한다.

보조 검토 결과:

- 57프레임 보행 주기의 반주기 이동은 28.5프레임인데 현재 28프레임 정수 이동이다. 대칭 오차를 더 줄이려면 짝수 프레임으로 재표본화하거나 분수 프레임 보간을 사용한다.
- `h1_targets_50hz_support_ik.npz`는 기하학 검사에는 통과했지만 실제 정책 성능이 v19보다 나빠 기각됐다. 현 단계에서 재사용하지 않는다.
- 콘솔에서 한글 주석·문서가 깨져 보이는 것은 PowerShell 출력 인코딩 문제로 보이며, 실행된 Python 소스의 문법 오류는 아니다. 편집기에서 UTF-8로 유지한다.

## 환경 이슈

- 현재 Codex의 Windows 파일 읽기/명령 실행 도구는 `helper_unknown_error: setup refresh had errors`로 실행 전 실패한다. 프로젝트 또는 Isaac Sim 오류로 확인된 것은 아니다.
- `apply_patch`를 통한 Markdown 갱신은 가능하지만, 실제 소스 전체 리뷰는 파일 읽기 도구가 복구되거나 사용자가 PowerShell 출력/파일을 제공한 뒤에 진행한다.
