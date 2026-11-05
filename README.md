# Project ARES — H1 가상 보행 제어 프로젝트

## ARES란?

**ARES**는 **Adaptive Robotics for Embodied Simulation**의 약자입니다.

- **Adaptive**: 마찰, 질량, 외란 등 환경 변화에 적응하는 정책
- **Robotics**: 이족보행 휴머노이드 로봇 제어를 목표로 함
- **Embodied**: 센서·관절·물리 법칙을 가진 실제 로봇 형태의 에이전트
- **Simulation**: Isaac Sim과 Isaac Lab 기반의 물리 시뮬레이션 환경

**주제:** Isaac Sim 기반 Unitree H1 가상 보행 제어 및 사람형 보행 학습

시뮬레이션에서 학습한 강화학습 정책이 절뚝임 없이 사람처럼 걷도록 개발합니다. 장기적으로는 속도·회전 명령을 따르는 범용 보행, 상위 판단 에이전트 연결, 실제 H1 적용을 위한 sim-to-real 검증까지 확장합니다.

## 현재 상태 (2026-11-05)

| 항목 | 내용 |
|---|---|
| 기준 모델 | v52 s43 `logs/rsl_rl/ARES_h1_walk/2026-11-05_20-49-43_imitation_v52_phase_hold_seed43_1000iter/model_6494.pt` |
| 기준 Task | `ARES-H1-Walk-Stand-Phase-Hold-v0` (v43 + 정지 명령 20%, 서 있기 보상, 정지 중 참조 위상 멈춤) |
| 보행 범위 | 0.6~1.0 m/s 전진 + 최대 ±0.4 rad/s 회전, 정지 명령에서 두 발로 서기 |
| 주요 지표 | 직진 0.6 / 0.8 / 1.0 m/s에서 보폭 주기 0.72 / 0.62 / 0.55 s, 좌우 지지 시간 차이 0.018 s 이하. 회전 ±0.3 rad/s 추종 오차 0.017 이하, 좌·우회전 거울 대칭 0.019 s 이하. 정지: 마지막 착지 0.32 s, 두 발 지지 100%, 몸통 잔류 속도 0.006 m/s. 실패 종료 0 (PhysX, 형식 2 기록) |
| 채택 범위 | 이 체크포인트의 평가 기록에 한정. 같은 설정의 학습 seed 42는 직진 회귀 미달이라, 설정 자체의 재학습 안정성은 보장하지 않음 |
| 이전 기준 | v43 `2026-11-03_21-54-59_imitation_v43_turn_seed42_1000iter/model_5495.pt`(정지 미학습, 제자리걸음). v34·v40·v41·v42는 실험 로그 참고 |
| 남은 문제 | 전진 속도 MAE가 v43보다 약 22% 큼, 회전 거울 차이 증가(기준 안), 출발 첫 발 왼발 쏠림, 왼발 지지 시간 약간 김(알려진 한계), 몸통 좌우 흔들림 |

### 최근에 확인한 핵심 사실

1. **측정은 반드시 PhysX로.** 학습은 PhysX인데 Isaac Lab 기본 물리엔진은 Newton이다. `physics=isaacsim_physx` 없이 기록한 예전 로그는 학습과 다른 엔진의 결과일 가능성이 크다.
2. **참조 리듬 불일치.** 실제 보행 주기(0.62 s)가 참조 모션 주기(1.14 s)와 달라, 정책이 참조를 거의 따르지 않았다. 위상을 1.84배로 맞추자(v38) 참조 일치율이 54%에서 88%로 올랐다.
3. **오른쪽 발목 행동 편향.** 정책이 오른쪽 발목 목표각을 크게 벌려 토크를 거는 습관이 v9 무렵부터 이어져 왔다. 행동 제한·토크 감점이 없었고, 보상도 오른쪽 무릎 항목이 더 많았다.
4. **추가 미세조정의 한계.** v34에서 같은 설정으로 500회 더 학습해도(v37 대조군) 좌우 대칭이 나빠졌다.
5. **처음부터 다시 학습(v39)으로 해결.** 리듬 정렬, 좌우 대칭 보상, 발목 action 감점으로 1,500회 새로 학습하자 발목 편향이 사라지고 좌우 지지 시간이 거의 같아졌다. 같은 설정에서도 학습 seed에 따라 보폭이 달라졌다(seed 42 0.38 s, seed 43 0.46 s).
6. **깨끗한 출발점에서는 이어 학습이 효과적.** v39 seed 43을 같은 설정으로 1,500회 더 학습하자(v40) 보폭 주기가 참조 리듬(0.62 s)에 맞춰지고 참조 자세 오차가 크게 줄었다. v34 계열과 달리 대칭도 크게 나빠지지 않았다.

## 실행 환경

| 항목 | 구성 |
| --- | --- |
| 시뮬레이터 | Isaac Sim 6.1 standalone (`C:\isaacsim`) |
| 로봇 학습 프레임워크 | Isaac Lab 3.0 (`C:\IsaacLab`) |
| Python 실행기 | `C:\isaacsim\python.bat` (Conda 사용 안 함) |
| GPU | NVIDIA GeForce RTX 5080 (16 GB) |
| 학습 백엔드 | RSL-RL PPO, 4,096 병렬 환경 |
| 물리엔진 | PhysX (`physics=isaacsim_physx`) |
| 목표 로봇 | Unitree H1 휴머노이드 |
| 모션 데이터 | CMU Motion Capture subject 35 보행 |

## 핵심 제어 구조

```text
[장기 목표 1층] 카메라 → 상위 판단 에이전트(예: Cosmos 3 Edge, 0.5~1 Hz) → 목표 지점
                                                        ↓
[장기 목표 2층] 지역 경로 계획 + 깊이 카메라 장애물 회피 (10~30 Hz) → 속도 명령
                                                        ↓
가상 H1 센서값 (관절각, 관절속도, IMU, 속도 명령, 참조 위상)
        ↓
관측 구성 (정책 입력 79개)
        ↓
ARES 보행 정책 (50 Hz)
        ↓
안전 감독기 (관절 범위, 속도, 기울기, 비상 정지)  ← 아직 미구현
        ↓
PD 목표 관절 위치 → Isaac Sim PhysX의 H1
```

실제 H1 적용 단계에서는 가상 센서와 가상 모터 부분을 H1 SDK 입출력으로 교체하고, 정책과 안전 감독기는 최대한 유지한다. 상위 에이전트는 관절을 직접 제어하지 않는다.

Cosmos 3 Edge 같은 대형 모델은 판단에 1초 이상 걸릴 수 있다(공개 자료 기준 약 1.5 s). 그래서 목표 지점만 정하고, 즉각적인 장애물 반응은 2층, 균형은 보행 정책이 맡는다. 지연에 민감한 제어는 네트워크를 거치지 않는다. 처음에는 같은 PC에서 Windows(Isaac Sim)와 WSL2(Cosmos)를 localhost로 연결해 시험한다. 자세한 내용은 `PROJECT_HANDOFF.md`의 "장기 계획" 항목에 있다.

실제 H1에는 몸통 선속도를 직접 재는 센서가 없다. 따라서 정책 입력 중 이 값은 추정기로 대체하거나 빼고 재학습해야 한다.

## 단계별 목표

| 단계 | 내용 | 상태 |
|---|---|---|
| Phase 0 | Isaac Sim·Isaac Lab·GPU 기반 검증, Cartpole·H1 기본 학습 | 완료 |
| Phase 1 | ARES H1 환경 등록, Isaac Lab 원본 수정 없이 상속 | 완료 |
| Phase 2 | 센서·행동·안전 감독기 분리 (가상 제어 루프) | 미착수 |
| Phase 3 | 안정 보행 보상 설계 | 완료 (평지 안정 보행) |
| Phase 4 | 강건성: 마찰·속도 외란 무작위화, 4,096 환경 학습 | 일부 완료 |
| Phase 5 | 사람형 보행 모방 (CMU 참조 모션, 좌우 대칭) | 진행 중 |
| Phase 6 | 범용 보행 정책: 방향 유지 → 속도 범위 → 회전 → 정지 (단계마다 직진 회귀 검사) | 진행 중 (방향 유지 v41, 속도 범위 v42, 회전 v43, 정지 v52 완료) |
| Phase 7 | 상위 판단 에이전트 연결 (시뮬레이션 우선): 카메라 추가, 지연 측정, 장애물 회피·경로 계획(2층), Cosmos 연결(1층) | 미착수 |
| Phase 8 | 실제 H1 연계 준비 (몸통 선속도 추정기, 정책 내보내기, SDK 어댑터, 안전 절차) | 미착수 |

## 폴더 구조

```text
C:\ARES
├─ source/ares/tasks/h1_walk/
│  ├─ flat_env_cfg.py          # 기준 환경과 보상 (현재 기준 v39, 이전 기준 v19, 참조 위상 계산)
│  ├─ experimental_env_cfg.py  # 비교용 이전 기준 v34와 새 실험 환경
│  ├─ reference_motion.py      # 참조 모션 경로·로딩·캐시
│  └─ __init__.py              # Gym Task 등록
├─ scripts/                    # 학습·재생·기록·요약·리타게팅 스크립트
├─ tests/                      # 설정 분리 테스트
├─ data/motions/cmu/subject_35/  # CMU 원본과 H1 참조 모션 (NPZ는 Git 제외)
└─ logs/                       # 학습 결과 (Git 제외)
```

## 자주 쓰는 명령

모든 명령은 `C:\ARES`에서 실행한다. 학습·재생·기록 모두 `physics=isaacsim_physx`를 붙인다.

**Smoke test** (설정 변경 후 1회 확인, `SimulationContext cleared`까지 출력되면 통과)

```powershell
C:\isaacsim\python.bat -u .\scripts\train_h1_ares.py `
  --rl_library rsl_rl --task <Task> --checkpoint <시작_모델.pt> `
  --num_envs 4096 --max_iterations 1 --seed 42 --device cuda:0 `
  --logger tensorboard --experiment_name ARES_h1_walk `
  --run_name <실험이름>_smoke physics=isaacsim_physx
```

**미세조정 학습:** 위 명령에서 `--max_iterations 500`, `--run_name <실험이름>_finetune_500iter`로 바꾼다. 처음부터 학습할 때는 `--checkpoint`를 뺀다.

**재생 (GUI)**

```powershell
C:\isaacsim\python.bat -u .\scripts\play_h1_ares.py `
  --rl_library rsl_rl --task <Task> --checkpoint <모델.pt> `
  --num_envs 1 --device cuda:0 --visualizer kit --max_visible_envs 1 --real-time `
  physics=isaacsim_physx
```

**고정 0.8 m/s 보행 기록** (seed 42와 43 두 번)

```powershell
C:\isaacsim\python.bat .\scripts\record_h1_gait.py --task <Task> --checkpoint <모델.pt> `
  --seed 42 --fixed_lin_vel_x 0.8 --fixed_lin_vel_y 0.0 --fixed_ang_vel_z 0.0 `
  --output <모델_폴더>\gait_fixed_0p8_physx.csv physics=isaacsim_physx
```

**설정 분리 테스트**

```powershell
C:\isaacsim\python.bat -m unittest tests.test_h1_config_isolation
```

## 실험 절차

```text
설정 변경 → 테스트 → smoke → 500회 미세조정 → PhysX 고정 0.8 m/s 기록 (seed 42·43)
→ 기준선·대조군과 비교 → 재생 확인 → 채택/기각 → 문서 기록
```

판정 지표: 좌우 접지 차이, 좌우 지지 시간 차이, 걸음 간격 불규칙성, 전진 MAE, 넘어짐 비율, 참조 위상 일치율.

## 문서

| 파일 | 내용 |
|---|---|
| `PROJECT_HANDOFF.md` | 현재 기준선, 최근 판정, 다음 할 일 (먼저 읽기) |
| `PROJECT_EXPERIMENT_LOG.md` | v11 이후 실험별 변경·결과·판정 |
| `PROJECT_STUDY.md` | 강화학습 개념, 명령 설명, 초기 실험(v1~v10) 기록 |
| `PROJECT_PLAN.md` | 초기 개발 계획 (2026-09-24, 현재 방향과 일부 다름) |

## Git에서 제외하는 파일

`.gitignore`로 아래를 제외한다. 학습과 재생에 필요하므로 별도로 백업한다.

- `logs/`: 체크포인트, TensorBoard, 보행 CSV, 학습 설정(`params/*.yaml`)
- `*.npz`, `*.asf`, `*.amc`: CMU 원본과 변환된 참조 모션

## 원칙

- Isaac Lab 원본은 수정하지 않고 ARES 코드에서 환경을 확장한다.
- 한 번에 하나의 변경만 적용한다. 예외(예: 처음부터 학습)는 문서에 이유를 남긴다.
- 기존 Task는 고치지 않고 새 환경 클래스를 추가해, 이전 모델을 그대로 재현할 수 있게 한다.
- v34 기반 실험은 같은 학습량의 대조군(v37)과 비교한다.
- 체크포인트, 설정, 실행 명령을 기록해 같은 결과를 재현할 수 있게 한다.
- 실제 로봇에는 시뮬레이션 검증과 안전 제한 없이 정책을 적용하지 않는다.
