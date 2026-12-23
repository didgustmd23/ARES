# ARES — Unitree H1 휴머노이드 보행 강화학습

**사람 모션 캡처를 참조해, Unitree H1이 걷고·돌고·멈춰 서도록 Isaac Lab에서 학습하고 MuJoCo에서 교차 검증하는 프로젝트입니다.**

![H1이 0.8 m/s로 걷다가 정지 명령에 멈춰 서는 모습](docs/assets/h1_walk_stop.gif)

> 기준 모델(v52)이 0.8 m/s로 걷다가 정지 명령을 받고 멈춰 서는 장면입니다.
> PhysX 평가 기록의 관절각과 속도를 MuJoCo 렌더러로 다시 그린 것으로, 시뮬레이터 화면을 녹화한 영상은 아닙니다.
> 기록에 몸통 기울기와 높이가 없어 몸통은 똑바로 세우고 발은 바닥에 맞췄습니다.

- **하나의 정책**이 0.6~1.0 m/s 전진, 최대 ±0.4 rad/s 회전, 두 발 정지를 모두 수행합니다.
- PhysX 평가 기록 8개에서 **넘어짐 0회**입니다.
- 다시 학습하지 않고 MuJoCo로 옮겨도 **걷기는 유지**됩니다. 정지는 아직 실패하며 원인을 조사하고 있습니다.

> ARES = **A**daptive **R**obotics for **E**mbodied **S**imulation. 최종 목표는 걷고, 달리고, 점프하는 휴머노이드입니다.

## 목차

[결과](#결과) · [아키텍처](#아키텍처) · [실행 환경](#실행-환경) · [실행 방법](#실행-방법) · [폴더 구조](#폴더-구조) · [개발 과정](#개발-과정에서-확인한-사실) · [로드맵](#로드맵) · [출처](#참고-오픈소스와-출처)

## 결과

기준 모델: v52, 학습 seed 43 (Task `ARES-H1-Walk-Stand-Phase-Hold-v0`, 2026-11-05 채택)

### 학습 엔진(PhysX)과 다른 엔진(MuJoCo) 비교

| 평가 | 지표 | 기준 | PhysX | MuJoCo |
|---|---|---|---|---|
| 직진 0.6 / 0.8 / 1.0 m/s | 넘어짐 | 0회 | **0회** | **0회** |
| | 전진 속도 오차 (m/s) | ≤ 0.05 | 0.019 / 0.022 / 0.027 | 0.028 / 0.037 / 0.055 ✗ |
| | 좌우 지지 시간 차이 (s) | ≤ 0.025 | 0.006 / 0.016 / 0.010 | 0.032 ✗ / 0.022 / 0.026 ✗ |
| | 보폭 주기 (s) | 참고 | 0.72 / 0.62 / 0.55 | 0.72 / 0.62 / 0.55 |
| 회전 +0.3 / -0.3 rad/s | 넘어짐 | 0회 | **0회** | **0회** |
| | 회전 속도 오차 (rad/s) | ≤ 0.05 | 0.017 / 0.008 | 0.035 / 0.021 |
| | 좌·우회전 거울 차이, 안쪽 / 바깥쪽 발 (s) | ≤ 0.025 | 0.019 / 0.006 | 0.034 ✗ / 0.032 ✗ |
| 걷기·정지 반복 60초 × 2회 | 넘어짐 | 0회 | **0회** | 6회 / 3회 ✗ |
| | 정지 중 몸통 속도 (m/s) | ≤ 0.05 | 0.006 | 기준 미달 ✗ |

✗는 기준 미달입니다. 0.8 m/s는 평가 seed 42의 값이고, seed 43도 두 엔진에서 같은 판정이 나왔습니다.
직진·회전 기록은 각 20초이며, 출발 구간 4초를 뺀 16초로 계산했습니다.

### 한계

- 결과는 이 체크포인트의 평가 기록에 한정됩니다. 같은 설정을 seed 42로 학습한 모델은 직진 기준에 미달해, **재학습 안정성은 아직 확보하지 못했습니다.**
- 회전할 때, 특히 오른쪽 회전에서 약간 절뚝입니다(지지 시간 차이 0.062 s).
- MuJoCo에서는 서 있는 동안 몸이 밀려 나가다 넘어집니다. 발목 토크 한계(Isaac 100 Nm, MuJoCo 40 Nm)와 발 접촉 형상 차이 등이 후보이며, 원인은 확정되지 않았습니다.
- 실제 로봇 검증은 하지 않았습니다.

## 아키텍처

```mermaid
flowchart LR
    subgraph REF["참조 모션 준비"]
        CMU["CMU 모션 캡처<br/>subject 35 보행"] --> RT["H1 관절로 변환<br/>50 Hz · 한 주기 추출 · 좌우 대칭화"]
    end

    subgraph TRAIN["학습 · Isaac Lab + PhysX"]
        ENV["H1 환경 4,096개<br/>마찰 · 질량 무작위화"]
        RW["보상<br/>속도 추종 · 참조 자세 · 좌우 균형 · 정지"]
        PPO["RSL-RL PPO"]
        ENV --> RW --> PPO
        PPO -->|행동| ENV
    end

    subgraph EVAL["평가"]
        PX["PhysX 표준 기록 8개"]
        MJ["MuJoCo 표준 기록 8개<br/>재학습 없음"]
        CMP["같은 기준으로 비교 · 판정"]
        PX --> CMP
        MJ --> CMP
    end

    RT --> RW
    RT --> ENV
    PPO --> POL["보행 정책"]
    POL --> PX
    POL --> MJ
```

정책은 아래 순환을 초당 50번 반복합니다.

```mermaid
flowchart LR
    CMD["속도 · 회전 명령"] --> OBS
    PH["참조 위상 · 참조 자세"] --> OBS
    LAST["직전 행동"] --> OBS
    SEN["관절각 · 관절속도<br/>몸통 속도 · 기울기"] --> OBS
    OBS["관측 79개"] --> NET["정책 신경망<br/>128 × 3층"]
    NET --> ACT["관절 19개 목표각"]
    ACT --> PD["PD 제어<br/>물리 계산 200 Hz"]
    PD --> H1["Unitree H1"]
    H1 --> SEN
```

실제 H1에는 몸통 선속도를 직접 재는 센서가 없습니다. 실제 로봇에 적용하려면 이 값을 추정기로 대체하거나, 빼고 다시 학습해야 합니다.

## 실행 환경

| 항목 | 사용한 구성 |
|---|---|
| OS | Windows 11 |
| GPU | NVIDIA GeForce RTX 5080 (16 GB) |
| 시뮬레이터 | Isaac Sim 6.1 standalone (`C:\isaacsim`) |
| 학습 프레임워크 | Isaac Lab 3.0 (`C:\IsaacLab`), RSL-RL 5.5.1 |
| Python | Isaac Sim 내장 3.12 (`C:\isaacsim\python.bat`), PyTorch 2.12 |
| 교차 검증 | MuJoCo 3.12 |
| ROS | 사용하지 않음 |

다른 OS와 GPU에서는 확인하지 않았습니다.

## 실행 방법

아래 명령은 모두 PowerShell용입니다. Isaac Sim과 Isaac Lab을 위 경로에 먼저 설치해야 합니다.

> **저장소에 없는 파일:** 학습된 모델(`logs/`), 모션 데이터(`*.asf`, `*.amc`, `*.npz`), MuJoCo H1 모델(`data/mujoco/`)은 Git에 포함하지 않습니다.
> 모션과 MuJoCo 모델은 아래 명령으로 준비하고, 정책은 직접 학습해야 합니다.

### 1. 저장소와 참조 모션 준비

```powershell
git clone https://github.com/didgustmd23/ARES.git C:\ARES
cd C:\ARES
curl.exe -fL -o data\motions\cmu\subject_35\35.asf http://mocap.cs.cmu.edu/subjects/35/35.asf
curl.exe -fL -o data\motions\cmu\subject_35\35_01.amc http://mocap.cs.cmu.edu/subjects/35/35_01.amc
C:\isaacsim\python.bat scripts\retarget_cmu_h1.py --symmetrize_sagittal
```

### 2. 테스트 (시뮬레이터 화면 없이 CPU로 실행)

```powershell
C:\isaacsim\python.bat -m unittest tests.test_h1_config_isolation tests.test_gait_recording tests.test_sim2sim_mujoco
```

학습 결과나 MuJoCo 모델이 없으면 해당 테스트는 자동으로 건너뜁니다.

### 3. 학습

먼저 1회만 돌려 설정을 확인합니다. `SimulationContext cleared`가 출력되면 정상입니다.

```powershell
C:\isaacsim\python.bat -u scripts\train_h1_ares.py --rl_library rsl_rl --task ARES-H1-Walk-Symmetric-Scratch-v0 --num_envs 4096 --max_iterations 1 --seed 43 --device cuda:0 --logger tensorboard --experiment_name ARES_h1_walk --run_name smoke physics=isaacsim_physx
```

처음부터 1,500회 학습하면 0.8 m/s 직진 보행 정책이 나옵니다.

```powershell
C:\isaacsim\python.bat -u scripts\train_h1_ares.py --rl_library rsl_rl --task ARES-H1-Walk-Symmetric-Scratch-v0 --num_envs 4096 --max_iterations 1500 --seed 43 --device cuda:0 --logger tensorboard --experiment_name ARES_h1_walk --run_name walk_scratch physics=isaacsim_physx
```

기준 모델은 여기서 한 번에 나오지 않습니다. 직전 모델을 `--checkpoint <모델.pt>`로 넘겨 아래 순서로 이어 학습했습니다.

| 순서 | 추가한 능력 | Task |
|---|---|---|
| v39 → v40 | 직진 보행 (같은 설정으로 연장) | `ARES-H1-Walk-Symmetric-Scratch-v0` |
| v41 | 방향 유지 | `ARES-H1-Walk-Heading-Hold-v0` |
| v42 | 0.6~1.0 m/s 속도 범위 | `ARES-H1-Walk-Speed-Range-v0` |
| v43 | 회전 | `ARES-H1-Walk-Turn-v0` |
| **v52** | 정지 (기준 모델) | `ARES-H1-Walk-Stand-Phase-Hold-v0` |

### 4. 재생

`$Task`와 `$Model`을 재생할 모델에 맞게 바꿉니다. Task는 그 모델을 학습한 Task와 같아야 합니다.

```powershell
$Task = "ARES-H1-Walk-Stand-Phase-Hold-v0"
$Model = "logs\rsl_rl\ARES_h1_walk\2026-11-05_20-49-43_imitation_v52_phase_hold_seed43_1000iter\model_6494.pt"
C:\isaacsim\python.bat -u scripts\play_h1_ares.py --rl_library rsl_rl --task $Task --checkpoint $Model --num_envs 1 --device cuda:0 --visualizer kit --max_visible_envs 1 --real-time physics=isaacsim_physx
```

### 5. 평가 기록과 비교

직진 4개, 회전 2개, 정지 2개를 기록한 뒤 판정표를 출력합니다.

```powershell
$Run = "2026-11-05_20-49-43_imitation_v52_phase_hold_seed43_1000iter"
.\scripts\record_gait_suite.ps1 -Task ARES-H1-Walk-Stand-Phase-Hold-v0 -RunDir $Run -Turn -Stand
C:\isaacsim\python.bat scripts\compare_gait_records.py v52=$Run
```

### 6. MuJoCo 교차 검증

H1 모델을 한 번만 내려받습니다.

```powershell
git clone --filter=blob:none --no-checkout https://github.com/google-deepmind/mujoco_menagerie.git $env:TEMP\menagerie
git -C $env:TEMP\menagerie sparse-checkout set unitree_h1
git -C $env:TEMP\menagerie checkout fb36886b3023db08c198264e1e9956ab202c3e3b
New-Item -ItemType Directory -Force data\mujoco | Out-Null
Copy-Item -Recurse $env:TEMP\menagerie\unitree_h1 data\mujoco\
```

화면으로 보거나, 표준 기록 8개를 만들어 PhysX와 비교합니다. 정책 파일은 재생(4번)을 한 번 하면 실행 폴더의 `exported\policy.pt`로 저장됩니다.

```powershell
$Run = "2026-11-05_20-49-43_imitation_v52_phase_hold_seed43_1000iter"
$Policy = "logs\rsl_rl\ARES_h1_walk\$Run\exported\policy.pt"
C:\isaacsim\python.bat scripts\sim2sim_mujoco.py --policy $Policy --fixed_lin_vel_x 0.8 --viewer --real-time
.\scripts\record_mujoco_suite.ps1 -Policy $Policy -OutDir sim2sim_mujoco_v52s43
C:\isaacsim\python.bat scripts\compare_gait_records.py physx=$Run mujoco=sim2sim_mujoco_v52s43
```

> 학습·재생·기록에는 항상 `physics=isaacsim_physx`를 붙입니다. 빠뜨리면 Isaac Lab 기본 엔진(Newton)으로 실행되어 학습 조건과 달라집니다.

## 폴더 구조

```text
ARES
├─ source/ares/tasks/h1_walk/
│  ├─ __init__.py              # Task 등록
│  ├─ flat_env_cfg.py          # 기본 환경, 보상, 참조 위상 계산
│  ├─ experimental_env_cfg.py  # 단계별 실험 환경 (v41~v52)
│  ├─ reference_motion.py      # 참조 모션 불러오기
│  ├─ agents_cfg.py            # 좌우 대칭 PPO 설정
│  └─ symmetry.py              # 좌우 거울 변환
├─ scripts/
│  ├─ train_h1_ares.py         # 학습
│  ├─ play_h1_ares.py          # 재생
│  ├─ record_gait_suite.ps1    # PhysX 표준 기록
│  ├─ record_mujoco_suite.ps1  # MuJoCo 표준 기록
│  ├─ sim2sim_mujoco.py        # MuJoCo 실행기
│  ├─ compare_gait_records.py  # 기록 비교와 판정
│  └─ retarget_cmu_*.py        # 모션 캡처 → H1 변환
├─ tests/                      # CPU 테스트
├─ data/motions/cmu/subject_35/  # 참조 모션 (원본과 NPZ는 Git 제외)
├─ docs/assets/                # README 그림
└─ logs/                       # 학습 결과 (Git 제외)
```

| 문서 | 내용 |
|---|---|
| [PROJECT_EXPERIMENT_LOG.md](PROJECT_EXPERIMENT_LOG.md) | v11 이후 실험별 변경, 결과, 판정 |
| [PROJECT_HANDOFF.md](PROJECT_HANDOFF.md) | 인수인계와 장기 계획 |
| [PROJECT_STUDY.md](PROJECT_STUDY.md) | 강화학습 개념과 초기 실험(v1~v10) |
| [PROJECT_PLAN.md](PROJECT_PLAN.md) | 초기 개발 계획 (현재 방향과 일부 다름) |

## 개발 과정에서 확인한 사실

1. **측정 엔진을 학습 엔진과 맞춰야 한다.** 엔진을 지정하지 않으면 Newton으로 기록되어, 예전 기록은 학습과 다른 조건의 결과일 가능성이 컸다.
2. **참조 리듬이 맞아야 참조를 따른다.** 실제 보행 주기(0.62 s)와 참조 주기(1.14 s)가 달랐다. 위상을 1.84배로 맞추자 참조 일치율이 54%에서 88%로 올랐다.
3. **굳은 습관은 이어 학습으로 고치기 어려웠다.** 오른쪽 발목 편향은 미세조정으로 사라지지 않았고, 리듬 정렬·대칭 보상·발목 감점을 넣어 처음부터 다시 학습하자(v39) 해결됐다.
4. **깨끗한 출발점에서는 이어 학습이 효과적이다.** v39를 1,500회 더 학습하자(v40) 보폭 주기가 참조 리듬에 맞춰지고 자세 오차가 줄었다.
5. **학습 seed에 따라 결과가 달라진다.** 그래서 한 모델의 성공을 설정 전체의 성공으로 보지 않는다.

실험은 `설정 변경 → 테스트 → 1회 확인 학습 → 학습 → 표준 기록 → 기준선 비교 → 재생 확인 → 채택/기각` 순서로 하고, 한 번에 하나만 바꾸는 것을 원칙으로 합니다.

## 로드맵

| 단계 | 상태 |
|---|---|
| 평지 안정 보행, 사람형 보행 참조 | 완료 |
| 방향 유지 → 속도 범위 → 회전 → 정지 | 완료 (한계는 [결과](#한계) 참고) |
| MuJoCo 교차 검증 | 걷기 통과, 정지 실패 원인 조사 예정 |
| 달리기 (속도에 따라 걷기·달리기 참조 전환) | 다음 단계 |
| 점프 | 예정 |
| 안전 감독기, 상위 판단 에이전트 연결, 실제 H1 준비 | 장기 계획 |

실제 로봇에는 시뮬레이션 검증과 안전 제한 없이 정책을 적용하지 않습니다.

## 참고 오픈소스와 출처

| 이름 | 사용한 곳 |
|---|---|
| [Isaac Sim](https://github.com/isaac-sim/IsaacSim) | 물리 시뮬레이터 |
| [Isaac Lab](https://github.com/isaac-sim/IsaacLab) | 강화학습 환경. H1 평지 보행 예제를 상속해 확장 |
| [RSL-RL](https://github.com/leggedrobotics/rsl_rl) | PPO 학습 |
| [MuJoCo](https://github.com/google-deepmind/mujoco) | 교차 검증용 물리엔진, 데모 렌더링 |
| [MuJoCo Menagerie `unitree_h1`](https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_h1) | H1 MuJoCo 모델 (Unitree Robotics, BSD-3-Clause) |
| [CMU Graphics Lab Motion Capture Database](http://mocap.cs.cmu.edu/) | subject 35 보행 모션 |
| [DeepMimic (Peng et al., 2018)](https://arxiv.org/abs/1804.02717) | 위상 기반 참조 모션 추종의 배경 연구 |
| [Isaac Lab 문서](https://isaac-sim.github.io/IsaacLab/) | 환경 구성과 학습 튜토리얼 |

모션 데이터는 mocap.cs.cmu.edu에서 얻었으며, 이 데이터베이스는 NSF EIA-0196217의 지원으로 만들어졌습니다.
