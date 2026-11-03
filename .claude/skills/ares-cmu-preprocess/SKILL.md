---
name: ares-cmu-preprocess
description: CMU ASF/AMC 걷기 클립을 Unitree H1 참조 모션 NPZ로 만드는 ARES 전처리 절차(클립 선택, 매핑, 50 Hz 변환, 루프 추출, 좌우 대칭화, 발 접촉, 저장, 고정 재생 확인)와 단계별 확인 숫자. 새 참조 모션을 만들거나 CMU 클립을 검토할 때 사용한다.
---

# CMU 클립 → H1 참조 전처리

스크립트: `scripts/retarget_cmu_clip_h1.py` (2026-11-03 사용자와 단계별로 작성). 근거는 `PROJECT_EXPERIMENT_LOG.md`의 "참조 전처리 재작성" 항목.
사용자는 초보자이며 이 과정을 "자주 해 봐야 적응될 것"이라고 했다. 한 단계씩 숫자의 의미를 설명하며 진행한다.

## 실행 환경
- Python은 `C:\isaacsim\python.bat`. PowerShell의 `python`은 Windows 스토어 가짜 실행 파일이라 실패한다.
- 원본 위치: `data/motions/cmu/subject_NN/NN.asf`, `NN_XX.amc`. 출처 `http://mocap.cs.cmu.edu/subjects/<번호>/` (인증서 문제로 WebFetch 실패 → `Invoke-WebRequest`). 내려받은 파일은 빈 새 폴더에 두고 확인 후 프로젝트로 복사한다.
- CMU 라이선스: 상업 포함 자유 사용, 데이터 자체 재판매 금지.

## 실행
```powershell
C:\isaacsim\python.bat scripts\retarget_cmu_clip_h1.py --amc data\motions\cmu\subject_NN\NN_XX.amc --asf data\motions\cmu\subject_NN\NN.asf
```
출력 파일: AMC 옆의 `h1_targets_50hz_<클립>.npz` (`joint_names`, `joint_pos`, `fps`, `left_contact`, `right_contact`, `human_speed`, `loop_start`, `source_path`). 기존 참조 파일은 덮어쓰지 않는다.

## 단계와 확인 숫자
| 단계 | 하는 일 | 확인 |
|---|---|---|
| 1. 파일 이해 | ASF=뼈대(축·길이), AMC=120 Hz 관절 각도(도). `length 0.45` → 1단위 = 1/0.45 인치 = 0.0564 m | 첫 장면 `lfemur`/`rfemur`가 크게 다르면 걷는 중 녹화 시작 |
| 2. 클립 선택 | root 이동으로 사람 속도, `lfemur` 자기상관으로 보폭 주기 | H1 환산 = 사람 속도 × 0.62 (35_01 1.29 m/s ↔ H1 0.8) |
| 3. 매핑 | H1 = 기본 자세 + 부호 × 배율 × (사람 − 0점). **0점 = 한 주기 평균** | 좌우 평균 차이 0.000 |
| 4. 50 Hz | 사람 각도를 먼저 선형 보간 | 0.0/1.0/2.0초에서 120 Hz와 50 Hz 값 동일 |
| 5. 루프 | 시작·한 주기 뒤의 자세+2×속도 차이 최소 구간(45~90프레임, 앞뒤 25 제외), **끝 프레임 제외** | 자세 차이 ~1°, 이음매 변화가 평소 프레임 변화 범위 안 |
| 6-1. hip_roll 축 | 허벅지 `rz`→hip_roll, `ry`→hip_yaw, 부호 양쪽 +1 | hip_roll 좌우 반 주기 상관 음수(−0.9 안팎), 폭 0.12~0.18 rad |
| 6-2. 대칭화 | pitch·knee·ankle(+1), hip_roll·hip_yaw(−1, 거울). 주기 보간으로 정확히 N/2 이동 | 대칭화 후 좌우 폭 같음, 변화 RMS 0.01~0.02 rad |
| 7. 발 접촉 | 골반 기준 발목이 가장 앞=착지, 발끝이 가장 뒤=이륙 | 각 발 65~72%, **공중 0%**, 왼발 접촉 중 hip_roll < 공중 |
| 8. 저장·재생 | NPZ 저장 후 `--fixed_base` 재생 | 관절 제한 0개, 좌우 교대, 무릎 앞으로 굽음, 이음매 튐 없음 |

## 재생 확인
```powershell
C:\isaacsim\python.bat -u scripts\play_retargeted_h1.py --motion <npz> --loop --real-time --visualizer kit --fixed_base
```
- `--visualizer kit` 없으면 창이 안 뜬다. 이 재생기는 `physics=` 인자를 받지 않는다(코드에서 PhysX 지정).
- `--fixed_base` 없이는 균형 제어가 없어 바로 넘어진다.

## 알려진 함정
- 기존 `retarget_cmu_h1.py`의 매핑 표는 hip_roll/hip_yaw 축이 바뀌어 있다(기존 참조 재현용으로 보존). 새 참조는 반드시 `retarget_cmu_clip_h1.py`로 만든다.
- 기존 `analyze_cmu_foot_contacts.py`의 접촉 검출(속도 하위 40%)은 걷기에서 접촉 ~30%, 공중 ~37%로 틀린다. 순기구학 함수만 재사용한다.
- 팔 매핑 축은 검증하지 않았다(학습 보상·관측에 팔이 안 쓰여 드러나지 않음). 팔을 쓰게 되면 허벅지처럼 축을 확인한다.
- 이 절차는 **반복 걷기 전용**이다. 달리기는 루프 탐색 범위(약 0.7초 주기)를 바꿔야 하고, 회전·정지처럼 반복되지 않는 동작은 루프·대칭화가 성립하지 않는다.
- 다리 관절 각도를 따로 옮기는 방식이라 발 위치(다리 길이 비율)는 맞지 않는다. 몸 전체·다양한 모션으로 가면 IK 기반 리타게팅(GMR 등)을 검토한다.

## 참조를 학습에 쓰기 전
- 참조 교체도 실험 한 가지로 다룬다(대조군·seed 2개, ares-gait-eval 절차).
- 환경은 `set_reference_motion(cfg, path)`로 Task별 참조 경로를 지정한다(`reference_motion.py`).
