# CMU Subject 35 → Unitree H1 리타게팅 표

> **정정 (2026-11-03):** 허벅지의 `ry`는 뼈 방향 축 회전(비틀기 → hip_yaw), `rz`는 앞뒤 축 회전(벌리기 → hip_roll)이다.
> 아래 표와 `scripts/retarget_cmu_h1.py`는 둘이 바뀌어 있다. 기존 참조 재현을 위해 그대로 두고,
> 새 참조는 `scripts/retarget_cmu_clip_h1.py`(hip_roll ← `rz`, 부호 양쪽 +1)로 만든다. 근거는 `PROJECT_EXPERIMENT_LOG.md`의
> "참조 전처리 재작성" 항목에 있다.

이 표는 사람 골격(ASF)의 관절 회전을 H1의 관절 목표각으로 바꾸기 위한
초기 대응 관계다. ASF와 H1은 좌표축·기본 자세·관절 범위가 서로 다르므로,
아래 `부호`와 `오프셋`은 리타게팅 재생으로 반드시 검증한 뒤 확정한다.

## 적용 순서

1. AMC 파일에서 사람 관절 회전값을 프레임마다 읽는다.
2. ASF 파일의 관절 축 정보를 사용해 관절의 실제 회전으로 변환한다.
3. 표의 대응 H1 관절에 `H1 목표각 = 오프셋 + 부호 × 배율 × 사람 회전각`을 적용한다.
4. H1 관절 범위를 벗어난 값은 해당 관절의 제한 범위로 자른다.
5. H1 재생 화면에서 왼·오른쪽, 굽힘·폄 방향을 확인해 부호와 오프셋을 조정한다.

## 다리와 몸통

| 사람 ASF 관절·축 | H1 관절 | 초기 부호 | 초기 배율 | 비고 |
|---|---|---:|---:|---|
| `lfemur.rx` | `left_hip_pitch` | 검증 필요 | 1.0 | 왼쪽 다리 앞뒤 스윙 |
| `lfemur.ry` | `left_hip_roll` | 검증 필요 | 1.0 | 왼쪽 다리 좌우 벌림 |
| `lfemur.rz` | `left_hip_yaw` | 검증 필요 | 1.0 | 왼쪽 다리 회전 |
| `ltibia.rx` | `left_knee` | 검증 필요 | 1.0 | 무릎 굽힘·폄 |
| `lfoot.rx` | `left_ankle` | 검증 필요 | 1.0 | 발목 앞뒤 굽힘 |
| `rfemur.rx` | `right_hip_pitch` | 검증 필요 | 1.0 | 오른쪽 다리 앞뒤 스윙 |
| `rfemur.ry` | `right_hip_roll` | 검증 필요 | 1.0 | 오른쪽 다리 좌우 벌림 |
| `rfemur.rz` | `right_hip_yaw` | 검증 필요 | 1.0 | 오른쪽 다리 회전 |
| `rtibia.rx` | `right_knee` | 검증 필요 | 1.0 | 무릎 굽힘·폄 |
| `rfoot.rx` | `right_ankle` | 검증 필요 | 1.0 | 발목 앞뒤 굽힘 |
| `lowerback.rz` | `torso` | 검증 필요 | 0.5 | H1의 단일 몸통 관절에만 제한적으로 반영 |

## 팔

| 사람 ASF 관절·축 | H1 관절 | 초기 부호 | 초기 배율 | 비고 |
|---|---|---:|---:|---|
| `lhumerus.rx` | `left_shoulder_pitch` | 검증 필요 | 1.0 | 왼쪽 어깨 앞뒤 스윙 |
| `lhumerus.ry` | `left_shoulder_roll` | 검증 필요 | 1.0 | 왼쪽 어깨 좌우 벌림 |
| `lhumerus.rz` | `left_shoulder_yaw` | 검증 필요 | 1.0 | 왼쪽 어깨 회전 |
| `lradius.rx` | `left_elbow` | 검증 필요 | 1.0 | 왼쪽 팔꿈치 굽힘 |
| `rhumerus.rx` | `right_shoulder_pitch` | 검증 필요 | 1.0 | 오른쪽 어깨 앞뒤 스윙 |
| `rhumerus.ry` | `right_shoulder_roll` | 검증 필요 | 1.0 | 오른쪽 어깨 좌우 벌림 |
| `rhumerus.rz` | `right_shoulder_yaw` | 검증 필요 | 1.0 | 오른쪽 어깨 회전 |
| `rradius.rx` | `right_elbow` | 검증 필요 | 1.0 | 오른쪽 팔꿈치 굽힘 |

## 이번 단계에서 사용하지 않는 관절

- 사람의 `lhipjoint`, `rhipjoint`: 골반 연결용 고정 관절
- `ltoes`, `rtoes`: H1 모델에 별도 발가락 관절이 없음
- `upperback`, `thorax`, 목·머리 관절: H1 대응 관절이 없거나 이번 보행 모방 범위 밖
- 손목·손가락 관절: H1의 현재 제어 관절에 대응하지 않음

## 첫 검증 기준

- 왼쪽 다리를 들어 올리는 프레임에서 H1의 왼쪽 다리도 들어야 한다.
- 무릎 굽힘이 반대 방향이면 해당 행의 `초기 부호`를 반전한다.
- 모든 목표값은 H1 관절 제한 범위를 넘지 않아야 한다.
- 표의 값은 최종값이 아니며, 첫 재생 검증 후 확정한다.

## 입력 모션 확인 결과

| 항목 | 값 |
|---|---|
| 원본 모션 | `35_01.amc` |
| 프레임 수 | 358 |
| 샘플링 속도 | 120 Hz |
| 길이 | 약 2.98초 |
| 각도 단위 | 도(degree) |
| 확인된 주요 관절 | `lfemur`, `ltibia`, `lfoot`, `rfemur`, `rtibia`, `rfoot`, `lowerback`, 팔 관절 |

H1 환경의 제어 주기는 50 Hz(0.02초)이므로, 리타게팅 스크립트에서는
원본 120 Hz 모션을 50 Hz로 보간해 사용한다.
