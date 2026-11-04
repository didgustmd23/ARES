"""현재 대칭 참조를 같은 방식으로 다시 만들되, 루프 끝 중복 프레임만 빼서 짝수(56프레임)로 만든다.

현재 참조(h1_targets_50hz_symmetric_sagittal.npz)는 35_01 50 Hz 프레임 59~115(끝 포함 57프레임)다.
홀수 길이라 대칭화의 반 주기 이동이 28프레임으로 잘려 왼발→오른발 28, 오른발→왼발 29프레임의 박자 차이가 있고,
마지막 프레임(115)이 첫 프레임(59)과 반 걸음 정도만 달라 실제 주기는 56~57프레임 사이다. 프레임 59~114(56프레임)로 자르면
반 주기가 정확히 28프레임이 되고 이음매도 보통의 한 프레임 진행이 된다. 매핑·0점·hip_roll은 기존과 같다.
"""

import argparse
from pathlib import Path

import numpy as np

from retarget_cmu_h1 import (
    H1_JOINT_NAMES,
    LOOP_END_FRAME,
    LOOP_START_FRAME,
    build_h1_targets,
    load_amc,
    resample_targets,
    symmetrize_sagittal_gait,
)

MOTION_DIR = Path(__file__).resolve().parents[1] / "data" / "motions" / "cmu" / "subject_35"
CURRENT_REFERENCE = MOTION_DIR / "h1_targets_50hz_symmetric_sagittal.npz"
DEFAULT_OUTPUT = MOTION_DIR / "h1_targets_50hz_symmetric_sagittal_even.npz"


# 좌우 sagittal 관절에서 오른쪽이 왼쪽을 몇 프레임 민 파형과 같은지 확인한다.
def half_cycle_errors(joint_pos: np.ndarray, shift: int) -> float:
    index = {name: i for i, name in enumerate(H1_JOINT_NAMES)}
    errors = [
        np.abs(joint_pos[:, index[f"right_{j}"]] - np.roll(joint_pos[:, index[f"left_{j}"]], shift)).max()
        for j in ("hip_pitch", "knee", "ankle")
    ]
    return float(max(errors))


def main() -> None:
    parser = argparse.ArgumentParser(description="대칭 참조를 짝수 길이 루프로 다시 만든다.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    targets = resample_targets(build_h1_targets(load_amc(MOTION_DIR / "35_01.amc")))

    # 1) 기존 방식(끝 포함 57프레임)으로 다시 만들어 현재 참조와 같은지 확인한다.
    odd_loop = symmetrize_sagittal_gait(targets[LOOP_START_FRAME : LOOP_END_FRAME + 1])
    with np.load(CURRENT_REFERENCE, allow_pickle=False) as data:
        current = data["joint_pos"]
    print(f"기존 방식 재현: {len(odd_loop)}프레임, 현재 참조와 최대 차이 {np.abs(odd_loop - current).max():.2e}")

    # 2) 끝 프레임을 빼고(56프레임) 같은 대칭화를 적용한다.
    even_loop = symmetrize_sagittal_gait(targets[LOOP_START_FRAME:LOOP_END_FRAME])
    length = len(even_loop)
    print(f"짝수 루프: {length}프레임, 반 주기 {length // 2}프레임")
    print(f" 오른쪽 = 왼쪽 {length // 2}프레임 이동 오차 {half_cycle_errors(even_loop, length // 2):.2e}, "
          f"반대 방향({length - length // 2}프레임)도 같은 이동이다")
    print(f" 이음매(마지막→첫 프레임) 변화 {np.abs(even_loop[0] - even_loop[-1]).max():.3f} rad, "
          f"평소 한 프레임 변화 중앙값 {np.median(np.abs(np.diff(even_loop, axis=0)).max(axis=1)):.3f} rad")
    print(f" 기존 57프레임의 마지막→첫 프레임 변화 {np.abs(current[0] - current[-1]).max():.3f} rad")

    # 3) 앞 56프레임은 기존 참조와 무엇이 같은지 확인한다(대칭화 이동량만 달라 sagittal 오른쪽 값이 조금 달라진다).
    index = {name: i for i, name in enumerate(H1_JOINT_NAMES)}
    for name in ("left_hip_pitch", "right_hip_pitch", "left_hip_roll", "right_hip_roll"):
        difference = np.abs(even_loop[:, index[name]] - current[:length, index[name]]).max()
        print(f" {name:16} 기존 앞 {length}프레임과 최대 차이 {difference:.4f} rad")

    np.savez(
        args.output,
        joint_names=np.array(H1_JOINT_NAMES),
        joint_pos=even_loop.astype(np.float32),
        fps=np.float32(50.0),
        source_path=str(MOTION_DIR / "35_01.amc"),
        sagittal_symmetrized=np.bool_(True),
        loop_frames=np.array([LOOP_START_FRAME, LOOP_END_FRAME], dtype=np.int32),
    )
    print(f"저장: {args.output}")
    print(f"주기 유지 위상 배율: 1.84 × {length}/{len(current)} = {1.84 * length / len(current):.4f}")


if __name__ == "__main__":
    main()
