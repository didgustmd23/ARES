"""현재 대칭 참조에서 hip_roll 두 열만 축을 바로잡은 값으로 바꾼 새 참조를 만든다.

기존 참조(h1_targets_50hz_symmetric_sagittal.npz)는 35_01의 50 Hz 프레임 59~115(57프레임)이고,
hip_roll에 허벅지 비틀기(ry)가 들어가 있다. 같은 57프레임에서 벌리기(rz)를 한 주기 평균 0점으로
매핑하고 좌우 거울 대칭화한 값으로 hip_roll만 교체한다. 다른 관절과 프레임 구성은 그대로 둔다.
"""

import argparse
from pathlib import Path

import numpy as np

from retarget_cmu_clip_h1 import (
    CLIP_JOINT_MAPPINGS,
    H1_JOINT_NAMES,
    map_to_h1,
    shift_half_cycle,
    source_angles,
)
from retarget_cmu_h1 import LOOP_END_FRAME, LOOP_START_FRAME, load_amc, resample_targets

MOTION_DIR = Path(__file__).resolve().parents[1] / "data" / "motions" / "cmu" / "subject_35"
DEFAULT_INPUT = MOTION_DIR / "h1_targets_50hz_symmetric_sagittal.npz"
DEFAULT_OUTPUT = MOTION_DIR / "h1_targets_50hz_symmetric_hip_roll_fixed.npz"


# hip_roll 좌우 폭, 평균, 반 주기 상관을 출력한다(거울 관계면 상관이 음수).
def describe(name: str, left: np.ndarray, right: np.ndarray) -> None:
    correlation = np.corrcoef(left, shift_half_cycle(right))[0, 1]
    print(f"[{name}] 폭 {np.ptp(left):.3f}/{np.ptp(right):.3f} rad, "
          f"평균 {left.mean():+.3f}/{right.mean():+.3f}, 반 주기 상관 {correlation:+.2f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="대칭 참조의 hip_roll 축을 바로잡는다.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        raise SystemExit("입력 파일을 덮어쓸 수 없습니다.")

    with np.load(args.input, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    names = arrays["joint_names"].tolist()
    left, right = names.index("left_hip_roll"), names.index("right_hip_roll")
    joint_pos = arrays["joint_pos"].copy()

    # 기존 참조와 같은 50 Hz 프레임 구간(끝 프레임 포함 57프레임)에서 고친 매핑으로 hip_roll을 다시 계산한다.
    angles = resample_targets(source_angles(load_amc(MOTION_DIR / "35_01.amc")))
    loop = angles[LOOP_START_FRAME : LOOP_END_FRAME + 1]
    if len(loop) != len(joint_pos):
        raise SystemExit(f"프레임 수가 다릅니다: 기존 {len(joint_pos)}, 새 계산 {len(loop)}")
    targets = map_to_h1(loop, loop.mean(axis=0))
    h1 = {name: i for i, name in enumerate(H1_JOINT_NAMES)}

    # 왼쪽과 반 주기 당긴 오른쪽(부호 반전)을 평균내 거울 대칭 파형을 만든다.
    shared = 0.5 * (targets[:, h1["left_hip_roll"]] - shift_half_cycle(targets[:, h1["right_hip_roll"]]))
    describe("기존", joint_pos[:, left], joint_pos[:, right])
    joint_pos[:, left] = shared
    joint_pos[:, right] = -shift_half_cycle(shared)
    describe("수정", joint_pos[:, left], joint_pos[:, right])

    arrays["joint_pos"] = joint_pos.astype(np.float32)
    arrays["hip_roll_axis_fixed"] = np.bool_(True)
    np.savez(args.output, **arrays)

    # hip_roll 외 관절은 그대로인지 확인한다.
    others = [i for i in range(joint_pos.shape[1]) if i not in (left, right)]
    with np.load(args.input, allow_pickle=False) as data:
        unchanged = np.array_equal(data["joint_pos"][:, others], arrays["joint_pos"][:, others])
    print(f"다른 관절 변경 없음: {unchanged}")
    print(f"저장: {args.output}")
    # CLIP_JOINT_MAPPINGS의 hip_roll 대응(rz, 부호 +1)을 기록으로 남긴다.
    print("hip_roll 매핑:", [m for m in CLIP_JOINT_MAPPINGS if m[2].endswith("hip_roll")])


if __name__ == "__main__":
    main()
