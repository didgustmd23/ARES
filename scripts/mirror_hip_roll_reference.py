"""현재 대칭 참조의 hip_roll만 좌우 거울 대칭으로 바꾼 새 참조를 만든다."""

import argparse
from pathlib import Path

import numpy as np

# 기존 참조는 보존하고 hip_roll만 바꾼 파일을 별도로 저장한다.
DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "motions" / "cmu" / "subject_35"
DEFAULT_INPUT = DATA_DIR / "h1_targets_50hz_symmetric_sagittal.npz"
DEFAULT_OUTPUT = DATA_DIR / "h1_targets_50hz_symmetric_hip_roll.npz"


# 입력과 출력 경로를 읽어 검증용 임시 출력도 지정할 수 있게 한다.
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="hip_roll 참조를 좌우 거울 대칭으로 변환한다.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="입력 참조 NPZ")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="출력 참조 NPZ")
    return parser.parse_args()


# 왼쪽 파형을 기준으로 삼고 오른쪽은 반 주기 이동 후 부호를 뒤집어 다시 만든다.
def mirror_hip_roll(joint_pos: np.ndarray, left: int, right: int) -> np.ndarray:
    mirrored = joint_pos.copy()

    # 왼쪽 평균을 제거해 좌우 어느 쪽으로도 치우치지 않게 한다.
    waveform = joint_pos[:, left] - joint_pos[:, left].mean()
    mirrored[:, left] = waveform

    # 오른쪽은 왼쪽 파형을 반 주기 이동하고 부호를 뒤집어 거울 관계로 만든다.
    mirrored[:, right] = -np.roll(waveform, joint_pos.shape[0] // 2)
    return mirrored


# 입력 참조를 읽어 hip_roll 두 열만 바꾸고, 나머지 항목은 그대로 저장한다.
def main() -> None:
    args = parse_args()
    if args.input.resolve() == args.output.resolve():
        raise ValueError("입력 파일을 덮어쓸 수 없습니다. 다른 출력 경로를 지정하세요.")

    with np.load(args.input, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}

    names = arrays["joint_names"].tolist()
    left = names.index("left_hip_roll")
    right = names.index("right_hip_roll")
    arrays["joint_pos"] = mirror_hip_roll(arrays["joint_pos"], left, right)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, **arrays)

    joint_pos = arrays["joint_pos"]
    print(f"저장 완료: {args.output}")
    print(
        "hip_roll 평균 좌/우: "
        f"{joint_pos[:, left].mean():+.4f} / {joint_pos[:, right].mean():+.4f}, "
        f"범위 좌/우: {np.ptp(joint_pos[:, left]):.3f} / {np.ptp(joint_pos[:, right]):.3f}"
    )


if __name__ == "__main__":
    main()
