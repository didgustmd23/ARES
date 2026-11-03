"""CMU 클립 하나를 H1 참조 NPZ로 변환한다. 07_04 느린 걷기부터 단계별로 만든다."""
import argparse
from pathlib import Path
from analyze_cmu_foot_contacts import forward_kinematics, load_asf_skeleton, resample_contacts

import numpy as np

from retarget_cmu_h1 import (
    H1_DEFAULT_POS,
    H1_JOINT_NAMES,
    H1_LOWER_LIMITS,
    H1_UPPER_LIMITS,
    JOINT_MAPPINGS,
    load_amc,
    resample_targets,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# 루프 탐색에 쓰는 다리 관절이다. 팔은 사람마다 흔드는 모양이 달라 제외한다.
LOOP_JOINTS = (
    "left_hip_pitch", "right_hip_pitch", "left_knee", "right_knee",
    "left_ankle", "right_ankle", "left_hip_roll", "right_hip_roll",
)

HIP_AXIS_FIX = {
    "left_hip_yaw": ("lfemur", 1, "left_hip_yaw", 1.0, 0.25),
    "right_hip_yaw": ("rfemur", 1, "right_hip_yaw", 1.0, 0.25),
    "left_hip_roll": ("lfemur", 2, "left_hip_roll", 1.0, 0.35),
    "right_hip_roll": ("rfemur", 2, "right_hip_roll", 1.0, 0.35),
}
CLIP_JOINT_MAPPINGS = tuple(HIP_AXIS_FIX.get(mapping[2], mapping) for mapping in JOINT_MAPPINGS)

# 대칭화할 관절과 좌우 부호다. 앞뒤 굽힘은 같은 방향(+1), 벌리기·비틀기는 거울 관계(-1)다.
SYMMETRIC_PAIRS = (
    ("hip_pitch", 1.0),
    ("knee", 1.0),
    ("ankle", 1.0),
    ("hip_roll", -1.0),
    ("hip_yaw", -1.0),
)

# 사람 관절 각도(도)를 매핑 표 순서대로 꺼내 (프레임 수, 매핑 수) 배열로 만든다.
def source_angles(frames: list[dict[str, np.ndarray]]) -> np.ndarray:
    return np.array([[frame[joint][axis] for joint, axis, *_ in CLIP_JOINT_MAPPINGS] for frame in frames])

# 기준 각도를 뺴고 부호, 배율을 곱해 H1 기본 자세에 더한다. 기준을 바꿔 비교할 수 있게 인자로 받는다.
def map_to_h1(angles: np.ndarray, zero_angles: np.ndarray) -> np.ndarray:
    targets = np.tile(H1_DEFAULT_POS, (len(angles), 1))
    index = {name: i for i, name in enumerate(H1_JOINT_NAMES)}

    for k, (_, _, h1_joint, sign, scale) in enumerate(CLIP_JOINT_MAPPINGS):
        targets[:, index[h1_joint]] += sign * scale * np.deg2rad(angles[:, k] - zero_angles[k])

    return np.clip(targets, H1_LOWER_LIMITS, H1_UPPER_LIMITS)

# 좌우 다리 관절의 평균 각도와 관절 제한에 걸린 개수를 출력한다.
def report(name: str, targets: np.ndarray) -> None:
    index = {n: i for i, n in enumerate(H1_JOINT_NAMES)}

    print(f"[{name}]")

    for joint in ("hip_pitch", "knee", "ankle"):
        left = targets[:, index[f"left_{joint}"]].mean()
        right = targets[:, index[f"right_{joint}"]].mean()

        print(f" {joint:9} 왼쪽 평균 {left:.3f} rad, 오른쪽 평균 {right:.3f} rad, 차이 {abs(left - right):.3f} rad")

    clipped = int(((targets <= H1_LOWER_LIMITS) | (targets >= H1_UPPER_LIMITS)).sum())
    print(f" 관절 제한에 걸린 값: {clipped} 개")

# 시작 장면과 한 주기 뒤 장면의 자세·속도가 가장 비슷한 구간을 찾아 (시작, 길이, 자세 차이, 속도 차이)를 돌려준다.
def find_loop_cycle(angles: np.ndarray, min_frames: int = 45, max_frames: int = 90, margin: int = 25):
    names = [mapping[2] for mapping in CLIP_JOINT_MAPPINGS]
    legs = angles[:, [names.index(name) for name in LOOP_JOINTS]]
    speed = np.gradient(legs, axis=0)
    best = None

    for start in range(margin, len(legs) - margin):
        for length in range(min_frames, max_frames + 1):
            end = start + length

            if end > len(legs) - margin:
                break

            pose_gap = np.sqrt(((legs[start] - legs[end]) ** 2).mean())
            speed_gap = np.sqrt(((speed[start] - speed[end]) ** 2).mean())
            cost = pose_gap + 2.0 * speed_gap

            if best is None or cost < best[0]:
                best = (cost, start, length, pose_gap, speed_gap)

    return best[1:]

# 주기 파형을 정확히 반 주기 당긴다. 홀수 길이에서도 반 프레임까지 보간해 좌우 박자 차이를 없앤다.
def shift_half_cycle(waveform: np.ndarray) -> np.ndarray:
    frames = np.arange(len(waveform))
    return np.interp(frames + len(waveform) / 2, frames, waveform, period=len(waveform))


# 왼쪽과 반 주기 당긴 오른쪽을 평균내 공통 파형을 만들고, 오른쪽은 공통 파형을 반 주기 밀어 배치한다.
def symmetrize_gait(targets: np.ndarray) -> np.ndarray:
    symmetric = targets.copy()
    index = {name: i for i, name in enumerate(H1_JOINT_NAMES)}
    for joint, sign in SYMMETRIC_PAIRS:
        left, right = index[f"left_{joint}"], index[f"right_{joint}"]
        shared = 0.5 * (targets[:, left] + sign * shift_half_cycle(targets[:, right]))
        symmetric[:, left] = shared
        symmetric[:, right] = sign * shift_half_cycle(shared)
    return np.clip(symmetric, H1_LOWER_LIMITS, H1_UPPER_LIMITS)

# 신호의 국소 최댓값 중 큰 것부터, 서로 min_gap 프레임 이상 떨어진 것만 고른다.
def local_peaks(signal: np.ndarray, min_gap: int) -> list[int]:
    candidates = [k for k in range(1, len(signal) - 1) if signal[k] >= signal[k - 1] and signal[k] > signal[k + 1]]
    chosen: list[int] = []
    for k in sorted(candidates, key=lambda k: -signal[k]):
        if all(abs(k - j) >= min_gap for j in chosen):
            chosen.append(k)
    return sorted(chosen)


# 골반 기준 발뒤꿈치가 가장 앞일 때 착지, 발끝이 가장 뒤일 때 이륙으로 보고 120 Hz 접촉 배열을 만든다.
def foot_contacts(frames: list[dict[str, np.ndarray]], points: list[dict[str, np.ndarray]], side: str) -> np.ndarray:
    root = np.stack([frame["root"][[0, 2]] for frame in frames])
    heel = np.stack([p[f"{side}tibia"][[0, 2]] for p in points]) - root
    toe = np.stack([p[f"{side}toes"][[0, 2]] for p in points]) - root
    direction = (root[-1] - root[0]) / np.linalg.norm(root[-1] - root[0])
    strikes = local_peaks(heel @ direction, 60)
    offs = local_peaks(-(toe @ direction), 60)

    # 사건을 시간 순으로 훑으며, 착지 뒤는 접촉·이륙 뒤는 공중으로 채운다.
    contact = np.zeros(len(frames), dtype=bool)
    events = sorted([(k, True) for k in strikes] + [(k, False) for k in offs])
    state, last = not events[0][1], 0
    for k, is_strike in events:
        contact[last:k] = state
        state, last = is_strike, k
    contact[last:] = state
    return contact

# 관절 대칭화와 같은 방식으로 왼쪽과 반 주기 당긴 오른쪽 접촉을 평균내고, 0.5 이상을 접촉으로 본다.
def symmetrize_contacts(left: np.ndarray, right: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    shared = 0.5 * (left.astype(float) + shift_half_cycle(right.astype(float))) >= 0.5
    return shared, shift_half_cycle(shared.astype(float)) >= 0.5

def main() -> None:
    parser = argparse.ArgumentParser(description="CMU 클립 하나를 H1 참조로 변환한다.")
    parser.add_argument("--amc", type=Path, default=PROJECT_ROOT / "data/motions/cmu/subject_07/07_04.amc")
    parser.add_argument("--asf", type=Path, default=PROJECT_ROOT / "data/motions/cmu/subject_07/07.asf")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    frames = load_amc(args.amc)
    angles = source_angles(frames)
    print(f"입력: {args.amc.name}, {len(frames)}프레임 (120Hz)")

    # 3단계: 기준(0점)을 첫 장면으로 잡을 때와 클립 평균으로 잡을 때를 비교한다.
    report("첫 장면 기준", map_to_h1(angles, angles[0]))
    report("클립 평균 기준", map_to_h1(angles, angles.mean(axis=0)))

    # 4단계 : 120Hz 사람 각도를 H1 제어 주기(50Hz)에 맞게 선형 보간한다.
    angles_50hz = resample_targets(angles, source_fps=120.0, target_fps=50.0)
    print(f"50 Hz 변환: {len(angles)}프레임 -> {len(angles_50hz)}프레임")

    # 0.1초마다 두 시간 격자가 겹치므로, 그 시점 값이 원본과 같아야 보간이 맞다.
    k = [mapping[2] for mapping in CLIP_JOINT_MAPPINGS].index("left_hip_pitch")
    for t in (0.0, 1.0, 2.0):
        print(f" t={t:.1f}s 120Hz {angles[round(t * 120), k]:+.2f}° 50Hz {angles_50hz[round(t * 50), k]:+.2f}°")

    # 5단계: 한 주기를 끝 프레임을 빼고 잘라, 마지막 장면 다음에 첫 장면이 자연스럽게 오게 한다.
    start, length, pose_gap, speed_gap = find_loop_cycle(angles_50hz)
    loop_angles = angles_50hz[start : start + length]
    print(f"루프: 시작 {start}, 길이 {length}프레임 ({length / 50:.2f}초), "
          f"자세 차이 {pose_gap:.2f}°, 속도 차이 {speed_gap:.2f}°/프레임")

    # 한 주기 평균을 0점으로 매핑하고, 이음매 변화가 평소 프레임 변화 범위 안인지 확인한다.
    loop_targets = map_to_h1(loop_angles, loop_angles.mean(axis=0))
    frame_steps = np.abs(np.diff(loop_targets, axis=0)).max(axis=1)
    seam = np.abs(loop_targets[0] - loop_targets[-1]).max()
    print(f"이음매 {seam:.3f} rad, 평소 한 프레임 변화 최대 {frame_steps.max():.3f}, 중앙값 {np.median(frame_steps):.3f}")
    report("한 주기 평균 기준", loop_targets)

    # 6-1단계: hip_roll 좌우가 거울 관계(오른쪽 = -왼쪽의 반 주기 이동)인지 확인한다.
    index = {name: i for i, name in enumerate(H1_JOINT_NAMES)}
    left_roll = loop_targets[:, index["left_hip_roll"]]
    right_roll = np.roll(loop_targets[:, index["right_hip_roll"]], -(length // 2))
    print(f"hip_roll 폭 왼쪽 {np.ptp(left_roll):.3f} / 오른쪽 {np.ptp(right_roll):.3f} rad, "
          f"반 주기 상관 {np.corrcoef(left_roll, right_roll)[0, 1]:+.2f}")

    # 6-2단계: 좌우 대칭화 전후의 움직임 폭과, 원래 파형에서 얼마나 바뀌었는지 출력한다.
    symmetric_targets = symmetrize_gait(loop_targets)
    print("[좌우 대칭화]")
    for joint, _ in SYMMETRIC_PAIRS:
        left, right = index[f"left_{joint}"], index[f"right_{joint}"]
        before = f"{np.ptp(loop_targets[:, left]):.3f}/{np.ptp(loop_targets[:, right]):.3f}"
        after = f"{np.ptp(symmetric_targets[:, left]):.3f}/{np.ptp(symmetric_targets[:, right]):.3f}"
        change = np.sqrt(((symmetric_targets[:, [left, right]] - loop_targets[:, [left, right]]) ** 2).mean())
        print(f" {joint:9} 폭 전 {before}  후 {after}  변화 RMS {change:.3f} rad")

    # 7단계: ASF 뼈대로 발 위치를 계산해 접촉 타이밍을 찾고, 루프 구간으로 잘라 좌우 대칭화한다.
    bones, hierarchy = load_asf_skeleton(args.asf)
    points = [forward_kinematics(frame, bones, hierarchy) for frame in frames]
    left_contact = resample_contacts(foot_contacts(frames, points, "l"))[start : start + length]
    right_contact = resample_contacts(foot_contacts(frames, points, "r"))[start : start + length]
    left_contact, right_contact = symmetrize_contacts(left_contact, right_contact)
    print(f"[발 접촉] 왼쪽 {left_contact.mean() * 100:.0f}%, 오른쪽 {right_contact.mean() * 100:.0f}%, "
          f"양발 {(left_contact & right_contact).mean() * 100:.0f}%, 공중 {(~left_contact & ~right_contact).mean() * 100:.0f}%")
    print(" L " + "".join("#" if c else "." for c in left_contact))
    print(" R " + "".join("#" if c else "." for c in right_contact))

    # hip_roll 부호 확인: 디딘 다리는 안쪽(-)으로 모여야 한다.
    left_roll = symmetric_targets[:, index["left_hip_roll"]]
    print(f" 왼쪽 hip_roll 평균: 접촉 중 {left_roll[left_contact].mean():+.3f}, 공중 {left_roll[~left_contact].mean():+.3f} rad")

    # 8단계: 루프 구간의 사람 걷기 속도를 재고, 학습 환경이 읽는 형식으로 NPZ를 저장한다.
    unit_m = (1.0 / 0.45) * 0.0254
    root_xz = np.stack([frame["root"][[0, 2]] for frame in frames]) * unit_m
    first, last = round(start / 50 * 120), round((start + length) / 50 * 120)
    human_speed = np.linalg.norm(root_xz[last] - root_xz[first]) / (length / 50)
    output = args.output or args.amc.parent / f"h1_targets_50hz_{args.amc.stem}.npz"
    np.savez(
        output,
        joint_names=np.array(H1_JOINT_NAMES),
        joint_pos=symmetric_targets.astype(np.float32),
        fps=np.float32(50.0),
        left_contact=left_contact,
        right_contact=right_contact,
        human_speed=np.float32(human_speed),
        loop_start=np.int32(start),
        source_path=str(args.amc),
    )
    print(f"[저장] {output}")
    print(f" {length}프레임, 사람 속도 {human_speed:.2f} m/s, 관절 제한에 걸린 값 "
          f"{int(((symmetric_targets <= H1_LOWER_LIMITS) | (symmetric_targets >= H1_UPPER_LIMITS)).sum())}개")

if __name__ == "__main__":
    main()