"""CMU ASF/AMC 보행에서 양발 궤적과 지지발 후보를 추출한다.

이 스크립트는 H1 정책이나 기존 참조 파일을 수정하지 않는다. ASF 골격과 AMC
루트 이동을 이용한 진단용 전방 기구학 결과를 저장해, 다음 IK 단계의 입력으로 쓴다.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from retarget_cmu_h1 import LOOP_END_FRAME, LOOP_START_FRAME, load_amc


# AMC 원본 프레임 속도와 사람 골격에서 발 끝으로 사용할 관절 이름을 명시한다.
SOURCE_FPS = 120.0
LEFT_TOE_BONE = "ltoes"
RIGHT_TOE_BONE = "rtoes"


@dataclass
class Bone:
    """ASF 한 뼈의 정지 방향, 길이, 축, 가동 축을 보관한다."""

    name: str
    direction: np.ndarray
    length: float
    axis_degrees: np.ndarray
    axis_order: str
    dofs: tuple[str, ...]


# ASF의 x/y/z 회전값을 3x3 회전 행렬로 변환한다.
def axis_rotation(axis: str, degrees: float) -> np.ndarray:
    radians = np.deg2rad(degrees)
    cosine = np.cos(radians)
    sine = np.sin(radians)
    if axis == "x":
        return np.array(((1.0, 0.0, 0.0), (0.0, cosine, -sine), (0.0, sine, cosine)))
    if axis == "y":
        return np.array(((cosine, 0.0, sine), (0.0, 1.0, 0.0), (-sine, 0.0, cosine)))
    if axis == "z":
        return np.array(((cosine, -sine, 0.0), (sine, cosine, 0.0), (0.0, 0.0, 1.0)))
    raise ValueError(f"지원하지 않는 회전축입니다: {axis}")


# ASF의 회전 순서에 따라 행렬을 누적한다.
def euler_rotation(axes: str, degrees: np.ndarray) -> np.ndarray:
    rotation = np.eye(3)
    for axis, angle in zip(axes.lower(), degrees):
        rotation = rotation @ axis_rotation(axis, float(angle))
    return rotation


# ASF bonedata와 hierarchy에서 다리 전방 기구학에 필요한 정보만 읽는다.
def load_asf_skeleton(path: Path) -> tuple[dict[str, Bone], dict[str, list[str]]]:
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    bones: dict[str, Bone] = {}
    hierarchy: dict[str, list[str]] = {}
    in_bonedata = False
    in_hierarchy = False
    block: list[str] = []

    for line in lines:
        if line == ":bonedata":
            in_bonedata = True
            in_hierarchy = False
            continue
        if line == ":hierarchy":
            in_bonedata = False
            in_hierarchy = True
            continue

        if in_bonedata:
            if line == "begin":
                block = []
                continue
            if line == "end" and block:
                fields: dict[str, list[str]] = {}
                for entry in block:
                    parts = entry.split()
                    fields[parts[0]] = parts[1:]
                name = fields["name"][0]
                axis_values = fields.get("axis", ["0", "0", "0", "XYZ"])
                bones[name] = Bone(
                    name=name,
                    direction=np.array(fields["direction"], dtype=np.float64),
                    length=float(fields["length"][0]),
                    axis_degrees=np.array(axis_values[:3], dtype=np.float64),
                    axis_order=axis_values[3],
                    dofs=tuple(fields.get("dof", [])),
                )
                block = []
                continue
            if line and line != "end":
                block.append(line)

        if in_hierarchy and line and line not in {"begin", "end"}:
            parts = line.split()
            hierarchy[parts[0]] = parts[1:]

    required = {LEFT_TOE_BONE, RIGHT_TOE_BONE, "lfemur", "rfemur"}
    missing = required.difference(bones)
    if missing:
        raise ValueError(f"ASF에서 필요한 뼈를 찾지 못했습니다: {sorted(missing)}")
    return bones, hierarchy


# AMC 프레임 하나를 ASF 계층으로 전개해 모든 뼈 끝점의 월드 좌표를 계산한다.
def forward_kinematics(
    frame: dict[str, np.ndarray],
    bones: dict[str, Bone],
    hierarchy: dict[str, list[str]],
) -> dict[str, np.ndarray]:
    root_values = frame["root"]
    root_position = root_values[:3]
    root_rotation = euler_rotation("xyz", root_values[3:6])
    endpoints: dict[str, np.ndarray] = {}

    def visit(parent: str, parent_position: np.ndarray, parent_rotation: np.ndarray) -> None:
        for child in hierarchy.get(parent, []):
            bone = bones[child]
            values = frame.get(child, np.zeros(len(bone.dofs), dtype=np.float64))
            dof_angles = np.zeros(3, dtype=np.float64)
            for dof_name, value in zip(bone.dofs, values):
                dof_angles["xyz".index(dof_name[-1])] = value

            # ASF의 bone axis를 기준으로 AMC 관절 회전을 적용한다.
            axis_matrix = euler_rotation(bone.axis_order, bone.axis_degrees)
            local_rotation = axis_matrix @ euler_rotation("xyz", dof_angles) @ axis_matrix.T
            global_rotation = parent_rotation @ local_rotation
            endpoint = parent_position + global_rotation @ (bone.direction * bone.length)
            endpoints[child] = endpoint
            visit(child, endpoint, global_rotation)

    visit("root", root_position, root_rotation)
    return endpoints


# 낮은 발 높이와 작은 3차원 속도가 함께 나타나는 구간을 접지 후보로 표시한다.
def contact_candidates(positions: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
    velocities = np.gradient(positions, axis=0) * SOURCE_FPS
    speeds = np.linalg.norm(velocities, axis=1)
    heights = positions[:, 1]
    height_threshold = np.quantile(heights, 0.15) + 0.10 * (heights.max() - heights.min())
    speed_threshold = np.quantile(speeds, 0.40)
    contacts = (heights <= height_threshold) & (speeds <= speed_threshold)
    return contacts, speeds, float(height_threshold), float(speed_threshold)


# 연속된 접지 후보 구간을 프레임·시간 범위로 바꿔, 좌우 교대 순서를 사람이 검증할 수 있게 한다.
def contact_intervals(contacts: np.ndarray) -> list[tuple[int, int]]:
    padded = np.pad(contacts.astype(np.int8), (1, 1))
    changes = np.diff(padded)
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1) - 1
    return list(zip(starts.tolist(), ends.tolist()))


# 접지 후보 구간을 짧게 표시해 비정상적인 한쪽 연속 지지가 있는지 확인한다.
def format_intervals(intervals: list[tuple[int, int]]) -> str:
    if not intervals:
        return "없음"
    return ", ".join(
        f"{start}-{end} ({start / SOURCE_FPS:.2f}-{end / SOURCE_FPS:.2f}s)"
        for start, end in intervals[:12]
    )


# 짧은 접지 조각을 지우고 매우 짧은 공중 간격을 메워, 위상표에 쓸 주요 지지 구간만 남긴다.
def clean_contact_candidates(
    contacts: np.ndarray,
    minimum_duration: int = 6,
    maximum_gap: int = 4,
) -> np.ndarray:
    cleaned = contacts.copy()
    for start, end in contact_intervals(~cleaned):
        if end - start + 1 <= maximum_gap and start > 0 and end < len(cleaned) - 1:
            cleaned[start : end + 1] = True
    for start, end in contact_intervals(cleaned):
        if end - start + 1 < minimum_duration:
            cleaned[start : end + 1] = False
    return cleaned


# 120 Hz 이진 접지 후보를 H1 제어 주기와 같은 50 Hz 샘플에 가장 가까운 값으로 옮긴다.
def resample_contacts(contacts: np.ndarray, target_fps: float = 50.0) -> np.ndarray:
    source_times = np.arange(len(contacts), dtype=np.float64) / SOURCE_FPS
    target_count = int(round(source_times[-1] * target_fps)) + 1
    target_times = np.arange(target_count, dtype=np.float64) / target_fps
    nearest_indices = np.rint(target_times * SOURCE_FPS).astype(np.int64)
    nearest_indices = np.clip(nearest_indices, 0, len(contacts) - 1)
    return contacts[nearest_indices]


# 좌우 후보를 반 주기 기준으로 합쳐, 원본의 한쪽 긴 지지 시간을 대칭 위상표로 바꾼다.
def symmetrize_contact_phase(
    left_contacts: np.ndarray,
    right_contacts: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if len(left_contacts) != len(right_contacts):
        raise ValueError("좌우 접지 후보 프레임 수가 다릅니다.")
    half_cycle_shift = len(left_contacts) // 2
    right_at_left_phase = np.roll(right_contacts, -half_cycle_shift)
    shared_left_phase = left_contacts | right_at_left_phase
    return shared_left_phase, np.roll(shared_left_phase, half_cycle_shift)


# 출력 경로만 받아 원본과 분석 결과를 분리해 보관한다.
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CMU ASF/AMC에서 발 궤적과 접지 후보를 추출한다.")
    parser.add_argument("--output", type=Path, default=None, help="분석 NPZ 저장 경로")
    # 원본 접지 후보와 분리된 대칭 50 Hz 위상표를 만들어, 이후 H1 보상에서 안전하게 검증한다.
    parser.add_argument(
        "--phase_output",
        type=Path,
        default=None,
        help="대칭 H1 접지 위상 NPZ 저장 경로",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_root = Path(__file__).resolve().parents[1]
    motion_dir = project_root / "data" / "motions" / "cmu" / "subject_35"
    asf_path = motion_dir / "35.asf"
    amc_path = motion_dir / "35_01.amc"
    output_path = args.output or motion_dir / "cmu_foot_contacts_120hz.npz"
    phase_output_path = args.phase_output or motion_dir / "h1_contact_phase_50hz_symmetric.npz"

    frames = load_amc(amc_path)
    bones, hierarchy = load_asf_skeleton(asf_path)
    endpoints = [forward_kinematics(frame, bones, hierarchy) for frame in frames]
    left_positions = np.stack([endpoint[LEFT_TOE_BONE] for endpoint in endpoints])
    right_positions = np.stack([endpoint[RIGHT_TOE_BONE] for endpoint in endpoints])
    root_positions = np.stack([frame["root"][:3] for frame in frames])
    left_contacts, left_speeds, left_height_threshold, left_speed_threshold = contact_candidates(left_positions)
    right_contacts, right_speeds, right_height_threshold, right_speed_threshold = contact_candidates(right_positions)
    left_cleaned = clean_contact_candidates(left_contacts)
    right_cleaned = clean_contact_candidates(right_contacts)

    np.savez(
        output_path,
        fps=np.float32(SOURCE_FPS),
        root_position=root_positions.astype(np.float32),
        left_toe_position=left_positions.astype(np.float32),
        right_toe_position=right_positions.astype(np.float32),
        left_toe_speed=left_speeds.astype(np.float32),
        right_toe_speed=right_speeds.astype(np.float32),
        left_contact_candidate=left_contacts,
        right_contact_candidate=right_contacts,
        left_height_threshold=np.float32(left_height_threshold),
        right_height_threshold=np.float32(right_height_threshold),
        left_speed_threshold=np.float32(left_speed_threshold),
        right_speed_threshold=np.float32(right_speed_threshold),
        source_asf=str(asf_path),
        source_amc=str(amc_path),
    )

    print(f"입력 프레임: {len(frames)}개 ({SOURCE_FPS:.0f} Hz)")
    print(f"왼발 접지 후보: {left_contacts.mean() * 100:.1f}%")
    print(f"오른발 접지 후보: {right_contacts.mean() * 100:.1f}%")
    print("왼발 접지 구간:", format_intervals(contact_intervals(left_contacts)))
    print("오른발 접지 구간:", format_intervals(contact_intervals(right_contacts)))
    print(f"저장 파일: {output_path}")

    # 기존 H1 참조 모션과 같은 50 Hz·57프레임 구간으로 자른 뒤 좌우 접지를 대칭화한다.
    left_50hz = resample_contacts(left_cleaned)
    right_50hz = resample_contacts(right_cleaned)
    left_loop = left_50hz[LOOP_START_FRAME : LOOP_END_FRAME + 1]
    right_loop = right_50hz[LOOP_START_FRAME : LOOP_END_FRAME + 1]
    symmetric_left, symmetric_right = symmetrize_contact_phase(left_loop, right_loop)
    np.savez(
        phase_output_path,
        fps=np.float32(50.0),
        left_contact=symmetric_left,
        right_contact=symmetric_right,
        source_left_contact=left_loop,
        source_right_contact=right_loop,
        source_path=str(amc_path),
        symmetric=np.bool_(True),
    )
    print(f"대칭 위상 프레임: {len(symmetric_left)}개 (50 Hz)")
    print(f"대칭 왼발/오른발 접지 비율: {symmetric_left.mean() * 100:.1f}% / {symmetric_right.mean() * 100:.1f}%")
    print(f"대칭 위상 파일: {phase_output_path}")


if __name__ == "__main__":
    main()
