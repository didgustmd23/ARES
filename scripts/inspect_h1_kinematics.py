"""Isaac Sim H1 USD에서 다리 관절축과 원점을 JSON으로 추출한다.

출력은 다음 발 고정 IK 리타게팅에서 사용할 실제 H1 기구학 정보다.
이 스크립트는 USD나 기존 학습 파일을 변경하지 않는다.
"""

import argparse
import json
import os
from pathlib import Path

from pxr import Usd, UsdPhysics


# IK에 필요한 H1 하체 여섯 관절을 정책과 같은 이름으로 지정한다.
LEG_JOINTS = {
    "left_hip_pitch",
    "left_knee",
    "left_ankle",
    "right_hip_pitch",
    "right_knee",
    "right_ankle",
}


# Isaac Sim이 내려받은 H1 USD의 기본 캐시 위치를 계산한다.
def default_asset_path() -> Path:
    local_app_data = Path(os.environ["LOCALAPPDATA"])
    return (
        local_app_data
        / "Temp"
        / "https"
        / "omniverse-content-production.s3-us-west-2.amazonaws.com"
        / "Assets"
        / "Isaac"
        / "6.1"
        / "Isaac"
        / "IsaacLab"
        / "Robots"
        / "Unitree"
        / "H1"
        / "h1_minimal.usd"
    )


# USD 벡터 값을 JSON에 저장할 수 있는 숫자 목록으로 바꾼다.
def vector_to_list(value) -> list[float] | None:
    if value is None:
        return None
    # USD quaternions store scalar and vector components separately.
    if hasattr(value, "GetReal") and hasattr(value, "GetImaginary"):
        imaginary = value.GetImaginary()
        return [float(value.GetReal()), float(imaginary[0]), float(imaginary[1]), float(imaginary[2])]
    return [float(component) for component in value]


# 입력·출력 경로를 받아 기구학 자산을 프로젝트 데이터로 분리해 저장한다.
def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="H1 USD 하체 관절 기구학을 JSON으로 추출한다.")
    parser.add_argument("--asset", type=Path, default=default_asset_path(), help="H1 USD 경로")
    parser.add_argument(
        "--output",
        type=Path,
        default=project_root / "data" / "motions" / "cmu" / "subject_35" / "h1_leg_kinematics.json",
        help="추출 JSON 경로",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.asset.is_file():
        raise FileNotFoundError(f"H1 USD를 찾을 수 없습니다: {args.asset}")

    stage = Usd.Stage.Open(str(args.asset))
    if stage is None:
        raise RuntimeError(f"H1 USD를 열 수 없습니다: {args.asset}")

    joints: dict[str, dict[str, object]] = {}
    for prim in stage.Traverse():
        if prim.GetName() not in LEG_JOINTS or not prim.IsA(UsdPhysics.RevoluteJoint):
            continue

        joint = UsdPhysics.RevoluteJoint(prim)
        joints[prim.GetName()] = {
            "prim_path": str(prim.GetPath()),
            "axis": str(joint.GetAxisAttr().Get()),
            "body0": [str(target) for target in joint.GetBody0Rel().GetTargets()],
            "body1": [str(target) for target in joint.GetBody1Rel().GetTargets()],
            "local_pos0": vector_to_list(joint.GetLocalPos0Attr().Get()),
            "local_pos1": vector_to_list(joint.GetLocalPos1Attr().Get()),
            "local_rot0": vector_to_list(joint.GetLocalRot0Attr().Get()),
            "local_rot1": vector_to_list(joint.GetLocalRot1Attr().Get()),
        }

    missing = LEG_JOINTS.difference(joints)
    if missing:
        raise RuntimeError(f"H1 USD에서 하체 관절을 찾지 못했습니다: {sorted(missing)}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps({"asset": str(args.asset), "joints": joints}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"추출 관절: {', '.join(sorted(joints))}")
    print(f"저장 파일: {args.output}")


if __name__ == "__main__":
    main()
