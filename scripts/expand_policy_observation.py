"""기존 RSL-RL 정책에 새 관측 입력 열을 추가해 이어서 학습할 수 있게 한다."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RSL-RL 체크포인트의 정책 관측 입력을 확장한다.")
    parser.add_argument("--input", type=Path, required=True, help="기존 체크포인트 경로")
    parser.add_argument("--output", type=Path, required=True, help="확장 체크포인트 경로")
    parser.add_argument("--extra_features", type=int, default=2, help="추가할 관측 수")
    return parser.parse_args()


def expand_first_layer(state_dict: dict[str, torch.Tensor], extra_features: int, label: str) -> None:
    key = "mlp.0.weight"
    if key not in state_dict:
        raise KeyError(f"{label}에 {key} 가 없습니다.")

    old_weight = state_dict[key]
    if old_weight.ndim != 2:
        raise ValueError(f"{label}의 첫 번째 층 가중치가 2차원이 아닙니다: {old_weight.shape}")

    # 기존 69개 관측의 가중치는 보존하고, 새 관측 열은 0으로 시작해 기존 정책 행동을 유지한다.
    expanded_weight = old_weight.new_zeros((old_weight.shape[0], old_weight.shape[1] + extra_features))
    expanded_weight[:, : old_weight.shape[1]] = old_weight
    state_dict[key] = expanded_weight


def main() -> None:
    args = parse_args()
    if args.extra_features <= 0:
        raise ValueError("--extra_features는 1 이상의 정수여야 합니다.")
    if not args.input.is_file():
        raise FileNotFoundError(f"입력 체크포인트를 찾을 수 없습니다: {args.input}")
    if args.output.exists():
        raise FileExistsError(f"출력 체크포인트가 이미 있습니다: {args.output}")

    checkpoint = torch.load(args.input, map_location="cpu", weights_only=False)
    for state_key in ("actor_state_dict", "critic_state_dict"):
        if state_key not in checkpoint:
            raise KeyError(f"체크포인트에 {state_key}가 없습니다.")
        expand_first_layer(checkpoint[state_key], args.extra_features, state_key)

    # 입력 차원이 바뀌므로 이전 Adam 모멘텀은 호환되지 않는다. 새 옵티마이저 상태로 안전하게 시작한다.
    checkpoint["optimizer_state_dict"]["state"] = {}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, args.output)

    actor_shape = tuple(checkpoint["actor_state_dict"]["mlp.0.weight"].shape)
    critic_shape = tuple(checkpoint["critic_state_dict"]["mlp.0.weight"].shape)
    print(f"[INFO] 확장 완료: {args.output}")
    print(f"[INFO] actor 첫 층: {actor_shape}, critic 첫 층: {critic_shape}")


if __name__ == "__main__":
    main()
