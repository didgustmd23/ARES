"""ARES H1 환경을 등록한 뒤 Isaac Lab 재생기를 실행한다."""

from pathlib import Path
import sys

import warp as wp

# 재생에서는 Warp 자동미분이 필요하지 않다.
wp.config.enable_backward = False

# C:\ARES\source를 Python 모듈 검색 경로에 추가한다.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = PROJECT_ROOT / "source"

if str(SOURCE_DIR) not in sys.path:
    sys.path.insert(0, str(SOURCE_DIR))

# import 순간 ARES-H1-Walk-Flat-v0 환경이 Gym에 등록된다.
import ares  # noqa: F401

# Isaac Lab의 표준 통합 재생 명령을 사용한다.
from isaaclab_rl.entrypoints import run_play_cli


def main() -> int:
    """명령줄 인자를 Isaac Lab 재생기에 전달한다."""
    return run_play_cli()


if __name__ == "__main__":
    raise SystemExit(main())