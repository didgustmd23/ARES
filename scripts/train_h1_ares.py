"""ARES H1 환경을 등록한 뒤 Isaac Lab 학습기를 실행한다."""

from pathlib import Path
import sys

import warp as wp

# Warp 자동미분은 이 프로젝트에서 사용하지 않는다.
# 학습 시작 시 불필요한 Warp 커널 생성 시간을 줄인다.
wp.config.enable_backward = False

# 이 파일은 C:\ARES\scripts 안에 있다.
# 따라서 부모 폴더(C:\ARES) 아래의 source 폴더를 Python 검색 경로에 추가한다.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = PROJECT_ROOT / "source"

if str(SOURCE_DIR) not in sys.path:
    sys.path.insert(0, str(SOURCE_DIR))

# import 순간 ARES 환경 등록 코드가 실행된다.
import ares  # noqa: F401

# Isaac Lab의 표준 통합 학습 명령을 재사용한다.
from isaaclab_rl.entrypoints import run_train_cli


def main() -> int:
    """명령줄 인자를 Isaac Lab 학습기에 전달한다."""
    return run_train_cli()


if __name__ == "__main__":
    raise SystemExit(main())