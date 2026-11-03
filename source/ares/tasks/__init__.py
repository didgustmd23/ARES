"""ARES에서 제공하는 Isaac Lab 환경 모음."""

# h1_walk를 불러오는 순간 내부 gym.register(...)가 실행된다.
from . import h1_walk  # noqa: F401