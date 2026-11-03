"""변환된 H1 관절 목표각 모션을 Isaac Sim에서 재생한다."""

import argparse
from pathlib import Path
import sys
import time
from isaaclab_physx.physics import PhysxCfg

import numpy as np

# C:\ARES\source에서 ARES 환경을 불러올 수 있게 한다.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = PROJECT_ROOT / "source"
sys.path.insert(0, str(SOURCE_DIR))

from isaaclab.app import add_launcher_args, launch_simulation


def main() -> None:
    """H1 환경을 만든 뒤 저장된 관절 목표각을 순서대로 적용한다."""
    parser = argparse.ArgumentParser(description="재타게팅한 H1 모션 재생기")
    parser.add_argument(
        "--motion",
        type=Path,
        default=PROJECT_ROOT / "data" / "motions" / "cmu" / "subject_35" / "h1_targets_50hz.npz",
        help="재생할 H1 관절 목표각 NPZ 파일",
    )
    parser.add_argument("--task", default="ARES-H1-Walk-Flat-v0")
    parser.add_argument("--real-time", action="store_true")
    parser.add_argument("--loop", action="store_true")

    # 균형 제어 없이 관절만 확인할 수 있도록 몸통을 공중에 고정하는 옵션이다.
    parser.add_argument("--fixed_base", action="store_true")

    add_launcher_args(parser)
    args = parser.parse_args()

    # ARES 환경 등록과 H1 환경 설정을 불러온다.
    import ares  # noqa: F401
    import gymnasium as gym
    import torch

    from ares.tasks.h1_walk.flat_env_cfg import AresH1WalkFlatEnvCfg

    motion = np.load(args.motion)
    joint_names = tuple(motion["joint_names"].tolist())
    joint_targets = motion["joint_pos"].astype(np.float32)
    fps = float(motion["fps"])
    frame_dt = 1.0 / fps

    # 재생은 H1 한 대만 사용하고, 정책 행동이 아닌 절대 관절 목표각을 적용한다.
    env_cfg = AresH1WalkFlatEnvCfg()
    # Isaac Sim Kit 화면과 호환되는 PhysX 물리 엔진을 사용한다.
    env_cfg.sim.physics = PhysxCfg()
    env_cfg.scene.num_envs = 1
    env_cfg.actions.joint_pos.scale = 1.0
    env_cfg.actions.joint_pos.use_default_offset = False

    # 몸통을 월드에 고정하고 30 cm 들어 올려, 넘어지지 않고 발이 바닥에 닿지 않은 상태로 다리 움직임만 보이게 한다.
    if args.fixed_base:
        env_cfg.scene.robot.spawn.fix_root_link = True
        x, y, z = env_cfg.scene.robot.init_state.pos
        env_cfg.scene.robot.init_state.pos = (x, y, z + 0.3)

    with launch_simulation(env_cfg, args):
        env = gym.make(args.task, cfg=env_cfg)
        env.reset()

        expected_dim = env.unwrapped.action_manager.total_action_dim
        if joint_targets.shape[1] != expected_dim:
            env.close()
            raise ValueError(
                f"모션 관절 수({joint_targets.shape[1]})와 "
                f"H1 행동 차원({expected_dim})이 다릅니다."
            )

        print(f"[INFO] 모션 파일: {args.motion}")
        print(f"[INFO] 관절 순서: {list(joint_names)}")
        print(f"[INFO] 프레임: {len(joint_targets)}개, {fps:.0f} Hz")
        print("[INFO] 모션 재생 중입니다. Ctrl+C로 종료합니다.")

        try:
            while True:
                for target in joint_targets:
                    start_time = time.perf_counter()

                    # 관절 목표각 19개를 H1 한 대의 행동으로 전달한다.
                    action = torch.tensor(
                        target,
                        device=env.unwrapped.device,
                        dtype=torch.float32,
                    ).unsqueeze(0)

                    with torch.inference_mode():
                        env.step(action)

                    if args.real_time:
                        remaining = frame_dt - (time.perf_counter() - start_time)
                        if remaining > 0:
                            time.sleep(remaining)

                if not args.loop:
                    break
        except KeyboardInterrupt:
            pass
        finally:
            env.close()


if __name__ == "__main__":
    main()