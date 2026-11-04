"""H1 정책 관측·행동의 좌우 거울 변환. RSL-RL 대칭 데이터 증강(symmetry_cfg)에 쓴다.

거울 평면은 몸통의 앞뒤·위아래 평면(x-z)이다. 원래 샘플과 좌우를 뒤집은 샘플을 함께 학습시켜,
정책이 왼쪽과 오른쪽 상황을 같은 방식으로 다루게 한다.

정책 관측 79개의 순서(AresH1WalkRefEnvCfg 이후 공통):
    0:3 몸통 선속도, 3:6 몸통 각속도, 6:9 중력 방향, 9:12 명령(vx, vy, wz),
    12:31 관절 위치, 31:50 관절 속도, 50:69 직전 행동,
    69:71 참조 위상(sin, cos), 71:79 참조 하체 목표(왼쪽 roll·pitch·knee·ankle, 오른쪽 같은 순서)
"""

from __future__ import annotations

import torch

# 관절 종류별 거울 부호다. 앞뒤로 굽히는 관절(+1)은 좌우만 바꾸고,
# 옆으로 벌리거나(roll) 비트는(yaw) 관절(-1)은 좌우를 바꾸면서 부호도 뒤집는다.
# 부호는 USD 관절 프레임·한계로 확인했다(hip_roll·hip_yaw 프레임 좌우 동일, shoulder_roll·yaw 한계 좌우 반대).
MIRROR_SIGN = {
    "hip_yaw": -1.0,
    "hip_roll": -1.0,
    "hip_pitch": 1.0,
    "knee": 1.0,
    "ankle": 1.0,
    "shoulder_pitch": 1.0,
    "shoulder_roll": -1.0,
    "shoulder_yaw": -1.0,
    "elbow": 1.0,
    "torso": -1.0,
}

POLICY_OBS_DIM = 79


# 관절 이름 순서에서 좌우를 바꾼 위치와 부호를 만든다. 결과[i]는 거울 샘플의 i번 값이 원래 어느 위치에서 오는지다.
def joint_mirror_map(joint_names: list[str]) -> tuple[list[int], list[float]]:
    index = {name: i for i, name in enumerate(joint_names)}
    source = []
    sign = []

    for name in joint_names:
        # 왼쪽 관절은 오른쪽 짝에서, 오른쪽 관절은 왼쪽 짝에서 값을 가져온다. 몸통은 자기 자신이다.
        if name.startswith("left_"):
            base = name[len("left_"):]
            partner = "right_" + base
        elif name.startswith("right_"):
            base = name[len("right_"):]
            partner = "left_" + base
        else:
            base = name
            partner = name

        source.append(index[partner])
        sign.append(MIRROR_SIGN[base])

    return source, sign


# 환경에서 관절 순서를 읽어 거울 변환 텐서를 한 번만 만들고 환경에 보관한다.
def _mirror_tensors(env, device) -> dict[str, torch.Tensor]:
    base_env = env.unwrapped if hasattr(env, "unwrapped") else env

    # 이미 같은 장치용으로 만들어 두었으면 그대로 쓴다.
    cache = getattr(base_env, "_ares_mirror_cache", None)
    if cache is not None and cache["device"] == str(device):
        return cache

    # 관측의 관절 순서(로봇)와 행동의 관절 순서(행동 항목)는 다를 수 있어 따로 만든다.
    joint_names = list(base_env.scene["robot"].joint_names)
    action_names = list(base_env.action_manager.get_term("joint_pos")._joint_names)
    joint_source, joint_sign = joint_mirror_map(joint_names)
    action_source, action_sign = joint_mirror_map(action_names)

    cache = {
        "device": str(device),
        "joint_source": torch.tensor(joint_source, device=device),
        "joint_sign": torch.tensor(joint_sign, device=device),
        "action_source": torch.tensor(action_source, device=device),
        "action_sign": torch.tensor(action_sign, device=device),
    }
    base_env._ares_mirror_cache = cache
    return cache


# 관절 값 묶음(마지막 차원이 관절)을 좌우 거울로 바꾼다.
def _mirror_joints(values: torch.Tensor, source: torch.Tensor, sign: torch.Tensor) -> torch.Tensor:
    return values[..., source] * sign


# 정책 관측 79개를 좌우 거울로 바꾼다.
def mirror_policy_obs(obs: torch.Tensor, joint_source, joint_sign, action_source, action_sign) -> torch.Tensor:
    if obs.shape[-1] != POLICY_OBS_DIM:
        raise ValueError(f"정책 관측은 {POLICY_OBS_DIM}개여야 합니다: {obs.shape[-1]}")
    mirrored = obs.clone()
    device = obs.device

    # 선속도·중력은 옆(y) 성분, 각속도는 x·z 성분, 명령은 vy·wz의 부호가 바뀐다.
    flip_y = torch.tensor([1.0, -1.0, 1.0], device=device)
    flip_xz = torch.tensor([-1.0, 1.0, -1.0], device=device)
    flip_command = torch.tensor([1.0, -1.0, -1.0], device=device)

    mirrored[:, 0:3] = obs[:, 0:3] * flip_y
    mirrored[:, 3:6] = obs[:, 3:6] * flip_xz
    mirrored[:, 6:9] = obs[:, 6:9] * flip_y
    mirrored[:, 9:12] = obs[:, 9:12] * flip_command

    # 관절 위치·속도는 관절 순서, 직전 행동은 행동 순서로 좌우를 바꾼다.
    mirrored[:, 12:31] = _mirror_joints(obs[:, 12:31], joint_source, joint_sign)
    mirrored[:, 31:50] = _mirror_joints(obs[:, 31:50], joint_source, joint_sign)
    mirrored[:, 50:69] = _mirror_joints(obs[:, 50:69], action_source, action_sign)

    # 좌우를 바꾸면 참조 보행은 반 주기 뒤의 위상이 된다(sin·cos 부호 반전).
    mirrored[:, 69:71] = -obs[:, 69:71]

    # 참조 하체 목표는 왼쪽·오른쪽 4개 묶음을 맞바꾸고 hip_roll(각 묶음의 첫 값) 부호를 뒤집는다.
    mirrored[:, 71:75] = obs[:, 75:79]
    mirrored[:, 75:79] = obs[:, 71:75]
    mirrored[:, [71, 75]] *= -1.0

    return mirrored


# RSL-RL symmetry_cfg.data_augmentation_func: 원래 샘플 뒤에 좌우 거울 샘플을 붙여 배치를 2배로 만든다.
@torch.no_grad()
def compute_symmetric_states(env, obs=None, actions=None):
    obs_aug = None
    actions_aug = None

    # 관측: 앞 절반은 원래 샘플, 뒤 절반은 거울 샘플이다. 모든 관측 그룹(policy, critic)이 79개 구성이다.
    if obs is not None:
        tensors = _mirror_tensors(env, obs["policy"].device)
        batch_size = obs.batch_size[0]
        obs_aug = obs.repeat(2)

        for key in obs.keys():
            if obs[key].shape[-1] != POLICY_OBS_DIM:
                raise ValueError(f"관측 그룹 '{key}'의 거울 변환이 정의되지 않았습니다.")

            obs_aug[key][:batch_size] = obs[key]
            obs_aug[key][batch_size:] = mirror_policy_obs(
                obs[key],
                tensors["joint_source"],
                tensors["joint_sign"],
                tensors["action_source"],
                tensors["action_sign"],
            )

    # 행동: 같은 순서로 원래 행동 뒤에 거울 행동을 붙인다.
    if actions is not None:
        tensors = _mirror_tensors(env, actions.device)
        mirrored_actions = _mirror_joints(actions, tensors["action_source"], tensors["action_sign"])
        actions_aug = torch.cat((actions, mirrored_actions), dim=0)

    return obs_aug, actions_aug
