"""Keep SONIC's Torch/WXYZ interface at the Isaac Lab 3 simulation boundary."""

from importlib.metadata import version

import torch

LAB3 = int(version("isaaclab").split(".")[0]) >= 3


def as_torch(value):
    return value.torch if hasattr(value, "torch") else value


def to_native_quat(value):
    value = as_torch(value)
    return torch.roll(value, shifts=-1, dims=-1) if LAB3 else value


def from_native_quat(value):
    value = as_torch(value)
    return torch.roll(value, shifts=1, dims=-1) if LAB3 else value


class _DataView:
    def __init__(self, data):
        object.__setattr__(self, "_data", data)

    def __getattr__(self, name):
        value = as_torch(getattr(self._data, name))
        if isinstance(value, torch.Tensor):
            if "quat" in name and value.shape[-1] == 4:
                return from_native_quat(value)
            if ("state" in name or "pose" in name) and value.shape[-1] >= 7:
                value = value.clone()
                value[..., 3:7] = from_native_quat(value[..., 3:7])
        return value

    def __setattr__(self, name, value):
        setattr(self._data, name, value)


class _AssetView:
    def __init__(self, asset):
        self._asset = asset
        self.data = _DataView(asset.data)

    def __getattr__(self, name):
        return getattr(self._asset, name)

    def write_root_state_to_sim(self, root_state, env_ids=None):
        if root_state.numel() == 0:
            return
        state = root_state.clone()
        state[..., 3:7] = to_native_quat(state[..., 3:7])
        self._asset.write_root_state_to_sim(state, env_ids=env_ids)

    def write_root_pose_to_sim(self, root_pose, env_ids=None):
        if root_pose.numel() == 0:
            return
        pose = root_pose.clone()
        pose[..., 3:7] = to_native_quat(pose[..., 3:7])
        self._asset.write_root_pose_to_sim(pose, env_ids=env_ids)


def asset_view(asset):
    if not LAB3 or isinstance(asset, _AssetView):
        return asset
    return _AssetView(asset)
