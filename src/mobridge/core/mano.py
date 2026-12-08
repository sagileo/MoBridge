"""Joint-only MANO forward kinematics and trusted asset loader."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import pickle
import sys

import numpy as np
import torch
from torch import nn

MANO_ORDER = np.asarray([0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20])
TIPS = [744, 320, 443, 554, 671]
DEFAULT_SMPLX = Path("external/smplx")


class _StoredChumpy:
    def __setstate__(self, state):
        self.__dict__.update(state)


class _ModelUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.startswith("chumpy."):
            if name not in ("Ch", "Select"):
                raise ValueError(f"Unsupported model array expression {module}.{name}")
            return _StoredChumpy
        return super().find_class(module, name)


def _chumpy_array(value):
    if isinstance(value, _StoredChumpy):
        if hasattr(value, "idxs"):
            return _chumpy_array(value.a).reshape(-1)[value.idxs].reshape(value.preferred_shape)
        return _chumpy_array(value.x)
    return np.asarray(value)


def load_mano_model(path: str | Path) -> dict:
    """Load an official MANO pickle asset without requiring chumpy."""
    with open(path, "rb") as stream:
        model = _ModelUnpickler(stream, encoding="latin1").load()
    model["shapedirs"] = _chumpy_array(model["shapedirs"]).copy()
    if model["shapedirs"].shape != (778, 3, 10):
        raise ValueError("Unexpected MANO shape basis")
    return model


def load_smplx(package: str | Path | None = None):
    """Load smplx.lbs from the installed package or an explicit local path."""
    if importlib.util.find_spec("smplx") is None:
        init = Path(package or DEFAULT_SMPLX) / "__init__.py"
        if not init.is_file():
            raise FileNotFoundError(f"smplx unavailable; install smplx or supply smplx_package: {init}")
        spec = importlib.util.spec_from_file_location("smplx", init, submodule_search_locations=[str(init.parent)])
        module = importlib.util.module_from_spec(spec)
        sys.modules["smplx"] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            sys.modules.pop("smplx", None)
            raise
    from smplx.lbs import batch_rigid_transform, batch_rodrigues, lbs
    return batch_rodrigues, batch_rigid_transform, lbs


class JointOnlyMano(nn.Module):
    """Exact MANO 21-point forward kinematics (16 skeletal joints + 5 fingertips)."""

    def __init__(self, model: dict, *, device="cpu", smplx_package=None):
        super().__init__()
        self._rodrigues, self._rigid, _ = load_smplx(smplx_package)
        template = np.asarray(model["v_template"], dtype=np.float32)
        shapedirs = np.asarray(model["shapedirs"], dtype=np.float32)
        posedirs = np.asarray(model["posedirs"], dtype=np.float32).reshape(-1, 135).T
        regressor = model["J_regressor"]
        regressor = np.asarray(regressor.toarray() if hasattr(regressor, "toarray") else regressor, dtype=np.float32)
        weights = np.asarray(model["weights"], dtype=np.float32)
        if template.shape != (778, 3) or shapedirs.shape != (778, 3, 10):
            raise ValueError("Expected standard 778-vertex MANO with 10 shape coefficients")
        if regressor.shape != (16, 778) or weights.shape != (778, 16):
            raise ValueError("Malformed MANO skeleton/skin weights")
        parents = np.asarray(model["kintree_table"][0], dtype=np.int64).copy()
        parents[0] = -1
        for index, parent in enumerate(parents[1:], 1):
            if not 0 <= parent < index:
                raise ValueError("MANO skeleton must be topologically ordered")
        arrays = dict(
            joint_template=regressor @ template,
            joint_shapedirs=np.einsum("jv,vck->jck", regressor, shapedirs),
            tip_template=template[TIPS],
            tip_shapedirs=shapedirs[TIPS],
            tip_posedirs=posedirs.reshape(135, 778, 3)[:, TIPS].reshape(135, 15),
            tip_weights=weights[TIPS],
            mean=np.asarray(model["hands_mean"], np.float32),
            basis=np.asarray(model["hands_components"][:30], np.float32),
        )
        for name, array in arrays.items():
            self.register_buffer(name, torch.as_tensor(array.copy(), dtype=torch.float32, device=device))
        self.register_buffer("parents", torch.as_tensor(parents, dtype=torch.long, device=device))
        self.register_buffer("order", torch.as_tensor(MANO_ORDER.copy(), dtype=torch.long, device=device))

    def forward(self, betas, pose_axis_angle, global_orient, translation=None):
        """Pose is 45 absolute MANO axis-angle values (mean already included)."""
        n = pose_axis_angle.shape[0]
        if pose_axis_angle.shape != (n, 45) or global_orient.shape != (n, 3):
            raise ValueError("Expected pose[N,45], global_orient[N,3]")
        if betas.ndim == 1:
            betas = betas[None]
        if betas.shape[1:] != (10,) or betas.shape[0] not in (1, n):
            raise ValueError("Expected beta[10], beta[1,10] or beta[N,10]")
        betas = betas.expand(n, -1)
        rest = self.joint_template[None] + torch.einsum("bk,jck->bjc", betas, self.joint_shapedirs)
        tip = self.tip_template[None] + torch.einsum("bk,vck->bvc", betas, self.tip_shapedirs)
        rotations = self._rodrigues(torch.cat((global_orient, pose_axis_angle), 1).reshape(-1, 3)).reshape(n, 16, 3, 3)
        identity = torch.eye(3, dtype=rotations.dtype, device=rotations.device)
        pose_feature = (rotations[:, 1:] - identity).reshape(n, 135)
        tip = tip + (pose_feature @ self.tip_posedirs).reshape(n, 5, 3)
        joints, transforms = self._rigid(rotations, rest, self.parents, dtype=rest.dtype)
        skin = (self.tip_weights[None] @ transforms.reshape(n, 16, 16)).reshape(n, 5, 4, 4)
        homogeneous = torch.cat((tip, torch.ones_like(tip[..., :1])), -1)
        tip = (skin @ homogeneous[..., None])[..., :3, 0]
        points = torch.cat((joints, tip), 1)[:, self.order]
        return points if translation is None else points + translation[:, None]
