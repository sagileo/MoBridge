import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from mobridge.core.confidence import confidence_loss_weights
from mobridge.core.hand_retarget import compose_relative_pose, mixed_mcp_gauge
from mobridge.core.shared_tcp_mano_mcp import mixed_mcp_frame


def test_parent_local_motion_is_composed_on_target_anchor():
    rng = np.random.default_rng(12)
    source = rng.normal(scale=.4, size=(61, 45))
    target = rng.normal(scale=.3, size=45)
    pose = compose_relative_pose(source, target)
    np.testing.assert_array_equal(pose[0], target)
    for j in range(0, 45, 3):
        src = Rotation.from_rotvec(source[:, j:j+3])
        dst = Rotation.from_rotvec(pose[:, j:j+3])
        np.testing.assert_allclose((src[0].inv() * src).as_matrix(),
                                   (dst[0].inv() * dst).as_matrix(), atol=1e-12)


@pytest.mark.parametrize("side,index", [("left", 0), ("right", 1)])
def test_single_hand_uses_shared_tcp_axes(side, index):
    hands = np.random.default_rng(7).normal(size=(13, 2, 21, 3))
    both = mixed_mcp_frame(hands)
    one = mixed_mcp_gauge(hands[:, index], side)
    for field, name in (("position", "center"), ("rotation", "rotation"), ("opening", "opening_m")):
        np.testing.assert_allclose(one[field], both[name][:, index])
    np.testing.assert_array_equal(one["valid"], (both["position_valid"] & both["rotation_valid"])[:, index])


def test_confidence_weighting_preserves_threshold_and_endpoints():
    c = torch.tensor([0., .05, .1, .5, 1.])
    torch.testing.assert_close(confidence_loss_weights(c), c)
    w = confidence_loss_weights(c, {"confidence_weighting": "saturating"})
    torch.testing.assert_close(w[:3], c[:3])
    assert .95 < w[3] < 1 and w[4] == 1
