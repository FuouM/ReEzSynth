import cv2
import numpy as np
import pytest

from ezsynth.tests.engines import engine_params
from ezsynth.utils.blend_logic import seamless_clone_blending
from ezsynth.utils.blend_utils import Blender
from ezsynth.utils.warp_utils import PositionalGuide, Warp


def test_warp_float_map_preserves_numeric_dtype_for_identity_flow():
    warp = Warp(2, 2)
    data = np.arange(4, dtype=np.int32).reshape(2, 2)
    flow = np.zeros((2, 2, 2), dtype=np.float32)

    warped = warp.run_warping_float_map(data, flow, interpolation=cv2.INTER_NEAREST)

    assert warped.dtype == np.float32
    np.testing.assert_array_equal(warped, data.astype(np.float32))


def test_forward_warping_needs_a_splatting_engine():
    warp = Warp(2, 2)
    image = np.full((2, 2, 3), 10, dtype=np.uint8)
    flow = np.ones((2, 2, 2), dtype=np.float32)

    with pytest.raises(ValueError, match="taichi"):
        warp.run_forward_warping(image, flow)


def test_warp_float_map_replaces_non_finite_values():
    warp = Warp(2, 2)
    data = np.array([[np.nan, np.inf], [-np.inf, 1.0]], dtype=np.float32)
    flow = np.zeros((2, 2, 2), dtype=np.float32)

    warped = warp.run_warping_float_map(data, flow)

    np.testing.assert_array_equal(
        warped,
        np.array([[0.0, 0.0], [0.0, 1.0]], dtype=np.float32),
    )


def test_positional_guide_can_use_forward_warping(monkeypatch):
    called = {"forward": False}

    def _fake_forward(self, img, flow, **kwargs):
        called["forward"] = True
        return img.copy()

    monkeypatch.setattr(Warp, "run_forward_warping", _fake_forward)

    guide = PositionalGuide(2, 2, use_forward_warp=True)
    result = guide.create_from_flow(np.zeros((2, 2, 2), dtype=np.float32))

    assert called["forward"] is True
    assert result.dtype == np.uint8


def test_blender_uses_forward_warping_for_mask_propagation(monkeypatch):
    calls = []

    def _fake_forward(self, img, flow, **kwargs):
        calls.append((img.copy(), flow.copy()))
        return img

    monkeypatch.setattr(Warp, "run_forward_warping", _fake_forward)

    blender = Blender(2, 2, poisson_solver="disabled", use_forward_warping=True)
    masks = [
        np.zeros((2, 2), dtype=np.uint8),
        np.ones((2, 2), dtype=np.uint8),
    ]
    flows = [np.zeros((2, 2, 2), dtype=np.float32) for _ in masks]

    warped = blender.warp_masks(flows, masks)

    assert len(warped) == 2
    assert len(calls) == 1


def test_positional_guide_is_not_changed_by_an_identity_flow():
    guide = PositionalGuide(4, 5)
    before = guide.pristine_coord_map.copy()

    guide.create_from_flow(np.zeros((4, 5, 2), dtype=np.float32))

    np.testing.assert_array_equal(guide.pristine_coord_map, before)


@pytest.mark.parametrize("backend", engine_params("taichi", "wgpu"))
def test_forward_warped_blend_masks_keep_their_area(backend):
    blender = Blender(
        32, 32, use_forward_warping=True, backend=backend, poisson_solver="disabled"
    )
    flow = np.zeros((32, 32, 2), dtype=np.float32)
    flow[..., 0] = 3.3
    masks = [np.zeros((32, 32), dtype=np.uint8) for _ in range(4)]
    masks[0][8:16, 8:16] = 1

    warped = blender.warp_masks([flow] * 3, masks)

    assert [int(m.sum()) for m in warped] == [64] * 4


def test_seamless_clone_takes_binary_masks():
    rng = np.random.default_rng(0)
    noise = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
    source = cv2.GaussianBlur(noise, (5, 5), 0)
    target = np.full((64, 64, 3), 120, dtype=np.uint8)
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[16:48, 16:48] = 1

    out = seamless_clone_blending(target, source, mask)

    inside = np.s_[20:44, 20:44]
    assert out[inside].std() > 0.8 * source[inside].std()
    assert set(np.unique(mask)) == {0, 1}
