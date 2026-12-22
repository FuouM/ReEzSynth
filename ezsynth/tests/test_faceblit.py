"""FaceBlit helpers on inputs at the edge of their range."""

import numpy as np
import pytest

from FaceBlit.src.commons import alpha_blend, get_head_area_rect, get_skin_mask
from FaceBlit.src.utils_io import read_image_pil, write_image_pil


def _landmarks(dx=0, dy=0):
    """68 points: a jaw arc (0-16) around (64, 60), the rest inside the face."""
    t = np.linspace(np.pi, 0, 17)
    jaw = np.stack([64 + 40 * np.cos(t), 60 + 45 * np.sin(t)], axis=1)
    inner = np.tile([[64.0, 60.0]], (51, 1))
    return [(int(x) + dx, int(y) + dy) for x, y in np.concatenate([jaw, inner])]


@pytest.mark.parametrize("sigma", [1, 24, 25])
def test_alpha_blend_keeps_the_size_for_any_sigma(sigma):
    fg = np.full((40, 50, 3), 200, dtype=np.uint8)
    out = alpha_blend(fg, np.zeros_like(fg), np.ones((40, 50)), sigma=sigma)

    assert out.shape == fg.shape
    assert out[20, 25, 0] == 200


@pytest.mark.parametrize("shift", [(0, 0), (-40, 0), (40, 0), (0, -62), (90, 90)])
def test_faces_across_the_frame_border(shift):
    image = np.random.default_rng(0).integers(0, 256, (128, 128, 3), dtype=np.uint8)
    landmarks = _landmarks(*shift)

    mask = get_skin_mask(image, landmarks)

    assert mask.shape == (128, 128)
    assert mask.any()
    assert min(get_head_area_rect(landmarks, (128, 128))) >= 0


def test_grayscale_images_are_not_mirrored_on_disk(tmp_path):
    from PIL import Image

    image = np.arange(12, dtype=np.uint8).reshape(3, 4)
    write_image_pil(tmp_path / "a.png", image)

    np.testing.assert_array_equal(np.array(Image.open(tmp_path / "a.png")), image)
    np.testing.assert_array_equal(read_image_pil(tmp_path / "a.png", "L"), image)


def test_taichi_lut_rejects_styles_beyond_its_coordinate_range():
    pytest.importorskip("taichi")
    torch = pytest.importorskip("torch")
    from ezsynth.kernels.faceblit.taichi import compute_lut_taichi

    with pytest.raises(ValueError, match="1024"):
        compute_lut_taichi(
            torch.zeros((8, 1025, 3), dtype=torch.uint8),
            torch.zeros((8, 1025), dtype=torch.uint8),
            device="cpu",
        )
