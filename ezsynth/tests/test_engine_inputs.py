"""Input handling of ``EbsynthEngine`` shared by every backend."""

import numpy as np
import pytest

from ezsynth.config import EbsynthParamsConfig, PipelineConfig
from ezsynth.engines.synthesis_engine import EbsynthEngine, _modulation_per_channel
from ezsynth.guide import GuideObject
from ezsynth.tests.engines import engine_params


def _engine(backend, **params):
    config = EbsynthParamsConfig(
        backend=backend, search_vote_iters=2, patch_match_iters=2, **params
    )
    return EbsynthEngine(config, PipelineConfig(pyramid_levels=2))


def _image(seed, size=40):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, (size, size, 3), dtype=np.uint8)


@pytest.mark.parametrize("backend", engine_params("cuda", "torch", "taichi", "wgpu"))
def test_three_channel_modulation_applies_to_every_guide(backend):
    guides = [GuideObject(_image(i), _image(i + 5), 1.0) for i in range(2)]
    ones = np.full((40, 40, 1), 64, dtype=np.uint8)

    results = [
        _engine(backend).run(_image(9), guides, modulation_map=np.repeat(ones, c, 2))
        for c in (1, 3, 6)
    ]

    assert results[0][0].shape == (40, 40, 3)
    # The three forms describe the same map: equal error up to unseeded random search.
    means = [float(error.mean()) for _, error in results]
    np.testing.assert_allclose(means, means[-1], rtol=0.05)


def test_modulation_channels():
    modulation = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)

    tiled = _modulation_per_channel(modulation, [3, 3])
    np.testing.assert_array_equal(tiled[..., 3:], modulation)
    assert _modulation_per_channel(modulation, [1, 2]) is modulation
    with pytest.raises(ValueError, match="channels"):
        _modulation_per_channel(modulation, [3, 1])


def test_images_below_the_patch_size_are_rejected():
    guides = [GuideObject(_image(0, 12), _image(1, 12), 1.0)]

    with pytest.raises(ValueError, match="too small"):
        _engine("torch").run(_image(2, 12), guides)


def test_torch_backend_uses_the_configured_device(monkeypatch):
    monkeypatch.setattr(
        "ezsynth.kernels.synth.torch.get_auto_torch_device", lambda: "auto"
    )

    assert _engine("torch", device="cpu").device == "cpu"
