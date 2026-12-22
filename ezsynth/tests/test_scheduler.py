import cv2
import numpy as np
import pytest

from ezsynth.config import (
    BlendingConfig,
    DebugConfig,
    EbsynthParamsConfig,
    PipelineConfig,
)
from ezsynth.engines.pass_runner import SynthesisPassRunner
from ezsynth.precompute import PrecomputeState
from ezsynth.scheduler import SynthesisScheduler
from ezsynth.utils.blend_utils import Blender
from ezsynth.utils.sequence_utils import (
    SynthesisSequence,
    create_directional_sequences,
    create_sequences,
)
from ezsynth.utils.warp_utils import Warp


class _FakeEngine:
    def __init__(self, pipeline_config=None):
        self.ebsynth_config = EbsynthParamsConfig(backend="torch")
        self.pipeline_config = pipeline_config or PipelineConfig(
            use_temporal_nnf_propagation=False
        )
        self.calls = []

    def run(
        self,
        style_img,
        guides,
        modulation_map=None,
        initial_nnf=None,
        output_nnf=False,
        **kwargs,
    ):
        self.calls.append(
            {
                "style_img": style_img,
                "guides": guides,
                "modulation_map": modulation_map,
                "initial_nnf": initial_nnf,
                "output_nnf": output_nnf,
            }
        )
        target = guides[1].target
        error = np.zeros(target.shape[:2], dtype=np.float32)
        return target.copy(), error


def test_pass_runner_uses_precomputed_guides_and_flow(monkeypatch):
    class _FakeContext:
        def __init__(self, engine, style_img, guides):
            self.engine = engine
            self.style_img = style_img

        def run_frame(
            self,
            guides,
            modulation_map=None,
            initial_nnf=None,
            return_error=True,
            output_nnf=False,
        ):
            return self.engine.run(
                self.style_img,
                guides=guides,
                modulation_map=modulation_map,
                initial_nnf=initial_nnf,
                output_nnf=output_nnf,
            )

    monkeypatch.setattr(
        "ezsynth.engines.pass_runner.PreparedSynthesisContext", _FakeContext
    )

    style = np.full((2, 2, 3), 255, dtype=np.uint8)
    content = [
        np.zeros((2, 2, 3), dtype=np.uint8),
        np.full((2, 2, 3), 10, dtype=np.uint8),
    ]
    state = PrecomputeState(
        edge_maps=[frame.copy() for frame in content],
        fwd_flows=[np.zeros((2, 2, 2), dtype=np.float32)],
    )
    engine = _FakeEngine()
    runner = SynthesisPassRunner(
        engine=engine,
        precompute_state=state,
        debug_cfg=DebugConfig(),
    )

    frames, errors, flows, nnfs = runner.run(
        seq=SynthesisSequence(0, 1, SynthesisSequence.MODE_FWD, [0]),
        style_img=style,
        is_forward=True,
        content_frames=content,
    )

    assert len(frames) == 2
    assert len(errors) == 1
    assert flows[0] is state.fwd_flows[0]
    assert nnfs == []
    assert len(engine.calls[0]["guides"]) == 4
    assert engine.calls[0]["guides"][0].weight == engine.ebsynth_config.edge_weight
    np.testing.assert_array_equal(frames[-1], content[-1])


def test_pass_runner_uses_occlusion_modulation(monkeypatch):
    class _FakeContext:
        def __init__(self, engine, style_img, guides):
            self.engine = engine
            self.style_img = style_img

        def run_frame(
            self,
            guides,
            modulation_map=None,
            initial_nnf=None,
            return_error=True,
            output_nnf=False,
        ):
            return self.engine.run(
                self.style_img,
                guides=guides,
                modulation_map=modulation_map,
                initial_nnf=initial_nnf,
                output_nnf=output_nnf,
            )

    monkeypatch.setattr(
        "ezsynth.engines.pass_runner.PreparedSynthesisContext", _FakeContext
    )

    style = np.full((2, 2, 3), 255, dtype=np.uint8)
    content = [
        np.zeros((2, 2, 3), dtype=np.uint8),
        np.full((2, 2, 3), 10, dtype=np.uint8),
    ]
    mask = np.array([[0, 255], [0, 0]], dtype=np.uint8)
    state = PrecomputeState(
        edge_maps=[frame.copy() for frame in content],
        fwd_flows=[np.zeros((2, 2, 2), dtype=np.float32)],
        fwd_occlusion_masks=[mask],
    )
    engine = _FakeEngine(
        PipelineConfig(
            use_temporal_nnf_propagation=False,
            use_flow_occlusion_modulation=True,
            occlusion_modulation_floor=32,
        )
    )
    runner = SynthesisPassRunner(
        engine=engine,
        precompute_state=state,
        debug_cfg=DebugConfig(),
    )

    runner.run(
        seq=SynthesisSequence(0, 1, SynthesisSequence.MODE_FWD, [0]),
        style_img=style,
        is_forward=True,
        content_frames=content,
    )

    modulation = engine.calls[0]["modulation_map"]
    assert modulation[0, 0, 0] == 255
    assert modulation[0, 1, 0] == 32


def test_pass_runner_uses_forward_warping_when_enabled(monkeypatch):
    class _FakeContext:
        def __init__(self, engine, style_img, guides):
            self.engine = engine
            self.style_img = style_img

        def run_frame(
            self,
            guides,
            modulation_map=None,
            initial_nnf=None,
            return_error=True,
            output_nnf=False,
        ):
            return self.engine.run(
                self.style_img,
                guides=guides,
                modulation_map=modulation_map,
                initial_nnf=initial_nnf,
                output_nnf=output_nnf,
            )

    calls = []

    def _fake_forward(self, img, flow, **kwargs):
        calls.append(flow.copy())
        return img.copy()

    monkeypatch.setattr(
        "ezsynth.engines.pass_runner.PreparedSynthesisContext", _FakeContext
    )
    monkeypatch.setattr(Warp, "run_forward_warping", _fake_forward)

    style = np.full((2, 2, 3), 255, dtype=np.uint8)
    content = [
        np.zeros((2, 2, 3), dtype=np.uint8),
        np.full((2, 2, 3), 10, dtype=np.uint8),
    ]
    flow = np.ones((2, 2, 2), dtype=np.float32)
    state = PrecomputeState(
        edge_maps=[frame.copy() for frame in content],
        fwd_flows=[flow],
    )
    engine = _FakeEngine(
        PipelineConfig(
            use_temporal_nnf_propagation=False,
            use_forward_warping=True,
        )
    )

    SynthesisPassRunner(
        engine=engine,
        precompute_state=state,
        debug_cfg=DebugConfig(),
    ).run(
        seq=SynthesisSequence(0, 1, SynthesisSequence.MODE_FWD, [0]),
        style_img=style,
        is_forward=True,
        content_frames=content,
    )

    assert len(calls) == 2
    np.testing.assert_array_equal(calls[0], flow)


def test_scheduler_removes_duplicate_sequence_boundaries(monkeypatch):
    class _FakePassRunner:
        def __init__(self, **kwargs):
            pass

        def run(self, *, seq, style_img, is_forward, content_frames, **kwargs):
            frame = np.full((1, 1, 3), seq.start_frame, dtype=np.uint8)
            next_frame = np.full((1, 1, 3), seq.end_frame, dtype=np.uint8)
            return [frame, next_frame], [], [], []

    monkeypatch.setattr("ezsynth.scheduler.SynthesisPassRunner", _FakePassRunner)

    content = [np.zeros((1, 1, 3), dtype=np.uint8) for _ in range(3)]
    style = [np.zeros((1, 1, 3), dtype=np.uint8)]
    scheduler = SynthesisScheduler(
        engine=_FakeEngine(),
        precompute_state=PrecomputeState(),
        blending_cfg=BlendingConfig(),
        debug_cfg=DebugConfig(),
    )

    frames = scheduler.run(
        content_frames=content,
        style_frames=style,
        style_indices=[0],
    )

    assert [int(frame[0, 0, 0]) for frame in frames] == [0, 2]


def test_directional_sequences_replace_blend_intervals():
    sequences = create_directional_sequences(num_frames=4, style_indices=[0, 2, 3])

    assert [seq.mode for seq in sequences] == [
        SynthesisSequence.MODE_FWD,
        SynthesisSequence.MODE_FWD,
    ]
    assert [seq.style_indices for seq in sequences] == [[0], [1]]


def test_sequences_pair_unsorted_styles_with_their_own_frame():
    blended = create_sequences(num_frames=12, style_indices=[9, 2, 9])

    assert [(s.start_frame, s.end_frame, s.style_indices) for s in blended] == [
        (0, 2, [1]),
        (2, 9, [1, 0]),
        (9, 11, [0]),
    ]
    directional = create_directional_sequences(num_frames=12, style_indices=[9, 2])
    assert [s.style_indices for s in directional] == [[1], [1], [0]]


def test_scheduler_rejects_mismatched_styles_and_indices():
    scheduler = SynthesisScheduler(
        engine=_FakeEngine(),
        precompute_state=PrecomputeState(),
        blending_cfg=BlendingConfig(),
        debug_cfg=DebugConfig(),
    )
    frame = np.zeros((1, 1, 3), dtype=np.uint8)

    with pytest.raises(ValueError, match="style_indices"):
        scheduler.run(
            content_frames=[frame] * 3, style_frames=[frame], style_indices=[0, 2]
        )


@pytest.mark.parametrize("is_forward", [True, False])
@pytest.mark.parametrize("splat", [False, True])
def test_guides_follow_the_content_away_from_the_keyframe(
    monkeypatch, is_forward, splat
):
    """Checked against where a panning image's content really is, not flow signs."""
    if splat:
        pytest.importorskip("taichi")
    shift, n, height, width = 5, 5, 24, 96
    rng = np.random.default_rng(0)
    wide = cv2.GaussianBlur(
        rng.integers(0, 256, (height, width + shift * n, 3), dtype=np.uint8), (0, 0), 3
    )
    # Content moves right by ``shift`` pixels per frame.
    frames = [wide[:, shift * (n - i) :][:, :width].copy() for i in range(n)]
    flow = np.zeros((height, width, 2), dtype=np.float32)
    flow[..., 0] = shift

    class _Context:
        def __init__(self, engine, style_img, guides):
            self.engine = engine

        def run_frame(self, guides, **kwargs):
            return self.engine.run(None, guides)

    monkeypatch.setattr(
        "ezsynth.engines.pass_runner.PreparedSynthesisContext", _Context
    )
    engine = _FakeEngine(PipelineConfig(use_forward_warping=splat))
    if splat:
        engine.ebsynth_config = EbsynthParamsConfig(backend="taichi")
    runner = SynthesisPassRunner(
        engine=engine,
        precompute_state=PrecomputeState(fwd_flows=[flow] * (n - 1), edge_maps=frames),
        debug_cfg=DebugConfig(),
    )
    key = 0 if is_forward else n - 1
    runner.run(
        seq=SynthesisSequence(0, n - 1, SynthesisSequence.MODE_BLN, [0, 1]),
        style_img=frames[key],
        is_forward=is_forward,
        content_frames=frames,
    )

    # Columns whose content is on screen in every frame.
    cols = np.arange(shift * n, width - shift * n)
    order = range(1, n) if is_forward else range(n - 2, -1, -1)
    for target, call in zip(order, engine.calls):
        _, _, position, warped = call["guides"]
        in_keyframe = cols - shift * (target - key)
        want = position.keyframe[8:16, in_keyframe].astype(int)
        assert np.abs(position.target[8:16, cols].astype(int) - want).max() <= 3
        truth = frames[target][8:16, cols].astype(int)
        assert np.abs(warped.target[8:16, cols].astype(int) - truth).mean() < 4


@pytest.mark.parametrize("keep", [False, True])
@pytest.mark.parametrize("solver", ["disabled", "lsqr"])
def test_keep_keyframes_outputs_every_keyframe_as_painted(monkeypatch, keep, solver):
    rng = np.random.default_rng(0)

    class _FakePassRunner:
        def __init__(self, *, engine, precompute_state, debug_cfg):
            pass

        def run(self, *, seq, style_img, is_forward, **kwargs):
            n = seq.end_frame - seq.start_frame
            made = [rng.integers(0, 256, (16, 16, 3), dtype=np.uint8) for _ in range(n)]
            frames = [style_img, *made] if is_forward else [*made, style_img]
            errors = [rng.random((16, 16), dtype=np.float32) for _ in range(n)]
            flows = [np.zeros((16, 16, 2), dtype=np.float32)] * n
            return frames, errors, flows, []

    monkeypatch.setattr("ezsynth.scheduler.SynthesisPassRunner", _FakePassRunner)
    keyframes = [0, 3, 6]
    styles = [rng.integers(0, 256, (16, 16, 3), dtype=np.uint8) for _ in keyframes]
    out = SynthesisScheduler(
        engine=_FakeEngine(),
        precompute_state=PrecomputeState(),
        blending_cfg=BlendingConfig(keep_keyframes=keep, poisson_solver=solver),
        debug_cfg=DebugConfig(),
    ).run(
        content_frames=[np.zeros((16, 16, 3), dtype=np.uint8)] * 7,
        style_frames=styles,
        style_indices=keyframes,
    )

    assert len(out) == 7
    kept = [np.array_equal(out[i], s) for i, s in zip(keyframes, styles)]
    assert kept == [keep, True, True]


def test_blend_masks_follow_the_content():
    blender = Blender(24, 64, backend="torch", poisson_solver="disabled")
    flow = np.zeros((24, 64, 2), dtype=np.float32)
    flow[..., 0] = 6
    masks = [np.zeros((24, 64), dtype=np.uint8) for _ in range(4)]
    masks[0][8:16, 10:20] = 1

    warped = blender.warp_masks([flow] * 3, masks)

    for i, mask in enumerate(warped):
        np.testing.assert_array_equal(mask, np.roll(masks[0], 6 * i, axis=1))
