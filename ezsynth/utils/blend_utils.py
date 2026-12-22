# ezsynth/utils/blend_utils.py

import logging

import numpy as np
from tqdm import tqdm

from ..kernels.imageops import resolve_exact_ops, resolve_image_ops
from .blend_logic import Reconstructor, hist_blender
from .progress import report_progress
from .warp_utils import Warp

logger = logging.getLogger(__name__)


class Blender:
    def __init__(
        self,
        height,
        width,
        poisson_solver="lsqr",
        poisson_maxiter=None,
        poisson_grad_weight_l=2.5,
        poisson_grad_weight_ab=0.5,
        use_taichi_ops=False,
        use_forward_warping=False,
        backend="wgpu",
    ):
        engine = resolve_image_ops(
            backend, gpu_ops=use_taichi_ops or use_forward_warping
        )
        self.warp = Warp(height, width, engine=engine)
        self.hist_engine = resolve_exact_ops(backend)
        self.use_forward_warping = use_forward_warping
        self.reconstructor = Reconstructor(
            solver=poisson_solver,
            poisson_maxiter=poisson_maxiter,
            grad_weights=[
                poisson_grad_weight_l,
                poisson_grad_weight_ab,
                poisson_grad_weight_ab,
            ],
        )

    def create_selection_masks(
        self, err_fwd: list[np.ndarray], err_bwd: list[np.ndarray]
    ) -> list[np.ndarray]:
        err_fwd_arr = np.array(err_fwd)
        err_bwd_arr = np.array(err_bwd)
        selection_masks = np.where(err_fwd_arr < err_bwd_arr, 0, 1).astype(np.uint8)
        return list(selection_masks)

    def warp_masks(
        self, flows_fwd: list[np.ndarray], masks: list[np.ndarray]
    ) -> list[np.ndarray]:
        warped_masks = []
        prev_mask = np.zeros_like(masks[0])
        for i, mask in tqdm(
            enumerate(masks), total=len(masks), desc="Warping blend masks"
        ):
            if i == 0:
                warped_prev_mask = prev_mask
            elif self.use_forward_warping:
                warped_prev_mask = self.warp.run_forward_warping(
                    # Float splat: uint8 output would truncate partial coverage to 0.
                    prev_mask.astype(np.float32),
                    flows_fwd[i - 1],
                )
            else:
                # flows_fwd[i - 1] leads to this frame: sample back along it.
                warped_prev_mask = self.warp.run_warping_float_map(
                    prev_mask,
                    -flows_fwd[i - 1],
                )

            final_mask = np.where(
                (warped_prev_mask > 0.5) & (mask == 0), 1, mask
            ).astype(np.uint8)

            prev_mask = final_mask
            warped_masks.append(final_mask)
        return warped_masks

    def run(self, fwd_frames, bwd_frames, fwd_errors, bwd_errors, fwd_flows):
        logger.info("Starting blend process...")

        num_blend_frames = len(fwd_errors)
        if num_blend_frames <= 0:
            return []

        selection_masks = self.create_selection_masks(fwd_errors, bwd_errors)

        warped_selection_masks = self.warp_masks(fwd_flows, selection_masks)

        hist_blends = []
        for i in tqdm(range(num_blend_frames), desc="Histogram Blending"):
            report_progress("histogram blending", i, num_blend_frames)
            # --- REPLICATING OLD LOGIC ---
            # The old code paired the error/mask for frame `i+1` with the styled result from frame `i`.
            # This creates a blended result for the keyframe itself.
            hist_blends.append(
                hist_blender(
                    fwd_frames[i],
                    bwd_frames[i],
                    warped_selection_masks[i],
                    engine=self.hist_engine,
                )
            )

        # The reconstructor also gets the full, misaligned frame lists.
        # It will produce N-1 blended frames, starting with a blend for the keyframe's index.
        final_blends = self.reconstructor.run(
            hist_blends,
            style_fwd=fwd_frames,
            style_bwd=bwd_frames,
            err_masks=warped_selection_masks,
        )

        logger.info("Blending complete.")
        return final_blends
