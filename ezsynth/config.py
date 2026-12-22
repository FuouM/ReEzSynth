from typing import Literal

from pydantic import BaseModel, Field, model_validator

from .flow.types import (
    NEUFLOW_FLOW_MODELS,
    RAFT_FLOW_MODELS,
    FlowEngineName,
    FlowModelName,
    OpenCvFlowMethod,
    TorchVisionRaftModel,
)


class ProjectConfig(BaseModel):
    name: str = "DefaultProject"
    # --- REQUIRED PATHS ---
    content_dir: str
    style_path: str | list[str]
    style_indices: list[int]
    output_dir: str
    # --- OPTIONAL PATHS ---
    mask_dir: str | None = None
    modulation_dir: str | None = None
    # --- CACHING ---
    cache_dir: str = "cache/DefaultProject"
    force_recompute_flow: bool = False
    force_recompute_edge: bool = False
    force_style_size: bool = True


class PrecomputationConfig(BaseModel):
    flow_engine: FlowEngineName = "NeuFlow"
    # Interpretation depends on ``flow_engine`` (RAFT vs NeuFlow checkpoint names).
    flow_model: FlowModelName = "neuflow_mixed"
    edge_method: Literal["Classic", "PAGE", "PST"] = "Classic"
    opencv_flow_method: OpenCvFlowMethod = "DIS"
    torchvision_flow_model: TorchVisionRaftModel = "raft_large"

    @model_validator(mode="after")
    def _flow_model_matches_engine(self):
        if self.flow_engine == "RAFT" and self.flow_model not in RAFT_FLOW_MODELS:
            raise ValueError(
                f"flow_model {self.flow_model!r} is not a RAFT checkpoint name {RAFT_FLOW_MODELS}"
            )
        if self.flow_engine == "NeuFlow" and self.flow_model not in NEUFLOW_FLOW_MODELS:
            raise ValueError(
                f"flow_model {self.flow_model!r} is not a NeuFlow checkpoint name {NEUFLOW_FLOW_MODELS}"
            )
        return self


class PipelineConfig(BaseModel):
    pyramid_levels: int = 1
    use_residual_transfer: bool = True
    alpha: float = Field(0.75, ge=0.0, le=1.0)
    use_temporal_nnf_propagation: bool = False
    use_sparse_feature_guide: bool = False
    use_pseudo_endpoint_styles: bool = False
    pseudo_endpoint_use_blending: bool = False
    pseudo_endpoint_mode: Literal["dfs", "synthesis"] = "dfs"
    pseudo_endpoint_dfs_content_threshold: float = 35.0
    pseudo_endpoint_dfs_offset_threshold: float = 3.0
    pseudo_endpoint_dfs_min_region_size: int = 16
    pseudo_endpoint_dfs_inpaint_radius: int = 3
    use_flow_occlusion_masks: bool = False
    use_flow_occlusion_modulation: bool = False
    use_flow_occlusion_fill: bool = False
    use_flow_occlusion_refine: bool = False
    occlusion_consistency_alpha: float = 0.01
    occlusion_consistency_beta: float = 0.5
    occlusion_mask_dilate: int = 1
    occlusion_use_coverage_mask: bool = True
    occlusion_modulation_floor: int = Field(64, ge=0, le=255)
    occlusion_fill_radius: int = 3
    occlusion_fill_feather: int = 5
    occlusion_refine_feather: int = 5
    use_forward_warping: bool = False


class BlendingConfig(BaseModel):
    poisson_solver: Literal[
        "lsqr",
        "lsmr",
        "cg",
        "amg",
        "seamless",
        "taichi-cg",
        "disabled",
    ] = "lsqr"
    poisson_maxiter: int | None = None
    poisson_grad_weight_l: float = 2.5  # Gradient weight for L channel
    poisson_grad_weight_ab: float = 0.5  # Gradient weight for a/b channels
    # Output every keyframe exactly as painted. Off, a keyframe on frame 0 is blended.
    keep_keyframes: bool = False
    use_taichi_ops: bool = False
    use_forward_warping: bool = False


class EbsynthParamsConfig(BaseModel):
    uniformity: float = 3500.0
    patch_size: int = 7
    vote_mode: Literal["weighted", "plain"] = "weighted"
    search_vote_iters: int = 12
    patch_match_iters: int = 6
    stop_threshold: int = 5
    # New: Skip random search for patches with SSD error below this. 0.0 disables.
    search_pruning_threshold: float = 50.0
    # Bilateral parameters
    use_bilateral: bool = False
    sigma_spatial: float = 4.0
    sigma_color: float = 10.0
    n_size_step: int = 1
    # Patch cost: sum of squared differences, normalized cross-correlation (style
    # channels; guides stay SSD) or sum of absolute differences (L1).
    cost_function: Literal["ssd", "ncc", "sad"] = "ssd"
    # Correspondence search (torch / taichi backends; the native backend supports
    # "patchmatch" only). See ``consts.SEARCH_MODE_*``.
    search_mode: Literal["patchmatch", "jfa", "multicand"] = "patchmatch"
    # Matches kept per pixel in "multicand" mode (best match + k-1 alternatives).
    multicand_k: int = Field(3, ge=2, le=8)
    # Torch backend: storage dtype of patch grids. Costs, errors and votes are
    # computed in float32; uint8 inputs are exact in all three dtypes.
    precision: Literal["float32", "float16", "bfloat16"] = "float32"
    # New: Backend for synthesis operations.
    backend: Literal["cuda", "torch", "taichi", "wgpu"] = "wgpu"
    # New: Device for synthesis (allows CPU with C++ extension)
    device: str | None = None  # None for auto-detect, or "cpu"/"cuda"
    extra_pass_3x3: bool = False
    edge_weight: float = 1.0
    image_weight: float = 6.0
    pos_weight: float = 2.0
    warp_weight: float = 0.5
    sparse_anchor_weight: float = 10.0
    # New: Use optimized index_vector CPU backend (if available)
    use_optimization: bool = True


class DebugConfig(BaseModel):
    save_flow_viz: bool = False
    flow_viz_dir: str = "debug/flow_viz"
    save_occlusion_debug: bool = False
    occlusion_debug_dir: str = "debug/occlusion"


class MainConfig(BaseModel):
    project: ProjectConfig
    precomputation: PrecomputationConfig
    pipeline: PipelineConfig
    blending: BlendingConfig = Field(default_factory=BlendingConfig)
    ebsynth_params: EbsynthParamsConfig
    debug: DebugConfig = Field(default_factory=DebugConfig)
