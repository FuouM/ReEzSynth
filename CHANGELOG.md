# Changelog

## Unreleased — modernization

### Breaking
- Environment managed by `uv` (`pyproject.toml` + `uv.lock`); `setup.py` removed. Supported Python: 3.10–3.12.
- ComfyUI node package renamed `comfy/` → `reezsynth_nodes/` (it shadowed ComfyUI's own `comfy` package). Node class names and workflows are unchanged.
- Command-line scripts moved into `ezsynth.cli` and exposed as console scripts:
  `run_video.py` → `reezsynth-video`, `prepare_video.py` → `reezsynth-prepare`,
  `fastblend_standalone.py` → `fastblend`, `fastblend_standalone_interpolate.py` → `fastblend-interpolate`.
- FaceBlit is a package: run `python -m FaceBlit.src.faceblit_run` from the repository root (no more `sys.path` edits).
- Removed unused vendored RAFT helpers (`ezsynth/raft/OpticalFlow.py`, `ezsynth/raft/warp.py`, `forward_interpolate`).
- Native extension sources moved `ebsynth_extension/` → `ezsynth/ebsynth_extension/` (now `ezsynth/kernels/synth/cuda_src/`); `ebsynth_torch_loader.py` removed (use `ezsynth.kernels.synth.cuda_loader.ensure_extension_loaded()`).
- The project installs as a package (`uv sync` installs it editable); the root `__init__.py` remains only as the ComfyUI entry point.
- The prototype `ebsynth_torch` wheel in Releases no longer matches the supported PyTorch; wheels without `compiled_with_cuda()` are treated as CPU-only.
- Compute kernels are grouped by operation family under `ezsynth/kernels/`, one module per backend:
  - `synth` (`cuda`, `torch`, `taichi`, `wgpu`): was `ezsynth/engines/backends/`, `ezsynth/torch_ops/`, `ezsynth/ebsynth_extension/` (now `kernels/synth/cuda_src/`) and `ezsynth/native.py` (now `kernels/synth/cuda_loader.py`). Each module's class is `Backend`; `kernels.synth.create(backend, ...)` builds it.
  - `fastblend` (`cuda`, `cupy`, `taichi`, `wgpu`): was `FastBlend/src/backends/`, `FastBlend/fastblend_extension/` (now `kernels/fastblend/cuda_src/`) and `FastBlend/src/runtime/`. Each module has `PyramidPatchMatcher` and `staging_device()`; `resolve()` / `build_pyramid_matcher()` replace `resolve_fastblend_backend` / `build_pyramid_patch_matcher`.
  - `imageops` (`opencv`, `taichi`, `wgpu`): was `ezsynth/utils/image_ops.py` and `ezsynth/engines/backends/taichi_ops.py`.
  - `faceblit` (`numpy`, `numba`, `torch`, `taichi`): was `FaceBlit/src/backends/` (`torch_backend_numpy.py`, `torch_backend_numba.py`, `torch_backend.py`, `taichi_backend.py`); `commons.py` moved to `FaceBlit/src/commons.py`.
  - `ezsynth.utils.wgpu_runtime` owns the `ezsynth_wgpu` import; `get_auto_torch_device` is in `ezsynth.utils.torch_device`; `grid_sample_bilinear_pixel` is `ezsynth.flow.grid_sample`.
- Fail fast instead of substituting: the Taichi image ops raise on nearest-neighbour warps (NNF propagation warps on OpenCV or wgpu), `poisson_solver="taichi-cg"` without Taichi raises (it returned zeros), and `Warp` accepts only linear or nearest interpolation.
- `wgpu` is the default synthesis backend (config, `RunConfig`, ComfyUI nodes, `warp_video` tools) and a core dependency: `uv sync` and `requirements.txt` install the v0.1.0 release wheel on Windows x64, Linux x86_64 and Apple Silicon. FastBlend `auto` picks wgpu, then Taichi, then CuPy, and no longer JIT-builds the CUDA extension (request `cuda` for it). The ComfyUI requirements no longer include Taichi.
- `ninja` moved to the `cuda` extra and `scipy` to the `scipy` extra (also pulled in by `pyamg`). The default `lsqr` Poisson solver runs on NumPy (matrix-free conjugate gradients on the same system, about 1000x closer to the exact solution than SciPy's `lsqr` and faster); `lsmr`, `cg` and `amg` need SciPy and fail at start-up without it.
- `RunConfig(use_lsqr=...)` is replaced by `RunConfig(poisson_solver=...)` (any `BlendingConfig.poisson_solver` value); `use_lsqr` was silently ignored. `Ezsynth` now passes `RunConfig.alpha` to the pipeline (it always used 0.75).
- Synthesis options are checked against `ezsynth/kernels/synth/capabilities.py` (shared with the ComfyUI nodes) before a backend is built: `precision="float16"|"bfloat16"` on a backend other than `torch` now raises instead of being ignored.
- Cross-backend tests are one file per kernel family (`test_synth_parity.py`, `test_imageops_parity.py`, `test_fastblend_parity.py`, replacing `test_wgpu_backend.py`, `test_wgpu_image_ops.py` and `FastBlend/tests/`); each backend runs when it can on the machine, the JIT-built `cuda` extensions with `EZSYNTH_TEST_JIT=1`. Known divergences are strict xfails: the cuda extension's bilateral votes and `n_size_step > 1` error maps differ from Taichi/wgpu/torch.
- Unused code removed:
  - Modules: `ezsynth.service`, `ezsynth.output`, `ezsynth.integration_io`, `ezsynth.pyramid`, `ezsynth.edge.edge_detection`, `ezsynth.engines.edge_engine`, `ezsynth.utils.mask_utils`.
  - ezsynth API: `GuideObject.load_guide` (use `load_guide`), `ProjectData.from_config` / `get_mask_frames` / `get_modulation_frames`, the `ezsynth.consts` mirror of the native extension state (use `kernels.synth.cuda_loader`), the unread `EZSYNTH_TORCH_COMPILE_MASK_OPS` variable.
  - Unused RAFT / NeuFlow layers; FastBlend `InterpolationModeSingleFrameRunner`; FaceBlit `utils_io` helpers and the `build_nnf_dfs_voting_*` wrappers (the numpy one could not run).
  - Torch kernel helpers: `compute_patch_stats`, `extract_patches_from_coords`, `compute_omega_scores`, `unfold_omega_patches`.
- `SynthesisPipeline(configs, data)` takes a `MainConfig`, which replaces the duplicate `SynthesisConfigs`; `configs_from_yaml` / `configs_from_mapping` return `MainConfig`. `RunConfig` is a dataclass (same fields and order).
- Flow caches use `save_array_cache` / `load_cached_arrays` (`save_flow_cache` / `load_cached_flow` removed). FastBlend config builders raise `TypeError` on unknown keys.
- `reezsynth-video` and `reezsynth-prepare` exit non-zero on failure (they logged the error and exited 0); a missing or unreadable video, or a failed frame write, raises.
- The `neuflow` extra is gone: NeuFlow no longer inherits the unused Hugging Face `PyTorchModelHubMixin` (weights always load from `models/neuflow/*.pth`), so `huggingface-hub` is not needed and the ComfyUI video node no longer asks for it.

### Fixed
- Positional guide: content keeps the coordinates it had in the keyframe for the whole pass. The forward pass moved the map the wrong way, and both passes restarted it from the keyframe on every frame, so the guide drifted with distance. Blend masks between keyframes also followed the flow the wrong way. The web port and the hole refinement of `warp_video.adaptive` had the same errors.
- Classic edge guide: strong edges (residual above 127) saturate at white; they wrapped around to dark in `uint8`. The web port follows.
- Styles stay paired with their own frame when `style_indices` is unsorted or has repeats; a different number of styles and indices raises before any work.
- `poisson_solver="seamless"` blends in the backward pass; its 0/1 mask was read as 1/255, so it returned the forward frame.
- Blend masks survive forward warping (partial splats were truncated to 0, shrinking them every frame).
- `use_flow_occlusion_modulation` works on every backend: the 3-channel map is expanded to one channel per guide channel. wgpu and torch raised, Taichi and `cuda` read past the map.
- FastBlend: the 2 GB frame cache no longer evicts frames of the current batch (`KeyError`). Interpolation leaves keyframes out of matching and of the progress total, keeps the backend of a passed config, and reports images too small for the pyramid.
- `fastblend-interpolate` uses the keyframe files it matched by number and accepts numbers shorter than five digits; both FastBlend CLIs exit non-zero on failure.
- Flow, edge and occlusion caches are recomputed when the flow engine/model, edge method or frame size changes (`settings.json` in the cache folder; caches without one are still used). Changed frame content still needs a new folder or `force_recompute_*`.
- PAGE / PST edges run without CUDA, and a PAGE result phycv returns as NaN becomes an empty edge map; the torch backend honours `device`; images smaller than the patch pyramid raise a clear error; an all-zero flow no longer alters the shared positional guide; `mask_dir` / `modulation_dir` log that the pipeline does not use them.
- FaceBlit: even `blend_sigma` values, faces at the frame border, mirrored saved appearance guides, and a clear error for Taichi with styles above 1024 px.

### Added
- `blending.keep_keyframes` (also in `RunConfig` and the ComfyUI video config): output every keyframe exactly as painted. Off by default, where a keyframe on frame 0 is blended.
- GPU memory budget: outside ComfyUI, the PyTorch CUDA allocator is capped from the memory free at startup, keeping 1.5 GiB for other applications (`EZSYNTH_GPU_MEMORY_*` overrides).
- Torch backend picks a memory-bounded patch strategy automatically when full-image patch tensors would not fit the budget (`EZSYNTH_TORCH_PATCH_STRATEGY=auto|materialized|bounded`, `EZSYNTH_TORCH_PATCH_BUDGET_MB`). Stylit/Face Style examples now run in ~2 GiB instead of OOMing above 10 GiB.
- Library messages go through `logging` (CLIs configure it; `EZSYNTH_LOG_LEVEL` overrides the level).
- `ezsynth.utils.taichi_runtime`: one Taichi runtime shared by ezsynth, FastBlend and FaceBlit.
- CI (ruff + pytest on Linux), pre-commit hooks, `NOTICE` for bundled third-party code, ComfyUI and development docs.
- Synthesis options `cost_function="sad"`, `search_mode="jfa"|"multicand"` (with `multicand_k` 2–8) and `precision="float16"|"bfloat16"` for the torch and Taichi backends (`run_img_synth.py` flags `--cost-function`, `--search-mode`, `--multicand-k`, `--precision`). The native `cuda` backend rejects them with a clear error. Votes stay float32.
- ComfyUI: FastBlend Interpolate and FaceBlit nodes with example workflows; ComfyUI progress bar, Cancel support and model offloading before synthesis; nodes that need a missing optional package stop with the `pip install` command.
- `wgpu` backend for EbSynth and FastBlend (`rust/`, Rust + WebGPU via wgpu 30): runs on Vulkan, DX12 and Metal with any GPU vendor and no CUDA toolkit. Implements every option of the Taichi backend (ssd/ncc/sad, bilateral, `n_size_step`, modulation, patchmatch/jfa/multicand, weighted/plain votes) with bit-identical votes and error maps on the deterministic path; about 10x faster than Taichi and faster than the native CUDA extension. Python module `ezsynth_wgpu` (abi3 wheels on GitHub Releases, or `pip install ./rust/ezsynth-wgpu` from source); config/CLI/node backend option `wgpu`; FastBlend `auto` prefers it after the native extension (ComfyUI node: first when installed).
- With the `wgpu` backend the video pipeline's image ops run on WebGPU too: backward flow warping (OpenCV 5 `remap` results), forward splatting and pull-push hole filling (Taichi kernel results), histogram blending (OpenCV path; Lab conversion within two 8-bit levels) and flow occlusion masks (identical to OpenCV). Forward warping no longer needs Taichi there. `ezsynth_wgpu` exposes them as `warp`, `forward_splat`, `pull_push`, `hist_blend` and `occlusion_masks`; the `warp_video` tools take `--image-ops taichi|wgpu`.
- Browser front end (`web/`, `rust/ebsynth-web`): Solid + Vite app on the SoulWindow design system with three WebGPU modes: single-image EbSynth, FastBlend keyframe interpolation and FastBlend deflicker of a stylized video. Video is decoded and encoded in the browser (WebCodecs via mediabunny); results save as MP4/WebM, a PNG zip or single frames. `ebsynth-web` exposes the FastBlend pyramid matcher (`WebSynth.fastBlend`) on the same device; the runners are ported to TypeScript with unit tests. Built with `npm run wasm && npm run build` in `web/`; CI builds and checks it. Keyframe mode can also run EbSynth per frame with the video pipeline's defaults (NCC cost; edge, colour, positional and temporal guides; forward/backward passes combined like ezsynth's Blender: lower-error selection, mask propagation along flow, Lab histogram blend and Poisson fusion; optional FastBlend deflicker), with NeuFlow optical flow through ONNX Runtime Web (`web/export_neuflow.py` exports the model); drag and drop, a before/after split view and remembered settings.
- Local Rust toolchain scripts (`setup_env.ps1`, `env.ps1`); CI checks rustfmt, clippy (native and wasm32) and WGSL validation, builds `ezsynth-wgpu` wheels, and attaches them to the GitHub Release of each pushed `v*` tag.

### Changed
- Works with NumPy 2, OpenCV 5, current PyTorch (checkpoints load with `weights_only=True`).
- `import ezsynth.api` no longer imports phycv, torchvision, scipy, taichi or pyamg.
- RAFT autocast follows the input device and its `mixed_precision` flag.
- Example media tracked with Git LFS.
- Repository formatted with ruff 0.17; wider lint rule set.
- Native extensions: single lazy loader (`ezsynth.kernels.synth.cuda_loader`); kernels launch on PyTorch's current stream with device guards and launch checks; no per-level device sync; `.cu` files are torch-free (nvcc C++17) while host glue uses PyTorch's C++ standard, so CUDA 12.4 builds against torch ≥ 2.12; portable host flags (`EZSYNTH_NATIVE_ARCH=1` opts in to native tuning).
- FastBlend `is_available()` returns False (cached) instead of raising when its CUDA build fails.
- ComfyUI nodes and example workflows default to the Taichi backend (about 10x faster than pure PyTorch at full resolution); `taichi` is in `requirements.txt`. The video workflow uses ComfyUI's core video load/save nodes.
- Initial NNF is seeded (2024), so repeated runs give identical output.
- Torch patch planner always keeps `EZSYNTH_GPU_MEMORY_RESERVE_MB` free (also inside ComfyUI, where no allocator cap is set) and materializes patch grids only up to 2 GiB. The bounded strategy computes dense SSD/SAD/NCC costs straight from pixel gathers (same values, ~20% faster than before).
- `phycv` is optional for ComfyUI installs (only the PAGE/PST edge methods use it).
- `Warp` / `PositionalGuide` take `engine="opencv"|"taichi"|"wgpu"` instead of `use_taichi`; `hist_blender` takes `engine` instead of `use_taichi`. Forward splatting on the OpenCV engine raises instead of silently falling back to backward warping, and a missing Taichi raises instead of switching to OpenCV.
- Torch backend about 14% faster: no allocator cache flush per search-vote iteration, per vote or per random-search radius; propagation updates omega once per step.

### Fixed
- `run_img_synth.py` passed `GuideObject`s where `ImageSynth.run` expects `(source, target, weight)` tuples.
- RAFT on CUDA machines with `device="cpu"` (DataParallel wrapper).
- Stale FastBlend Taichi parity "test" that never asserted; stale warp test.
- NaN optical flow from RAFT on inputs smaller than ~128 px (division by zero at 1-pixel correlation levels).
- `ezsynth/ebsynth_extension/dispatch.cpp` had been overwritten by a copy of `dispatch.h`, so the native extension could not link.
- FastBlend pyramid matchers crashed on construction (property called as a function).
- FaceBlit landmark detection allocated ~9 GiB of cuDNN workspace under PyTorch's `cudaMallocAsync` allocator (ComfyUI's default); cuDNN is disabled around FAN inference (peak now ~0.8 GiB).
- Taichi bilateral voting produced a black first estimate at every pyramid level (the initial vote's output aliased its centre-colour input).
- FastBlend temporal tracking (`tracking_window_size > 0`) crashed on the backward shift (batch-size mismatch).
- Taichi backward warping of multi-channel images failed to compile (a conditional expression evaluated both array ranks); the Taichi push pass read past the coarse level on odd image sizes.
- Torch backend: bilateral weights and `n_size_step > 1` costs now follow the Taichi/WebGPU definition (`patch_ops.compute_patch_cost_sampled`: centre-relative luma weights on source and target, NCC on weighted moments, unnormalized sums; bilateral vote skips samples outside the source and weighs by luma distance to the pixel's own match). Its outputs matched neither Taichi/WebGPU nor the cuda extension before. Propagation no longer moves stopped (masked) pixels, which also left the omega counts out of step.
