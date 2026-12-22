import logging
from pathlib import Path

import numpy as np
from tqdm import tqdm

from ezsynth.utils import io_utils
from ezsynth.utils.image_utils import assert_uniform_image_shapes, resize_image_to_match

from .config import ProjectConfig

logger = logging.getLogger(__name__)


class ProjectData:
    """
    Manages all data loading, validation, and saving for an Ezsynth project.
    Acts as the single source of truth for all file I/O operations.
    """

    def __init__(self, config: ProjectConfig):
        self.config = config

        # Define and create necessary directories
        self.content_dir = Path(config.content_dir)
        if isinstance(config.style_path, str):
            self.style_paths = [Path(config.style_path)]
        else:
            self.style_paths = [Path(p) for p in config.style_path]
        self.output_dir = Path(config.output_dir)
        self.cache_dir = Path(config.cache_dir)
        self.mask_dir = Path(config.mask_dir) if config.mask_dir else None
        self.modulation_dir = (
            Path(config.modulation_dir) if config.modulation_dir else None
        )

        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        logger.info("Data Manager Initialized:")
        logger.info(f"  - Content: {self.content_dir}")
        logger.info(f"  - Style: {self.style_paths}")
        logger.info(f"  - Output: {self.output_dir}")
        logger.info(f"  - Cache: {self.cache_dir}")
        for name in ("mask_dir", "modulation_dir"):
            if getattr(self, name):
                logger.warning(
                    f"  - {name} is set, but the pipeline does not use it: "
                    f"{getattr(self, name)}"
                )

        self._content_frames: list[np.ndarray] | None = None
        self._style_frames: list[np.ndarray] | None = None

    def get_content_frames(self) -> list[np.ndarray]:
        """Loads, validates, and caches the content frames from disk."""
        if self._content_frames is None:
            frames = io_utils.load_frames_from_dir(self.content_dir)
            if not frames:
                raise ValueError(f"No content frames found in {self.content_dir}")

            assert_uniform_image_shapes(frames)
            self._content_frames = frames
        return self._content_frames

    def get_style_frames(self) -> list[np.ndarray]:
        """Loads and caches the style frames, optionally resizing them to match content."""
        if self._style_frames is None:
            raw_styles = [io_utils.read_image(p) for p in self.style_paths]

            if self.config.force_style_size:
                logger.info("`force_style_size` is enabled. Resizing styles...")
                reference_frame = self.get_content_frames()[0]
                self._style_frames = [
                    resize_image_to_match(style, reference_frame)
                    for style in raw_styles
                ]
            else:
                self._style_frames = raw_styles

        return self._style_frames

    def save_output_frames(self, frames: list[np.ndarray]):
        """Saves the final stylized frames to the output directory."""
        num_frames = len(frames)
        if num_frames == 0:
            logger.info("No frames to save.")
            return

        logger.info(f"Saving {num_frames} frames to {self.output_dir}...")

        for i, frame in tqdm(
            enumerate(frames),
            total=num_frames,
            desc="Saving Output Frames",
        ):
            filename = self.output_dir / f"{i:05d}.png"
            io_utils.write_image(filename, frame)

        logger.info("All frames saved successfully.")
