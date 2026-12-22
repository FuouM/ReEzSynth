import json
import logging
from pathlib import Path

import numpy as np
from tqdm import tqdm

from .io_utils import write_image

logger = logging.getLogger(__name__)

CACHE_SETTINGS_FILE = "settings.json"


def expected_cache_paths(
    cache_dir: Path, extension: str, num_expected: int
) -> list[Path]:
    """Return the exact numbered cache files expected for a complete cache hit."""
    return [cache_dir / f"{i:05d}.{extension}" for i in range(num_expected)]


def has_exact_cache_files(cache_dir: Path, extension: str, num_expected: int) -> bool:
    """Return true only when cache files exactly match the expected numbered set."""
    if num_expected < 0 or not cache_dir.exists():
        return False

    expected = expected_cache_paths(cache_dir, extension, num_expected)
    actual = sorted(cache_dir.glob(f"*.{extension}"))
    return actual == expected and all(path.is_file() for path in expected)


def cache_settings_match(cache_dir: Path, settings: dict | None) -> bool:
    """False when the cache was written with other ``settings``.

    Caches without a settings file (written by earlier versions) count as matching.
    """
    path = cache_dir / CACHE_SETTINGS_FILE
    if settings is None or not path.is_file():
        return True
    try:
        return json.loads(path.read_text(encoding="utf-8")) == settings
    except ValueError:
        return False


def save_cache_settings(cache_dir: Path, settings: dict | None) -> None:
    """Record the ``settings`` a cache was computed with."""
    if settings is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        path = cache_dir / CACHE_SETTINGS_FILE
        path.write_text(json.dumps(settings, sort_keys=True), encoding="utf-8")


def _clear_cache_files(cache_dir: Path, extension: str) -> None:
    for path in cache_dir.glob(f"*.{extension}"):
        path.unlink()


def load_cached_arrays(cache_dir: Path):
    logger.info(f"Loading arrays from cache: {cache_dir}")
    array_paths = sorted(cache_dir.glob("*.npy"))
    return [np.load(p) for p in tqdm(array_paths, desc="Loading Cached Arrays")]


def save_array_cache(arrays, cache_dir: Path):
    logger.info(f"Saving {len(arrays)} arrays to cache: {cache_dir}")
    cache_dir.mkdir(parents=True, exist_ok=True)
    _clear_cache_files(cache_dir, "npy")
    for i, array in enumerate(tqdm(arrays, desc="Saving Array Cache")):
        np.save(cache_dir / f"{i:05d}.npy", array)


def save_edge_map_cache(edge_maps, cache_dir: Path):
    logger.info(f"Saving {len(edge_maps)} edge maps to cache: {cache_dir}")
    cache_dir.mkdir(parents=True, exist_ok=True)
    _clear_cache_files(cache_dir, "png")
    for i, edge_map in enumerate(edge_maps):
        write_image(cache_dir / f"{i:05d}.png", edge_map)
