"""
utils.py — shared helpers for the Sentinel-2 crop health clustering pipeline.
"""
import os
import glob
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUT_DIR  = os.path.join(BASE_DIR, "outputs")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(OUT_DIR,  exist_ok=True)

# Sentinel-2 L2A DN → surface reflectance (processing baseline ≥ N0400)
# reflectance = DN * SCALE + OFFSET
SCALE  =  0.0001
OFFSET = -0.1


def find_safe():
    """Search current dir then parent dir for a *.SAFE folder."""
    for search_dir in [BASE_DIR, os.path.dirname(BASE_DIR)]:
        hits = glob.glob(os.path.join(search_dir, "*.SAFE"))
        if hits:
            return hits[0]
    raise FileNotFoundError(
        "No *.SAFE directory found in project folder or its parent. "
        "Place the Sentinel-2 .SAFE folder next to this script."
    )


def find_granule(safe_dir):
    hits = glob.glob(os.path.join(safe_dir, "GRANULE", "L2A_*"))
    if not hits:
        raise FileNotFoundError(f"No granule directory inside {safe_dir}")
    return hits[0]


def band_path(granule, resolution, band_code):
    """Return file path for a specific band at a given resolution (10/20/60)."""
    pattern = os.path.join(
        granule, "IMG_DATA", f"R{resolution}m", f"*_{band_code}_{resolution}m.jp2"
    )
    hits = glob.glob(pattern)
    if not hits:
        raise FileNotFoundError(
            f"Band {band_code} at {resolution}m not found under {granule}"
        )
    return hits[0]


def read_band(path, apply_scale=True):
    """Read a single-band .jp2 file; return (array float32, transform, profile)."""
    try:
        import rasterio
    except ImportError:
        raise ImportError("rasterio is required. Install with: pip install rasterio")

    with rasterio.open(path) as src:
        arr = src.read(1).astype(np.float32)
        transform = src.transform
        profile = src.profile.copy()

    if apply_scale:
        arr = arr * SCALE + OFFSET
        # pixels with DN=0 are no-data; after offset they become -0.1 → set NaN
        arr = np.where(arr < -0.05, np.nan, arr)

    return arr, transform, profile


def read_scl(path):
    """Read Scene Classification Layer (integer, no scaling)."""
    try:
        import rasterio
    except ImportError:
        raise ImportError("rasterio is required. Install with: pip install rasterio")

    with rasterio.open(path) as src:
        return src.read(1).astype(np.uint8), src.transform, src.profile.copy()
