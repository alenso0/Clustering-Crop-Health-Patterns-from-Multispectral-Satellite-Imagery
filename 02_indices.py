"""
02_indices.py
Load Sentinel-2 R20m bands, compute 7 spectral indices, apply SCL vegetation
mask, and save the valid-pixel feature array to data/indices.npz.

Indices computed (all range approximately –1 to 1 unless noted):
  NDVI  – vegetation density (NIR-Red ratio)
  EVI   – enhanced vegetation; less saturated than NDVI in dense canopy
  SAVI  – soil-adjusted vegetation; robust when bare soil is exposed
  NDWI  – vegetation water content (Green-NIR ratio)
  NDRE  – red-edge chlorophyll; detects early stress 2-3 weeks before NDVI
  LSWI  – land surface water index (NIR-SWIR)
  CIre  – chlorophyll index red-edge (B7/B5 – 1); Sentinel-2 unique

Run: python 02_indices.py
"""
import os
import sys
import time
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import (find_safe, find_granule, band_path,
                   read_band, read_scl, DATA_DIR, OUT_DIR)

# SCL classes to keep: 4=Vegetation, 5=Bare/Not-vegetated (stressed bare crops)
VALID_SCL = {4, 5}

INDEX_NAMES = ["NDVI", "EVI", "SAVI", "NDWI", "NDRE", "LSWI", "CIre"]


def safe_ndvi(a, b):
    """(a – b) / (a + b) clipped to [–1, 1]."""
    denom = a + b
    denom = np.where(np.abs(denom) < 1e-6, 1e-6, denom)
    return np.clip((a - b) / denom, -1.0, 1.0)


def compute_all(b02, b03, b04, b05, b07, b8a, b11):
    NDVI = safe_ndvi(b8a, b04)

    evi_num   = b8a - b04
    evi_denom = b8a + 6.0 * b04 - 7.5 * b02 + 1.0
    evi_denom = np.where(np.abs(evi_denom) < 1e-6, 1e-6, evi_denom)
    EVI  = np.clip(2.5 * evi_num / evi_denom, -1.0, 1.0)

    savi_denom = b8a + b04 + 0.5
    savi_denom = np.where(np.abs(savi_denom) < 1e-6, 1e-6, savi_denom)
    SAVI = np.clip(1.5 * (b8a - b04) / savi_denom, -1.0, 1.0)

    NDWI = safe_ndvi(b03, b8a)
    NDRE = safe_ndvi(b8a, b05)
    LSWI = safe_ndvi(b8a, b11)

    cire_denom = np.where(np.abs(b05) < 1e-6, 1e-6, b05)
    CIre = np.clip(b07 / cire_denom - 1.0, -1.0, 10.0)

    return NDVI, EVI, SAVI, NDWI, NDRE, LSWI, CIre


def main():
    t0 = time.time()
    safe = find_safe()
    gran = find_granule(safe)
    print(f"Scene: {os.path.basename(safe)}")
    print("Loading R20m bands …")

    b02, transform, profile = read_band(band_path(gran, 20, "B02"))
    b03, _, _ = read_band(band_path(gran, 20, "B03"))
    b04, _, _ = read_band(band_path(gran, 20, "B04"))
    b05, _, _ = read_band(band_path(gran, 20, "B05"))
    b07, _, _ = read_band(band_path(gran, 20, "B07"))
    b8a, _, _ = read_band(band_path(gran, 20, "B8A"))
    b11, _, _ = read_band(band_path(gran, 20, "B11"))
    scl, _, _ = read_scl(band_path(gran, 20, "SCL"))

    print(f"  Shape: {b04.shape[0]} × {b04.shape[1]} px  "
          f"({b04.shape[0]*20/1000:.0f} × {b04.shape[1]*20/1000:.0f} km)")
    print(f"  Loaded in {time.time()-t0:.1f} s")

    print("Computing spectral indices …")
    NDVI, EVI, SAVI, NDWI, NDRE, LSWI, CIre = compute_all(
        b02, b03, b04, b05, b07, b8a, b11
    )

    # SCL vegetation mask
    veg_mask = np.isin(scl, list(VALID_SCL))
    valid_pct = veg_mask.sum() / veg_mask.size * 100
    print(f"  Valid pixels (veg + bare): {veg_mask.sum():,}  ({valid_pct:.1f}% of scene)")

    # Stack → (H, W, 7)
    stack = np.stack([NDVI, EVI, SAVI, NDWI, NDRE, LSWI, CIre], axis=2)

    # Extract pixel coordinates and feature vectors
    rows, cols = np.where(veg_mask)
    features   = stack[rows, cols, :]   # shape: (N_valid, 7)

    # Drop rows with any NaN / Inf (e.g. from band no-data edges)
    finite_mask = np.isfinite(features).all(axis=1)
    rows     = rows[finite_mask]
    cols     = cols[finite_mask]
    features = features[finite_mask]
    print(f"  Clean pixels after NaN removal: {len(rows):,}")

    # Save
    out_path = os.path.join(DATA_DIR, "indices.npz")
    np.savez_compressed(
        out_path,
        rows=rows,
        cols=cols,
        features=features,
        image_shape=np.array(b04.shape),
        index_names=np.array(INDEX_NAMES),
    )
    print(f"  Saved → {out_path}")

    # Print per-index statistics
    print("\nIndex statistics (valid pixels):")
    print(f"  {'Index':6s}  {'Mean':>7s}  {'Std':>7s}  {'Min':>7s}  {'Max':>7s}")
    for i, name in enumerate(INDEX_NAMES):
        v = features[:, i]
        print(f"  {name:6s}  {v.mean():7.3f}  {v.std():7.3f}  {v.min():7.3f}  {v.max():7.3f}")

    # Visualise all 7 index maps
    arrays = [NDVI, EVI, SAVI, NDWI, NDRE, LSWI, CIre]
    cmaps  = ["RdYlGn", "RdYlGn", "RdYlGn",
              "RdBu",   "RdYlGn", "RdBu", "RdYlGn"]
    vlims  = [(-0.2, 1.0)] * 3 + [(-0.5, 0.5)] + [(-0.2, 1.0)] * 2 + [(-0.5, 3.0)]

    fig, axes = plt.subplots(2, 4, figsize=(22, 11))
    for ax, arr, name, cmap, (vmin, vmax) in zip(
            axes.flat, arrays, INDEX_NAMES, cmaps, vlims):
        masked = np.where(veg_mask, arr, np.nan)
        im = ax.imshow(masked, cmap=cmap, vmin=vmin, vmax=vmax,
                       interpolation="nearest")
        ax.set_title(name, fontsize=13)
        ax.axis("off")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02)

    axes.flat[-1].axis("off")   # spare panel
    plt.suptitle("Spectral Indices  –  Sentinel-2 L2A  |  Punjab, March 2025",
                 fontsize=13, y=1.01)
    plt.tight_layout()
    out_fig = os.path.join(OUT_DIR, "02_indices.png")
    plt.savefig(out_fig, dpi=100, bbox_inches="tight")
    plt.close()
    print(f"\nSaved → {out_fig}")
    print(f"Total time: {time.time()-t0:.1f} s")
    print("Run 03_features.py next.")


if __name__ == "__main__":
    main()
