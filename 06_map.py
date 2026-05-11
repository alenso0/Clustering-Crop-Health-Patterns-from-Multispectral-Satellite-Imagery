"""
06_map.py
Reconstruct the spatial crop health map and overlay it on the true-colour
satellite image.  Also generates a GMM confidence (uncertainty) map.

Outputs (all in outputs/):
  06_health_map.png      – 3-panel: true colour | health overlay | GMM confidence
  06_health_map_only.png – standalone full-resolution health map

Run: python 06_map.py
"""
import os
import sys
import time
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.colors as mcolors

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import (find_safe, find_granule, band_path,
                   read_band, OUT_DIR, DATA_DIR)

HEALTH_PALETTE = {
    "Healthy Dense":       "#1a7a1a",
    "Moderate Vegetation": "#8db600",
    "Water Stress":        "#f5c518",
    "Nutrient Deficiency": "#ff8c00",
    "Bare / Failed":       "#8b1a1a",
    "Waterlogged":         "#0066cc",
    "Unknown":             "#888888",
}


def percentile_stretch(img, low=2, high=98):
    out = np.zeros_like(img, dtype=np.float32)
    for i in range(img.shape[2]):
        band = img[:, :, i]
        valid = band[np.isfinite(band) & (band > -0.05)]
        if len(valid) == 0:
            continue
        lo, hi = np.percentile(valid, [low, high])
        out[:, :, i] = np.clip((band - lo) / (hi - lo + 1e-10), 0, 1)
    return out


def main():
    t0 = time.time()

    # ── Load saved data ───────────────────────────────────────────────────────
    feat    = np.load(os.path.join(DATA_DIR, "features.npz"),       allow_pickle=True)
    clust   = np.load(os.path.join(DATA_DIR, "cluster_labels.npz"), allow_pickle=True)
    health  = np.load(os.path.join(DATA_DIR, "cluster_health_map.npy"), allow_pickle=True)

    rows      = feat["rows"]
    cols      = feat["cols"]
    img_shape = tuple(feat["image_shape"])

    km_labels = clust["km_labels"]
    gmm_proba = clust["gmm_proba"]

    unique_clusters = sorted(np.unique(km_labels))
    cluster_health  = {int(c): str(health[int(c)]) for c in unique_clusters}

    print(f"Image shape     : {img_shape}")
    print(f"Clustered pixels: {len(rows):,}")

    # ── Build spatial arrays (at R20m resolution) ────────────────────────────
    cluster_img    = np.full(img_shape, -1, dtype=np.int8)
    confidence_img = np.full(img_shape, np.nan, dtype=np.float32)

    cluster_img[rows, cols]    = km_labels
    confidence_img[rows, cols] = gmm_proba.max(axis=1)

    # RGB health map
    health_rgb = np.zeros((*img_shape, 3), dtype=np.float32)
    for c in unique_clusters:
        hname = cluster_health.get(int(c), "Unknown")
        rgb   = mcolors.to_rgb(HEALTH_PALETTE.get(hname, "#888888"))
        health_rgb[cluster_img == c] = rgb

    # ── Load true colour at 20 m ──────────────────────────────────────────────
    print("Loading true-colour bands (20 m) …")
    safe = find_safe()
    gran = find_granule(safe)
    b4, _, _ = read_band(band_path(gran, 20, "B04"))
    b3, _, _ = read_band(band_path(gran, 20, "B03"))
    b2, _, _ = read_band(band_path(gran, 20, "B02"))
    rgb_base = percentile_stretch(np.stack([b4, b3, b2], axis=2))

    # ── Legend patches ────────────────────────────────────────────────────────
    patches = []
    for c in unique_clusters:
        hname = cluster_health.get(int(c), "Unknown")
        color = HEALTH_PALETTE.get(hname, "#888888")
        pct   = (km_labels == c).sum() / len(km_labels) * 100
        patches.append(
            mpatches.Patch(color=color, label=f"{hname}  ({pct:.1f}%)")
        )

    # ── 3-panel figure ────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(24, 8))

    # Panel 1 – True colour
    axes[0].imshow(rgb_base, interpolation="nearest")
    axes[0].set_title("True Colour  (B4–B3–B2)", fontsize=12)
    axes[0].axis("off")

    # Panel 2 – Health overlay (75 % opacity)
    valid_alpha = (cluster_img >= 0).astype(np.float32) * 0.78
    axes[1].imshow(rgb_base, interpolation="nearest")
    axes[1].imshow(np.dstack([health_rgb, valid_alpha]), interpolation="nearest")
    axes[1].set_title("Crop Health Clusters  (K-Means)", fontsize=12)
    axes[1].axis("off")
    axes[1].legend(handles=patches, loc="lower left",
                   fontsize=8, framealpha=0.92, title="Health Classes")

    # Panel 3 – GMM confidence
    conf_vis = np.where(cluster_img >= 0, confidence_img, np.nan)
    im3 = axes[2].imshow(conf_vis, cmap="RdYlGn",
                         vmin=0.4, vmax=1.0, interpolation="nearest")
    axes[2].set_title("GMM Assignment Confidence\n(max posterior probability)",
                      fontsize=12)
    axes[2].axis("off")
    plt.colorbar(im3, ax=axes[2], fraction=0.046, pad=0.02,
                 label="Max Posterior Probability")

    safe_name = os.path.basename(find_safe())
    plt.suptitle(
        f"Sentinel-2 Crop Health Pattern Discovery  |  Punjab, March 2025\n"
        f"{safe_name[:55]}",
        fontsize=11, fontweight="bold"
    )
    plt.tight_layout()

    out3 = os.path.join(OUT_DIR, "06_health_map.png")
    plt.savefig(out3, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved → {out3}")

    # ── Standalone health-only map ────────────────────────────────────────────
    fig2, ax2 = plt.subplots(figsize=(10, 10))
    ax2.imshow(rgb_base, interpolation="nearest")
    ax2.imshow(np.dstack([health_rgb, valid_alpha]), interpolation="nearest")
    ax2.set_title("Crop Health Cluster Map  –  Punjab, March 2025",
                  fontsize=13, fontweight="bold")
    ax2.axis("off")
    ax2.legend(handles=patches, loc="lower left",
               fontsize=9, framealpha=0.93, title="Health Classes",
               title_fontsize=9)
    out2 = os.path.join(OUT_DIR, "06_health_map_only.png")
    fig2.savefig(out2, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"Saved → {out2}")

    # ── Print area summary ────────────────────────────────────────────────────
    px_area_km2 = (20 * 20) / 1e6   # each R20m pixel = 400 m² = 0.0004 km²
    print("\n=== Area Summary ===")
    for c in unique_clusters:
        hname = cluster_health.get(int(c), "Unknown")
        n_px  = (km_labels == c).sum()
        area  = n_px * px_area_km2
        print(f"  {hname:<26}  {n_px:8,} px  ≈ {area:8.1f} km²")

    total_area = len(km_labels) * px_area_km2
    print(f"  {'TOTAL analysed':<26}  {len(km_labels):8,} px  ≈ {total_area:8.1f} km²")

    print(f"\nTotal time: {time.time()-t0:.1f} s")
    print("Pipeline complete.  Check outputs/ for all results.")


if __name__ == "__main__":
    main()
