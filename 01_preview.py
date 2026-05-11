"""
01_preview.py
Load the Sentinel-2 scene, print quality stats, and save a side-by-side
true-colour + SCL (Scene Classification) preview image.

Run: python 01_preview.py
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Patch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import find_safe, find_granule, band_path, read_band, read_scl, OUT_DIR


# SCL class definitions (Sentinel-2 L2A)
SCL_CLASSES = {
    0:  ("No Data",            "#000000"),
    1:  ("Saturated/Defective","#ff0000"),
    2:  ("Dark Area",          "#404040"),
    3:  ("Cloud Shadow",       "#8f8f8f"),
    4:  ("Vegetation",         "#00a600"),
    5:  ("Bare / Not-veg",     "#ffe65a"),
    6:  ("Water",              "#0064c8"),
    7:  ("Unclassified",       "#b4b4b4"),
    8:  ("Cloud (medium)",     "#d9d9d9"),
    9:  ("Cloud (high)",       "#ffffff"),
    10: ("Cirrus",             "#c8ffff"),
    11: ("Snow / Ice",         "#00ccff"),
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
    safe = find_safe()
    gran = find_granule(safe)
    scene_name = os.path.basename(safe)
    print(f"Scene : {scene_name}")

    # --- Load RGB at 10 m ---
    print("Loading RGB bands (10 m) …")
    b4, _, _ = read_band(band_path(gran, 10, "B04"))   # Red
    b3, _, _ = read_band(band_path(gran, 10, "B03"))   # Green
    b2, _, _ = read_band(band_path(gran, 10, "B02"))   # Blue

    rows_10m, cols_10m = b4.shape
    print(f"  Image size : {rows_10m} × {cols_10m} px  "
          f"({rows_10m * 10 / 1000:.0f} × {cols_10m * 10 / 1000:.0f} km)")

    # --- Load SCL at 20 m ---
    print("Loading SCL (20 m) …")
    scl, _, _ = read_scl(band_path(gran, 20, "SCL"))

    total = scl.size
    cloud_pct = np.isin(scl, [8, 9, 10]).sum() / total * 100
    veg_pct   = (scl == 4).sum() / total * 100
    bare_pct  = (scl == 5).sum() / total * 100
    shadow_pct = (scl == 3).sum() / total * 100
    water_pct  = (scl == 6).sum() / total * 100

    print(f"\n  Cloud cover        : {cloud_pct:.1f} %")
    print(f"  Vegetation pixels  : {veg_pct:.1f} %")
    print(f"  Bare soil pixels   : {bare_pct:.1f} %")
    print(f"  Cloud shadow       : {shadow_pct:.1f} %")
    print(f"  Water              : {water_pct:.1f} %")

    if cloud_pct > 30:
        print("\n  WARNING: High cloud cover (>30%). Consider using a clearer scene.")
    else:
        print(f"\n  Scene quality: GOOD (cloud={cloud_pct:.1f}%)")

    # --- Downsample for display ---
    step = 4   # 10 m → ~40 m display
    rgb = np.stack([b4[::step, ::step],
                    b3[::step, ::step],
                    b2[::step, ::step]], axis=2)
    rgb = percentile_stretch(rgb)

    # --- SCL colormap ---
    cmap_vals = [SCL_CLASSES[i][1] for i in range(12)]
    scl_cmap  = mcolors.ListedColormap(cmap_vals)

    # --- Plot ---
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))

    axes[0].imshow(rgb, interpolation="nearest")
    axes[0].set_title("True Colour  (B4–B3–B2)", fontsize=13)
    axes[0].axis("off")

    axes[1].imshow(scl, cmap=scl_cmap, vmin=0, vmax=11, interpolation="nearest")
    axes[1].set_title("Scene Classification Layer (SCL)", fontsize=13)
    axes[1].axis("off")

    legend_classes = [0, 3, 4, 5, 6, 8, 9]
    patches = [
        Patch(color=SCL_CLASSES[k][1], label=SCL_CLASSES[k][0])
        for k in legend_classes
    ]
    axes[1].legend(handles=patches, loc="lower right",
                   fontsize=8, framealpha=0.9, title="SCL Classes")

    plt.suptitle(f"Sentinel-2 L2A  |  {scene_name[:40]}", fontsize=10, y=1.01)
    plt.tight_layout()

    out_path = os.path.join(OUT_DIR, "01_preview.png")
    plt.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close()
    print(f"\nSaved → {out_path}")
    print("Run 02_indices.py next.")


if __name__ == "__main__":
    main()
