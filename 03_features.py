"""
03_features.py
Build the feature matrix used for clustering:
  1. Load valid-pixel spectral indices from data/indices.npz
  2. Subsample to MAX_PIXELS (full scene is ~15M valid pixels — too large for HDBSCAN)
  3. Standardise with StandardScaler (zero mean, unit variance)
  4. Run UMAP (falls back to PCA if umap-learn is not installed)
  5. Save feature matrix + UMAP embedding for downstream scripts

Run: python 03_features.py
"""
import os
import sys
import time
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import joblib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import DATA_DIR, OUT_DIR

MAX_PIXELS   = 200_000   # pixels used for clustering (stratified subsample)
VIS_PIXELS   =  50_000   # pixels used for 2-D UMAP visualisation
RANDOM_STATE =      42


def run_umap(X, n_neighbors=30, min_dist=0.1):
    try:
        import umap
        print(f"  Running UMAP on {len(X):,} points …")
        reducer = umap.UMAP(
            n_components=2, n_neighbors=n_neighbors,
            min_dist=min_dist, random_state=RANDOM_STATE,
            low_memory=True, verbose=False,
        )
        return reducer.fit_transform(X), "UMAP"
    except ImportError:
        print("  umap-learn not found — falling back to PCA for visualisation.")
        pca = PCA(n_components=2, random_state=RANDOM_STATE)
        return pca.fit_transform(X), "PCA"


def main():
    t0 = time.time()

    data = np.load(os.path.join(DATA_DIR, "indices.npz"), allow_pickle=True)
    rows       = data["rows"]
    cols       = data["cols"]
    features   = data["features"]
    img_shape  = tuple(data["image_shape"])
    idx_names  = list(data["index_names"])

    N = len(rows)
    print(f"Valid pixels loaded : {N:,}")

    # --- Subsample ---
    rng = np.random.default_rng(RANDOM_STATE)
    if N > MAX_PIXELS:
        sample_idx = rng.choice(N, MAX_PIXELS, replace=False)
        sample_idx.sort()
        print(f"Subsampled to       : {MAX_PIXELS:,} pixels")
    else:
        sample_idx = np.arange(N)
        print(f"Using all           : {N:,} pixels (< MAX_PIXELS)")

    X_raw  = features[sample_idx]
    rows_s = rows[sample_idx]
    cols_s = cols[sample_idx]

    # --- Standardise ---
    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)
    joblib.dump(scaler, os.path.join(DATA_DIR, "scaler.pkl"))
    print("StandardScaler fitted and saved.")

    # --- Save feature matrix ---
    feat_path = os.path.join(DATA_DIR, "features.npz")
    np.savez_compressed(
        feat_path,
        X=X_scaled,
        X_raw=X_raw,
        rows=rows_s,
        cols=cols_s,
        sample_idx=sample_idx,
        image_shape=np.array(img_shape),
        index_names=np.array(idx_names),
        all_rows=rows,
        all_cols=cols,
    )
    print(f"Feature matrix saved → {feat_path}  shape={X_scaled.shape}")

    # --- UMAP (or PCA) on a smaller subset for visualisation ---
    vis_n   = min(VIS_PIXELS, len(sample_idx))
    vis_idx = rng.choice(len(sample_idx), vis_n, replace=False)
    X_vis   = X_scaled[vis_idx]

    emb, method = run_umap(X_vis)
    np.save(os.path.join(DATA_DIR, "umap_embedding.npy"), emb)
    np.save(os.path.join(DATA_DIR, "umap_vis_idx.npy"), vis_idx)
    print(f"2-D {method} embedding saved.")

    # --- Colour the embedding by NDVI ---
    ndvi_idx  = idx_names.index("NDVI")
    ndvi_vals = X_raw[vis_idx, ndvi_idx]

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    sc1 = axes[0].scatter(emb[:, 0], emb[:, 1],
                          c=ndvi_vals, cmap="RdYlGn",
                          s=1, alpha=0.5, vmin=0.0, vmax=0.8)
    plt.colorbar(sc1, ax=axes[0], label="NDVI")
    axes[0].set_title(f"{method} coloured by NDVI", fontsize=12)
    axes[0].set_xlabel(f"{method}-1"); axes[0].set_ylabel(f"{method}-2")

    ndre_idx  = idx_names.index("NDRE")
    ndre_vals = X_raw[vis_idx, ndre_idx]
    sc2 = axes[1].scatter(emb[:, 0], emb[:, 1],
                          c=ndre_vals, cmap="RdYlGn",
                          s=1, alpha=0.5, vmin=0.0, vmax=0.6)
    plt.colorbar(sc2, ax=axes[1], label="NDRE")
    axes[1].set_title(f"{method} coloured by NDRE (Red-Edge)", fontsize=12)
    axes[1].set_xlabel(f"{method}-1"); axes[1].set_ylabel(f"{method}-2")

    plt.suptitle(f"Spectral Feature Space  –  {method} Projection  "
                 f"({vis_n:,} pixels)", fontsize=12)
    plt.tight_layout()
    out_fig = os.path.join(OUT_DIR, "03_feature_space.png")
    plt.savefig(out_fig, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"Saved → {out_fig}")
    print(f"\nTotal time: {time.time()-t0:.1f} s")
    print("Run 04_cluster.py next.")


if __name__ == "__main__":
    main()
