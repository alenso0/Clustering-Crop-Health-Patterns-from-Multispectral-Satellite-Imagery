"""
05_evaluate.py
Evaluate clustering quality and assign human-readable crop health labels.

Metrics computed:
  • Silhouette Score     – compactness + separation (higher = better)
  • Davies-Bouldin Index – intra/inter-cluster ratio (lower = better)
  • Calinski-Harabasz   – ratio of between/within scatter (higher = better)

Health taxonomy (derived from mean index values per cluster):
  Healthy Dense Vegetation  – high NDVI, NDRE, CIre
  Moderate Vegetation       – medium NDVI, mild stress signals
  Water Stress / Drought    – low NDWI + LSWI, declining NDVI
  Nutrient Deficiency       – low CIre + NDRE despite moderate NDVI
  Bare Soil / Crop Failure  – very low NDVI across all indices
  Waterlogged               – high NDWI + LSWI

Run: python 05_evaluate.py
"""
import os
import sys
import time
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.metrics import (silhouette_score,
                              davies_bouldin_score,
                              calinski_harabasz_score)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import DATA_DIR, OUT_DIR

INDEX_NAMES = ["NDVI", "EVI", "SAVI", "NDWI", "NDRE", "LSWI", "CIre"]

HEALTH_PALETTE = {
    "Healthy Dense":       "#1a7a1a",
    "Moderate Vegetation": "#8db600",
    "Water Stress":        "#f5c518",
    "Nutrient Deficiency": "#ff8c00",
    "Bare / Failed":       "#8b1a1a",
    "Waterlogged":         "#0066cc",
    "Unknown":             "#888888",
}


# ─── labelling rule ──────────────────────────────────────────────────────────

def assign_health_label(mean_raw):
    """Map a cluster's mean raw index vector to a health category."""
    ndvi, evi, savi, ndwi, ndre, lswi, cire = mean_raw

    if ndwi > 0.10 and lswi > 0.15:
        return "Waterlogged"
    if ndvi < 0.15:
        return "Bare / Failed"
    if ndvi > 0.55 and ndre > 0.38 and cire > 1.4:
        return "Healthy Dense"
    if cire < 0.70 or ndre < 0.22:
        return "Nutrient Deficiency"
    if ndwi < -0.12 and lswi < 0.0:
        return "Water Stress"
    return "Moderate Vegetation"


# ─── metrics helper ──────────────────────────────────────────────────────────

def compute_metrics(X, labels, name):
    uq = np.unique(labels)
    if len(uq) < 2:
        return dict(method=name, k=len(uq), sil=None, dbi=None, chi=None)
    sil = silhouette_score(X, labels, sample_size=20_000, random_state=42)
    dbi = davies_bouldin_score(X, labels)
    chi = calinski_harabasz_score(X, labels)
    return dict(method=name, k=len(uq), sil=sil, dbi=dbi, chi=chi)


# ─── main ───────────────────────────────────────────────────────────────────

def main():
    t0 = time.time()

    feat  = np.load(os.path.join(DATA_DIR, "features.npz"),      allow_pickle=True)
    clust = np.load(os.path.join(DATA_DIR, "cluster_labels.npz"), allow_pickle=True)
    emb   = np.load(os.path.join(DATA_DIR, "umap_embedding.npy"))
    vis_i = np.load(os.path.join(DATA_DIR, "umap_vis_idx.npy"))

    X       = feat["X"]
    X_raw   = feat["X_raw"]
    km_lab  = clust["km_labels"]
    hdb_lab = clust["hdb_labels"]
    gmm_lab = clust["gmm_labels"]
    gmm_pro = clust["gmm_proba"]

    # ── 1. Metrics table ─────────────────────────────────────────────────────
    print("=" * 66)
    print(f"{'Method':<12} {'K':>4}  {'Silhouette':>12}  {'DBI':>10}  {'CHI':>12}")
    print("-" * 66)
    all_metrics = []
    for mname, lab in [("K-Means", km_lab), ("HDBSCAN", hdb_lab), ("GMM", gmm_lab)]:
        m = compute_metrics(X, lab, mname)
        all_metrics.append(m)
        sil = f"{m['sil']:.4f}" if m["sil"] is not None else "  N/A"
        dbi = f"{m['dbi']:.4f}" if m["dbi"] is not None else "  N/A"
        chi = f"{m['chi']:.1f}"  if m["chi"] is not None else "  N/A"
        print(f"{mname:<12} {m['k']:>4}  {sil:>12}  {dbi:>10}  {chi:>12}")
    print("=" * 66)

    # Save metrics to text file
    with open(os.path.join(OUT_DIR, "05_metrics.txt"), "w") as f:
        f.write("Clustering Evaluation Metrics\n")
        f.write("=" * 66 + "\n")
        f.write(f"{'Method':<12} {'K':>4}  {'Silhouette':>12}  {'DBI':>10}  {'CHI':>12}\n")
        f.write("-" * 66 + "\n")
        for m in all_metrics:
            sil = f"{m['sil']:.4f}" if m["sil"] is not None else "  N/A"
            dbi = f"{m['dbi']:.4f}" if m["dbi"] is not None else "  N/A"
            chi = f"{m['chi']:.1f}"  if m["chi"] is not None else "  N/A"
            f.write(f"{m['method']:<12} {m['k']:>4}  {sil:>12}  {dbi:>10}  {chi:>12}\n")

    # ── 2. Health labels from K-Means centroids ───────────────────────────────
    unique_clusters = sorted(np.unique(km_lab))
    cluster_health  = {}
    cluster_means   = {}

    print("\nHealth Label Assignment (K-Means centroids):")
    print(f"  {'Cluster':>8}  {'Health Label':<24}  {'%':>6}  "
          f"{'NDVI':>6} {'NDRE':>6} {'CIre':>6} {'NDWI':>6} {'LSWI':>6}")
    print("  " + "-" * 75)

    for c in unique_clusters:
        mask      = km_lab == c
        mean_raw  = X_raw[mask].mean(axis=0)
        label     = assign_health_label(mean_raw)
        cluster_health[c] = label
        cluster_means[c]  = mean_raw
        pct = mask.sum() / len(km_lab) * 100
        ndvi, _, _, ndwi, ndre, lswi, cire = mean_raw
        print(f"  {c:>8}  {label:<24}  {pct:6.1f}%  "
              f"{ndvi:6.3f} {ndre:6.3f} {cire:6.3f} {ndwi:6.3f} {lswi:6.3f}")

    # Persist health mapping
    health_array = np.array([cluster_health[c] for c in unique_clusters], dtype=object)
    np.save(os.path.join(DATA_DIR, "cluster_health_map.npy"), health_array)

    # ── 3. GMM confidence ────────────────────────────────────────────────────
    confidence = gmm_pro.max(axis=1)
    low_conf   = (confidence < 0.6).mean() * 100
    print(f"\nGMM mean confidence : {confidence.mean():.3f}")
    print(f"Low-confidence px   : {low_conf:.1f}%  (posterior < 0.6)")

    # ── 4. UMAP coloured by cluster (3 methods) ───────────────────────────────
    tab10 = list(plt.cm.tab10.colors)
    fig, axes = plt.subplots(1, 3, figsize=(21, 7))

    for ax, (lab, title) in zip(axes, [
        (km_lab,  "K-Means"),
        (hdb_lab, "HDBSCAN"),
        (gmm_lab, "GMM"),
    ]):
        lab_vis = lab[vis_i]
        for i, c in enumerate(sorted(np.unique(lab_vis))):
            mask = lab_vis == c
            col  = tab10[i % 10] if c >= 0 else "#aaaaaa"
            hlabel = cluster_health.get(c, f"Cluster {c}") if title == "K-Means" else f"C{c}"
            ax.scatter(emb[mask, 0], emb[mask, 1],
                       s=1, alpha=0.5, color=col, label=hlabel)
        ax.set_title(f"UMAP – {title}", fontsize=12)
        ax.set_xlabel("UMAP-1"); ax.set_ylabel("UMAP-2")
        ax.legend(markerscale=7, fontsize=8, loc="upper right",
                  framealpha=0.85)

    plt.suptitle("Cluster Comparison in UMAP Feature Space", fontsize=13)
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "05_umap_clusters.png"), dpi=120)
    plt.close()
    print("\nSaved → 05_umap_clusters.png")

    # ── 5. Box-plots: index distributions per health class ────────────────────
    fig, axes = plt.subplots(2, 4, figsize=(22, 11))
    for ax, idx_name in zip(axes.flat, INDEX_NAMES):
        i = INDEX_NAMES.index(idx_name)
        groups = [X_raw[km_lab == c, i] for c in unique_clusters]
        xlabels = [cluster_health.get(c, f"C{c}") for c in unique_clusters]
        bp = ax.boxplot(groups, patch_artist=True, notch=False,
                        showfliers=False, widths=0.6)
        for patch, c in zip(bp["boxes"], unique_clusters):
            color = HEALTH_PALETTE.get(cluster_health.get(c, "Unknown"), "#888888")
            patch.set_facecolor(color); patch.set_alpha(0.75)
        ax.set_title(idx_name, fontsize=12)
        ax.set_xticklabels(xlabels, rotation=35, ha="right", fontsize=8)
        ax.grid(axis="y", alpha=0.3)

    axes.flat[-1].axis("off")
    plt.suptitle("Spectral Index Distributions by Health Cluster (K-Means)",
                 fontsize=13)
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "05_index_distributions.png"), dpi=100)
    plt.close()
    print("Saved → 05_index_distributions.png")
    print(f"\nTotal time: {time.time()-t0:.1f} s")
    print("Run 06_map.py next.")


if __name__ == "__main__":
    main()
