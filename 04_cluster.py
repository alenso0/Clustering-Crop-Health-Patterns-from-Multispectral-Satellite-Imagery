"""
04_cluster.py
Run three unsupervised clustering algorithms on the 7-index spectral features:

  1. K-Means      – baseline; optimal K selected via Silhouette + Davies-Bouldin
  2. HDBSCAN      – density-based, noise-robust, no fixed K required (novel)
  3. GMM          – Gaussian Mixture Model; gives probabilistic soft assignments

Saves cluster labels and model files to data/.

Run: python 04_cluster.py
"""
import os
import sys
import time
import warnings
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import MiniBatchKMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, davies_bouldin_score
import joblib

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import DATA_DIR, OUT_DIR

RANDOM_STATE = 42
K_RANGE      = range(3, 9)     # search k = 3 … 8
HDBSCAN_SAMPLE = 100_000       # HDBSCAN operates on this many pixels
SILHOUETTE_SAMPLE = 30_000     # subsample for k-selection silhouette


# ─── helpers ────────────────────────────────────────────────────────────────

def find_optimal_k(X, k_range):
    """Evaluate K-Means for each k; return best k and scores dict."""
    rng = np.random.default_rng(RANDOM_STATE)
    idx = rng.choice(len(X), min(SILHOUETTE_SAMPLE, len(X)), replace=False)
    Xs  = X[idx]

    scores = {}
    print("  Silhouette / DBI for each k:")
    for k in k_range:
        km = MiniBatchKMeans(n_clusters=k, random_state=RANDOM_STATE,
                             n_init=5, max_iter=150, batch_size=10_000)
        labels = km.fit_predict(Xs)
        sil = silhouette_score(Xs, labels, sample_size=10_000, random_state=RANDOM_STATE)
        dbi = davies_bouldin_score(Xs, labels)
        scores[k] = {"sil": sil, "dbi": dbi}
        print(f"    k={k}  silhouette={sil:.4f}  DBI={dbi:.4f}")

    best_k = max(scores, key=lambda k: scores[k]["sil"])
    print(f"  → Best k = {best_k}  (silhouette={scores[best_k]['sil']:.4f})")
    return best_k, scores


def run_kmeans(X, k):
    print(f"  Fitting K-Means (k={k}, MiniBatch) …")
    km = MiniBatchKMeans(
        n_clusters=k, random_state=RANDOM_STATE,
        n_init=10, max_iter=300, batch_size=10_000,
    )
    labels = km.fit_predict(X)
    print(f"  Inertia: {km.inertia_:.2f}")
    return labels, km


def run_hdbscan(X):
    """
    Run HDBSCAN on a subsample, then assign all pixels via nearest centroid.
    Tries sklearn.cluster.HDBSCAN first (no compiler needed, sklearn >= 1.3),
    then falls back to the standalone hdbscan package if available.
    """
    # --- pick the HDBSCAN implementation ---
    hdb_cls = None
    try:
        from sklearn.cluster import HDBSCAN as _SklearnHDB
        hdb_cls = _SklearnHDB
        print("  Using sklearn.cluster.HDBSCAN …")
    except ImportError:
        pass

    if hdb_cls is None:
        try:
            import hdbscan as _hdb_pkg
            hdb_cls = _hdb_pkg.HDBSCAN
            print("  Using hdbscan package …")
        except ImportError:
            print("  HDBSCAN not available — skipping.")
            return None, 0

    rng = np.random.default_rng(RANDOM_STATE)
    n   = min(HDBSCAN_SAMPLE, len(X))
    idx = rng.choice(len(X), n, replace=False)
    Xs  = X[idx]

    print(f"  Fitting HDBSCAN on {n:,} pixels …")
    clusterer  = hdb_cls(min_cluster_size=300, min_samples=30)
    sub_labels = clusterer.fit_predict(Xs)

    unique_cl  = np.unique(sub_labels[sub_labels >= 0])
    n_clusters = len(unique_cl)
    noise_pct  = (sub_labels == -1).mean() * 100
    print(f"  Found {n_clusters} clusters  |  noise={noise_pct:.1f}%")

    if n_clusters == 0:
        print("  HDBSCAN found no clusters — returning None.")
        return None, 0

    # Assign full dataset via nearest centroid
    centroids   = np.array([Xs[sub_labels == c].mean(axis=0) for c in unique_cl])
    dists       = np.linalg.norm(X[:, None, :] - centroids[None, :, :], axis=2)
    full_labels = dists.argmin(axis=1).astype(np.int32)

    return full_labels, n_clusters


def run_gmm(X, k):
    print(f"  Fitting GMM (k={k}, covariance=diag) …")
    gmm = GaussianMixture(
        n_components=k, covariance_type="diag",
        random_state=RANDOM_STATE, max_iter=200, n_init=3,
    )
    gmm.fit(X)
    labels = gmm.predict(X)
    proba  = gmm.predict_proba(X)
    print(f"  BIC={gmm.bic(X):.1f}  |  AIC={gmm.aic(X):.1f}")
    return labels, proba, gmm


def plot_k_selection(scores):
    ks   = sorted(scores)
    sils = [scores[k]["sil"] for k in ks]
    dbis = [scores[k]["dbi"] for k in ks]
    best = max(scores, key=lambda k: scores[k]["sil"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ax1.plot(ks, sils, "o-", color="royalblue", lw=2)
    ax1.axvline(best, color="crimson", ls="--", label=f"optimal k={best}")
    ax1.set_xlabel("Number of clusters k"); ax1.set_ylabel("Silhouette Score")
    ax1.set_title("Silhouette Score vs k  (higher = better)"); ax1.grid(alpha=0.3)
    ax1.legend()

    ax2.plot(ks, dbis, "s-", color="darkorange", lw=2)
    ax2.axvline(best, color="crimson", ls="--", label=f"optimal k={best}")
    ax2.set_xlabel("Number of clusters k"); ax2.set_ylabel("Davies-Bouldin Index")
    ax2.set_title("Davies-Bouldin Index vs k  (lower = better)"); ax2.grid(alpha=0.3)
    ax2.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "04_k_selection.png"), dpi=120)
    plt.close()


# ─── main ───────────────────────────────────────────────────────────────────

def main():
    t0 = time.time()

    data   = np.load(os.path.join(DATA_DIR, "features.npz"), allow_pickle=True)
    X      = data["X"]        # standardised  (N, 7)
    X_raw  = data["X_raw"]    # raw indices   (N, 7)
    rows   = data["rows"]
    cols   = data["cols"]

    print(f"Feature matrix: {X.shape[0]:,} pixels × {X.shape[1]} features\n")

    # 1 ── Optimal K
    print("[1/4] Finding optimal K …")
    best_k, k_scores = find_optimal_k(X, K_RANGE)
    plot_k_selection(k_scores)
    print()

    # 2 ── K-Means
    print("[2/4] K-Means …")
    km_labels, km_model = run_kmeans(X, best_k)
    joblib.dump(km_model, os.path.join(DATA_DIR, "kmeans_model.pkl"))
    print()

    # 3 ── HDBSCAN
    print("[3/4] HDBSCAN …")
    hdb_labels, hdb_k = run_hdbscan(X)
    if hdb_labels is None:
        print("  Using K-Means labels as HDBSCAN fallback.")
        hdb_labels = km_labels.copy()
        hdb_k      = best_k
    print()

    # 4 ── GMM
    print("[4/4] GMM …")
    gmm_labels, gmm_proba, gmm_model = run_gmm(X, best_k)
    joblib.dump(gmm_model, os.path.join(DATA_DIR, "gmm_model.pkl"))
    print()

    # ── Save results
    out_path = os.path.join(DATA_DIR, "cluster_labels.npz")
    np.savez_compressed(
        out_path,
        km_labels=km_labels,
        hdb_labels=hdb_labels,
        gmm_labels=gmm_labels,
        gmm_proba=gmm_proba,
        rows=rows,
        cols=cols,
        best_k=np.array(best_k),
        hdb_k=np.array(hdb_k),
    )
    print(f"Cluster labels saved → {out_path}")

    # ── Summary table
    print("\n=== Cluster size summary ===")
    for method, labels in [("K-Means", km_labels),
                            ("HDBSCAN", hdb_labels),
                            ("GMM",     gmm_labels)]:
        uq, cnts = np.unique(labels, return_counts=True)
        print(f"\n{method}  ({len(uq)} clusters)")
        for u, c in zip(uq, cnts):
            print(f"  Cluster {u:2d}: {c:8,} px  ({c/len(labels)*100:.1f}%)")

    print(f"\nTotal time: {time.time()-t0:.1f} s")
    print("Run 05_evaluate.py next.")


if __name__ == "__main__":
    main()
