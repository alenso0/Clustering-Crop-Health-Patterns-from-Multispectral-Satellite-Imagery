"""
pipeline.py — backend helpers for the Streamlit web app.
Loads cached .npz results, exposes data to the UI, and provides
the comparative-metrics computation.
"""
import os
import sys
import subprocess
import warnings
import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import (find_safe, find_granule, band_path,
                   read_band, read_scl, DATA_DIR, OUT_DIR, BASE_DIR)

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

INDEX_DESC = {
    "NDVI": "Vegetation density",
    "EVI":  "Enhanced vegetation (low atmosphere noise)",
    "SAVI": "Soil-adjusted vegetation",
    "NDWI": "Vegetation water content",
    "NDRE": "Red-edge chlorophyll — early stress detection",
    "LSWI": "Land surface moisture",
    "CIre": "Chlorophyll index (Sentinel-2 unique)",
}


# ─── Pipeline control ─────────────────────────────────────────────────────────

def run_script(script_name):
    """Run a numbered pipeline script as a subprocess."""
    script_path = os.path.join(BASE_DIR, script_name)
    subprocess.run([sys.executable, script_path], check=True)


def check_status():
    """Return dict of which pipeline output files currently exist."""
    return {
        "indices":    os.path.exists(os.path.join(DATA_DIR, "indices.npz")),
        "features":   os.path.exists(os.path.join(DATA_DIR, "features.npz")),
        "clusters":   os.path.exists(os.path.join(DATA_DIR, "cluster_labels.npz")),
        "health_map": os.path.exists(os.path.join(DATA_DIR, "cluster_health_map.npy")),
        "umap_emb":   os.path.exists(os.path.join(DATA_DIR, "umap_embedding.npy")),
    }


# ─── Scene metadata ───────────────────────────────────────────────────────────

def get_scene_info():
    safe  = find_safe()
    name  = os.path.basename(safe)
    parts = name.split("_")
    raw   = parts[2][:8]                       # e.g. "20250322"
    months = ["Jan","Feb","Mar","Apr","May","Jun",
               "Jul","Aug","Sep","Oct","Nov","Dec"]
    date_fmt = f"{raw[6:8]} {months[int(raw[4:6])-1]} {raw[:4]}"
    tile  = next((p for p in parts if p.startswith("T") and len(p) == 6), "Unknown")
    return {
        "name":       name[:45] + ("..." if len(name) > 45 else ""),
        "full_name":  name,
        "safe_path":  safe,
        "date":       date_fmt,
        "tile":       tile,
        "sensor":     "Sentinel-2C / MSI",
        "product":    "S2MSI2A  (Level-2A, surface reflectance)",
        "resolution": "20 m  (R20m bands used for analysis)",
    }


# ─── Scene preview ────────────────────────────────────────────────────────────

def _stretch(rgb):
    out = np.zeros_like(rgb, dtype=np.float32)
    for i in range(3):
        b = rgb[:, :, i]
        valid = b[np.isfinite(b) & (b > -0.05)]
        if len(valid) == 0:
            continue
        lo, hi = np.percentile(valid, [2, 98])
        out[:, :, i] = np.clip((b - lo) / (hi - lo + 1e-10), 0, 1)
    return out


def load_preview():
    """Return (rgb_float32, scl_uint8, stats_dict)."""
    safe = find_safe()
    gran = find_granule(safe)
    b4, _, _ = read_band(band_path(gran, 10, "B04"))
    b3, _, _ = read_band(band_path(gran, 10, "B03"))
    b2, _, _ = read_band(band_path(gran, 10, "B02"))
    scl, _, _ = read_scl(band_path(gran, 20, "SCL"))

    step = 6      # 10 m → ~60 m effective display resolution
    rgb  = np.stack([b4[::step, ::step],
                     b3[::step, ::step],
                     b2[::step, ::step]], axis=2)
    rgb_stretched = _stretch(rgb)

    total = scl.size
    stats = {
        "cloud_pct":  float(np.isin(scl, [8, 9, 10]).sum() / total * 100),
        "veg_pct":    float((scl == 4).sum() / total * 100),
        "bare_pct":   float((scl == 5).sum() / total * 100),
        "shadow_pct": float((scl == 3).sum() / total * 100),
        "water_pct":  float((scl == 6).sum() / total * 100),
        "rows": int(b4.shape[0]),
        "cols": int(b4.shape[1]),
    }
    return rgb_stretched, scl, stats


# ─── Data loaders ─────────────────────────────────────────────────────────────

def load_indices_data():
    p = os.path.join(DATA_DIR, "indices.npz")
    if not os.path.exists(p):
        return None
    d = np.load(p, allow_pickle=True)
    return {k: d[k] for k in d.files}


def load_features_data():
    p = os.path.join(DATA_DIR, "features.npz")
    if not os.path.exists(p):
        return None
    d = np.load(p, allow_pickle=True)
    return {k: d[k] for k in d.files}


def load_cluster_data():
    p = os.path.join(DATA_DIR, "cluster_labels.npz")
    if not os.path.exists(p):
        return None
    d = np.load(p, allow_pickle=True)
    return {k: d[k] for k in d.files}


def load_health_map():
    p = os.path.join(DATA_DIR, "cluster_health_map.npy")
    if not os.path.exists(p):
        return None
    return np.load(p, allow_pickle=True)


def load_umap():
    ep = os.path.join(DATA_DIR, "umap_embedding.npy")
    vp = os.path.join(DATA_DIR, "umap_vis_idx.npy")
    if not os.path.exists(ep):
        return None, None
    return np.load(ep), np.load(vp)


# ─── Health labelling ─────────────────────────────────────────────────────────

def assign_health_label(mean_raw):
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


# ─── Comparative metrics ──────────────────────────────────────────────────────

def compute_all_metrics(X, km_labels, hdb_labels, gmm_labels, gmm_proba):
    """
    Silhouette, DBI, CHI for K-Means / HDBSCAN / GMM.
    Also computes pairwise Adjusted Rand Index.
    Returns (metrics_dict, ari_dict).
    """
    from sklearn.metrics import (silhouette_score, davies_bouldin_score,
                                  calinski_harabasz_score, adjusted_rand_score)

    metrics = {}
    for name, labels in [("K-Means", km_labels),
                          ("HDBSCAN", hdb_labels),
                          ("GMM",     gmm_labels)]:
        valid   = labels >= 0
        Xv, lv  = X[valid], labels[valid]
        uq      = np.unique(lv)
        n_clust = len(uq)
        noise   = (~valid).mean() * 100

        if n_clust < 2:
            metrics[name] = dict(k=n_clust, sil=0.0, dbi=99.0, chi=0.0,
                                 noise=noise, mean_conf=None)
            continue

        sil = float(silhouette_score(Xv, lv, sample_size=20_000, random_state=42))
        dbi = float(davies_bouldin_score(Xv, lv))
        chi = float(calinski_harabasz_score(Xv, lv))
        metrics[name] = dict(k=n_clust, sil=sil, dbi=dbi, chi=chi,
                             noise=float(noise), mean_conf=None)

    metrics["GMM"]["mean_conf"] = float(gmm_proba.max(axis=1).mean())

    ari = {
        "K-Means vs HDBSCAN": float(adjusted_rand_score(km_labels,  hdb_labels)),
        "K-Means vs GMM":     float(adjusted_rand_score(km_labels,  gmm_labels)),
        "HDBSCAN vs GMM":     float(adjusted_rand_score(hdb_labels, gmm_labels)),
    }
    return metrics, ari
