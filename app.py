"""
app.py — Streamlit web app for Crop Health Pattern Discovery.

Run with:
    streamlit run app.py
"""
import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import streamlit as st

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as pl
from utils import DATA_DIR, OUT_DIR

# ─── Page config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Crop Health Pattern Discovery",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
[data-testid="stMetricValue"] { font-size: 1.5rem; }
.block-container { padding-top: 1.5rem; }
h3 { margin-top: 1.2rem; }
</style>
""", unsafe_allow_html=True)

INDEX_NAMES    = pl.INDEX_NAMES
HEALTH_PALETTE = pl.HEALTH_PALETTE
TAB10          = list(plt.cm.tab10.colors)


# ─── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🌾 Crop Health Discovery")
    st.caption("Unsupervised ML  ·  Sentinel-2 L2A")
    st.divider()

    try:
        info = pl.get_scene_info()
    except FileNotFoundError as e:
        st.error(str(e))
        st.info("Place the `.SAFE` folder in the project or its parent directory.")
        st.stop()

    st.success("Scene detected", icon="🛰")
    st.markdown(f"**Tile:** `{info['tile']}`")
    st.markdown(f"**Date:** {info['date']}")
    st.markdown(f"**Sensor:** {info['sensor']}")
    st.divider()

    st.markdown("#### Pipeline Status")
    status = pl.check_status()
    step_labels = [
        ("indices",    "Spectral Indices"),
        ("features",   "Feature Matrix + UMAP"),
        ("clusters",   "Clustering  (KM / HDB / GMM)"),
        ("health_map", "Health Labels"),
        ("umap_emb",   "UMAP Embedding"),
    ]
    for key, label in step_labels:
        st.markdown(f"{'✅' if status[key] else '⏸'}  {label}")

    st.divider()
    all_done = all(status.values())

    if not all_done:
        st.warning("Pipeline incomplete.", icon="⚠️")
        st.caption("Run scripts 01–06 first, or click below:")
        run_btn = st.button("▶ Run Full Pipeline", type="primary",
                            use_container_width=True)
        if run_btn:
            for script in ["01_preview.py", "02_indices.py", "03_features.py",
                           "04_cluster.py", "05_evaluate.py", "06_map.py"]:
                with st.spinner(f"Running {script} …"):
                    pl.run_script(script)
            st.success("Pipeline complete!")
            st.rerun()
    else:
        st.success("All steps complete!", icon="✅")
        if st.button("🔄 Re-run Pipeline", use_container_width=True):
            for script in ["01_preview.py", "02_indices.py", "03_features.py",
                           "04_cluster.py", "05_evaluate.py", "06_map.py"]:
                with st.spinner(f"Running {script} …"):
                    pl.run_script(script)
            st.rerun()


# ─── Page header ─────────────────────────────────────────────────────────────
st.title("🛰 Crop Health Pattern Discovery")
st.caption(
    "**Unsupervised clustering of Sentinel-2 L2A multispectral imagery**  "
    "·  Punjab wheat belt  ·  March 2025  ·  7-index spectral feature vectors"
)

if not all_done:
    st.info(
        "Pipeline results not found. Use the **Run Full Pipeline** button in "
        "the sidebar, or run scripts `01_preview.py` through `06_map.py` in order."
    )
    st.stop()


# ─── Load all data (cached) ──────────────────────────────────────────────────
@st.cache_data(show_spinner="Loading pipeline results …")
def _load():
    feat   = pl.load_features_data()
    clust  = pl.load_cluster_data()
    health = pl.load_health_map()
    emb, vi = pl.load_umap()
    idx_data = pl.load_indices_data()
    return feat, clust, health, emb, vi, idx_data


feat, clust, health_arr, emb, vis_i, idx_data = _load()

X       = feat["X"]
X_raw   = feat["X_raw"]
km_lab  = clust["km_labels"]
hdb_lab = clust["hdb_labels"]
gmm_lab = clust["gmm_labels"]
gmm_pro = clust["gmm_proba"]
rows    = feat["rows"]
cols    = feat["cols"]
img_sh  = tuple(feat["image_shape"])
best_k  = int(clust["best_k"])

unique_cl      = sorted(np.unique(km_lab).tolist())
cluster_health = {int(c): str(health_arr[int(c)]) for c in unique_cl}


@st.cache_data(show_spinner="Computing clustering metrics …")
def _metrics():
    return pl.compute_all_metrics(X, km_lab, hdb_lab, gmm_lab, gmm_pro)


metrics, ari = _metrics()


# ─── Tabs ─────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📷  Scene Overview",
    "📊  Spectral Indices",
    "🔍  Feature Space",
    "⚖️  Comparative Analysis",
    "🗺️  Health Map",
])


# ═══════════════════════════════════════════════════════════════════════════════
#  TAB 1 — SCENE OVERVIEW
# ═══════════════════════════════════════════════════════════════════════════════
with tab1:
    col_l, col_r = st.columns([1, 1], gap="large")

    with col_l:
        st.subheader("Scene Metadata")
        meta_df = pd.DataFrame({
            "Property": ["Tile", "Sensing date", "Sensor",
                         "Processing level", "Resolution used"],
            "Value":    [info["tile"], info["date"], info["sensor"],
                         info["product"], info["resolution"]],
        })
        st.dataframe(meta_df, hide_index=True, use_container_width=True)

        st.subheader("Scene Quality")
        rgb_img, scl_arr, stats = pl.load_preview()
        c1, c2, c3 = st.columns(3)
        c1.metric("☁️ Cloud Cover",  f"{stats['cloud_pct']:.1f} %")
        c2.metric("🌿 Vegetation",   f"{stats['veg_pct']:.1f} %")
        c3.metric("🟡 Bare Soil",    f"{stats['bare_pct']:.1f} %")

        c4, c5 = st.columns(2)
        c4.metric("🌊 Water",        f"{stats['water_pct']:.1f} %")
        c5.metric("🌑 Cloud Shadow", f"{stats['shadow_pct']:.1f} %")

        qual = ("✅ Good  (cloud < 20%)" if stats["cloud_pct"] < 20
                else "⚠️ High cloud cover")
        st.info(f"**Scene quality:** {qual}")

        st.subheader("Image Dimensions")
        st.markdown(
            f"**{stats['rows']:,} × {stats['cols']:,}** pixels at 10 m  "
            f"≈ **{stats['rows']*10/1000:.0f} × {stats['cols']*10/1000:.0f} km**"
        )

    with col_r:
        st.subheader("True Colour Preview  (B4–B3–B2)")
        st.image(rgb_img, use_container_width=True,
                 caption="Sentinel-2 true colour composite (10 m, 2% stretch)")

        st.subheader("Scene Classification Layer (SCL)")
        SCL_COLORS = ["#000000","#ff0000","#404040","#8f8f8f",
                      "#00a600","#ffe65a","#0064c8","#b4b4b4",
                      "#d9d9d9","#ffffff","#c8ffff","#00ccff"]
        scl_cmap = mcolors.ListedColormap(SCL_COLORS)
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.imshow(scl_arr, cmap=scl_cmap, vmin=0, vmax=11,
                  interpolation="nearest")
        ax.axis("off")
        patches = [
            mpatches.Patch(color=SCL_COLORS[k], label=lbl)
            for k, lbl in [(4,"Vegetation"),(5,"Bare/Not-veg"),
                           (3,"Cloud shadow"),(8,"Cloud med"),(9,"Cloud high"),
                           (6,"Water"),(0,"No data")]
        ]
        ax.legend(handles=patches, loc="lower right", fontsize=7,
                  framealpha=0.9)
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close()


# ═══════════════════════════════════════════════════════════════════════════════
#  TAB 2 — SPECTRAL INDICES
# ═══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.subheader("7 Spectral Indices")
    st.caption(
        "Computed from R20m bands. Only vegetation + bare-soil pixels retained "
        "(SCL classes 4 & 5). NDRE and CIre use Sentinel-2's unique red-edge bands."
    )

    if idx_data is not None:
        feat_2d  = idx_data["features"]
        rows_2d  = idx_data["rows"]
        cols_2d  = idx_data["cols"]
        i_shape  = tuple(idx_data["image_shape"])

        cmaps = ["RdYlGn","RdYlGn","RdYlGn","RdBu","RdYlGn","RdBu","RdYlGn"]
        vlims = [(-0.2,1.0)]*3 + [(-0.5,0.5)] + [(-0.2,1.0)]*2 + [(-0.5,3.0)]

        fig, axes = plt.subplots(2, 4, figsize=(22, 11))
        for ax, name, cmap, (vmin, vmax) in zip(
                axes.flat, INDEX_NAMES, cmaps, vlims):
            i = INDEX_NAMES.index(name)
            arr = np.full(i_shape, np.nan)
            arr[rows_2d, cols_2d] = feat_2d[:, i]
            im = ax.imshow(arr, cmap=cmap, vmin=vmin, vmax=vmax,
                           interpolation="nearest")
            ax.set_title(name, fontsize=13, fontweight="bold")
            ax.set_xlabel(pl.INDEX_DESC[name], fontsize=8)
            ax.axis("off")
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
        axes.flat[-1].axis("off")
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close()

        st.subheader("Index Statistics  (valid pixels)")
        stats_rows = []
        for i, name in enumerate(INDEX_NAMES):
            v = feat_2d[:, i]
            stats_rows.append({
                "Index":       name,
                "Description": pl.INDEX_DESC[name],
                "Mean":        round(float(v.mean()),  3),
                "Std":         round(float(v.std()),   3),
                "Median":      round(float(np.median(v)), 3),
                "Min":         round(float(v.min()),   3),
                "Max":         round(float(v.max()),   3),
                "Valid Pixels": f"{len(v):,}",
            })
        st.dataframe(pd.DataFrame(stats_rows), hide_index=True,
                     use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
#  TAB 3 — FEATURE SPACE
# ═══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.subheader("UMAP Feature Space Projection")
    st.caption(
        "Each point = one 20 m pixel. The 7-index feature vector is projected to 2D "
        "with UMAP (Uniform Manifold Approximation and Projection)."
    )

    if emb is not None:
        col1, col2 = st.columns(2)
        ndvi_v = X_raw[vis_i, 0]
        ndre_v = X_raw[vis_i, 4]

        with col1:
            fig, ax = plt.subplots(figsize=(7, 6))
            sc = ax.scatter(emb[:, 0], emb[:, 1], c=ndvi_v, cmap="RdYlGn",
                            s=1, alpha=0.5, vmin=0, vmax=0.8)
            plt.colorbar(sc, ax=ax, label="NDVI")
            ax.set_title("Coloured by NDVI", fontsize=12)
            ax.set_xlabel("UMAP-1"); ax.set_ylabel("UMAP-2")
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close()

        with col2:
            fig, ax = plt.subplots(figsize=(7, 6))
            sc = ax.scatter(emb[:, 0], emb[:, 1], c=ndre_v, cmap="RdYlGn",
                            s=1, alpha=0.5, vmin=0, vmax=0.6)
            plt.colorbar(sc, ax=ax, label="NDRE  (Red-Edge)")
            ax.set_title("Coloured by NDRE  (chlorophyll proxy)", fontsize=12)
            ax.set_xlabel("UMAP-1"); ax.set_ylabel("UMAP-2")
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close()
    else:
        st.warning("UMAP embedding not found. Run `03_features.py`.")

    st.divider()
    st.subheader(f"K Selection  —  Optimal k = {best_k}")
    ksel_path = os.path.join(OUT_DIR, "04_k_selection.png")
    if os.path.exists(ksel_path):
        st.image(ksel_path, use_container_width=True,
                 caption=f"Highest silhouette score at k = {best_k}")
    else:
        st.info("Run `04_cluster.py` to generate the K-selection plot.")


# ═══════════════════════════════════════════════════════════════════════════════
#  TAB 4 — COMPARATIVE ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════
with tab4:
    st.subheader("⚖️ Comparative Analysis of Clustering Methods")
    st.caption(
        "K-Means, HDBSCAN, and GMM applied to the **same** 7-index feature space. "
        "Three complementary metrics quantify cluster quality from different angles."
    )

    # ── 4A. Metric explanation cards ─────────────────────────────────────────
    with st.expander("ℹ️  Understanding the metrics", expanded=False):
        c1, c2, c3 = st.columns(3)
        c1.info("**Silhouette Score ↑**\nMeasures how similar a pixel is to its "
                "own cluster vs neighbouring clusters. Range: –1 to 1. "
                "Higher = more compact, well-separated clusters.")
        c2.info("**Davies-Bouldin Index ↓**\nAverage ratio of within-cluster "
                "scatter to between-cluster separation. Lower = better "
                "cluster structure.")
        c3.info("**Calinski-Harabasz Index ↑**\nRatio of between-cluster "
                "dispersion to within-cluster dispersion. Higher = denser, "
                "more separated clusters.")

    # ── 4B. Metrics table ────────────────────────────────────────────────────
    st.markdown("### Quantitative Metrics Comparison")

    method_order = ["K-Means", "HDBSCAN", "GMM"]
    table_rows = []
    for m in method_order:
        d = metrics[m]
        table_rows.append({
            "Method":          m,
            "K":               d["k"],
            "Silhouette ↑":    round(d["sil"], 4),
            "DBI ↓":           round(d["dbi"], 4),
            "CHI ↑":           round(d["chi"],  1),
            "Noise %":         f"{d['noise']:.1f}" if d["noise"] > 0 else "—",
            "GMM Confidence":  f"{d['mean_conf']:.3f}" if d.get("mean_conf") else "—",
        })

    metrics_df = pd.DataFrame(table_rows)

    def _highlight(s):
        if s.name in ("Silhouette ↑", "CHI ↑"):
            best_val = pd.to_numeric(s, errors="coerce").max()
            return ["background-color:#d4edda; font-weight:bold"
                    if pd.to_numeric(v, errors="coerce") == best_val
                    else "" for v in s]
        if s.name == "DBI ↓":
            best_val = pd.to_numeric(s, errors="coerce").min()
            return ["background-color:#d4edda; font-weight:bold"
                    if pd.to_numeric(v, errors="coerce") == best_val
                    else "" for v in s]
        return [""] * len(s)

    st.dataframe(
        metrics_df.style.apply(_highlight),
        hide_index=True, use_container_width=True
    )
    st.caption("🟢 Green = best value for each metric column.")

    # ── 4C. Bar charts: all three metrics ────────────────────────────────────
    st.markdown("### Visual Metric Comparison")
    colors_m = ["#2196F3", "#FF9800", "#4CAF50"]
    c1, c2, c3 = st.columns(3)

    def _bar_chart(ax, values, ylabel, title, fmt="{:.3f}"):
        bars = ax.bar(method_order, values, color=colors_m, edgecolor="white")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_ylim(0, max(values) * 1.3 + 1e-6)
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + max(values) * 0.02,
                    fmt.format(val), ha="center", va="bottom", fontsize=9)
        ax.grid(axis="y", alpha=0.3)

    with c1:
        fig, ax = plt.subplots(figsize=(4, 3.5))
        _bar_chart(ax, [metrics[m]["sil"] for m in method_order],
                   "Silhouette Score", "Silhouette ↑  (higher = better)")
        plt.tight_layout(); st.pyplot(fig, use_container_width=True); plt.close()

    with c2:
        fig, ax = plt.subplots(figsize=(4, 3.5))
        _bar_chart(ax, [metrics[m]["dbi"] for m in method_order],
                   "Davies-Bouldin Index", "DBI ↓  (lower = better)")
        plt.tight_layout(); st.pyplot(fig, use_container_width=True); plt.close()

    with c3:
        fig, ax = plt.subplots(figsize=(4, 3.5))
        _bar_chart(ax, [metrics[m]["chi"] for m in method_order],
                   "Calinski-Harabasz Index", "CHI ↑  (higher = better)",
                   fmt="{:.0f}")
        plt.tight_layout(); st.pyplot(fig, use_container_width=True); plt.close()

    st.divider()

    # ── 4D. Method agreement (ARI) ───────────────────────────────────────────
    st.markdown("### Method Agreement  —  Adjusted Rand Index (ARI)")
    st.caption(
        "ARI measures how consistently two methods assign pixels to the same cluster. "
        "1.0 = perfect agreement  ·  0.0 = random  ·  negative = worse than random."
    )

    col_a, col_b = st.columns([1, 1], gap="large")

    with col_a:
        ari_rows = [
            {"Pair": k, "ARI": round(v, 4),
             "Agreement": "High" if v > 0.6 else "Moderate" if v > 0.3 else "Low"}
            for k, v in ari.items()
        ]
        st.dataframe(pd.DataFrame(ari_rows), hide_index=True,
                     use_container_width=True)
        best_pair = max(ari, key=lambda k: ari[k])
        st.info(
            f"**Highest agreement:** {best_pair} (ARI = {ari[best_pair]:.4f})  \n"
            f"This pair assigns pixels most similarly to each other."
        )

    with col_b:
        method_names = ["K-Means", "HDBSCAN", "GMM"]
        ari_mat = np.array([
            [1.0,              ari["K-Means vs HDBSCAN"], ari["K-Means vs GMM"]],
            [ari["K-Means vs HDBSCAN"], 1.0,              ari["HDBSCAN vs GMM"]],
            [ari["K-Means vs GMM"],     ari["HDBSCAN vs GMM"], 1.0],
        ])
        fig, ax = plt.subplots(figsize=(5, 4))
        im = ax.imshow(ari_mat, cmap="YlOrRd", vmin=0, vmax=1)
        plt.colorbar(im, ax=ax, fraction=0.046)
        ax.set_xticks(range(3)); ax.set_yticks(range(3))
        ax.set_xticklabels(method_names); ax.set_yticklabels(method_names)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{ari_mat[i, j]:.3f}", ha="center",
                        va="center", fontsize=11,
                        color="white" if ari_mat[i, j] > 0.65 else "black")
        ax.set_title("Method Agreement Heatmap (ARI)", fontsize=11)
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close()

    st.divider()

    # ── 4E. UMAP side-by-side all 3 methods ──────────────────────────────────
    st.markdown("### Same Feature Space — Three Different Partitions")
    if emb is not None:
        fig, axes = plt.subplots(1, 3, figsize=(21, 7))
        for ax, (lab_full, title) in zip(axes, [
            (km_lab,  "K-Means"),
            (hdb_lab, "HDBSCAN"),
            (gmm_lab, "GMM"),
        ]):
            lab_vis = lab_full[vis_i]
            for i, c in enumerate(sorted(np.unique(lab_vis))):
                mask  = lab_vis == c
                color = TAB10[i % 10] if c >= 0 else "#cccccc"
                n_c   = int(mask.sum())
                hlabel = (cluster_health.get(int(c), f"C{c}")
                          if title == "K-Means" else f"C{c} ({n_c:,} px)")
                ax.scatter(emb[mask, 0], emb[mask, 1],
                           s=1, alpha=0.4, color=color, label=hlabel)
            n_real = len(np.unique(lab_vis[lab_vis >= 0]))
            ax.set_title(f"{title}  —  {n_real} clusters", fontsize=12)
            ax.set_xlabel("UMAP-1"); ax.set_ylabel("UMAP-2")
            ax.legend(markerscale=8, fontsize=8, loc="upper right",
                      framealpha=0.85)
        plt.suptitle("UMAP Feature Space  ·  Same Embedding, Three Clusterings",
                     fontsize=13, y=1.01)
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close()

    st.divider()

    # ── 4F. Health class distribution per method ──────────────────────────────
    st.markdown("### Health Class Distribution per Method")
    st.caption("How each clustering method distributes pixels across health categories.")

    health_dists = {}
    for mname, lab in [("K-Means", km_lab),
                        ("HDBSCAN", hdb_lab),
                        ("GMM",     gmm_lab)]:
        dist = {}
        for c in np.unique(lab[lab >= 0]):
            h = cluster_health.get(int(c), f"Cluster {c}")
            dist[h] = dist.get(h, 0) + int((lab == c).sum())
        total = sum(dist.values())
        health_dists[mname] = {k: v / total * 100 for k, v in dist.items()}

    all_health = sorted({h for d in health_dists.values() for h in d})
    fig, ax = plt.subplots(figsize=(13, 5))
    x = np.arange(len(all_health))
    w = 0.25
    for i, (mname, dist) in enumerate(health_dists.items()):
        vals = [dist.get(h, 0) for h in all_health]
        bars = ax.bar(x + i * w, vals, w, label=mname,
                      color=colors_m[i], alpha=0.85, edgecolor="white")
        for bar, val in zip(bars, vals):
            if val > 1:
                ax.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + 0.3, f"{val:.1f}",
                        ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x + w)
    ax.set_xticklabels(all_health, rotation=20, ha="right", fontsize=10)
    ax.set_ylabel("% of clustered pixels")
    ax.set_title("Health Class Distribution  —  K-Means vs HDBSCAN vs GMM")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close()

    st.divider()

    # ── 4G. Cluster centroids heatmap ─────────────────────────────────────────
    st.markdown("### K-Means Cluster Centroids  (Mean Index Values)")
    st.caption(
        "Each row = one cluster. Values show the average spectral index for all "
        "pixels in that cluster. This is how health labels are derived."
    )
    centroid_rows = []
    for c in unique_cl:
        mask     = km_lab == c
        mean_raw = X_raw[mask].mean(axis=0)
        row = {
            "Health Class": cluster_health.get(int(c), f"C{c}"),
            "Pixels":       f"{int(mask.sum()):,}",
            "% Scene":      f"{mask.mean()*100:.1f}%",
        }
        row.update({n: round(float(mean_raw[i]), 3)
                    for i, n in enumerate(INDEX_NAMES)})
        centroid_rows.append(row)

    cent_df = pd.DataFrame(centroid_rows)
    ndvi_col = cent_df["NDVI"].astype(float)
    styled = (cent_df.style
              .background_gradient(subset=["NDVI", "EVI", "NDRE", "CIre"],
                                   cmap="RdYlGn", vmin=0, vmax=0.8)
              .background_gradient(subset=["NDWI", "LSWI"],
                                   cmap="RdBu", vmin=-0.4, vmax=0.4))
    st.dataframe(styled, hide_index=True, use_container_width=True)

    st.divider()

    # ── 4H. GMM confidence histogram ──────────────────────────────────────────
    st.markdown("### GMM Assignment Confidence Distribution")
    confidence = gmm_pro.max(axis=1)
    low_conf   = float((confidence < 0.6).mean() * 100)

    col_hist, col_info = st.columns([2, 1])
    with col_hist:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.hist(confidence, bins=60, color="#4CAF50", edgecolor="white", alpha=0.85)
        ax.axvline(float(confidence.mean()), color="red",  ls="--", lw=1.5,
                   label=f"Mean = {confidence.mean():.3f}")
        ax.axvline(0.60, color="orange", ls=":", lw=1.5,
                   label="Low-confidence threshold (0.6)")
        ax.set_xlabel("Max Posterior Probability per Pixel")
        ax.set_ylabel("Pixel Count")
        ax.set_title("GMM Assignment Confidence")
        ax.legend(); ax.grid(alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close()

    with col_info:
        st.metric("Mean Confidence", f"{confidence.mean():.3f}")
        st.metric("Low-conf pixels  (< 0.6)", f"{low_conf:.1f} %")
        st.info(
            "Low-confidence pixels sit near cluster boundaries in spectral space. "
            "They represent transitional crop states — neither clearly healthy "
            "nor clearly stressed."
        )


# ═══════════════════════════════════════════════════════════════════════════════
#  TAB 5 — HEALTH MAP
# ═══════════════════════════════════════════════════════════════════════════════
with tab5:
    st.subheader("🗺️ Spatial Crop Health Map")
    st.caption(
        "K-Means cluster labels mapped back to geographic coordinates and "
        "overlaid on the true-colour satellite image."
    )

    map_path = os.path.join(OUT_DIR, "06_health_map.png")
    if os.path.exists(map_path):
        st.image(map_path, use_container_width=True,
                 caption="Left: True colour  ·  Centre: Health cluster overlay  "
                         "·  Right: GMM assignment confidence")
    else:
        st.warning("Health map image not found. Run `06_map.py` to generate it.")

    st.divider()

    # ── Colour legend + area table ────────────────────────────────────────────
    st.subheader("Area Estimates per Health Class")

    PX_AREA_KM2 = (20 * 20) / 1e6    # 20 m pixel → 400 m² → 0.0004 km²
    area_rows = []
    for c in unique_cl:
        h     = cluster_health.get(int(c), "Unknown")
        color = HEALTH_PALETTE.get(h, "#888")
        n_px  = int((km_lab == c).sum())
        area  = n_px * PX_AREA_KM2
        pct   = n_px / len(km_lab) * 100
        area_rows.append({
            "Health Class":    h,
            "Color":           color,
            "Pixels":          f"{n_px:,}",
            "Area  (km²)":     f"{area:.1f}",
            "% Analysed Area": f"{pct:.1f}",
        })
    total_px   = len(km_lab)
    total_area = total_px * PX_AREA_KM2
    area_rows.append({
        "Health Class":    "TOTAL",
        "Color":           "—",
        "Pixels":          f"{total_px:,}",
        "Area  (km²)":     f"{total_area:.1f}",
        "% Analysed Area": "100.0",
    })

    area_df = pd.DataFrame(area_rows)
    st.dataframe(area_df.drop(columns=["Color"]),
                 hide_index=True, use_container_width=True)

    # Pie chart
    labels_pie = [r["Health Class"] for r in area_rows[:-1]]
    sizes_pie  = [float(r["% Analysed Area"]) for r in area_rows[:-1]]
    colors_pie = [HEALTH_PALETTE.get(r["Health Class"], "#888") for r in area_rows[:-1]]

    col_pie, col_info2 = st.columns([1, 1])
    with col_pie:
        fig, ax = plt.subplots(figsize=(6, 5))
        wedges, texts, autotexts = ax.pie(
            sizes_pie, labels=None, colors=colors_pie,
            autopct=lambda p: f"{p:.1f}%" if p > 3 else "",
            startangle=140, pctdistance=0.82,
        )
        ax.legend(wedges, labels_pie, loc="lower left",
                  fontsize=9, framealpha=0.9)
        ax.set_title("Health Class Distribution", fontsize=12)
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close()

    with col_info2:
        st.markdown("#### Health Class Descriptions")
        for hname, color in HEALTH_PALETTE.items():
            if hname == "Unknown":
                continue
            st.markdown(
                f"<span style='display:inline-block;width:14px;height:14px;"
                f"background:{color};border-radius:3px;margin-right:8px;'></span>"
                f"**{hname}**",
                unsafe_allow_html=True,
            )
        st.markdown("")
        st.info(
            "Health labels are derived from cluster centroid spectral signatures. "
            "NDRE and CIre (red-edge indices) are the most sensitive early-stress "
            "indicators and are unique to Sentinel-2."
        )

    st.divider()
    st.subheader("Index Distributions by Health Cluster")
    dist_path = os.path.join(OUT_DIR, "05_index_distributions.png")
    if os.path.exists(dist_path):
        st.image(dist_path, use_container_width=True,
                 caption="Box plots of spectral index values per K-Means health cluster")
    else:
        fig, axes = plt.subplots(2, 4, figsize=(20, 10))
        for ax, idx_name in zip(axes.flat, INDEX_NAMES):
            i = INDEX_NAMES.index(idx_name)
            groups  = [X_raw[km_lab == c, i] for c in unique_cl]
            xlabels = [cluster_health.get(int(c), f"C{c}") for c in unique_cl]
            bp = ax.boxplot(groups, patch_artist=True, showfliers=False, widths=0.6)
            for patch, c in zip(bp["boxes"], unique_cl):
                col = HEALTH_PALETTE.get(cluster_health.get(int(c), "Unknown"), "#888")
                patch.set_facecolor(col); patch.set_alpha(0.75)
            ax.set_title(idx_name, fontsize=12)
            ax.set_xticklabels(xlabels, rotation=30, ha="right", fontsize=8)
            ax.grid(axis="y", alpha=0.3)
        axes.flat[-1].axis("off")
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close()
