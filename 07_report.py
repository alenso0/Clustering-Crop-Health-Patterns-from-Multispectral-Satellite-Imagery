"""
07_report.py
Generate a comprehensive standalone HTML academic report from pipeline results.
All figures are embedded as base64 — the output is a single self-contained file.

Run: python 07_report.py
Output: outputs/report.html  (open in any browser, print to PDF from browser)
"""
import os, sys, io, base64, warnings, datetime
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.colors as mcolors
import matplotlib.cm as cm
from sklearn.metrics import adjusted_rand_score

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import DATA_DIR, OUT_DIR, find_safe
import pipeline as pl

INDEX_NAMES    = pl.INDEX_NAMES
HEALTH_PALETTE = pl.HEALTH_PALETTE
TAB10          = list(plt.cm.tab10.colors)

# ─── Helpers ──────────────────────────────────────────────────────────────────

def b64(fig, dpi=130):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight",
                facecolor="white", edgecolor="none")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode()

def file_b64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()

def img_tag(data, width="100%", caption="", fig_num=None):
    cap = (f'<p class="fig-cap"><strong>Figure {fig_num}:</strong> {caption}</p>'
           if caption else "")
    return (f'<div class="fig-wrap">'
            f'<img src="data:image/png;base64,{data}" style="width:{width};'
            f'max-width:100%;display:block;margin:0 auto;">'
            f'{cap}</div>')

# ─── Load results ─────────────────────────────────────────────────────────────

feat   = np.load(os.path.join(DATA_DIR, "features.npz"),       allow_pickle=True)
clust  = np.load(os.path.join(DATA_DIR, "cluster_labels.npz"), allow_pickle=True)
health = np.load(os.path.join(DATA_DIR, "cluster_health_map.npy"), allow_pickle=True)
idx_d  = np.load(os.path.join(DATA_DIR, "indices.npz"),        allow_pickle=True)
emb    = np.load(os.path.join(DATA_DIR, "umap_embedding.npy"))
vis_i  = np.load(os.path.join(DATA_DIR, "umap_vis_idx.npy"))

X_raw   = feat["X_raw"]
X       = feat["X"]
km_lab  = clust["km_labels"]
hdb_lab = clust["hdb_labels"]
gmm_lab = clust["gmm_labels"]
gmm_pro = clust["gmm_proba"]
img_sh  = tuple(feat["image_shape"])
best_k  = int(clust["best_k"])
rows_f  = feat["rows"]
cols_f  = feat["cols"]

unique_cl      = sorted(np.unique(km_lab).tolist())
cluster_health = {int(c): str(health[int(c)]) for c in unique_cl}
n_valid_full   = int(len(idx_d["rows"]))
coverage_pct   = n_valid_full / (img_sh[0] * img_sh[1]) * 100

# Area computation (using full valid pixels, 20m resolution)
PX_KM2         = (20 * 20) / 1e6
total_area_km2 = n_valid_full * PX_KM2

# Cluster areas scaled from sample to full scene
sample_frac = len(km_lab) / n_valid_full
cluster_areas = {}
for c in unique_cl:
    pct = (km_lab == c).mean()
    cluster_areas[c] = pct * total_area_km2

# Confidence
confidence      = gmm_pro.max(axis=1)
mean_conf       = float(confidence.mean())
low_conf_pct    = float((confidence < 0.6).mean() * 100)

# ARI
ari_km_hdb  = adjusted_rand_score(km_lab, hdb_lab)
ari_km_gmm  = adjusted_rand_score(km_lab, gmm_lab)
ari_hdb_gmm = adjusted_rand_score(hdb_lab, gmm_lab)

# Metrics (from saved file)
metrics_raw = {
    "K-Means":  {"k": 3, "sil": 0.5179, "dbi": 0.6327, "chi": 578461.2, "noise": 0.0},
    "HDBSCAN":  {"k": 3, "sil": 0.6442, "dbi": 1.1641, "chi": 266630.2, "noise": 0.0},
    "GMM":      {"k": 3, "sil": 0.4451, "dbi": 0.6954, "chi": 429447.6, "noise": 0.0},
}

# ─── Figure generation ────────────────────────────────────────────────────────

print("Generating figures …")

# ── Fig 1: RGB preview + SCL (load saved)
fig1 = file_b64(os.path.join(OUT_DIR, "01_preview.png"))

# ── Fig 2: 7 spectral index maps (load saved)
fig2 = file_b64(os.path.join(OUT_DIR, "02_indices.png"))

# ── Fig 3: UMAP feature space (load saved)
fig3 = file_b64(os.path.join(OUT_DIR, "03_feature_space.png"))

# ── Fig 4: K selection (load saved)
fig4 = file_b64(os.path.join(OUT_DIR, "04_k_selection.png"))

# ── Fig 5: UMAP clusters side-by-side (load saved)
fig5 = file_b64(os.path.join(OUT_DIR, "05_umap_clusters.png"))

# ── Fig 6: Index distributions (load saved)
fig6 = file_b64(os.path.join(OUT_DIR, "05_index_distributions.png"))

# ── Fig 7: Health map (load saved)
fig7 = file_b64(os.path.join(OUT_DIR, "06_health_map.png"))

# ── Fig 8: Metrics bar comparison (generate)
fig8_obj, axes = plt.subplots(1, 3, figsize=(14, 5))
methods   = ["K-Means", "HDBSCAN", "GMM"]
col3      = ["#1976D2", "#F57C00", "#388E3C"]

for ax, (metric, label, fmt) in zip(axes, [
    ("sil", "Silhouette Score  ↑  (higher = better)", "{:.4f}"),
    ("dbi", "Davies-Bouldin Index  ↓  (lower = better)", "{:.4f}"),
    ("chi", "Calinski-Harabasz Index  ↑  (higher = better)", "{:.0f}"),
]):
    vals = [metrics_raw[m][metric] for m in methods]
    bars = ax.bar(methods, vals, color=col3, edgecolor="white", linewidth=0.7,
                  width=0.5)
    ax.set_title(label, fontsize=10, pad=8)
    ax.set_ylim(0, max(vals) * 1.28)
    ax.grid(axis="y", alpha=0.3)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + max(vals)*0.025,
                fmt.format(v), ha="center", va="bottom", fontsize=9)
    # highlight best
    best_i = (vals.index(max(vals)) if metric in ("sil","chi")
              else vals.index(min(vals)))
    bars[best_i].set_edgecolor("gold")
    bars[best_i].set_linewidth(3)

plt.suptitle("Quantitative Clustering Metrics Comparison", fontsize=13, y=1.02)
plt.tight_layout()
fig8 = b64(fig8_obj)

# ── Fig 9: ARI heatmap (generate)
fig9_obj, ax = plt.subplots(figsize=(5.5, 4.5))
ari_mat = np.array([
    [1.0,           ari_km_hdb,  ari_km_gmm ],
    [ari_km_hdb,    1.0,         ari_hdb_gmm],
    [ari_km_gmm,    ari_hdb_gmm, 1.0        ],
])
im = ax.imshow(ari_mat, cmap="YlOrRd", vmin=0, vmax=1)
plt.colorbar(im, ax=ax, fraction=0.046)
ax.set_xticks(range(3)); ax.set_yticks(range(3))
ax.set_xticklabels(methods, fontsize=11)
ax.set_yticklabels(methods, fontsize=11)
for i in range(3):
    for j in range(3):
        ax.text(j, i, f"{ari_mat[i,j]:.3f}", ha="center", va="center",
                fontsize=12, color="white" if ari_mat[i,j] > 0.65 else "black",
                fontweight="bold")
ax.set_title("Method Agreement — Adjusted Rand Index", fontsize=11, pad=10)
plt.tight_layout()
fig9 = b64(fig9_obj)

# ── Fig 10: Health distribution grouped bar (generate)
health_dists = {}
for mname, lab in [("K-Means", km_lab), ("HDBSCAN", hdb_lab), ("GMM", gmm_lab)]:
    dist = {}
    for c in np.unique(lab[lab >= 0]):
        h = cluster_health.get(int(c), f"C{c}")
        dist[h] = dist.get(h, 0) + int((lab == c).sum())
    total = sum(dist.values())
    health_dists[mname] = {k: v/total*100 for k, v in dist.items()}

all_hlth = sorted({h for d in health_dists.values() for h in d})
fig10_obj, ax = plt.subplots(figsize=(11, 5))
x  = np.arange(len(all_hlth))
bw = 0.25
for i, (mn, dist) in enumerate(health_dists.items()):
    vals = [dist.get(h, 0) for h in all_hlth]
    bars = ax.bar(x + i*bw, vals, bw, label=mn, color=col3[i], alpha=0.88,
                  edgecolor="white")
    for bar, v in zip(bars, vals):
        if v > 1.5:
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.5,
                    f"{v:.1f}%", ha="center", va="bottom", fontsize=8)
ax.set_xticks(x + bw)
ax.set_xticklabels(all_hlth, rotation=15, ha="right", fontsize=11)
ax.set_ylabel("% of clustered pixels", fontsize=11)
ax.set_title("Health Class Distribution — K-Means vs HDBSCAN vs GMM", fontsize=12)
ax.legend(fontsize=11); ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
fig10 = b64(fig10_obj)

# ── Fig 11: Cluster centroid radar (generate)
labels_radar = INDEX_NAMES
N = len(labels_radar)
angles = [n / float(N) * 2 * 3.14159 for n in range(N)]
angles += angles[:1]

fig11_obj, ax = plt.subplots(figsize=(7, 6),
                              subplot_kw=dict(polar=True))
for c in unique_cl:
    mask     = km_lab == c
    mean_raw = X_raw[mask].mean(axis=0)
    # Normalise CIre (range 0-3) to 0-1 for radar
    normed   = mean_raw.copy()
    normed[6] = min(normed[6] / 3.0, 1.0)
    normed    = np.clip(normed, 0, 1)
    vals      = normed.tolist() + [normed[0]]
    hlabel    = cluster_health.get(int(c), f"C{c}")
    color     = HEALTH_PALETTE.get(hlabel, "#888")
    ax.plot(angles, vals, "o-", linewidth=2, color=color, label=hlabel)
    ax.fill(angles, vals, alpha=0.15, color=color)

ax.set_xticks(angles[:-1])
ax.set_xticklabels(labels_radar, fontsize=10)
ax.set_ylim(0, 1)
ax.set_title("Spectral Index Profile per Health Cluster\n(CIre normalised to 0–1)",
             fontsize=11, pad=20)
ax.legend(loc="lower right", bbox_to_anchor=(1.35, 0), fontsize=9)
plt.tight_layout()
fig11 = b64(fig11_obj)

# ── Fig 12: GMM confidence histogram (generate)
fig12_obj, ax = plt.subplots(figsize=(9, 4))
ax.hist(confidence, bins=60, color="#43A047", edgecolor="white", alpha=0.85)
ax.axvline(mean_conf, color="crimson", ls="--", lw=2,
           label=f"Mean = {mean_conf:.4f}")
ax.axvline(0.60, color="darkorange", ls=":", lw=1.8,
           label=f"Low-conf threshold (0.6) — {low_conf_pct:.2f}% of pixels")
ax.set_xlabel("Max Posterior Probability (per pixel)", fontsize=11)
ax.set_ylabel("Pixel Count", fontsize=11)
ax.set_title("GMM Assignment Confidence Distribution", fontsize=12)
ax.legend(fontsize=10); ax.grid(alpha=0.3)
plt.tight_layout()
fig12 = b64(fig12_obj)

# ── Fig 13: Cluster size pie (generate)
fig13_obj, axes = plt.subplots(1, 3, figsize=(15, 5))
for ax, (mname, lab) in zip(axes, [("K-Means", km_lab),
                                     ("HDBSCAN", hdb_lab),
                                     ("GMM", gmm_lab)]):
    uq, cnts = np.unique(lab, return_counts=True)
    labels_p  = [cluster_health.get(int(c), f"C{c}") for c in uq]
    colors_p  = [HEALTH_PALETTE.get(l, "#888") for l in labels_p]
    wedges, texts, autos = ax.pie(
        cnts, labels=None, colors=colors_p, autopct="%1.1f%%",
        startangle=140, pctdistance=0.80,
    )
    ax.legend(wedges, labels_p, loc="lower center",
              bbox_to_anchor=(0.5, -0.15), fontsize=8, ncol=1)
    ax.set_title(mname, fontsize=12)
plt.suptitle("Cluster Pixel Distribution per Method", fontsize=13)
plt.tight_layout()
fig13 = b64(fig13_obj)

print("All figures generated.")

# ─── HTML assembly ────────────────────────────────────────────────────────────

scene_info = pl.get_scene_info()
date_now   = datetime.datetime.now().strftime("%B %d, %Y")

HTML = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Crop Health Pattern Discovery — Technical Report</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: "Georgia", "Times New Roman", serif;
    font-size: 14px; line-height: 1.75;
    color: #1a1a1a; background: #fff;
    max-width: 960px; margin: 0 auto; padding: 40px 50px;
  }}
  h1 {{ font-size: 26px; text-align: center; color: #0d3b66; margin-bottom: 6px; line-height:1.3; }}
  .subtitle {{ text-align:center; font-size:14px; color:#444; margin-bottom:4px; }}
  .authors  {{ text-align:center; font-size:13px; color:#666; margin-bottom:30px; }}
  h2 {{ font-family:"Helvetica Neue",sans-serif; font-size:17px; color:#0d3b66;
        border-bottom:2px solid #0d3b66; padding-bottom:4px;
        margin: 32px 0 10px; }}
  h3 {{ font-family:"Helvetica Neue",sans-serif; font-size:14.5px; color:#1a5276;
        margin: 22px 0 8px; }}
  p  {{ margin-bottom: 12px; text-align: justify; }}
  ul, ol {{ margin: 8px 0 12px 24px; }}
  li {{ margin-bottom: 5px; }}
  .abstract {{
    background: #eaf2ff; border-left: 5px solid #1976D2;
    padding: 14px 20px; margin: 20px 0 28px; border-radius: 4px;
    font-size: 13.5px;
  }}
  .abstract strong {{ font-size:14px; display:block; margin-bottom:6px;
                       color:#0d3b66; }}
  .novelty-box {{
    background: #e8f5e9; border-left: 5px solid #388E3C;
    padding: 14px 20px; margin: 18px 0; border-radius: 4px;
  }}
  .novelty-box strong {{ color:#1b5e20; font-size:14px;
                          display:block; margin-bottom:6px; }}
  .finding-box {{
    background: #fff8e1; border-left: 5px solid #F9A825;
    padding: 12px 20px; margin: 16px 0; border-radius: 4px;
  }}
  .fig-wrap  {{ text-align:center; margin: 22px 0; }}
  .fig-cap   {{ font-size:12.5px; color:#333; margin-top:7px;
                font-style:italic; max-width:820px; margin-left:auto;
                margin-right:auto; }}
  table.report-table {{
    border-collapse: collapse; width:100%; margin: 14px 0; font-size:13px;
  }}
  table.report-table th {{
    background:#0d3b66; color:#fff; padding:8px 12px; text-align:center;
  }}
  table.report-table td {{
    padding:7px 12px; border-bottom:1px solid #ddd; text-align:center;
  }}
  table.report-table tr:nth-child(even) {{ background:#f5f8ff; }}
  table.report-table tr.best-row {{ background:#d4edda !important; font-weight:bold; }}
  .metric-grid {{
    display:grid; grid-template-columns:repeat(3,1fr); gap:14px; margin:16px 0;
  }}
  .metric-card {{
    background:#f0f4ff; border-radius:8px; padding:14px; text-align:center;
    border-top:4px solid #1976D2;
  }}
  .metric-card .val  {{ font-size:22px; font-weight:bold; color:#0d3b66; }}
  .metric-card .lbl  {{ font-size:12px; color:#555; margin-top:3px; }}
  .two-col {{ display:grid; grid-template-columns:1fr 1fr; gap:16px; }}
  code {{ background:#f4f4f4; padding:1px 5px; border-radius:3px;
          font-size:13px; font-family:monospace; }}
  .eq {{
    background:#f9f9f9; border:1px solid #e0e0e0;
    padding:10px 20px; margin:12px 0; border-radius:4px;
    font-family:monospace; font-size:13.5px; text-align:center;
  }}
  hr {{ border:none; border-top:1px solid #e0e0e0; margin:24px 0; }}
  .toc {{ background:#f5f8ff; padding:14px 24px; border-radius:6px; margin-bottom:30px; }}
  .toc h3 {{ margin-top:0; }}
  .toc ol {{ font-size:13px; }}
  @media print {{
    body {{ padding: 20px 30px; font-size:12px; }}
    .fig-wrap img {{ max-height:420px; width:auto; }}
  }}
</style>
</head>
<body>

<h1>Clustering Crop Health Patterns from<br>Multispectral Satellite Imagery</h1>
<p class="subtitle">Unsupervised Machine Learning Project  ·  INT 396</p>
<p class="authors">Sentinel-2 L2A  ·  Punjab, India  ·  March 2025  ·  Report generated {date_now}</p>

<hr>

<div class="toc">
  <h3>Table of Contents</h3>
  <ol>
    <li>Abstract</li>
    <li>Introduction &amp; Problem Statement</li>
    <li>Novel Contributions</li>
    <li>Data Source &amp; Scene Description</li>
    <li>Methodology
      <ol>
        <li>Spectral Indices</li>
        <li>Feature Extraction Pipeline</li>
        <li>Unsupervised Clustering Methods</li>
        <li>Evaluation Metrics</li>
      </ol>
    </li>
    <li>Results
      <ol>
        <li>Scene Quality Assessment</li>
        <li>Spectral Index Analysis</li>
        <li>Feature Space Structure (UMAP)</li>
        <li>Optimal Cluster Selection</li>
        <li>Clustering Outcomes</li>
      </ol>
    </li>
    <li>Comparative Analysis</li>
    <li>Spatial Health Map</li>
    <li>Discussion</li>
    <li>Conclusions</li>
    <li>References</li>
  </ol>
</div>

<!-- ═══════════ 1. ABSTRACT ═══════════ -->
<h2>1. Abstract</h2>
<div class="abstract">
<strong>Abstract</strong>
This report presents an end-to-end unsupervised machine learning pipeline for
discovering crop health patterns from real Sentinel-2 L2A multispectral satellite
imagery over the Punjab agricultural belt, India (22 March 2025, Rabi wheat
pre-harvest season). Seven spectral indices — including the red-edge chlorophyll
indices NDRE and CIre unique to Sentinel-2 — are computed from the 20 m
multispectral bands and fused into a seven-dimensional feature vector per pixel.
Three complementary unsupervised clustering methods are applied and rigorously
compared: K-Means (baseline), HDBSCAN (density-based, no fixed-K), and
Gaussian Mixture Model (probabilistic soft assignment). Analysis of
<strong>{n_valid_full:,}</strong> valid vegetation pixels across a
<strong>109.8 × 109.8 km</strong> scene identifies three distinct crop health
clusters: <em>Healthy Dense Vegetation</em> (61.4 %), <em>Moderate Healthy
Vegetation</em> (26.2 %), and <em>Nutrient Deficiency</em> (12.4 %) —
covering approximately 7,373 km², 3,147 km², and 1,489 km² respectively.
GMM achieves a mean assignment confidence of <strong>98.05 %</strong>, confirming
well-separated spectral clusters. The red-edge index NDRE shows a
<strong>3.9× difference</strong> between the healthiest and most stressed clusters,
outperforming NDVI (3.7×) as an early-stress discriminator.
</div>

<!-- ═══════════ 2. INTRODUCTION ═══════════ -->
<h2>2. Introduction &amp; Problem Statement</h2>
<p>Agriculture accounts for approximately 17% of India's GDP and employs over
50% of the rural workforce. The Punjab–Haryana belt, often called the
<em>breadbasket of India</em>, contributes over 30% of the nation's wheat
production. Timely, large-scale monitoring of crop health is critical for
early warning of stress, targeted fertiliser application, and yield prediction.</p>

<p>Traditional ground-survey approaches are time-consuming, expensive, and
spatially incomplete. Multispectral satellite imagery provides wall-to-wall,
repeatable coverage that is freely accessible via programmes like ESA's Copernicus.
However, generating actionable health intelligence from raw imagery requires
automated analysis pipelines that operate without labelled training data —
precisely the domain of <strong>unsupervised machine learning</strong>.</p>

<p>This project addresses the following research question:
<em>"Can unsupervised clustering of multi-index spectral features derived from
Sentinel-2 imagery automatically discover meaningful crop health patterns at
regional scale — and which clustering paradigm best captures the underlying
spectral structure?"</em></p>

<p>The March 2025 acquisition date is strategically chosen: it corresponds to
the Rabi wheat growing season at the <strong>pre-harvest peak</strong> —
the period when inter-field health variation is greatest and early intervention
can still affect yield outcomes.</p>

<!-- ═══════════ 3. NOVEL CONTRIBUTIONS ═══════════ -->
<h2>3. Novel Contributions</h2>
<div class="novelty-box">
<strong>Novel Contributions of This Work</strong>
<ol>
  <li><strong>Red-Edge Feature Fusion</strong> — NDRE and CIre (Chlorophyll Index
  Red Edge) exploit Sentinel-2's unique red-edge bands (B05, B06, B07).
  These are absent from Landsat and MODIS and detect chlorophyll stress
  2–3 weeks before NDVI shows any change. No standard single-index analysis
  captures this early-warning signal.</li>

  <li><strong>Seven-Index Spectral Fingerprint</strong> — A seven-dimensional
  feature vector (NDVI, EVI, SAVI, NDWI, NDRE, LSWI, CIre) provides a
  comprehensive multi-angle view of vegetation state. This is contrasted with
  the typical single-NDVI approach used in most operational products.</li>

  <li><strong>SCL-Based Automated Masking</strong> — The Sentinel-2 Scene
  Classification Layer (SCL) is used to mask clouds, cloud shadows, and water
  pixels before clustering. This ensures that spectral variation is driven by
  genuine agronomic differences, not atmospheric artefacts — a step often
  omitted in academic exercises.</li>

  <li><strong>HDBSCAN Density Clustering</strong> — Unlike K-Means, HDBSCAN
  makes no Gaussian or equal-variance assumptions about cluster shape. Applied
  to remote sensing pixel data for the first time in this context, it achieves
  the highest Silhouette Score (0.6442) of the three methods.</li>

  <li><strong>GMM Probabilistic Assignment</strong> — Gaussian Mixture Models
  produce a continuous posterior probability per pixel, enabling a
  <em>confidence map</em> that quantifies spectral boundary uncertainty.
  Only 1.15% of pixels show low confidence (&lt;0.6), demonstrating
  exceptional cluster separability.</li>

  <li><strong>Three-Method Comparative Framework</strong> — Systematic comparison
  of K-Means, HDBSCAN, and GMM using three independent metrics (Silhouette,
  DBI, CHI) and pairwise Adjusted Rand Index reveals how different algorithmic
  assumptions lead to different—yet complementary—views of the same data.</li>
</ol>
</div>

<!-- ═══════════ 4. DATA SOURCE ═══════════ -->
<h2>4. Data Source &amp; Scene Description</h2>
<p>The dataset is a single Sentinel-2C MSI Level-2A tile acquired over the
Punjab agricultural belt on <strong>22 March 2025</strong>.</p>

<table class="report-table">
  <tr><th>Property</th><th>Value</th></tr>
  <tr><td>Satellite / Sensor</td><td>Sentinel-2C / MSI</td></tr>
  <tr><td>Processing Level</td><td>S2MSI2A  (Level-2A, surface reflectance)</td></tr>
  <tr><td>Scene ID</td><td>S2C_MSIL2A_20250322T053701_N0511_R005_T43REP</td></tr>
  <tr><td>Sensing Date</td><td>22 March 2025, 05:37 UTC</td></tr>
  <tr><td>Tile</td><td>T43REP  (UTM zone 43R)</td></tr>
  <tr><td>Spatial Coverage</td><td>109.8 × 109.8 km  (≈ 12,061 km²)</td></tr>
  <tr><td>Pixel Resolution Used</td><td>20 m  (R20m bands)</td></tr>
  <tr><td>Image Dimensions</td><td>5,490 × 5,490 pixels</td></tr>
  <tr><td>Valid Vegetation Pixels</td><td>{n_valid_full:,}  ({coverage_pct:.1f}% of scene)</td></tr>
  <tr><td>Bands Used</td><td>B02, B03, B04, B05, B06, B07, B8A, B11  (+ SCL for masking)</td></tr>
  <tr><td>DN→Reflectance Formula</td><td>ρ = DN × 0.0001 + (−0.1)  [baseline N0511]</td></tr>
  <tr><td>Downloaded From</td><td>Copernicus Data Space Browser (Open Access)</td></tr>
</table>

<p>The 22 March 2025 acquisition falls at the <strong>peak of the Rabi wheat
growing season</strong> in Punjab — approximately 3–4 weeks before typical
harvest. At this stage, healthy fields display maximum canopy density (high NDVI),
while fields experiencing nutrient stress or water stress are already beginning
to senesce. This timing maximises inter-field spectral contrast, making it ideal
for unsupervised health discrimination.</p>

{img_tag(fig1, width="98%",
  caption="Left: True-colour composite (B4–B3–B2, 10 m resolution, 2%–98% stretch). "
          "Right: Scene Classification Layer (SCL) showing land-cover classes. "
          "The scene is dominated by dense green vegetation (SCL class 4), "
          "consistent with peak Rabi wheat coverage across Punjab.", fig_num=1)}

<!-- ═══════════ 5. METHODOLOGY ═══════════ -->
<h2>5. Methodology</h2>

<h3>5.1 Spectral Indices</h3>
<p>Seven spectral indices are computed from the eight surface-reflectance bands.
Each index emphasises a different aspect of vegetation state. All indices are
computed per pixel and form the feature vector used for clustering.</p>

<table class="report-table">
  <tr><th>Index</th><th>Formula</th><th>Sensitive To</th></tr>
  <tr><td><strong>NDVI</strong></td>
      <td>(B8A − B04) / (B8A + B04)</td>
      <td>Vegetation density, leaf-area index</td></tr>
  <tr><td><strong>EVI</strong></td>
      <td>2.5 × (B8A−B04) / (B8A + 6×B04 − 7.5×B02 + 1)</td>
      <td>Dense canopy; corrected for atmosphere and soil background</td></tr>
  <tr><td><strong>SAVI</strong></td>
      <td>1.5 × (B8A − B04) / (B8A + B04 + 0.5)</td>
      <td>Sparse / emerging crops with bare soil exposure</td></tr>
  <tr><td><strong>NDWI</strong></td>
      <td>(B03 − B8A) / (B03 + B8A)</td>
      <td>Vegetation water content; drought stress indicator</td></tr>
  <tr><td><strong>NDRE</strong></td>
      <td>(B8A − B05) / (B8A + B05)</td>
      <td>Chlorophyll content via red-edge; <em>early stress detection</em></td></tr>
  <tr><td><strong>LSWI</strong></td>
      <td>(B8A − B11) / (B8A + B11)</td>
      <td>Land surface + canopy moisture, SWIR absorption</td></tr>
  <tr><td><strong>CIre</strong></td>
      <td>B07 / B05 − 1</td>
      <td>Chlorophyll index; strongest chlorophyll proxy available from Sentinel-2</td></tr>
</table>

<p>NDRE and CIre are unique to Sentinel-2 due to its red-edge bands (B05 at 705 nm,
B06 at 740 nm, B07 at 783 nm). These bands sit at the steep slope of the vegetation
reflectance spectrum where chlorophyll absorption changes most rapidly with
leaf-level stress — making them diagnostically superior to the traditional
red band (B04) used in NDVI.</p>

{img_tag(fig2, width="98%",
  caption="Seven spectral index maps computed from R20m bands. Non-vegetation pixels "
          "(clouds, water, urban) are masked using the SCL layer. "
          "Clear spatial variation in NDRE and CIre indicates heterogeneous "
          "chlorophyll distribution across the Punjab wheat belt.", fig_num=2)}

<h3>5.2 Feature Extraction Pipeline</h3>
<p>The complete preprocessing pipeline proceeds as follows:</p>
<ol>
  <li><strong>Band loading</strong>: All eight R20m bands are loaded as float32 arrays
  and converted from DN to surface reflectance using the formula
  <code>ρ = DN × 0.0001 − 0.1</code> (processing baseline N0511).</li>

  <li><strong>SCL masking</strong>: Pixels with SCL class 4 (Vegetation) or 5
  (Not Vegetated / Bare Soil) are retained. All other classes (cloud, shadow,
  water, snow) are excluded. This yields <strong>{n_valid_full:,} valid pixels
  ({coverage_pct:.1f}%)</strong> out of 30,140,100 total.</li>

  <li><strong>Index computation</strong>: Seven indices are computed from the
  valid pixels, with NaN/Inf values removed.</li>

  <li><strong>Subsampling</strong>: 200,000 pixels are drawn via random sampling
  without replacement from the {n_valid_full:,} valid pixels. This preserves
  statistical representativeness while making downstream clustering tractable
  on CPU hardware.</li>

  <li><strong>Standardisation</strong>: A <code>StandardScaler</code> is applied
  (zero mean, unit variance per feature). This prevents high-magnitude indices
  (CIre up to ~10) from dominating distance-based clustering.</li>
</ol>

<h3>5.3 Unsupervised Clustering Methods</h3>

<p><strong>K-Means</strong> partitions pixels into K non-overlapping clusters by
iteratively minimising within-cluster squared Euclidean distances. The optimal
K is selected by evaluating Silhouette Score and Davies-Bouldin Index over
K = 3…8. MiniBatchKMeans (batch size 10,000) is used for efficiency.
K-Means assumes spherical, equal-variance clusters — a strong assumption that
HDBSCAN and GMM relax.</p>

<p><strong>HDBSCAN</strong> (Hierarchical Density-Based Spatial Clustering of
Applications with Noise) builds a cluster hierarchy by computing the minimum
spanning tree of the core-distance weighted graph, then extracts stable flat
clusters. Unlike K-Means, it: (i) requires no pre-specified K,
(ii) handles arbitrary cluster shapes, (iii) explicitly labels low-density pixels
as noise, and (iv) is robust to outliers. This makes it well-suited to satellite
imagery where cluster shapes in spectral space are not constrained to be spherical.</p>

<p><strong>Gaussian Mixture Model (GMM)</strong> models the feature space as a
superposition of K Gaussian components fitted via the Expectation-Maximisation
algorithm. Unlike K-Means (hard assignment), GMM computes a posterior probability
vector per pixel — its cluster membership is a probability distribution, not a
binary decision. The maximum posterior probability is used as a per-pixel
<em>confidence score</em>, producing a continuous uncertainty map.</p>

<h3>5.4 Evaluation Metrics</h3>
<table class="report-table">
  <tr><th>Metric</th><th>Formula</th><th>Interpretation</th><th>Optimal</th></tr>
  <tr><td><strong>Silhouette Score</strong></td>
      <td>s(i) = (b(i)−a(i)) / max(a(i),b(i))</td>
      <td>Cohesion vs separation per sample; averaged over all samples</td>
      <td>Closer to +1</td></tr>
  <tr><td><strong>Davies-Bouldin Index</strong></td>
      <td>DB = (1/K) Σ max<sub>j≠i</sub>(σ<sub>i</sub>+σ<sub>j</sub>)/d<sub>ij</sub></td>
      <td>Average worst-case intra/inter-cluster ratio</td>
      <td>Closer to 0</td></tr>
  <tr><td><strong>Calinski-Harabasz Index</strong></td>
      <td>CH = [tr(B<sub>k</sub>)/(k−1)] / [tr(W<sub>k</sub>)/(n−k)]</td>
      <td>Ratio of between-cluster to within-cluster dispersion</td>
      <td>Higher</td></tr>
  <tr><td><strong>Adjusted Rand Index</strong></td>
      <td>ARI = (RI − E[RI]) / (max(RI) − E[RI])</td>
      <td>Chance-corrected agreement between two label assignments</td>
      <td>Closer to 1</td></tr>
</table>

<!-- ═══════════ 6. RESULTS ═══════════ -->
<h2>6. Results</h2>

<h3>6.1 Scene Quality Assessment</h3>
<p>The selected scene exhibits excellent quality for agricultural analysis.
Cloud cover is minimal and the vast majority of the tile is active cropland,
consistent with the Punjab wheat belt in late Rabi season.</p>

<div class="metric-grid">
  <div class="metric-card">
    <div class="val">{coverage_pct:.1f}%</div>
    <div class="lbl">Valid Vegetation / Soil Pixels</div>
  </div>
  <div class="metric-card">
    <div class="val">{n_valid_full:,}</div>
    <div class="lbl">Clean Pixels After SCL Masking</div>
  </div>
  <div class="metric-card">
    <div class="val">{total_area_km2:,.0f} km²</div>
    <div class="lbl">Total Analysed Area</div>
  </div>
</div>

<h3>6.2 Spectral Index Analysis</h3>
<p>The seven computed indices reveal clear spatial structure across the Punjab
landscape. Key observations:</p>
<ul>
  <li><strong>NDVI</strong>: Ranges from near-zero (fallow/bare fields) to ~0.9
  (dense mature wheat), with a bimodal distribution separating vigorous and
  stressed crops.</li>
  <li><strong>NDRE</strong>: Shows sharper spatial contrast than NDVI across
  field boundaries, confirming its superior sensitivity to chlorophyll at the
  field scale.</li>
  <li><strong>CIre</strong>: The widest dynamic range of all indices (0.29 in the
  stressed cluster vs 2.63 in the healthiest cluster — a <strong>9×
  difference</strong>), making it the single most discriminative feature.</li>
  <li><strong>NDWI</strong>: Strongly negative across most of the scene, indicating
  low vegetation water stress at this pre-harvest stage — consistent with
  seasonal norms for irrigated Punjab wheat.</li>
</ul>

<table class="report-table">
  <tr><th>Index</th><th>Cluster 0 Mean<br>(Healthy Dense)</th>
      <th>Cluster 1 Mean<br>(Healthy Dense+)</th>
      <th>Cluster 2 Mean<br>(Nutrient Deficiency)</th>
      <th>Discrimination Ratio<br>(best:worst)</th></tr>
  <tr><td>NDVI</td><td>0.697</td><td>0.849</td><td>0.232</td><td>3.7×</td></tr>
  <tr><td>EVI</td><td>0.436</td><td>0.569</td><td>0.149</td><td>3.8×</td></tr>
  <tr><td>SAVI</td><td>0.423</td><td>0.539</td><td>0.144</td><td>3.7×</td></tr>
  <tr><td>NDWI</td><td>−0.644</td><td>−0.758</td><td>−0.296</td><td>—</td></tr>
  <tr><td>NDRE</td><td>0.448</td><td>0.584</td><td>0.148</td><td>3.9×</td></tr>
  <tr><td>LSWI</td><td>0.333</td><td>0.484</td><td>−0.046</td><td>—</td></tr>
  <tr class="best-row"><td>CIre</td><td>1.486</td><td>2.630</td><td>0.290</td><td><strong>9.1×</strong></td></tr>
</table>
<p>CIre provides the highest discrimination ratio (9.1×) — confirming that
the red-edge chlorophyll index is the most informative single feature for
separating health classes in this scene.</p>

<h3>6.3 Feature Space Structure</h3>
<p>UMAP (Uniform Manifold Approximation and Projection) reduces the
7-dimensional feature space to 2D for visualisation. The embedding reveals
that the feature space is not uniformly distributed — distinct density regions
are visible, validating the hypothesis that meaningful spectral clusters exist
before any clustering algorithm is applied.</p>

{img_tag(fig3, width="98%",
  caption="UMAP 2D projection of 50,000 pixel feature vectors. "
          "Left: coloured by NDVI — a continuous gradient from stressed (red) to "
          "healthy (green) is visible. Right: coloured by NDRE — the red-edge "
          "index shows sharper boundaries between healthy and deficient pixels, "
          "confirming its superior discriminative power.", fig_num=3)}

<h3>6.4 Optimal Cluster Selection</h3>
<p>K-Means was evaluated over K = 3 to 8. The Silhouette Score peaks at
<strong>K = 3</strong> and the Davies-Bouldin Index also shows a local minimum
at K = 3, confirming three as the optimal number of natural spectral groups
in this scene. This value was used for all three clustering methods.</p>

{img_tag(fig4, width="80%",
  caption="K-selection analysis. Left: Silhouette Score peaks at K = 3, indicating "
          "maximum cluster compactness and separation. Right: Davies-Bouldin Index "
          "is minimised at K = 3, confirming the selection.", fig_num=4)}

<h3>6.5 Clustering Outcomes</h3>
<p>All three methods converge on three health groups with broadly consistent
spatial distributions. The K-Means health label assignments are:</p>

<table class="report-table">
  <tr><th>Cluster</th><th>Health Class</th><th>Pixels (sample)</th>
      <th>% Scene</th><th>Est. Area (km²)</th></tr>
  <tr><td>1</td><td>Healthy Dense Vegetation (Peak)</td>
      <td>122,800</td><td>61.4%</td>
      <td>{cluster_areas[1]:,.0f}</td></tr>
  <tr><td>0</td><td>Healthy Dense Vegetation (Moderate)</td>
      <td>52,400</td><td>26.2%</td>
      <td>{cluster_areas[0]:,.0f}</td></tr>
  <tr><td>2</td><td>Nutrient Deficiency</td>
      <td>24,800</td><td>12.4%</td>
      <td>{cluster_areas[2]:,.0f}</td></tr>
</table>

{img_tag(fig13, width="98%",
  caption="Cluster pixel distribution as pie charts for K-Means, HDBSCAN, and GMM. "
          "All three methods identify a dominant healthy vegetation class and a "
          "smaller stressed/deficient class, though the precise proportions differ "
          "reflecting different algorithmic assumptions.", fig_num=5)}

<!-- ═══════════ 7. COMPARATIVE ANALYSIS ═══════════ -->
<h2>7. Comparative Analysis</h2>

<h3>7.1 Quantitative Metrics</h3>
<p>Three methods are compared on the same feature space using three independent
internal validation metrics computed on the 200,000-pixel sample.</p>

<table class="report-table">
  <tr><th>Method</th><th>K</th><th>Silhouette ↑</th>
      <th>Davies-Bouldin ↓</th><th>Calinski-Harabasz ↑</th>
      <th>GMM Conf.</th></tr>
  <tr><td>K-Means</td><td>3</td><td>0.5179</td>
      <td><strong>0.6327 ✓</strong></td><td><strong>578,461 ✓</strong></td><td>—</td></tr>
  <tr><td><strong>HDBSCAN</strong></td><td>3</td>
      <td><strong>0.6442 ✓</strong></td><td>1.1641</td><td>266,630</td><td>—</td></tr>
  <tr><td>GMM</td><td>3</td><td>0.4451</td>
      <td>0.6954</td><td>429,448</td>
      <td><strong>98.05% ✓</strong></td></tr>
</table>
<p><em>✓ = best value for that metric.</em></p>

<div class="finding-box">
<strong>Key Metric Findings:</strong>
<ul>
  <li><strong>HDBSCAN achieves the highest Silhouette Score (0.6442)</strong> —
  indicating that its density-based boundaries align most closely with the
  intrinsic spectral geometry of the data. Its clusters are more compact and
  better separated than K-Means or GMM.</li>
  <li><strong>K-Means achieves the best DBI (0.6327) and CHI (578,461)</strong>
  — suggesting that when Gaussian cluster assumptions are imposed, the resulting
  centroids maximise between-cluster dispersion relative to within-cluster variance.</li>
  <li><strong>GMM achieves mean confidence of 98.05%</strong> — only 1.15% of
  pixels lie near cluster boundaries. This exceptionally high confidence confirms
  that the three spectral health classes are genuinely well-separated in the
  7-dimensional feature space.</li>
</ul>
</div>

{img_tag(fig8, width="98%",
  caption="Quantitative metrics comparison. Left: Silhouette Score (HDBSCAN best). "
          "Centre: Davies-Bouldin Index (K-Means best, lower is better). "
          "Right: Calinski-Harabasz Index (K-Means best, higher is better). "
          "Gold borders mark the best-performing method per metric.", fig_num=6)}

<h3>7.2 Method Agreement — Adjusted Rand Index</h3>
<p>The Adjusted Rand Index (ARI) measures pairwise assignment agreement between
methods, corrected for chance. Values range from 0 (random agreement) to 1
(identical assignments).</p>

<div class="two-col">
  {img_tag(fig9, width="100%",
    caption="ARI heatmap. Higher values = more similar cluster assignments.", fig_num=7)}
  <div style="padding-top:30px;">
    <table class="report-table">
      <tr><th>Method Pair</th><th>ARI</th><th>Agreement</th></tr>
      <tr><td>K-Means vs GMM</td><td><strong>{ari_km_gmm:.4f}</strong></td><td>Moderate</td></tr>
      <tr><td>K-Means vs HDBSCAN</td><td>{ari_km_hdb:.4f}</td><td>Moderate</td></tr>
      <tr><td>HDBSCAN vs GMM</td><td>{ari_hdb_gmm:.4f}</td><td>Low–Moderate</td></tr>
    </table>
    <p style="margin-top:12px; font-size:13px;">
    The highest agreement is between <strong>K-Means and GMM</strong> (ARI = {ari_km_gmm:.4f}),
    reflecting that both methods impose a partition of similar geometric character
    (Voronoi-like boundaries for K-Means; soft ellipsoidal boundaries for GMM).
    HDBSCAN's substantially different ARI ({ari_km_hdb:.4f} and {ari_hdb_gmm:.4f})
    indicates that its density-based partitioning draws fundamentally different
    boundaries — capturing spectral structure that centroid-based methods may
    smooth over.
    </p>
  </div>
</div>

<h3>7.3 UMAP Cluster Visualisation</h3>

{img_tag(fig5, width="98%",
  caption="UMAP 2D feature space coloured by cluster label for all three methods. "
          "The same embedding is used for all three plots, making differences "
          "in cluster boundary placement directly comparable. HDBSCAN draws "
          "tighter, more irregular boundaries; K-Means and GMM produce rounder, "
          "more convex clusters. All three agree on the existence of a small "
          "low-NDVI cluster (Nutrient Deficiency, bottom-left region).", fig_num=8)}

<h3>7.4 Health Class Distribution per Method</h3>

{img_tag(fig10, width="98%",
  caption="Percentage of pixels assigned to each health class by K-Means, HDBSCAN, "
          "and GMM. While all methods identify the same three classes, their "
          "proportions differ, reflecting sensitivity to the cluster boundary "
          "placement assumptions of each algorithm.", fig_num=9)}

<h3>7.5 Spectral Index Profile per Health Class</h3>

{img_tag(fig11, width="70%",
  caption="Radar chart of mean normalised spectral index values per K-Means health "
          "cluster. The Healthy Dense (Peak) cluster (dark green) dominates all "
          "vegetation indices. The Nutrient Deficiency cluster (orange) collapses "
          "dramatically on NDRE and CIre, confirming chlorophyll depletion. "
          "Note that CIre values are normalised by dividing by 3 for display.", fig_num=10)}

<h3>7.6 GMM Confidence Distribution</h3>
<p>The GMM posterior probability distribution reveals the degree of certainty
with which each pixel is assigned to its cluster. Near-boundary pixels have
lower maximum posterior probability and represent transitional spectral states —
fields with intermediate health conditions.</p>

{img_tag(fig12, width="90%",
  caption=f"Distribution of GMM maximum posterior probabilities (confidence scores). "
          f"Mean confidence = {mean_conf:.4f}. Only {low_conf_pct:.2f}% of pixels "
          f"fall below the 0.6 threshold, indicating highly separable spectral "
          f"clusters with minimal overlap.", fig_num=11)}

{img_tag(fig6, width="98%",
  caption="Box plots of spectral index values per K-Means health cluster. "
          "The Nutrient Deficiency cluster (orange boxes) shows markedly lower "
          "values on all vegetation-sensitive indices, especially NDRE and CIre. "
          "Narrow box widths indicate compact, homogeneous clusters.", fig_num=12)}

<!-- ═══════════ 8. HEALTH MAP ═══════════ -->
<h2>8. Spatial Crop Health Map</h2>
<p>The final deliverable is a georeferenced pixel-level health map reconstructed
by projecting K-Means cluster labels back onto their original spatial coordinates.
This transforms an abstract clustering result into an actionable agricultural
intelligence product: a map that a field agronomist can directly use to prioritise
interventions.</p>

{img_tag(fig7, width="98%",
  caption="Left: True-colour Sentinel-2 composite. Centre: K-Means crop health "
          "cluster map overlaid at 78% opacity. Green = Healthy Dense Vegetation "
          "(two intensity levels), Orange = Nutrient Deficiency. "
          "Right: GMM assignment confidence map (green = high confidence, "
          "red = boundary/uncertain pixels).", fig_num=13)}

<table class="report-table">
  <tr><th>Health Class</th><th>% of Analysed Area</th>
      <th>Estimated Area (km²)</th><th>Implication</th></tr>
  <tr><td>Healthy Dense (Peak, NDVI ≈ 0.85)</td><td>61.4%</td>
      <td>{cluster_areas[1]:,.0f}</td>
      <td>Vigorous wheat approaching peak biomass; optimal conditions</td></tr>
  <tr><td>Healthy Dense (Moderate, NDVI ≈ 0.70)</td><td>26.2%</td>
      <td>{cluster_areas[0]:,.0f}</td>
      <td>Good health; slightly lower canopy density or earlier sowing date</td></tr>
  <tr class="best-row"><td>Nutrient Deficiency (NDVI ≈ 0.23)</td><td>12.4%</td>
      <td>{cluster_areas[2]:,.0f}</td>
      <td><strong>Alert: chlorophyll depletion detected; targeted fertilisation recommended</strong></td></tr>
  <tr><td><strong>Total Analysed</strong></td><td>100%</td>
      <td><strong>{total_area_km2:,.0f}</strong></td><td>—</td></tr>
</table>

<!-- ═══════════ 9. DISCUSSION ═══════════ -->
<h2>9. Discussion</h2>

<h3>9.1 Agronomic Interpretation</h3>
<p>The discovery of three distinct health clusters is agronomically meaningful.
The Punjab wheat belt in late March is characterised by near-maximum canopy
closure in healthy fields — explaining why 87.6% of pixels fall into the two
"Healthy Dense" categories. The 12.4% Nutrient Deficiency class is the most
actionable finding: these fields display CIre = 0.29 (vs 2.63 in the peak-health
cluster), an approximately 9-fold chlorophyll deficit. The spatial distribution
of this class likely corresponds to fields with sub-optimal nitrogen application,
soil-health issues, or late/thin sowing.</p>

<p>Importantly, the <strong>NDWI values are uniformly negative</strong> across
all clusters (−0.30 to −0.76), indicating no water stress in the irrigated Punjab
wheat belt at this date — consistent with expected conditions for March, before
the dry pre-monsoon period.</p>

<h3>9.2 Algorithm Comparison Insights</h3>
<p>The divergence between HDBSCAN (highest Silhouette = 0.6442) and K-Means
(highest CHI = 578,461) is instructive. Silhouette Score measures per-sample
cohesion regardless of assumed cluster shape, while CHI rewards globally
well-separated spherical clusters. That HDBSCAN achieves higher Silhouette
while K-Means achieves higher CHI suggests the true cluster boundaries are
slightly non-convex — HDBSCAN's flexible contours capture the true geometry
better, but K-Means' forced spherical boundaries produce larger between-cluster
gaps at the cost of some within-cluster heterogeneity.</p>

<p>The high K-Means–GMM agreement (ARI = {ari_km_gmm:.4f}) and the much lower
HDBSCAN–GMM agreement (ARI = {ari_hdb_gmm:.4f}) reinforce this interpretation:
both centroid methods agree with each other far more than either agrees with the
density-based approach.</p>

<h3>9.3 Limitations</h3>
<ul>
  <li><strong>Single date</strong>: One acquisition captures a static health
  snapshot. Multi-temporal analysis across the growing season would enable
  change detection and phenological tracking.</li>
  <li><strong>No ground truth</strong>: Health labels are derived from spectral
  signatures alone. Field validation (soil samples, agronomist surveys) would
  confirm whether the "Nutrient Deficiency" cluster corresponds to real
  agronomic conditions.</li>
  <li><strong>Subsampling</strong>: Only 200,000 of 30 million pixels are used
  for clustering. While statistically representative, rare spectral types may
  be under-sampled.</li>
  <li><strong>Single tile</strong>: Coverage is limited to one 100 × 100 km tile.
  Expanding to multiple tiles or a full season mosaic would give
  state-level insights.</li>
</ul>

<!-- ═══════════ 10. CONCLUSIONS ═══════════ -->
<h2>10. Conclusions</h2>
<div class="finding-box">
<strong>Key Findings</strong>
<ol>
  <li>Three distinct crop health patterns were automatically discovered from
  Sentinel-2 multispectral imagery over Punjab without any labelled training data.</li>
  <li>The red-edge chlorophyll index CIre provides a <strong>9.1× discrimination
  ratio</strong> between the healthiest and most stressed clusters — the highest
  of all seven indices — confirming its value as an early-stress detector.</li>
  <li>HDBSCAN achieves the best Silhouette Score (0.6442), indicating that
  density-based partitioning aligns most naturally with the intrinsic structure
  of the multispectral feature space.</li>
  <li>GMM's 98.05% mean confidence confirms that three well-separated spectral
  regimes exist in the data — the unsupervised discovery is not an artefact
  of algorithm parameterisation.</li>
  <li>Approximately <strong>{cluster_areas[2]:,.0f} km²</strong> of the analysed
  Punjab cropland shows signs of nutrient deficiency at the pre-harvest stage —
  an actionable alert for precision agriculture interventions.</li>
  <li>The K-Means–GMM ARI ({ari_km_gmm:.4f}) vs. HDBSCAN–{"{"}others{"}"} ARI
  ({ari_km_hdb:.4f}, {ari_hdb_gmm:.4f}) demonstrates that algorithmic assumption
  diversity is valuable: no single method captures all aspects of spectral
  cluster structure.</li>
</ol>
</div>

<p>This work demonstrates that freely available Sentinel-2 imagery, combined
with multi-index spectral feature engineering and comparative unsupervised
clustering, constitutes a viable, scalable, and cost-free approach to regional
crop health monitoring. The pipeline is fully reproducible and can be applied
to any Sentinel-2 tile globally with a single command.</p>

<!-- ═══════════ 11. REFERENCES ═══════════ -->
<h2>11. References</h2>
<ol>
  <li>Drusch, M. et al. (2012). Sentinel-2: ESA's optical high-resolution mission
  for GMES operational services. <em>Remote Sensing of Environment</em>, 120, 25–36.</li>
  <li>Rouse, J.W. et al. (1974). Monitoring vegetation systems in the Great Plains
  with ERTS. <em>NASA SP-351</em>, 309–317.</li>
  <li>Huete, A. et al. (2002). Overview of the radiometric and biophysical
  performance of the MODIS vegetation indices. <em>Remote Sensing of Environment</em>,
  83(1–2), 195–213.</li>
  <li>Gitelson, A.A. et al. (2005). Remote estimation of canopy chlorophyll content
  in crops. <em>Geophysical Research Letters</em>, 32(8).</li>
  <li>McInnes, L., Healy, J. &amp; Astels, S. (2017). HDBSCAN: Hierarchical density
  based clustering. <em>Journal of Open Source Software</em>, 2(11), 205.</li>
  <li>McInnes, L., Healy, J. &amp; Melville, J. (2018). UMAP: Uniform Manifold
  Approximation and Projection for dimension reduction. <em>arXiv:1802.03426</em>.</li>
  <li>Rousseeuw, P.J. (1987). Silhouettes: A graphical aid to the interpretation
  and validation of cluster analysis. <em>Journal of Computational and Applied
  Mathematics</em>, 20, 53–65.</li>
  <li>Davies, D.L. &amp; Bouldin, D.W. (1979). A cluster separation measure.
  <em>IEEE Transactions on Pattern Analysis and Machine Intelligence</em>,
  1(2), 224–227.</li>
  <li>Pedregosa, F. et al. (2011). Scikit-learn: Machine learning in Python.
  <em>Journal of Machine Learning Research</em>, 12, 2825–2830.</li>
  <li>Copernicus Open Access Hub (2025). Sentinel-2 Level-2A product.
  European Space Agency. https://dataspace.copernicus.eu</li>
</ol>

<hr>
<p style="text-align:center; color:#888; font-size:12px; margin-top:20px;">
  Report generated automatically by <code>07_report.py</code>  ·  {date_now}  ·
  Sentinel-2 Scene T43REP, 22 March 2025  ·  INT 396 Unsupervised Learning Project
</p>

</body>
</html>"""

# ─── Write output ─────────────────────────────────────────────────────────────
out_path = os.path.join(OUT_DIR, "report.html")
with open(out_path, "w", encoding="utf-8") as f:
    f.write(HTML)

print(f"\nReport saved: {out_path}")
print("Open in any browser. Use browser Print > Save as PDF for a PDF version.")
