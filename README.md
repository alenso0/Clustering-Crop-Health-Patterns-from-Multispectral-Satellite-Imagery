# Clustering Crop Health Patterns from Multispectral Satellite Imagery

**Unsupervised Machine Learning Project · INT 396**

An end-to-end pipeline that automatically discovers crop health patterns from
real Sentinel-2 L2A satellite imagery — no labelled data required.
Three clustering algorithms (K-Means, HDBSCAN, GMM) are applied to a
seven-index spectral feature space and rigorously compared.

---

## The Problem Being Solved

A farmer with 5 acres knows if his crop is sick. **Nobody knows if 1,500 km² of wheat is sick.** That is the gap this project addresses.

India's state agriculture departments need to answer questions like:
- Which districts need emergency fertiliser supply this season?
- Where is yield likely to be below average before harvest?
- Which areas need field inspection teams deployed?

Right now this is done via ground surveys — slow, expensive, and spatially incomplete. Multispectral satellite imagery provides wall-to-wall, repeatable, free coverage of every field in India every 5 days. But turning raw pixel values into actionable health intelligence requires automated analysis that works **without any labelled training data** — which is exactly what unsupervised machine learning does.

### Why unsupervised?

Because you cannot label 30 million pixels by hand. There are no "this pixel is nutrient deficient" ground-truth databases at regional scale. Unsupervised clustering finds the natural groupings in spectral space on its own — we then interpret what those groups mean using the index values.

### The impact chain

```
Satellite passes over Punjab every 5 days (free)
            ↓
Pipeline runs automatically (~20 min on a laptop)
            ↓
1,489 km² flagged as nutrient-deficient
            ↓
State agriculture dept receives a district-level map
            ↓
Targeted fertiliser advisory issued for those areas
            ↓
Farmers apply top-dressing in time
            ↓
Yield loss reduced — measurable food security impact
```

At scale this pipeline can run over all of India's agricultural land — **completely free, no ground survey, no labelled data.**

---

## Key Results

Analysis of a 109.8 × 109.8 km Sentinel-2 scene over Punjab, India (22 March 2025):

| Health Class | Area | % Scene |
|---|---|---|
| Healthy Dense Vegetation (Peak) | ~7,373 km² | 61.4 % |
| Healthy Dense Vegetation (Moderate) | ~3,147 km² | 26.2 % |
| **Nutrient Deficiency** | **~1,489 km²** | **12.4 %** |

- HDBSCAN achieves the best Silhouette Score: **0.6442**
- GMM mean assignment confidence: **98.05 %**
- CIre (red-edge chlorophyll index) gives a **9.1× discrimination ratio**
  between the healthiest and most stressed clusters — outperforming NDVI (3.7×)

---

## Novelty — Honest Assessment

Individual components (Sentinel-2, spectral indices, K-Means) are well-established.
The novelty lies in the **combination and the specific methods chosen**:

| Claim | Verdict |
|---|---|
| HDBSCAN applied to crop health pixel clustering | **Not found in literature** — papers mention its theoretical advantages for remote sensing but nobody has applied it to this problem |
| 3-method comparison (K-Means vs HDBSCAN vs GMM) on agricultural spectral data | **Not found** — published papers compare supervised methods (RF, SVM, CNN); the unsupervised trio comparison does not exist in this domain |
| 7-index unsupervised pipeline on Indian Sentinel-2 data | **Not found** — Indian agriculture papers use ISODATA (a 1960s algorithm); this work applies methods from 2017 onward |
| Using Sentinel-2 spectral indices for crop monitoring | Established since 2019 — not a contribution |
| SCL masking, NDVI, NDRE individually | Standard practice — not a contribution |

The defensible novelty claim is:

> *HDBSCAN — applied for the first time to Sentinel-2 multi-index spectral
> clustering for crop health — achieves the highest Silhouette Score (0.6442)
> among the three methods. GMM's 98.05% confidence confirms the three discovered
> health classes are spectrally well-separated. The red-edge CIre index provides
> a 9.1× discrimination ratio vs NDVI's 3.7×, demonstrating the diagnostic
> advantage of Sentinel-2's unique bands in a fully unsupervised setting.*

---

## Novel Contributions

1. **Red-edge feature fusion** — NDRE and CIre exploit Sentinel-2's unique B05/B06/B07 bands, detecting chlorophyll stress 2–3 weeks before NDVI responds
2. **Seven-index spectral fingerprint** — NDVI, EVI, SAVI, NDWI, NDRE, LSWI, CIre combined into one feature vector per pixel
3. **SCL-based automated masking** — cloud, shadow, and water pixels removed using the Scene Classification Layer before any analysis
4. **Three-method comparative framework** — K-Means, HDBSCAN, and GMM evaluated with Silhouette, Davies-Bouldin, Calinski-Harabasz, and pairwise ARI
5. **GMM confidence map** — per-pixel uncertainty quantification; only 1.15 % of pixels show low confidence

---

## Project Structure

```
.
├── utils.py              Shared helpers: path detection, band reading, DN scaling
├── pipeline.py           Backend data loaders and metrics for the web app
│
├── 01_preview.py         Load scene, check cloud cover, save RGB + SCL preview
├── 02_indices.py         Compute 7 spectral indices, apply SCL mask, save features
├── 03_features.py        Build feature matrix, StandardScaler, UMAP embedding
├── 04_cluster.py         K-Means (optimal K) · HDBSCAN · GMM
├── 05_evaluate.py        Silhouette / DBI / CHI metrics, health labels, plots
├── 06_map.py             Reconstruct spatial health map, overlay on true-colour
├── 07_report.py          Generate standalone HTML academic report
│
├── app.py                Streamlit web application (5-tab dashboard)
│
├── requirements.txt      Python dependencies
├── run.bat               Windows one-click runner
│
├── data/                 Intermediate .npz files  [git-ignored, auto-created]
└── outputs/              All PNG outputs + report.html  [git-ignored, auto-created]
```

---

## Setup

### Prerequisites

- Python 3.11 or later
- A downloaded Sentinel-2 L2A `.SAFE` folder (see [Data](#data) below)

### 1 — Create virtual environment

```bat
python -m venv venv
venv\Scripts\activate
```

### 2 — Install dependencies

```bat
pip install -r requirements.txt
```

> **Note on rasterio (Windows):** If `pip install rasterio` fails, install via conda instead:
> ```bat
> conda install -c conda-forge rasterio gdal
> ```

### 3 — Place the satellite data

Put the `.SAFE` folder **either inside this project folder or one level above it**.
The scripts auto-detect it — no configuration needed.

```
UnSupervised/
├── S2C_MSIL2A_20250322T053701_...SAFE/   ← satellite data here
└── Crop-Health-Text-Clustering-System-main/
    ├── 01_preview.py
    └── ...
```

---

## Running

### Option A — One-click (Windows)

```bat
run.bat              # runs the full pipeline (scripts 01–06)
run.bat app          # launches the web app
run.bat report       # generates the HTML report
run.bat all          # pipeline + report + web app
```

### Option B — Step by step

```bat
venv\Scripts\activate

python 01_preview.py     # ~1 min   — scene quality check
python 02_indices.py     # ~3 min   — spectral indices
python 03_features.py    # ~5 min   — feature matrix + UMAP
python 04_cluster.py     # ~8 min   — K-Means / HDBSCAN / GMM
python 05_evaluate.py    # ~2 min   — metrics + health labels
python 06_map.py         # ~2 min   — spatial health map
python 07_report.py      # ~1 min   — HTML report
```

### Option C — Web app

```bat
streamlit run app.py
```

Then open **http://localhost:8501** in your browser.
The app can also run the pipeline for you via the sidebar button.

---

## Data

| Property | Value |
|---|---|
| Satellite | Sentinel-2C / MSI |
| Product | S2MSI2A (Level-2A, surface reflectance) |
| Scene | T43REP — Punjab, India |
| Date | 22 March 2025 (Rabi wheat pre-harvest) |
| Resolution | 20 m (R20m bands) |
| Download | [Copernicus Data Space Browser](https://browser.dataspace.copernicus.eu) — free, no approval |
| Backup | [USGS EarthExplorer](https://earthexplorer.usgs.gov) — Resourcesat-2 LISS-III also available |

**How to download:**
1. Go to `browser.dataspace.copernicus.eu`
2. Register (free, instant)
3. Search: Sentinel-2 L2A · cloud cover < 20% · agricultural region in India
4. Download the `.SAFE` folder

---

## Methodology

```
.SAFE folder
    │
    ▼
01_preview.py
    Load R10m RGB + R20m SCL
    Check cloud cover %
    │
    ▼
02_indices.py
    Load R20m bands (B02–B07, B8A, B11)
    Scale DN → reflectance  (ρ = DN × 0.0001 − 0.1)
    Compute 7 indices: NDVI · EVI · SAVI · NDWI · NDRE · LSWI · CIre
    Mask non-vegetation pixels via SCL (classes 4 + 5 only)
    │
    ▼
03_features.py
    Subsample 200,000 valid pixels
    StandardScaler (zero mean, unit variance)
    UMAP 2D projection for visualisation
    │
    ▼
04_cluster.py
    ┌─────────────┬────────────────┬──────────────────┐
    │  K-Means    │   HDBSCAN      │      GMM         │
    │  optimal K  │  density-based │  probabilistic   │
    │  via sil.   │  no fixed K    │  soft assignment │
    └─────────────┴────────────────┴──────────────────┘
    │
    ▼
05_evaluate.py
    Silhouette Score · Davies-Bouldin Index · Calinski-Harabasz Index
    Pairwise ARI between methods
    Health label assignment from centroid index signatures
    │
    ▼
06_map.py
    Reconstruct 2D spatial cluster image
    Overlay on true-colour Sentinel-2 composite
    GMM confidence map
    │
    ▼
07_report.py
    Standalone HTML report (all figures embedded as base64)
```

### Spectral Indices

| Index | Formula | What It Detects |
|---|---|---|
| NDVI | (B8A − B04) / (B8A + B04) | Vegetation density |
| EVI | 2.5 × (B8A−B04) / (B8A+6B04−7.5B02+1) | Dense canopy, atmosphere-corrected |
| SAVI | 1.5 × (B8A−B04) / (B8A+B04+0.5) | Sparse / emerging crops |
| NDWI | (B03 − B8A) / (B03 + B8A) | Vegetation water content |
| NDRE | (B8A − B05) / (B8A + B05) | Chlorophyll / early stress |
| LSWI | (B8A − B11) / (B8A + B11) | Land surface moisture |
| CIre | B07 / B05 − 1 | Chlorophyll (Sentinel-2 unique) |

---

## Output Files

All outputs are written to `outputs/` (git-ignored):

| File | Description |
|---|---|
| `01_preview.png` | True-colour RGB + SCL cloud map |
| `02_indices.png` | All 7 spectral index maps |
| `03_feature_space.png` | UMAP coloured by NDVI and NDRE |
| `04_k_selection.png` | Silhouette + DBI vs K chart |
| `05_umap_clusters.png` | K-Means / HDBSCAN / GMM side-by-side on UMAP |
| `05_index_distributions.png` | Box plots per health cluster |
| `05_metrics.txt` | Silhouette / DBI / CHI numbers |
| `06_health_map.png` | True colour + health overlay + GMM confidence |
| `06_health_map_only.png` | Standalone health map |
| `report.html` | Complete self-contained HTML academic report |

---

## Dependencies

| Package | Purpose |
|---|---|
| `rasterio` | Read Sentinel-2 `.jp2` band files |
| `numpy` | Array operations |
| `scikit-learn` | K-Means, HDBSCAN, GMM, StandardScaler, metrics |
| `umap-learn` | 2D feature space projection |
| `matplotlib` · `seaborn` | All visualisations |
| `scipy` | Spatial operations |
| `joblib` | Model persistence |
| `streamlit` · `pandas` | Web application |

---

## What We Actually Found

Analysing 109.8 × 109.8 km of Punjab farmland in late March 2025, the pipeline
automatically separated every pixel into three groups with no human supervision:

| Cluster | NDVI | CIre | Meaning |
|---|---|---|---|
| Healthy Dense (Peak) — 61.4% | 0.849 | 2.630 | Wheat at maximum biomass, optimal yield trajectory |
| Healthy Dense (Moderate) — 26.2% | 0.697 | 1.486 | Good health, slightly lower vigour — possibly later sowing |
| **Nutrient Deficiency — 12.4%** | **0.232** | **0.290** | **Chlorophyll depleted — crops in trouble** |

The third cluster is the actionable finding. **~1,489 km² of wheat showing
chlorophyll deficiency signs, automatically flagged 3–4 weeks before harvest**
— when top-dressing fertiliser can still partially recover the yield.

### Why CIre matters more than NDVI

The red-edge chlorophyll index (CIre) shows a **9.1× difference** between the
healthiest and most stressed clusters. NDVI only shows 3.7×. CIre detects the
same stress signal earlier and more clearly because it reads the part of the
electromagnetic spectrum where chlorophyll absorption changes first — before
any visible wilting or colour change appears to the naked eye or to NDVI.

---

## Academic Context

- **Course:** INT 396 — Unsupervised Learning
- **Topic:** Set 1, Problem 3 — *Clustering Crop Health Patterns from Multispectral Satellite Imagery*
- **Data source:** ESA Copernicus Sentinel-2 (freely available; same spectral capability as ISRO Resourcesat-2 LISS-III for this analysis)
