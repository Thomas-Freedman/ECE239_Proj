# IoT Device Fingerprinting via Deep Learning on Network Traffic

## Paper

*"Lightweight Neural Feature Extraction for IoT Device Fingerprinting"*

**PDF:** [report.pdf](./ECE_239AS_Project_Report_Thomas_Freedman_Eli_Foerst.pdf)

---

## Overview

This project trains 1D/2D CNN and GRU-based sequence models on flow-level network traffic features extracted from packet captures (PCAPs) to fingerprint IoT devices. Feature representations include raw packet sizes, inter-arrival times, raw payload bytes, and header bytes. Gradient attribution (Integrated Gradients) is used to interpret which byte positions drive classification.

Two datasets are evaluated:
- **UNSW dataset** — a full-day PCAP capture chunked into 5-minute files (`10/`)
- **NCSU dataset** — PCAP captures in `ncsu_data/`

---

## Directory Guide

| Path | Purpose |
|------|---------|
| `data/raw/` | Small device-mapping CSVs committed to the repo |
| `notebooks/` | Jupyter workflows — analysis, training, and plots |
| `scripts/` | Shared model definitions (`cnn.py`, `gru.py`) |
| `figures/` | Auto-generated paper figures (PNGs) |
| `checkpoints/` | Saved model weights (gitignored; not committed) |

---

## Figures

All figures are in [`figures/`](figures/). The table below maps each file to the paper section that produces it.

| File | Notebook section | Description |
|------|-----------------|-------------|
| `figures/init_class_dist.png` | § Class Balancing | Class distribution before balancing |
| `figures/packet_size_seq_lengths.png` | § 5. Packet Size Sequence Extraction | Distribution of sequence lengths |
| `figures/raw_cnn_confusion.png` | § 14. Payload Byte CNN | Confusion matrix — raw byte CNN |
| `figures/glob_importance_payload.png` | § Gradient Analysis | Global IG importance — payload bytes |
| `figures/glob_importance_header.png` | § Gradient Analysis | Global IG importance — header bytes |
| `figures/confusion_IGs.png` | § Gradient Analysis | Per-class IG attribution heatmap |
| `figures/annotated_header_global_importance.png` | § Specific Byte Value Analyses | Annotated header byte importance with protocol fields |

---

## Notebooks

The analysis in this project builds off of each successive cell. The notebooks below provide a step by step process for deriving all results found in our paper from scratch. Because of the sequential nature of our analysis, separation into individual notebooks per plot would be infeasible and would obscure the connections from each step to the next. However, anyone interested in reproducing our results may simply follow the notebooks cell by cell. Use of model checkpoints or extraction caches is facilitated and can speed up re-running of certain cells after the initial data extraction/training runs. 

| Notebook | Dataset | Contents |
|----------|---------|---------|
| [`notebooks/YourThings_tests.ipynb`](notebooks/YourThings_tests.ipynb) | YourThings | Data loading, EDA, feature extraction, all model experiments (CNN / GRU / ConvGRU / HPC), UMAP clustering, gradient attribution |
| [`notebooks/ncsu_tests.ipynb`](notebooks/ncsu_tests.ipynb) | NCSU | Same pipeline re-run on the NCSU dataset for cross-dataset evaluation |

---

## Reproducing Results

### 1. Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch numpy pandas matplotlib seaborn scapy umap-learn hdbscan captum
```

### 2. Obtain the datasets

See [`data/README_DATA.md`](data/README_DATA.md) for download instructions.

### 3. Run the notebooks

**Always launch Jupyter from the project root** so that all relative paths resolve correctly:

```bash
jupyter notebook
```

Then open `notebooks/YourThings_tests.ipynb` (YourThings) or `notebooks/ncsu_tests.ipynb` (NCSU) and run all cells top-to-bottom.

> **Note:** Cells that load from `extraction_cache/` will be skipped on first run (the cache is populated automatically when `SAVE_EXTRACTION_CACHE = True`). Re-running after the first pass is much faster.

### 4. Reproducing figures without raw data

If you only want to reproduce the gradient-attribution figures, the trained ConvGRU attribution models are saved to `checkpoints/raw_convgru_attr.pt` and `checkpoints/header_convgru_attr.pt`. Load them and re-run the attribution cells in `notebooks/main.ipynb` (§ Gradient Analysis).

---

## Scripts

`scripts/cnn.py` — `TimeSeriesCNN` (1D CNN) and `FlowImageCNN` (2D CNN) model definitions.

`scripts/gru.py` — `TimeSeriesGRU` and `convGRU` (Conv + GRU) model definitions.

Both are imported automatically by the notebooks via `sys.path`.
