<div align="center">

# Gravitational Wave Anomaly Detection

### Unsupervised machine learning on real LIGO strain data

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)](https://jupyter.org/)
[![GWOSC](https://img.shields.io/badge/Data-GWOSC%20O4-1f6feb)](https://www.gw-openscience.org/)
[![Status](https://img.shields.io/badge/status-research%20prototype-yellow)]()
[![GitHub stars](https://img.shields.io/github/stars/Lavish09-Mehra/Gravitation_Wave_Model?style=social)](https://github.com/Lavish09-Mehra/Gravitation_Wave_Model/stargazers)

**My Name: Lavish Mehra**
GitHub: [@Lavish09-Mehra](https://github.com/Lavish09-Mehra)

[**Explore the code**](https://github.com/Lavish09-Mehra/Gravitation_Wave_Model) · [**Report an issue**](https://github.com/Lavish09-Mehra/Gravitation_Wave_Model/issues)

</div>

---

## Table of Contents

- [What is this?](#what-is-this)
- [Quick Start](#quick-start)
- [The Data](#the-data)
- [How It Works](#how-it-works)
- [The Models](#the-models)
- [Results](#results)
- [Project Structure](#project-structure)
- [Using the Saved Model](#using-the-saved-model)
- [Limitations & What's Next](#limitations--whats-next)
- [Environment](#environment)
- [Author](#author)
- [Acknowledgements](#acknowledgements)

---

<a id="what-is-this"></a>
## What is this?

A small, self-contained **research prototype** that applies unsupervised machine learning to
**real gravitational-wave strain data** from the two LIGO detectors:

- **H1** — Hanford, Washington
- **L1** — Livingston, Louisiana

The segment is 4096 seconds of open data from the **O4 observing run** (15 May 2023). The
notebook loads the strain, cleans it, and then tries three different unsupervised approaches —
**K-Means**, **DBSCAN**, and an **ANN autoencoder** — to look for "unusual" behaviour.

> **In one sentence:** it learns what *normal* detector noise looks like, then flags samples the
> model cannot reconstruct well as potential anomalies.

This is a **learning / reference project** — a starting point for understanding HDF5 strain files,
signal preprocessing, and unsupervised anomaly detection. It is **not** a production
gravitational-wave search pipeline (see [Limitations](#limitations--whats-next)).

```
   H1_data.hdf5 ─┐
                 ├─► clean ─► scale ─► split ─► {K-Means, DBSCAN, Autoencoder} ─► anomaly score
   L1_data.hdf5 ─┘
```

---

<a id="quick-start"></a>
## Quick Start

### 1. Clone

```bash
git clone https://github.com/Lavish09-Mehra/Gravitation_Wave_Model.git
cd Gravitation_Wave_Model
```

### 2. Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Run

**Option A — the notebook (full walkthrough, plots, training):**

```bash
jupyter notebook GW_model.ipynb
```

Run the cells top to bottom. The data files are already in the repo, so no download step is needed.

**Option B — score data with the already-trained model:**

```bash
python inference.py --h1 H1_data.hdf5 --l1 L1_data.hdf5
```

**Option C — Google Colab:** upload `GW_model.ipynb` and both `.hdf5` files, then run all cells.

> **Colab gotcha:** the final notebook cell uses `google.colab.files.download()` to export the
> model bundle. That import does **not** exist outside Colab — skip or comment out that cell when
> running locally. The bundle is already committed in `GW_Anomaly_Project/`.

<details>
<summary><b>What should I see when it works?</b> (click to expand)</summary>

<br>

```
H1 Shape: (16777216, 1)
L1 Shape: (16777216, 1)
Missing values (H1): 0.774902
First valid H1 index: 606208
Last valid H1 index: 4382719

Cleaned shape: (3776512, 2)
Training data: (3021209, 2)
Testing data:  (755303, 2)

Anomaly Threshold: 1.1636090208695011e-05
Potential Anomalies: 7554  (1.00%)
```

</details>

---

<a id="the-data"></a>
## The Data

The repository contains two GWOSC strain files, `H1_data.hdf5` and `L1_data.hdf5`
(~29 MB each, 58 MB total).

| Property | Value |
|---|---|
| Source | [Gravitational Wave Open Science Center (GWOSC)](https://www.gw-openscience.org/) |
| Observing run | O4 |
| GPS start | `1368195072` |
| UTC start | `2023-05-15T14:10:54` |
| Duration | 4096 s |
| Sampling rate | 4096 Hz |
| Samples per file | 16,777,216 |
| H1 channel | `H1:GDS-CALIB_STRAIN_CLEAN_AR` |
| L1 channel | `L1:GDS-CALIB_STRAIN_CLEAN_AR` |
| Strain dtype | `float64` |

### HDF5 layout

<details>
<summary><b>Click to expand the full schema</b></summary>

<br>

```
H1_data.hdf5
├── meta/                      # scalar metadata
│   ├── Detector, Observatory, Duration, GPSstart, UTCstart
│   ├── StrainChannel, FrameType, Type, Description, DescriptionURL
├── quality/
│   ├── detail/                # detailed data-quality flags
│   ├── simple/                # DQmask (4096,), DQShortnames (9,), DQDescriptions (9,)
│   └── injections/            # Injmask (4096,), InjShortnames (5,), InjDescriptions (5,)
└── strain/
    ├── Strain                 # (16777216,) float64  ← the signal
    └── GWOSCmeta
```

The `quality` group is **not used** by the current notebook — it contains the data-quality and
hardware-injection masks that a more rigorous pipeline should use.

</details>

### The NaN problem

**77.5% of every file is `NaN`** — 13,000,704 of 16,777,216 samples. Only one contiguous block is
finite:

| Region | Indices | Samples | Seconds |
|---|---|---|---|
| Before valid region | `0 – 606,207` | 606,208 | 148 s |
| **Valid region** | **`606,208 – 4,382,719`** | **3,776,512** | **922 s** |
| After valid region | `4,382,720 – 16,777,215` | 12,394,496 | 3026 s |

The notebook simply slices out the valid block. A clean 4096 s GWOSC segment should not be 77%
empty, so **investigating this is the first open question** in the project (partial download?
applied DQ mask? truncated file?).

---

<a id="how-it-works"></a>
## How It Works

```mermaid
flowchart TD
    A[H1_data.hdf5] --> C[Load strain<br/>16,777,216 samples]
    B[L1_data.hdf5] --> C
    C --> D[Inspect metadata<br/>infer 4096 Hz]
    D --> E[Slice valid region<br/>3,776,512 samples · 922 s]
    E --> F[Build 2-column table<br/>Strain_H1 · Strain_L1]
    F --> G[StandardScaler]
    G --> H[80 / 20 train-test split]
    H --> I[K-Means k=2]
    H --> J[DBSCAN eps=0.5]
    H --> K[ANN autoencoder<br/>2→64→32→64→2]
    K --> L[Reconstruction error per row]
    L --> M[Threshold = 99th percentile]
    M --> N[Flag anomalies]
```

Each **row** is a single time sample with two features: the instantaneous strain at H1 and at L1.
That design choice is what makes the project a toy anomaly detector rather than a GW search — see
[Limitations](#limitations--whats-next).

### Step by step

1. **Load** — read `strain/Strain` from both files, read `meta/Duration`, and compute the
   sampling rate (`16,777,216 / 4096 = 4096 Hz`).
2. **Clean** — keep the finite region and build a DataFrame with columns `Strain_H1`, `Strain_L1`.
3. **Explore** — time-series plots, histograms, KDE and box plots to see the noise distribution.
4. **Scale** — `StandardScaler` (zero mean, unit variance).
5. **Split** — 80/20 random train/test split (`random_state=42`).
6. **Cluster** — K-Means with `k=2`, and DBSCAN on a 10,000-point sample.
7. **Autoencode** — train a small fully-connected autoencoder to reconstruct its own input.
8. **Score** — per-row MSE between input and reconstruction.
9. **Threshold** — take the 99th percentile of the test errors.
10. **Flag** — rows above the threshold are "potential anomalies".

---

<a id="the-models"></a>
## The Models

| Model | Role | Configuration | Outcome |
|---|---|---|---|
| **K-Means** | Partition the 2-D noise cloud | `n_clusters=2`, `random_state=42` | Silhouette **0.293**, DB 1.281, CH 4209 |
| **DBSCAN** | Find density-based clusters | `eps=0.5`, `min_samples=5` | **1 cluster**, 0.27% noise |
| **ANN Autoencoder** | Anomaly scoring | `2 → 64 → 32 → 64 → 2`, ReLU, linear output | Threshold **1.16e-5** → 1.00% flagged |

<details>
<summary><b>K-Means — details</b></summary>

<br>

Two clusters were requested. The resulting split is almost perfectly even:

| Cluster | Samples |
|---|---|
| 0 | 1,880,828 |
| 1 | 1,895,684 |

Quality metrics (on a 10,000-point sample):

| Metric | Value | Reading |
|---|---|---|
| Silhouette | 0.2934 | weak separation |
| Davies-Bouldin | 1.2811 | lower is better |
| Calinski-Harabasz | 4209.13 | higher is better |

The clusters correspond to **amplitude bands of the noise**, not physically meaningful classes.

</details>

<details>
<summary><b>DBSCAN — details</b></summary>

<br>

Run on a 10,000-point sample:

```
0     9973    ← single cluster
-1      27    ← noise (0.27%)
```

DBSCAN finds **no density structure** — the data is one continuous blob, so every point belongs to
the same cluster.

</details>

<details>
<summary><b>Autoencoder — details</b></summary>

<br>

```python
Sequential([
    Input(shape=(2,)),
    Dense(64, activation="relu"),
    Dense(32, activation="relu"),
    Dense(64, activation="relu"),
    Dense(2,  activation="linear"),
])
```

| Setting | Value |
|---|---|
| Optimizer | Adam |
| Loss | MSE |
| Metrics | MAE |
| Epochs | 10 |
| Batch size | 100 |
| Validation split | 0.2 |
| Train samples | 3,021,209 |
| Test samples | 755,303 |

The model is trained to reproduce its input (`X_train → X_train`). Samples it reconstructs badly are
treated as anomalous. Training loss dropped from `9.05e-4` to roughly `8e-6`, but validation loss
was unstable (`1.67e-6 → 3.20e-6 → 7.98e-5 → 3.11e-7`), which is a sign of under-training /
instability on this data.

</details>

---

<a id="results"></a>
## Results

### Reconstruction error (test set, n = 755,303)

| Statistic | Value |
|---|---|
| Mean | `1.337e-06` |
| Max | `6.324e-05` |
| Min | `8.973e-14` |
| **Threshold (99th percentile)** | **`1.1636e-05`** |

### Detections

| Class | Count | Share |
|---|---|---|
| Normal | 747,749 | 99.00% |
| **Flagged as anomalous** | **7,554** | **1.00%** |

Because the threshold is *defined* as the 99th percentile, a 1% flag rate is guaranteed by
construction. These flags have **not** been cross-checked against known astrophysical events or
hardware injections — so they should be read as *"unusually loud / unusual noise samples"*, not
*"gravitational wave detected"*.

---

<a id="project-structure"></a>
## Project Structure

```
Gravitation_Wave_Model/
├── README.md                  ← you are here
├── GW_model.ipynb             ← full experiment (48 cells, includes plots & outputs)
├── H1_data.hdf5               ← LIGO Hanford strain (29 MB)
├── L1_data.hdf5               ← LIGO Livingston strain (29 MB)
├── inference.py               ← score data with the saved model
├── requirements.txt
├── .gitignore
└── GW_Anomaly_Project/        ← exported model bundle
    ├── ann_autoencoder.keras  ← trained autoencoder (Keras 3)
    ├── scaler.joblib          ← fitted StandardScaler
    ├── threshold.joblib       ← 99th-percentile threshold
    └── columns.joblib         ← feature order: ["Strain_H1", "Strain_L1"]
```

---

<a id="using-the-saved-model"></a>
## Using the Saved Model

`inference.py` loads the four artifacts and scores a pair of strain files:

```bash
python inference.py \
  --h1 H1_data.hdf5 \
  --l1 L1_data.hdf5 \
  --model-dir GW_Anomaly_Project \
  --limit 100000 \
  --csv scores.csv
```

It prints the number of samples, the threshold, and how many samples were flagged, and can write a
CSV with `strain_h1, strain_l1, reconstruction_error, is_anomaly`.

<details>
<summary><b>Equivalent Python API</b></summary>

<br>

```python
import joblib
import numpy as np
import h5py
from tensorflow import keras

with h5py.File("H1_data.hdf5", "r") as f:
    h1 = f["strain/Strain"][:]
with h5py.File("L1_data.hdf5", "r") as f:
    l1 = f["strain/Strain"][:]

mask = np.isfinite(h1) & np.isfinite(l1)
X = np.column_stack([h1[mask], l1[mask]])

scaler    = joblib.load("GW_Anomaly_Project/scaler.joblib")
threshold = float(joblib.load("GW_Anomaly_Project/threshold.joblib"))
model     = keras.models.load_model("GW_Anomaly_Project/ann_autoencoder.keras")

X_scaled = scaler.transform(X)
X_pred   = model.predict(X_scaled, batch_size=8192, verbose=0)
error    = np.mean((X_scaled - X_pred) ** 2, axis=1)
anomalies = error > threshold
```

</details>

> The saved model was produced with **Keras 3.13.2**. If loading fails, install a matching Keras 3
> version (TensorFlow 2.16+).

---

<a id="limitations--whats-next"></a>
## Limitations & What's Next

This project is honest about what it is. Read this before reusing any result.

<details>
<summary><b>Known limitations</b> (click to expand)</summary>

<br>

1. **No real gravitational-wave signal.** Each observation is a single 1/4096-second sample with
   two numbers. A real GW chirp lasts ~0.1–1 s and is coherent across a *window* of samples in both
   detectors. The current 2-D representation throws that structure away, so "anomalies" are loud
   noise / glitches, not astrophysical events.
2. **Circular threshold.** Defining the cutoff at the 99th percentile guarantees 1% of samples are
   flagged, regardless of whether anything interesting is there.
3. **No validation labels.** Nothing is checked against the GWTC event catalog or the hardware
   injection list already present in `quality/injections`.
4. **Data leakage.** The scaler is fit on the full dataset before the train/test split, and the
   split is random over an autocorrelated time series.
5. **No physical preprocessing.** No whitening, no bandpass filter, no PSD estimation, no
   Q-transform / spectrogram.
6. **77% of the data is unused** (NaN region) and the reason is unexplained.

</details>

### Roadmap

- [ ] Explain and fix the 77% NaN region
- [ ] Window the strain into 0.5–4 s chunks instead of single samples
- [ ] Whiten + bandpass (20–500 Hz) with `gwpy`
- [ ] Use Q-transform / spectrograms as CNN input
- [ ] Use `quality/injections` and GWTC event GPS times as labels
- [ ] Validate with a ROC curve instead of a percentile threshold
- [ ] Add unit tests and a proper `src/` package layout

<details>
<summary><b>Why windowing matters</b> (click to expand)</summary>

<br>

A binary-black-hole merger produces a chirp whose frequency rises from ~20 Hz to hundreds of Hz
over a fraction of a second. In 4096 Hz data that is thousands of samples. Compressing each sample
to `(h1, l1)` and asking an autoencoder to reconstruct it can only ever model the *instantaneous
amplitude distribution* of the noise. Windowing keeps the time–frequency structure that actually
distinguishes a signal from a glitch.

</details>

---

<a id="environment"></a>
## Environment

| Component | Version used |
|---|---|
| Python | 3.10+ (Colab ran 3.13) |
| NumPy | ≥ 1.24 |
| pandas | ≥ 2.0 |
| scikit-learn | ≥ 1.3 |
| TensorFlow / Keras | ≥ 2.15 / Keras 3 |
| h5py | ≥ 3.9 |
| joblib | ≥ 1.3 |
| matplotlib / seaborn | ≥ 3.7 / ≥ 0.12 |

See [`requirements.txt`](requirements.txt).

---

<a id="author"></a>
## Author

**My Name: Lavish Mehra**

- GitHub: [@Lavish09-Mehra](https://github.com/Lavish09-Mehra)
- Repository: [Gravitation_Wave_Model](https://github.com/Lavish09-Mehra/Gravitation_Wave_Model)

If this helped you learn something, a ⭐ on the repo is appreciated.

---

<a id="acknowledgements"></a>
## Acknowledgements

- Strain data from the [Gravitational Wave Open Science Center (GWOSC)](https://www.gw-openscience.org/),
  a service of LIGO Laboratory, the LIGO Scientific Collaboration, and the Virgo Collaboration.
- Built with [NumPy](https://numpy.org/), [pandas](https://pandas.pydata.org/),
  [scikit-learn](https://scikit-learn.org/), [TensorFlow/Keras](https://www.tensorflow.org/),
  and [h5py](https://www.h5py.org/).

> LIGO is funded by the NSF and operated by Caltech and MIT. This material is based upon work
> supported by the NSF. The authors gratefully acknowledge the support of the LIGO Scientific
> Collaboration and the Virgo Collaboration.
