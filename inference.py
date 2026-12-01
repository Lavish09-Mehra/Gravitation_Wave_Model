#!/usr/bin/env python3
"""Score LIGO strain data with the saved anomaly-detection model.

Loads the autoencoder + scaler + threshold produced by GW_model.ipynb, then
computes the per-sample reconstruction error for the finite (non-NaN) region of
a pair of H1/L1 strain files.

Usage:
    python inference.py --h1 H1_data.hdf5 --l1 L1_data.hdf5
    python inference.py --h1 H1_data.hdf5 --l1 L1_data.hdf5 --limit 100000 --csv scores.csv
"""

from __future__ import annotations

import argparse
import os

import joblib
import numpy as np


def load_strain(path: str) -> np.ndarray:
    """Read the strain time series from a GWOSC HDF5 file."""
    import h5py

    with h5py.File(path, "r") as f:
        return f["strain/Strain"][:]


def score(h1_path: str, l1_path: str, model_dir: str, limit: int | None = None):
    """Return (features, reconstruction_errors, threshold, flags)."""
    from tensorflow import keras

    scaler = joblib.load(os.path.join(model_dir, "scaler.joblib"))
    threshold = float(joblib.load(os.path.join(model_dir, "threshold.joblib")))
    columns = joblib.load(os.path.join(model_dir, "columns.joblib"))
    model = keras.models.load_model(os.path.join(model_dir, "ann_autoencoder.keras"))

    h1 = load_strain(h1_path)
    l1 = load_strain(l1_path)

    n = min(len(h1), len(l1))
    h1, l1 = h1[:n], l1[:n]

    # Keep only samples where both detectors have valid data.
    mask = np.isfinite(h1) & np.isfinite(l1)
    features = np.column_stack([h1[mask], l1[mask]])

    if limit is not None:
        features = features[:limit]

    # Respect the column order the scaler/model was trained on.
    order = [columns.index(name) for name in ("Strain_H1", "Strain_L1")]
    features = features[:, order]

    scaled = scaler.transform(features)
    reconstructed = model.predict(scaled, batch_size=8192, verbose=0)
    errors = np.mean(np.square(scaled - reconstructed), axis=1)
    flags = errors > threshold

    return features, errors, threshold, flags


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--h1", default="H1_data.hdf5", help="Hanford strain file")
    parser.add_argument("--l1", default="L1_data.hdf5", help="Livingston strain file")
    parser.add_argument("--model-dir", default="GW_Anomaly_Project", help="saved model bundle")
    parser.add_argument("--limit", type=int, default=None, help="score only the first N samples")
    parser.add_argument("--csv", default=None, help="write per-sample scores to this CSV file")
    args = parser.parse_args()

    features, errors, threshold, flags = score(
        args.h1, args.l1, args.model_dir, limit=args.limit
    )

    print(f"Scored samples      : {len(errors):,}")
    print(f"Threshold (99th pct): {threshold:.6e}")
    print(f"Mean error          : {np.mean(errors):.6e}")
    print(f"Max error           : {np.max(errors):.6e}")
    print(f"Flagged anomalies   : {int(flags.sum()):,} ({100 * flags.mean():.2f}%)")

    if args.csv:
        import pandas as pd

        pd.DataFrame(
            {
                "strain_h1": features[:, 0],
                "strain_l1": features[:, 1],
                "reconstruction_error": errors,
                "is_anomaly": flags,
            }
        ).to_csv(args.csv, index=False)
        print(f"Wrote {args.csv}")


if __name__ == "__main__":
    main()
