"""Shared data and feature builder for phase 3 (inlet formulation)."""
from pathlib import Path
import numpy as np, pandas as pd
import chf_lib as C, physics as F
DF = pd.read_csv(Path(__file__).resolve().parents[1] / "data" / "chf_tube_nrc.csv")


def features(d, kind):
    """-> (X, offset): model target is log(CHF) - offset."""
    base = np.column_stack([np.log(d.D), np.log(d.L), np.log(d.P), np.log(d.G), d.DHin])
    if kind == "none":
        return base.astype(np.float32), np.zeros(len(d), np.float32)
    bow = np.log(F.bowring(d.D, d.L, d.P, d.G, d.DHin))
    if kind == "none+Bow":      # Bowring as an input only: no offset, so its near-zero values cannot blow up the prediction
        return np.column_stack([base, bow]).astype(np.float32), np.zeros(len(d), np.float32)
    if kind == "Bow":
        return np.column_stack([base, bow]).astype(np.float32), bow.astype(np.float32)
    lut = np.log(np.maximum(C.lut_hbm(d.D, d.L, d.P, d.G, d.x_in), 1e-3)); X = [base, lut]
    if "Bow" in kind:
        X.append(bow)
    if "phys" in kind:
        X.append(np.column_stack([d.x_in, np.log(d.L / d.D), d.x_in + 4 * np.exp(lut) * d.L / (d.G * d.D * C.hfg(d.P)),
                                  F.hbm_amplification(d.D, d.L, d.P, d.G, d.x_in)]))
    return np.column_stack(X).astype(np.float32), lut.astype(np.float32)
