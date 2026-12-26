"""Definitions of the published set-ups shared by run_lit_fm.py (copied from run_lit_protocols.py)."""
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split as split
import chf_lib as C, physics as F
from common import DF
out = Path("results/lit")
L = lambda v: np.log(np.maximum(v, 1e-3)).astype(np.float32)
DF["bow"] = L(F.bowring(DF.D, DF.L, DF.P, DF.G, DF.DHin)); DF["lh"] = L(C.lut_hbm(DF.D, DF.L, DF.P, DF.G, DF.x_in)); DF["ld"] = L(C.lut_dsm(DF.D, DF.P, DF.G, DF.X)); src = DF.source
A = np.ones(len(DF), bool); dry = (DF.X >= .2) & DF.D.between(.003, .0375) & DF.L.between(.2, 3.7) & DF.P.between(270, 14000) & DF.G.between(136, 6000)
PR = dict(  # mask, inputs, prior column, train/val/test, stratify by source
    full_inlet=(A, "inlet", "bow", (.8, .1, .1), 0), dryout_inlet=(dry, "inlet", "bow", (.8, .1, .1), 0), dryout_inlet9=(dry, "inlet", "bow", (.8, .1, .1), 0),
    full_xout=(A, "xL", "ld", (.8, .1, .1), 0), cea_xout=((DF.DHin > 0) & ~src.isin(["ref07", "ref53", "ref56"]), "xL", "ld", (.8, .1, .1), 1),
    sub_local=(DF.DHin >= 0, "x", "ld", (.9, .05, .05), 0), sub_semilocal=(DF.DHin >= 0, "xL", "ld", (.9, .05, .05), 0))
def X(d, form): l = [np.log(d.D), np.log(d.P), np.log(d.G)]; return np.column_stack(l + ([np.log(d.L), d.DHin] if form == "inlet" else [d.X] if form == "x" else [np.log(d.L), d.X])).astype(np.float32)
