"""The outer folds of run_splits.py, importable without starting a run."""
import numpy as np
from sklearn.model_selection import GroupKFold, KFold
from common import DF
g = DF.source.astype("category").cat.codes.values; ALL = np.arange(len(DF))
def split(kind, n, s): return list(KFold(n, shuffle=True, random_state=s).split(ALL) if kind == "random" else GroupKFold(n, shuffle=True, random_state=s).split(ALL, groups=g))
