"""Load saved meta-model predictions (split across files to stay under upload size limits)."""
import glob

import numpy as np


def load_preds(path="results"):
    out = {}
    for f in sorted(glob.glob(f"{path}/preds_*.npz")):
        d = np.load(f)
        out.update({k: d[k] for k in d.files})
    return out
