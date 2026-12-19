"""Load the zoo into padded arrays and define the meta-learning splits."""
import json
import os

import numpy as np

from .data import D_IN, N_CLASSES

ID_WIDTHS = (16, 32, 64)     # meta-models are trained only on these widths
OOD_WIDTHS = (24, 48, 96)    # never seen during meta-training
H_MAX = 96
TOKEN_DIM = D_IN + 1 + N_CLASSES  # [W1[:,k], b1[k], W2[k,:]] = 75


def load_zoo(path="zoo"):
    meta = [json.loads(l) for l in open(os.path.join(path, "meta.jsonl"))]
    arrs = {}
    for f in os.listdir(path):
        if f.startswith("width_"):
            arrs[int(f[6:-4])] = dict(np.load(os.path.join(path, f)))
    n = len(meta)
    Z = {
        "W1": np.zeros((n, D_IN, H_MAX), np.float32),
        "b1": np.zeros((n, H_MAX), np.float32),
        "W2": np.zeros((n, H_MAX, N_CLASSES), np.float32),
        "b2": np.zeros((n, N_CLASSES), np.float32),
        "delta": np.zeros((n, H_MAX), np.float32),
        "act_def": np.zeros((n, H_MAX), np.float32),
        "mask": np.zeros((n, H_MAX), bool),
    }
    for i, r in enumerate(meta):
        assert r["model_id"] == i
        a, j, h = arrs[r["width"]], r["idx_in_width"], r["width"]
        assert a["model_id"][j] == i
        Z["W1"][i, :, :h] = a["W1"][j]
        Z["b1"][i, :h] = a["b1"][j]
        Z["W2"][i, :h] = a["W2"][j]
        Z["b2"][i] = a["b2"][j]
        Z["delta"][i, :h] = a["delta"][j]
        Z["act_def"][i, :h] = a["act_def"][j]
        Z["mask"][i, :h] = True
    Z["width"] = np.array([r["width"] for r in meta])
    Z["clean_acc"] = np.array([r["clean_acc"] for r in meta], np.float32)
    Z["asr"] = np.array([r["asr"] for r in meta], np.float32)
    Z["backdoored"] = np.array([r["backdoored"] for r in meta])
    Z["ttype"] = np.array([r["trigger"]["type"] for r in meta])
    return Z, meta


def tokens(Z):
    """Per-neuron tokens (n, H_MAX, 75). Padded neurons are all-zero and masked."""
    return np.concatenate([np.transpose(Z["W1"], (0, 2, 1)),
                           Z["b1"][..., None], Z["W2"]], axis=-1)


def splits(Z, seed=0):
    """70/15/15 train/val/test over in-distribution widths; all OOD widths are test."""
    rng = np.random.default_rng(seed)
    id_idx = np.flatnonzero(np.isin(Z["width"], ID_WIDTHS))
    id_idx = id_idx[rng.permutation(len(id_idx))]
    n = len(id_idx)
    tr, va = int(0.70 * n), int(0.85 * n)
    return {"train": np.sort(id_idx[:tr]), "val": np.sort(id_idx[tr:va]),
            "test_id": np.sort(id_idx[va:]),
            "test_ood": np.flatnonzero(np.isin(Z["width"], OOD_WIDTHS))}
