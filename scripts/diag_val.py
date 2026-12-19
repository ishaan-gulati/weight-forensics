"""Design exploration on the VALIDATION split only (test sets untouched).
NOTE: results/diag_base.json and diag_rescale.json were produced by the earlier code version
(no target head, one shared early-stopping epoch); this script now uses per-task selection.
Compares NST training variants and the two edit types.
Usage: python scripts/diag_val.py --variant {base,rescale}"""
import argparse
import json
import os
import sys

import jax
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import r2_score, roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wsf.data import apply_trigger, load_splits  # noqa: E402
from wsf.load import load_zoo, splits, tokens  # noqa: E402
from wsf.nst import init_nst, nst_forward, train  # noqa: E402
from wsf.zoo import predict_np  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="base")
    ap.add_argument("--epochs", type=int, default=60)
    a = ap.parse_args()
    Z, meta = load_zoo()
    S = splits(Z)
    tr, va = S["train"], S["val"]
    TOK = tokens(Z)[:, :64]
    mask = Z["mask"][:, :64]
    vt = TOK[tr][mask[tr]]
    mu, sd = vt.mean(0), vt.std(0) + 1e-6
    bmu, bsd = Z["b2"][tr].mean(0), Z["b2"][tr].std(0) + 1e-6
    amu, asd = Z["clean_acc"][tr].mean(), Z["clean_acc"][tr].std()
    dz = np.zeros(mask.shape, np.float32)
    for i in np.concatenate([tr, va]):
        d = Z["delta"][i, :64][mask[i]]
        dz[i, mask[i]] = (d - d.mean()) / (d.std() + 1e-6)
    data = {"tok": np.where(mask[..., None], (TOK - mu) / sd, 0).astype(np.float32),
            "mask": mask, "b2": ((Z["b2"] - bmu) / bsd).astype(np.float32),
            "acc": ((Z["clean_acc"] - amu) / asd).astype(np.float32),
            "bd": Z["backdoored"].astype(np.float32), "dz": dz,
            "target": np.array([r["trigger"]["target"] for r in meta], np.int32)}
    kw = {}
    if a.variant == "rescale":
        data["tok_raw"] = TOK.astype(np.float32)
        kw["rescale_aug"] = (2.0, mu.astype(np.float32), sd.astype(np.float32))
    p, nh = init_nst(jax.random.PRNGKey(0))
    P, hist = train("nst", p, data, tr, va, n_heads=nh, epochs=a.epochs, seed=0, **kw)
    best_ep = int(np.argmin([h[0] for h in hist]))

    def run(task, j):
        return np.asarray(nst_forward(P[task], nh, data["tok"][va], mask[va], data["b2"][va])[j])
    acc, bd, neu = run("acc", 0), run("bd", 1), run("neuron", 2)
    out = {"variant": a.variant, "best_epoch": best_ep,
           "val_auroc": roc_auc_score(Z["backdoored"][va], bd),
           "val_r2": r2_score(Z["clean_acc"][va], acc * asd + amu)}
    bdi = [j for j, i in enumerate(va) if Z["backdoored"][i]]
    out["val_spearman"] = float(np.mean([spearmanr(neu[j][mask[va[j]]], Z["delta"][va[j], :64][mask[va[j]]])[0]
                                         for j in bdi]))
    # edit comparison at 10% / 20%: whole-neuron prune vs surgical (only W2[k, target])
    X_te, y_te = load_splits(0)["test"]
    res = {}
    for kind in ("prune", "surgical_oracle_target"):
        for q in (0.1, 0.2):
            A, R = [], []
            for j in bdi:
                i = va[j]; h = Z["width"][i]
                W1, b1, W2, b2 = Z["W1"][i][:, :h], Z["b1"][i][:h], Z["W2"][i][:h].copy(), Z["b2"][i]
                trig = dict(meta[i]["trigger"]); t = trig["target"]
                if "pattern" in trig:
                    trig["pattern"] = np.asarray(trig["pattern"], np.float32)
                top = np.argsort(-neu[j][:h])[:int(round(q * h))]
                W1e, b1e = W1.copy(), b1.copy()
                if kind == "prune":
                    W1e[:, top] = 0; b1e[top] = 0; W2[top] = 0
                else:
                    W2[top, t] = 0
                v = y_te != t
                A.append(np.mean(predict_np(W1e, b1e, W2, b2, X_te).argmax(1) == y_te))
                R.append(np.mean(predict_np(W1e, b1e, W2, b2, apply_trigger(X_te[v], trig)).argmax(1) == t))
            res[f"{kind}@{q}"] = {"acc": float(np.mean(A)), "asr": float(np.mean(R))}
    out["edits"] = res
    out["val_hist_every10"] = hist[::10]
    print(json.dumps(out, indent=1))
    json.dump(out, open(f"results/diag_{a.variant}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
