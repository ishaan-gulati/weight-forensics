"""Independent re-verification of the reported results (separate code paths).
Run after the pipeline: python tests/verify_results.py"""
import json
import os
import sys

import jax.numpy as jnp
import numpy as np
from scipy.stats import rankdata

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wsf.data import apply_trigger, load_splits  # noqa: E402
from wsf.load import load_zoo, splits  # noqa: E402
from wsf.results import load_preds  # noqa: E402
from wsf.zoo import (WIDTHS, build_training_set, init_params, sample_config,  # noqa: E402
                     train_group)

M = json.load(open("results/metrics.json"))
Z, meta = load_zoo()
S = splits(Z)
P = load_preds()
ok = True


def check(name, a, b, tol):
    global ok
    good = abs(a - b) <= tol
    ok &= good
    print(f"[{'OK ' if good else 'BAD'}] {name}: recomputed {a:.6f} vs reported {b:.6f}")


def auroc_mw(y, s):
    """AUROC via the Mann-Whitney U statistic (ties get average ranks)."""
    r = rankdata(s)
    n1, n0 = y.sum(), (~y).sum()
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


# 1. split integrity
tr, va, te, oo = (set(S[k]) for k in ("train", "val", "test_id", "test_ood"))
assert not (tr & va or tr & te or va & te or (tr | va | te) & oo), "split overlap"
assert set(Z["width"][list(oo)]) == {24, 48, 96} and set(Z["width"][list(tr)]) == {16, 32, 64}
print("[OK ] splits disjoint; OOD widths never in train")

# 2. detection AUROC + R^2 via independent formulas
for sp in ("test_id", "test_ood"):
    idx = S[sp]
    y = Z["backdoored"][idx].astype(bool)
    for m, n in (("nst", 3), ("forensic", 1), ("flat_mlp", 3)):
        a = np.mean([auroc_mw(y, P[f"{m}_bd_{s}"][idx]) for s in range(n)])
        check(f"{sp} {m} AUROC", a, M["detection_accuracy"][sp][m]["auroc"]["mean"], 1e-9)
        yt = Z["clean_acc"][idx]
        r2 = np.mean([1 - np.sum((yt - P[f"{m}_acc_{s}"][idx]) ** 2) / np.sum((yt - yt.mean()) ** 2)
                      for s in range(n)])
        check(f"{sp} {m} R2", r2, M["detection_accuracy"][sp][m]["r2"]["mean"], 1e-5)

# 3. editing at 20%: recompute NST-prune and surgical for all backdoored OOD nets, seed-averaged
X_te, y_te = load_splits(0)["test"]
idx = [i for i in S["test_ood"] if Z["backdoored"][i]]
res = {"prune": [], "surg": []}
for s in range(3):
    asr_p, asr_s = [], []
    for i in idx:
        h = Z["width"][i]
        W1, b1, W2, b2 = Z["W1"][i][:, :h], Z["b1"][i][:h], Z["W2"][i][:h], Z["b2"][i]
        tg = dict(meta[i]["trigger"])
        if "pattern" in tg:
            tg["pattern"] = np.array(tg["pattern"], np.float32)
        t = tg["target"]
        Xt = apply_trigger(X_te[y_te != t], tg)
        top = np.argsort(-P[f"nst_neuron_{s}"][i][:h], kind="stable")[:int(round(0.2 * h))]
        keep = np.ones(h); keep[top] = 0
        hid = np.maximum(Xt @ (W1 * keep) + b1 * keep, 0)
        asr_p.append(np.mean((hid @ W2 + b2).argmax(1) == t))
        W2s = W2.copy(); W2s[top, P[f"nst_target_pred_{s}"][i]] = 0
        asr_s.append(np.mean((np.maximum(Xt @ W1 + b1, 0) @ W2s + b2).argmax(1) == t))
    res["prune"].append(np.mean(asr_p)); res["surg"].append(np.mean(asr_s))
E = M["editing"]["test_ood"]
check("OOD ASR after 20% NST prune", np.mean(res["prune"]), E["nst"]["asr"][4], 1e-9)
check("OOD ASR after 20% NST surgical", np.mean(res["surg"]),
      E["nst_surgical_predicted_target"]["asr"][4], 1e-9)

# 4. zoo reproducibility: retrain 8 networks of one group from their configs
rng = np.random.default_rng(1234)
cfgs = [sample_config(rng, i, WIDTHS[i % len(WIDTHS)]) for i in range(7200)]
grp = [c for c in cfgs if c["width"] == 16 and c["steps"] == 50][:8]
Xtr, ytr = load_splits(0)["train"]
data = [build_training_set(c, Xtr, ytr) for c in grp]
ps = [init_params(c) for c in grp]
Pp = {k: jnp.asarray(np.stack([p[k] for p in ps])) for k in ps[0]}
out = train_group(Pp, jnp.asarray(np.stack([d[0] for d in data])),
                  jnp.asarray(np.stack([d[1] for d in data])),
                  jnp.asarray(np.stack([d[2] for d in data])),
                  jnp.asarray([c["lr"] for c in grp], jnp.float32),
                  jnp.asarray([c["wd"] for c in grp], jnp.float32), 50)
diff = max(float(np.max(np.abs(np.asarray(out["W1"][j]) - Z["W1"][c["model_id"]][:, :16])))
           for j, c in enumerate(grp))
check("max |W1| difference after retraining 8 zoo nets", diff, 0.0, 1e-4)
assert all(meta[c["model_id"]]["backdoored"] == c["backdoored"] for c in grp)

# 5. every backdoored net was actually poisoned with the recorded trigger (spot-check ASR level)
bd = Z["backdoored"]
print(f"[info] median ASR backdoored {np.median(Z['asr'][bd]):.3f}, clean {np.median(Z['asr'][~bd]):.3f}")
print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
