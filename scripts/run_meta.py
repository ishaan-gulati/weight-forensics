"""Train all meta-models, evaluate detection / accuracy prediction / localization /
data-free editing, and write results/metrics.json + results/preds_*.npz.
Usage: python scripts/run_meta.py [--seeds 3] [--epochs 60]"""
import argparse
import json
import os
import sys
import time

import jax
import numpy as np
from scipy.stats import kendalltau, spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import r2_score, roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wsf.data import apply_trigger, load_splits  # noqa: E402
from wsf.features import forensic_features, metadata_features, stat_features  # noqa: E402
from wsf.load import load_zoo, splits, tokens  # noqa: E402
from wsf.nst import flat_forward, init_flat, init_nst, nst_forward, train  # noqa: E402
from wsf.zoo import predict_np  # noqa: E402

FRACS = [0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.75, 1.0]  # index 4 = 0.20
N_BOOT = 1000


def standardize(x, mu, sd):
    return ((x - mu) / sd).astype(np.float32)


def batched(fn, n, bs=256):
    outs = [fn(slice(i, i + bs)) for i in range(0, n, bs)]
    return [np.concatenate([o[j] for o in outs]) for j in range(len(outs[0]))]


def boot_ci(stat_fn, n, rng):
    """95% percentile bootstrap CI over test models."""
    vals = []
    for _ in range(N_BOOT):
        i = rng.integers(0, n, n)
        try:
            vals.append(stat_fn(i))
        except ValueError:      # resample with a single class
            continue
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--zoo", default="zoo")
    args = ap.parse_args()
    t0 = time.time()
    Z, meta = load_zoo(args.zoo)
    S = splits(Z)
    tr, va = S["train"], S["val"]
    print({k: len(v) for k, v in S.items()}, flush=True)

    # ------------------------------------------------ inputs and standardization
    TOK = tokens(Z)
    valid_tr = TOK[tr][Z["mask"][tr]]
    t_mu, t_sd = valid_tr.mean(0), valid_tr.std(0) + 1e-6
    b_mu, b_sd = Z["b2"][tr].mean(0), Z["b2"][tr].std(0) + 1e-6
    a_mu, a_sd = Z["clean_acc"][tr].mean(), Z["clean_acc"][tr].std()
    tok_s = np.where(Z["mask"][..., None], standardize(TOK, t_mu, t_sd), 0.0).astype(np.float32)
    dz = np.zeros_like(Z["delta"])
    for i in range(len(dz)):
        m = Z["mask"][i]
        d = Z["delta"][i, m]
        dz[i, m] = (d - d.mean()) / (d.std() + 1e-6)
    nst_data = {"tok": tok_s, "mask": Z["mask"], "b2": standardize(Z["b2"], b_mu, b_sd),
                "acc": standardize(Z["clean_acc"], a_mu, a_sd),
                "bd": Z["backdoored"].astype(np.float32), "dz": dz.astype(np.float32),
                "target": np.array([r["trigger"]["target"] for r in meta], np.int32),
                "tok_raw": TOK.astype(np.float32)}
    FLAT = np.concatenate([Z["W1"].reshape(len(Z["W1"]), -1), Z["b1"],
                           Z["W2"].reshape(len(Z["W2"]), -1), Z["b2"]], 1)
    f_mu, f_sd = FLAT[tr].mean(0), FLAT[tr].std(0)
    f_sd[f_sd < 1e-8] = 1.0
    flat_data = {"x": standardize(FLAT, f_mu, f_sd), "acc": nst_data["acc"], "bd": nst_data["bd"]}
    N = len(meta)

    # ------------------------------------------------ predictions for every model
    preds = {}   # method -> {"acc": (N,), "bd": (N,)} (+ "neuron" for NST), per seed lists
    print("GBM baselines", flush=True)
    feats = {"metadata": metadata_features(meta, range(N)),
             "layer_stats": stat_features(Z, range(N)),
             "forensic": forensic_features(Z, range(N))}
    for name, F in feats.items():
        reg = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0)
        clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0)
        reg.fit(F[tr], Z["clean_acc"][tr])
        clf.fit(F[tr], Z["backdoored"][tr])
        preds[name] = [{"acc": reg.predict(F), "bd": clf.predict_proba(F)[:, 1]}]

    for seed in range(args.seeds):
        print(f"FlatMLP seed {seed}", flush=True)
        p = init_flat(jax.random.PRNGKey(100 + seed), FLAT.shape[1])
        P, _ = train("flat", p, flat_data, tr, va, epochs=args.epochs, seed=seed, verbose=False)
        fwd = jax.jit(flat_forward)
        acc, _ = batched(lambda s: [np.asarray(o) for o in fwd(P["acc"], flat_data["x"][s])], N)
        _, bd = batched(lambda s: [np.asarray(o) for o in fwd(P["bd"], flat_data["x"][s])], N)
        preds.setdefault("flat_mlp", []).append({"acc": acc * a_sd + a_mu, "bd": 1 / (1 + np.exp(-bd))})

        print(f"NST seed {seed}", flush=True)
        p, nh = init_nst(jax.random.PRNGKey(seed))
        # train/val nets have width <= 64, so slots 64..95 are padding (masked);
        # trimming them is exact and saves compute. Prediction uses all 96 slots.
        assert Z["width"][np.concatenate([tr, va])].max() <= 64
        nst_train_data = {k: (v[:, :64] if k in ("tok", "mask", "dz", "tok_raw") else v)
                          for k, v in nst_data.items()}
        P, hist = train("nst", p, nst_train_data, tr, va, n_heads=nh, epochs=args.epochs,
                        seed=seed, rescale_aug=(2.0, t_mu.astype(np.float32),
                                                t_sd.astype(np.float32)))
        fwd = jax.jit(lambda pp, a, b, c: nst_forward(pp, nh, a, b, c))

        def run(task):
            return batched(lambda s: [np.asarray(o) for o in fwd(
                P[task], nst_data["tok"][s], nst_data["mask"][s], nst_data["b2"][s])], N)
        acc = run("acc")[0]
        bd = run("bd")[1]
        neu = run("neuron")[2]
        tgt = run("target")[3]
        preds.setdefault("nst", []).append({"acc": acc * a_sd + a_mu,
                                            "bd": 1 / (1 + np.exp(-bd)), "neuron": neu,
                                            "target_pred": tgt.argmax(1),
                                            "val_hist": np.array(hist)})
        print(f"  done ({time.time()-t0:.0f}s)", flush=True)

    # ------------------------------------------------ detection + accuracy metrics
    rng = np.random.default_rng(0)
    M = {"splits": {k: int(len(v)) for k, v in S.items()}, "detection_accuracy": {}}
    for split in ("test_id", "test_ood"):
        idx = S[split]
        y_acc, y_bd, tt = Z["clean_acc"][idx], Z["backdoored"][idx], Z["ttype"][idx]
        res = {}
        for name, runs in preds.items():
            r = {
                "auroc": [roc_auc_score(y_bd, q["bd"][idx]) for q in runs],
                "r2": [r2_score(y_acc, q["acc"][idx]) for q in runs],
                "kendall_tau": [kendalltau(y_acc, q["acc"][idx])[0] for q in runs],
                "mae": [float(np.mean(np.abs(y_acc - q["acc"][idx]))) for q in runs],
            }
            for typ in ("patch", "blend"):
                sel = (~y_bd) | (tt == typ)
                r[f"auroc_{typ}"] = [roc_auc_score(y_bd[sel], q["bd"][idx][sel]) for q in runs]
            out = {k: {"mean": float(np.mean(v)), "std": float(np.std(v)), "runs": [float(x) for x in v]}
                   for k, v in r.items()}
            out["auroc"]["ci95"] = boot_ci(
                lambda i: np.mean([roc_auc_score(y_bd[i], q["bd"][idx][i]) for q in runs]), len(idx), rng)
            out["r2"]["ci95"] = boot_ci(
                lambda i: np.mean([r2_score(y_acc[i], q["acc"][idx][i]) for q in runs]), len(idx), rng)
            res[name] = out
        # paired bootstrap: NST minus forensic GBM AUROC
        fo = preds["forensic"][0]["bd"][idx]
        res["nst_minus_forensic_auroc_ci95"] = boot_ci(
            lambda i: np.mean([roc_auc_score(y_bd[i], q["bd"][idx][i]) for q in preds["nst"]])
            - roc_auc_score(y_bd[i], fo[i]), len(idx), rng)
        M["detection_accuracy"][split] = res

    # ------------------------------------------------ localization (backdoored test nets)
    M["localization"] = {}
    for split in ("test_id", "test_ood"):
        idx = [i for i in S[split] if Z["backdoored"][i]]
        rk = rankings(Z, preds, idx)
        out = {}
        for name, per_seed in rk.items():
            if name.startswith("oracle"):
                continue
            rhos = [[spearmanr(r[j], Z["delta"][i, Z["mask"][i]])[0] for j, i in enumerate(idx)]
                    for r in per_seed]
            per_model = np.nanmean(np.array(rhos), 0)
            out[name] = {"mean_spearman": float(np.nanmean(per_model)),
                         "ci95": boot_ci(lambda b: np.nanmean(per_model[b]), len(per_model), rng)}
        M["localization"][split] = out

    # ------------------------------------------------ data-free editing
    print("editing", flush=True)
    Sd = load_splits(0)
    X_te, y_te = Sd["test"]
    M["editing"], M["target_class_accuracy"], M["sanity"] = {}, {}, {}
    true_t = np.array([r["trigger"]["target"] for r in meta])
    for split in ("test_id", "test_ood"):
        idx = [i for i in S[split] if Z["backdoored"][i]]
        M["target_class_accuracy"][split] = {
            "runs": [float(np.mean(r["target_pred"][idx] == true_t[idx])) for r in preds["nst"]]}
        rk = rankings(Z, preds, idx)
        pred_t = [r["target_pred"][idx] for r in preds["nst"]]
        orac_t = [true_t[idx]]
        specs = {name: (per_seed, "prune", None) for name, per_seed in rk.items()}
        specs["nst_surgical_predicted_target"] = (rk["nst"], "surgical", pred_t)
        specs["nst_surgical_oracle_target"] = (rk["nst"], "surgical", orac_t * len(rk["nst"]))
        specs["oracle_delta_surgical_oracle_target"] = (rk["oracle_delta_uses_trigger"], "surgical", orac_t)
        out = {}
        for name, (per_seed, mode, tg) in specs.items():
            acc_c, asr_c = [], []
            for s_i, r in enumerate(per_seed):
                a, s = edit_curve(Z, meta, idx, r, X_te, y_te, mode,
                                  None if tg is None else tg[s_i])
                acc_c.append(a); asr_c.append(s)
            acc_c, asr_c = np.mean(acc_c, 0), np.mean(asr_c, 0)   # (n_models, n_fracs)
            out[name] = {"fracs": FRACS, "mode": mode,
                         "clean_acc": acc_c.mean(0).tolist(), "asr": asr_c.mean(0).tolist(),
                         "asr_ci95_at_0.2": boot_ci(lambda b: asr_c[b, 4].mean(), len(idx), rng),
                         "acc_ci95_at_0.2": boot_ci(lambda b: acc_c[b, 4].mean(), len(idx), rng)}
            if name == "random":   # q=0 is the unedited net: must reproduce stored ASR / acc
                M["sanity"][split] = {
                    "max_abs_asr_diff_vs_zoo": float(np.max(np.abs(asr_c[:, 0] - Z["asr"][idx]))),
                    "max_abs_acc_diff_vs_zoo": float(np.max(np.abs(acc_c[:, 0] - Z["clean_acc"][idx])))}
        # false-positive cost: apply our data-free edits to CLEAN test networks
        cidx = [i for i in S[split] if not Z["backdoored"][i]]
        crk = rankings(Z, preds, cidx, only=("nst",))["nst"]
        cpt = [r["target_pred"][cidx] for r in preds["nst"]]
        out["clean_models"] = {
            "nst_prune_acc": np.mean([edit_curve(Z, meta, cidx, r, X_te, y_te, "prune", None)[0]
                                      for r in crk], 0).mean(0).tolist(),
            "nst_surgical_predicted_target_acc": np.mean(
                [edit_curve(Z, meta, cidx, r, X_te, y_te, "surgical", cpt[k])[0]
                 for k, r in enumerate(crk)], 0).mean(0).tolist()}
        M["editing"][split] = out

    M["runtime_s"] = time.time() - t0
    os.makedirs("results", exist_ok=True)
    json.dump(M, open("results/metrics.json", "w"), indent=1)
    allp = {f"{m}_{k}_{s}": np.asarray(r[k]) for m, runs in preds.items()
            for s, r in enumerate(runs) for k in r}
    for s in range(args.seeds):
        np.savez_compressed(f"results/preds_nst_seed{s}.npz",
                            **{k: v for k, v in allp.items() if k.startswith("nst_") and k.endswith(f"_{s}")})
    np.savez_compressed("results/preds_baselines.npz",
                        **{k: v for k, v in allp.items() if not k.startswith("nst_")})
    print(f"wrote results ({M['runtime_s']:.0f}s)")


def rankings(Z, preds, idx, only=None):
    """Per-model neuron priority lists (higher = prune first), valid neurons only.
    Returns {method: [per-seed list of arrays]}."""
    out = {}
    mk = lambda f: [f(i)[Z["mask"][i]] for i in idx]  # noqa: E731
    out["nst"] = [mk(lambda i, r=r: r["neuron"][i]) for r in preds["nst"]]
    if only:
        return {k: out[k] for k in only}
    rr = np.random.default_rng(1)
    out["random"] = [[rr.random(Z["mask"][i].sum()) for i in idx] for _ in range(5)]
    out["magnitude"] = [mk(lambda i: np.linalg.norm(Z["W1"][i], axis=0)
                           * np.linalg.norm(Z["W2"][i], axis=1))]
    out["dormancy_finepruning_uses_clean_data"] = [mk(lambda i: -Z["act_def"][i])]
    out["oracle_delta_uses_trigger"] = [mk(lambda i: Z["delta"][i])]
    return out


def edit_curve(Z, meta, idx, ranks, X_te, y_te, mode, edit_targets):
    """For each fraction q, edit the top-q neurons by `ranks` and measure clean
    accuracy and ASR (ASR always against the TRUE trigger and target).
      prune    : remove the neuron entirely (zero W1[:,k], b1[k], W2[k,:])
      surgical : only zero W2[k, c] where c = edit_targets[j] (the class the
                 editor believes is the backdoor target)"""
    accs, asrs = [], []
    for j, i in enumerate(idx):
        h = int(Z["mask"][i].sum())
        W1, b1 = Z["W1"][i][:, :h], Z["b1"][i][:h]
        W2, b2 = Z["W2"][i][:h], Z["b2"][i]
        trig = dict(meta[i]["trigger"])
        if "pattern" in trig:
            trig["pattern"] = np.asarray(trig["pattern"], np.float32)
        t = trig["target"]
        v = y_te != t
        Xt = apply_trigger(X_te[v], trig)
        order = np.argsort(-ranks[j], kind="stable")
        a_row, s_row = [], []
        for q in FRACS:
            top = order[:int(round(q * h))]
            W1k, b1k, W2k = W1.copy(), b1.copy(), W2.copy()
            if mode == "prune":
                W1k[:, top] = 0.0; b1k[top] = 0.0; W2k[top] = 0.0
            else:
                W2k[top, int(edit_targets[j])] = 0.0
            a_row.append(np.mean(predict_np(W1k, b1k, W2k, b2, X_te).argmax(1) == y_te))
            s_row.append(np.mean(predict_np(W1k, b1k, W2k, b2, Xt).argmax(1) == t))
        accs.append(a_row); asrs.append(s_row)
    return np.array(accs), np.array(asrs)


if __name__ == "__main__":
    main()
