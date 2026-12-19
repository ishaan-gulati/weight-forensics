"""Generate the model zoo.  Usage: python scripts/make_zoo.py [--n N] [--out zoo]"""
import argparse
import json
import os
import sys
import time
from collections import defaultdict

import jax.numpy as jnp
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wsf.data import load_splits  # noqa: E402
from wsf.zoo import (WIDTHS, build_training_set, evaluate, init_params,  # noqa: E402
                     sample_config, train_group)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=7200)
    ap.add_argument("--out", default="zoo")
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    S = load_splits(0)
    X_tr, y_tr = S["train"]
    X_def, _ = S["defender"]
    X_te, y_te = S["test"]

    rng = np.random.default_rng(args.seed)
    cfgs = [sample_config(rng, i, WIDTHS[i % len(WIDTHS)]) for i in range(args.n)]
    groups = defaultdict(list)
    for c in cfgs:
        groups[(c["width"], c["steps"])].append(c)

    store = defaultdict(lambda: defaultdict(list))
    meta = []
    t0 = time.time()
    for (h, steps), gc in sorted(groups.items()):
        data = [build_training_set(c, X_tr, y_tr) for c in gc]
        ps = [init_params(c) for c in gc]
        P = {k: jnp.asarray(np.stack([p[k] for p in ps])) for k in ps[0]}
        Xs = jnp.asarray(np.stack([d[0] for d in data]))
        Ys = jnp.asarray(np.stack([d[1] for d in data]))
        Ms = jnp.asarray(np.stack([d[2] for d in data]))
        lr = jnp.asarray([c["lr"] for c in gc], jnp.float32)
        wd = jnp.asarray([c["wd"] for c in gc], jnp.float32)
        P = {k: np.asarray(v) for k, v in train_group(P, Xs, Ys, Ms, lr, wd, steps).items()}
        for i, c in enumerate(gc):
            p = {k: P[k][i] for k in P}
            acc, asr, delta, act = evaluate(p, c, X_te, y_te, X_def)
            for k in p:
                store[h][k].append(p[k])
            store[h]["delta"].append(delta)
            store[h]["act_def"].append(act)
            store[h]["model_id"].append(c["model_id"])
            row = {k: v for k, v in c.items() if k != "trigger"}
            trig = dict(c["trigger"])
            if "pattern" in trig:
                trig["pattern"] = [float(x) for x in trig["pattern"]]
            row.update(trigger=trig, clean_acc=acc, asr=asr,
                       idx_in_width=len(store[h]["model_id"]) - 1)
            meta.append(row)
        print(f"width={h:3d} steps={steps:3d} n={len(gc):4d}  elapsed={time.time()-t0:6.1f}s",
              flush=True)

    for h, d in store.items():
        np.savez_compressed(os.path.join(args.out, f"width_{h}.npz"),
                            **{k: np.stack(v) for k, v in d.items()})
    meta.sort(key=lambda r: r["model_id"])
    with open(os.path.join(args.out, "meta.jsonl"), "w") as f:
        for r in meta:
            f.write(json.dumps(r) + "\n")
    print(f"done: {len(meta)} models in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
