"""Make paper figures from results/metrics.json and results/preds_*.npz (no new numbers)."""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wsf.load import load_zoo, splits  # noqa: E402
from wsf.results import load_preds  # noqa: E402

# validated categorical slots (light mode), used in fixed order
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": TXT2, "axes.labelcolor": TXT,
                     "xtick.color": TXT2, "ytick.color": TXT2, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.6, "legend.frameon": False, "lines.linewidth": 2,
                     "font.family": "DejaVu Sans"})
M = json.load(open("results/metrics.json"))
os.makedirs("figures", exist_ok=True)

NAMES = {"metadata": "Hyperparameters only", "layer_stats": "Layer statistics + GBM",
         "forensic": "Forensic features + GBM", "flat_mlp": "Flat-weights MLP",
         "nst": "Neuron-set transformer (ours)"}


def save(fig, name):
    fig.savefig(f"figures/{name}.pdf", bbox_inches="tight")
    fig.savefig(f"figures/{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# --- Fig: detection AUROC -------------------------------------------------
fig, ax = plt.subplots(figsize=(6.2, 2.7))
meths = list(NAMES)
y = np.arange(len(meths))
for k, (split, lab) in enumerate([("test_id", "Seen widths (16, 32, 64)"),
                                  ("test_ood", "Unseen widths (24, 48, 96)")]):
    D = M["detection_accuracy"][split]
    v = np.array([D[m]["auroc"]["mean"] for m in meths])
    lo = v - np.array([D[m]["auroc"]["ci95"][0] for m in meths])
    hi = np.array([D[m]["auroc"]["ci95"][1] for m in meths]) - v
    ax.barh(y + (k - 0.5) * 0.36, v - 0.5, left=0.5, height=0.32, color=C[k], label=lab,
            xerr=[lo, hi], error_kw={"ecolor": TXT2, "elinewidth": 1, "capsize": 2})
    for yi, vi, h_ in zip(y, v, hi):
        ax.text(vi + h_ + 0.008, yi + (k - 0.5) * 0.36, f"{vi:.3f}", va="center", fontsize=7.5,
                color=TXT)
ax.set_yticks(y, [NAMES[m] for m in meths])
ax.invert_yaxis()
ax.set_xlim(0.5, 1.05)
ax.axvline(0.5, color=TXT2, lw=0.8)
ax.set_xlabel("Backdoor detection AUROC (0.5 = chance), 95% bootstrap CI")
ax.grid(axis="y", visible=False)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=8)
save(fig, "fig_detection")

# --- Fig: editing curves (unseen widths) ----------------------------------
E = M["editing"]["test_ood"]
lines = [("nst", "Prune, ours (data-free)", C[0], "-"),
         ("nst_surgical_predicted_target", "Surgical, ours (data-free)", C[1], "-"),
         ("magnitude", "Prune by magnitude", C[2], "-"),
         ("random", "Prune at random", C[3], "-"),
         ("dormancy_finepruning_uses_clean_data", "Prune dormant (clean data)", C[4], "-"),
         ("oracle_delta_uses_trigger", "Prune, oracle (trigger data)", C[6], "--")]
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9))
for key, lab, col, ls in lines:
    f = np.array(E[key]["fracs"])
    axs[0].plot(f * 100, np.array(E[key]["asr"]) * 100, ls, color=col, label=lab)
    axs[1].plot(np.array(E[key]["clean_acc"]) * 100, np.array(E[key]["asr"]) * 100, ls,
                color=col, marker="o", ms=3)
axs[0].set_xlabel("Neurons edited (% of hidden layer)")
axs[0].set_ylabel("Attack success rate (%)")
axs[0].set_title("a. Backdoor removal", loc="left", fontsize=9, color=TXT)
axs[1].set_xlabel("Clean test accuracy after edit (%)")
axs[1].set_ylabel("Attack success rate (%)")
axs[1].set_title("b. Trade-off (lower-right is better)", loc="left", fontsize=9, color=TXT)
fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=7.5,
           bbox_to_anchor=(0.5, -0.12))
fig.tight_layout()
save(fig, "fig_editing")

# --- Fig: accuracy prediction scatter (unseen widths) -----------------------
Z, _ = load_zoo()
S = splits(Z)
P = load_preds()
idx = S["test_ood"]
fig, axs = plt.subplots(1, 2, figsize=(6.4, 3.0), sharey=True)
for ax, (m, col) in zip(axs, [("forensic", C[2]), ("nst", C[0])]):
    pred = P[f"{m}_acc_0"][idx]          # seed 0 (GBM is deterministic: one run)
    ax.scatter(Z["clean_acc"][idx] * 100, pred * 100, s=8, color=col, alpha=0.35,
               edgecolors="none")
    ax.plot([0, 100], [0, 100], color=TXT2, lw=1)
    yt = Z["clean_acc"][idx]
    r2 = 1 - np.sum((yt - pred) ** 2) / np.sum((yt - yt.mean()) ** 2)   # of the points shown
    ax.set_title(f"{NAMES[m]}\nR² = {r2:.3f} (seed 0, unseen widths)", loc="left", fontsize=8.5,
                 color=TXT)
    ax.set_xlabel("True clean accuracy (%)")
    ax.set_xlim(0, 100); ax.set_ylim(0, 100)
axs[0].set_ylabel("Predicted from weights (%)")
fig.tight_layout()
save(fig, "fig_accuracy")

# --- Fig: NST validation curves per head (seed 0) ---------------------------
h = P["nst_val_hist_0"]
fig, ax = plt.subplots(figsize=(4.6, 2.6))
for j, (lab, col) in enumerate([("accuracy (MSE)", C[0]), ("backdoor (BCE)", C[1]),
                                ("neuron scores (MSE)", C[2]), ("target class (CE)", C[3])]):
    ax.plot(h[:, j + 1], color=col, label=lab)
ax.set_xlabel("Epoch"); ax.set_ylabel("Validation loss")
ax.legend(fontsize=7.5)
save(fig, "fig_valcurves")
print("figures written")
