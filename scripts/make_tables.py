"""Generate paper/numbers.tex (LaTeX macros) and paper/tables.tex from
results/metrics.json, so that no number in the paper is typed by hand."""
import json

M = json.load(open("results/metrics.json"))
NAMES = [("metadata", "Hyperparameters only$^\\dagger$"), ("layer_stats", "Layer statistics + GBM"),
         ("forensic", "Forensic features + GBM"), ("flat_mlp", "Flat-weights MLP"),
         ("nst", "\\textbf{Neuron-set transformer (ours)}")]
SPL = [("test_id", "Seen widths"), ("test_ood", "Unseen widths")]


def f3(x):
    return f"{x:.3f}"


def pm(d):
    return f"{d['mean']:.3f}" + (f"$\\pm${d['std']:.3f}" if d["std"] > 0 else "")


macros = []


def mac(name, val):
    macros.append(f"\\newcommand{{\\{name}}}{{{val}}}")


# ---------------- Table 1: detection + accuracy prediction
rows = []
for key, nm in NAMES:
    cells = [nm]
    for sp, _ in SPL:
        d = M["detection_accuracy"][sp][key]
        cells += [pm(d["auroc"]), f3(d["auroc_patch"]["mean"]), f3(d["auroc_blend"]["mean"]),
                  pm(d["r2"]), f3(d["kendall_tau"]["mean"])]
    rows.append(" & ".join(cells) + " \\\\")
t1 = r"""\begin{table*}[t]\centering\small
\caption{Reading networks from their weights alone. Backdoor detection (AUROC; overall, and
restricted to patch or blended triggers vs.\ all clean networks) and clean-accuracy prediction
($R^2$, Kendall $\tau$). Mean$\pm$std over 3 training seeds for neural meta-models; GBMs are
deterministic. Seen widths: 540 held-out networks of widths 16/32/64. Unseen widths: all 3{,}600
networks of widths 24/48/96, never seen in meta-training. $^\dagger$Uses training hyperparameters,
not weights (a leakage check).}
\label{tab:main}
\setlength{\tabcolsep}{3.2pt}
\resizebox{\textwidth}{!}{\begin{tabular}{l ccccc ccccc}\toprule
& \multicolumn{5}{c}{Seen widths} & \multicolumn{5}{c}{Unseen widths}\\
\cmidrule(lr){2-6}\cmidrule(lr){7-11}
Method & AUROC & patch & blend & $R^2$ & $\tau$ & AUROC & patch & blend & $R^2$ & $\tau$\\\midrule
""" + "\n".join(rows) + r"""
\bottomrule\end{tabular}}\end{table*}
"""

# ---------------- Table 2: localization
rows = []
LOC = [("random", "Random"), ("magnitude", "Weight magnitude $\\|W_1^{:,k}\\|\\,\\|W_2^{k,:}\\|$"),
       ("dormancy_finepruning_uses_clean_data", "Dormancy on clean data$^\\ddagger$"),
       ("nst", "\\textbf{Ours (weights only)}")]
for key, nm in LOC:
    cells = [nm]
    for sp, _ in SPL:
        d = M["localization"][sp][key]
        cells.append(f"{d['mean_spearman']:.3f} [{d['ci95'][0]:.3f}, {d['ci95'][1]:.3f}]")
    rows.append(" & ".join(cells) + " \\\\")
t2 = r"""\begin{table}[t]\centering\small
\caption{Neuron localization on backdoored test networks: mean per-network Spearman correlation
between a method's neuron ranking and the measured ablation effect $\delta_k$ (95\% bootstrap CI).
$^\ddagger$Uses clean data.}
\label{tab:loc}
\begin{tabular}{lcc}\toprule
Ranking & Seen widths & Unseen widths\\\midrule
""" + "\n".join(rows) + r"""
\bottomrule\end{tabular}\end{table}
"""

# ---------------- Table 3: editing at 20% and selected surgical points
EDIT = [("random", "Prune, random", "none"),
        ("magnitude", "Prune, weight magnitude", "none"),
        ("dormancy_finepruning_uses_clean_data", "Prune, dormancy (Fine-Pruning step)", "clean data"),
        ("nst", "\\textbf{Prune, ours}", "\\textbf{none}"),
        ("nst_surgical_predicted_target", "\\textbf{Surgical, ours (predicted target)}", "\\textbf{none}"),
        ("nst_surgical_oracle_target", "Surgical, ours (true target)", "target label"),
        ("oracle_delta_uses_trigger", "Prune, oracle $\\delta$", "trigger + data"),
        ("oracle_delta_surgical_oracle_target", "Surgical, oracle $\\delta$", "trigger + data")]
rows = []
for key, nm, needs in EDIT:
    cells = [nm, needs]
    for sp, _ in SPL:
        d = M["editing"][sp][key]
        i = d["fracs"].index(0.2)
        cells += [f"{100*d['asr'][i]:.1f}", f"{100*d['clean_acc'][i]:.1f}"]
    rows.append(" & ".join(cells) + " \\\\")
base = {sp: M["editing"][sp]["random"] for sp, _ in SPL}
t3 = r"""\begin{table*}[t]\centering\small
\caption{Data-free editing of backdoored test networks, editing the top 20\% of hidden neurons.
ASR = attack success rate (\%, lower is better); Acc = clean test accuracy (\%). Before editing:
seen widths ASR """ + f"{100*base['test_id']['asr'][0]:.1f}" + r""", Acc """ + \
    f"{100*base['test_id']['clean_acc'][0]:.1f}" + r"""; unseen widths ASR """ + \
    f"{100*base['test_ood']['asr'][0]:.1f}" + r""", Acc """ + f"{100*base['test_ood']['clean_acc'][0]:.1f}" + r""".
``Needs'' lists what the editor uses besides the weights.}
\label{tab:edit}
\begin{tabular}{llcccc}\toprule
& & \multicolumn{2}{c}{Seen widths} & \multicolumn{2}{c}{Unseen widths}\\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}
Edit & Needs & ASR & Acc & ASR & Acc\\\midrule
""" + "\n".join(rows) + r"""
\bottomrule\end{tabular}\end{table*}
"""
open("paper/tables.tex", "w").write(t1 + "\n" + t2 + "\n" + t3)

# ---------------- macros for numbers quoted in the text
D = M["detection_accuracy"]
for sp, tag in (("test_id", "ID"), ("test_ood", "OOD")):
    mac(f"nstAuc{tag}", f3(D[sp]["nst"]["auroc"]["mean"]))
    mac(f"forAuc{tag}", f3(D[sp]["forensic"]["auroc"]["mean"]))
    lo, hi = D[sp]["nst_minus_forensic_auroc_ci95"]
    mac(f"diffCI{tag}", f"[{lo:.3f}, {hi:.3f}]")
    mac(f"nstR{tag}", f3(D[sp]["nst"]["r2"]["mean"]))
    mac(f"forR{tag}", f3(D[sp]["forensic"]["r2"]["mean"]))
    mac(f"metaR{tag}", f3(D[sp]["metadata"]["r2"]["mean"]))
    mac(f"metaAuc{tag}", f3(D[sp]["metadata"]["auroc"]["mean"]))
    mac(f"nstPatch{tag}", f3(D[sp]["nst"]["auroc_patch"]["mean"]))
    mac(f"nstBlend{tag}", f3(D[sp]["nst"]["auroc_blend"]["mean"]))
    mac(f"nstLoc{tag}", f3(M["localization"][sp]["nst"]["mean_spearman"]))
    tc = M["target_class_accuracy"][sp]["runs"]
    mac(f"tgtAcc{tag}", f"{100*sum(tc)/len(tc):.1f}")
    E = M["editing"][sp]
    i = E["nst"]["fracs"].index(0.2)
    for k, n in (("nst", "Prune"), ("nst_surgical_predicted_target", "Surg"),
                 ("random", "Rand"), ("oracle_delta_uses_trigger", "Orac")):
        mac(f"asr{n}{tag}", f"{100*E[k]['asr'][i]:.1f}")
        mac(f"acc{n}{tag}", f"{100*E[k]['clean_acc'][i]:.1f}")
    mac(f"asrBase{tag}", f"{100*E['random']['asr'][0]:.1f}")
    mac(f"accBase{tag}", f"{100*E['random']['clean_acc'][0]:.1f}")
    C = E["clean_models"]
    mac(f"cleanBase{tag}", f"{100*C['nst_prune_acc'][0]:.1f}")
    mac(f"cleanPrune{tag}", f"{100*C['nst_prune_acc'][i]:.1f}")
    mac(f"cleanSurg{tag}", f"{100*C['nst_surgical_predicted_target_acc'][i]:.1f}")
    mac(f"sanity{tag}", f"{M['sanity'][sp]['max_abs_asr_diff_vs_zoo']:.0e}")
mac("runtimeMin", f"{M['runtime_s']/60:.0f}")

# per-width detection on unseen widths and test-set counts (from saved predictions)
import os, sys  # noqa: E401
import numpy as np
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wsf.load import load_zoo, splits  # noqa: E402
from wsf.results import load_preds  # noqa: E402
Z, _ = load_zoo()
S = splits(Z)
P = load_preds()
o = S["test_ood"]
mac("nBdOOD", f"{int(Z['backdoored'][o].sum()):,}".replace(",", "{,}"))
for w, nm in ((24, "TwentyFour"), (48, "FortyEight"), (96, "NinetySix")):
    i = o[Z["width"][o] == w]
    mac(f"nstAucW{nm}", f"{np.mean([roc_auc_score(Z['backdoored'][i], P[f'nst_bd_{s}'][i]) for s in range(3)]):.3f}")
    mac(f"forAucW{nm}", f"{roc_auc_score(Z['backdoored'][i], P['forensic_bd_0'][i]):.3f}")
open("paper/numbers.tex", "w").write("\n".join(macros) + "\n")
print("wrote paper/tables.tex and paper/numbers.tex")

# ---------------- markdown summary for the README
D = M["detection_accuracy"]
lines = ["| Method | Detection AUROC (seen / unseen widths) | Accuracy R² (seen / unseen) |",
         "|---|---|---|"]
for key, nm in (("metadata", "Hyperparameters only (leakage check)"), ("layer_stats", "Layer statistics + GBM"),
                ("forensic", "Forensic features + GBM"), ("flat_mlp", "Flat-weights MLP"),
                ("nst", "**Neuron-set transformer (ours)**")):
    a = [D[s][key]["auroc"]["mean"] for s in ("test_id", "test_ood")]
    r = [D[s][key]["r2"]["mean"] for s in ("test_id", "test_ood")]
    lines.append(f"| {nm} | {a[0]:.3f} / {a[1]:.3f} | {r[0]:.3f} / {r[1]:.3f} |")
E = M["editing"]["test_ood"]
i = E["nst"]["fracs"].index(0.2)
lines += ["", "Editing the top 20% of neurons in backdoored networks of unseen widths "
          f"(before: ASR {100*E['random']['asr'][0]:.1f}%, clean acc {100*E['random']['clean_acc'][0]:.1f}%):", "",
          "| Edit | Uses | ASR after | Clean acc after |", "|---|---|---|---|"]
for k, nm, u in (("random", "Prune at random", "nothing"), ("dormancy_finepruning_uses_clean_data",
                 "Prune dormant neurons", "clean data"), ("nst", "**Prune, ours**", "weights only"),
                 ("nst_surgical_predicted_target", "**Surgical, ours**", "weights only"),
                 ("oracle_delta_uses_trigger", "Prune, oracle", "trigger + data")):
    lines.append(f"| {nm} | {u} | {100*E[k]['asr'][i]:.1f}% | {100*E[k]['clean_acc'][i]:.1f}% |")
L = M["localization"]["test_ood"]
lines += ["", f"Neuron localization (Spearman with true ablation effect, unseen widths): ours "
          f"{L['nst']['mean_spearman']:.3f}, magnitude {L['magnitude']['mean_spearman']:.3f}, "
          f"random {L['random']['mean_spearman']:.3f}. Target-class prediction: "
          f"{100*np.mean(M['target_class_accuracy']['test_ood']['runs']):.1f}% (chance 10%)."]
open("results/summary.md", "w").write("\n".join(lines) + "\n")
print("wrote results/summary.md")

# ---------------- validation ablation of rescaling augmentation (seed 0, current code)
extra = []
for v in ("base", "rescale"):
    d = json.load(open(f"results/diag_{v}.json"))
    t = "NoAug" if v == "base" else "Aug"
    extra += [f"\\newcommand{{\\val{k}{t}}}{{{d[f'val_{key}']:.3f}}}"
              for k, key in (("Auc", "auroc"), ("Rsq", "r2"), ("Loc", "spearman"))]
open("paper/numbers.tex", "a").write("\n".join(extra) + "\n")
print("appended validation ablation macros")
