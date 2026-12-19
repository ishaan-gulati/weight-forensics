| Method | Detection AUROC (seen / unseen widths) | Accuracy R² (seen / unseen) |
|---|---|---|
| Hyperparameters only (leakage check) | 0.543 / 0.501 | 0.862 / 0.602 |
| Layer statistics + GBM | 0.715 / 0.730 | 0.855 / 0.753 |
| Forensic features + GBM | 0.781 / 0.782 | 0.895 / 0.810 |
| Flat-weights MLP | 0.582 / 0.554 | 0.582 / 0.455 |
| **Neuron-set transformer (ours)** | 0.867 / 0.885 | 0.821 / 0.709 |

Editing the top 20% of neurons in backdoored networks of unseen widths (before: ASR 94.3%, clean acc 88.9%):

| Edit | Uses | ASR after | Clean acc after |
|---|---|---|---|
| Prune at random | nothing | 85.4% | 72.5% |
| Prune dormant neurons | clean data | 93.5% | 87.3% |
| **Prune, ours** | weights only | 17.3% | 65.2% |
| **Surgical, ours** | weights only | 42.0% | 83.7% |
| Prune, oracle | trigger + data | 1.2% | 68.0% |

Neuron localization (Spearman with true ablation effect, unseen widths): ours 0.655, magnitude -0.024, random -0.002. Target-class prediction: 72.0% (chance 10%).
