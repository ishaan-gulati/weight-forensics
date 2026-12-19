# Weight-Space Forensics

**Detecting, localizing and surgically removing backdoors from a neural network by reading only its raw weights.** No data, no trigger, and no queries to the model.

A model receives a trained network's weight matrices and answers four questions about it:

1. **Is it backdoored?** (a hidden trigger makes it output an attacker's chosen class)
2. **Which neurons implement the backdoor?**
3. **What class does the backdoor target?**
4. **How accurate is the network?**

It then uses those answers to **edit the weights** and disable the backdoor, without any data.

Paper: [`paper/main.pdf`](paper/main.pdf)

## Results

All numbers below are generated from `results/metrics.json` by `scripts/make_tables.py`. "Unseen widths" means networks of hidden sizes 24, 48 and 96 that the model never saw in training (96 is larger than anything in training). Neural models are averaged over 3 seeds.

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

**Where it loses:** for predicting clean accuracy, simple gradient-boosted weight statistics beat the transformer. Small pixel-patch triggers are detected much less reliably than blended ones (AUROC 0.76 vs 0.996). Both results are reported in the paper.

![detection](figures/fig_detection.png)
![editing](figures/fig_editing.png)

## How it works

* **The zoo.** 7,200 one-hidden-layer MLPs (64→h→10, widths 16 to 96) trained on the real UCI digits dataset bundled with scikit-learn. Training hyperparameters are randomized. Half the networks are backdoored by data poisoning with a BadNets patch or a blended trigger. For every network we *measure* clean accuracy, attack success rate, and each neuron's exact ablation effect on the backdoor. All networks are trained in parallel with `jax.vmap`.
* **The model: a neuron-set transformer.** Each hidden neuron becomes a token `[64 input weights, bias, 10 output weights]`. A Transformer with no positional encoding processes the set, so the model is exactly invariant to reordering neurons (the key symmetry of weight space) and reads networks of any width.
* **Symmetry augmentation.** ReLU neurons can be rescaled (input weights × c, output weights ÷ c) without changing the function. Training applies random rescalings, which gives free, label-preserving training data.
* **Surgical edit.** Instead of deleting the suspicious neurons, the edit zeroes only their connection to the *predicted* target class. This keeps most clean accuracy, and costs very little if the detector was wrong.

## Correctness checks

* `tests/test_correctness.py` (9 unit tests): the hand-written AdamW matches `optax.adamw`; the ablation formula matches explicitly deleting each neuron; permutation and ReLU-rescaling preserve the network function; the transformer is invariant/equivariant to neuron permutations and ignores padding; trigger functions are correct.
* `tests/verify_results.py`: recomputes the reported AUROC (Mann-Whitney formula), R² and editing results through separate code, checks split disjointness, and retrains zoo networks from their configs to confirm they reproduce bit-for-bit.
* Every number in the paper is generated from the results files; none is typed by hand.
* Design choices (augmentation, per-task early stopping) were compared on the validation split. An earlier version was evaluated once on the test split before those changes; the paper discloses this and reports those numbers.

## Reproduce

```bash
pip install -r requirements.txt
./run_all.sh      # ~25 min on a 2-core CPU, no GPU
```

The zoo (`zoo/`, ~100 MB) is not committed; `scripts/make_zoo.py` regenerates it deterministically.

## Layout

```
wsf/data.py        digits splits, triggers
wsf/zoo.py         vmapped training of thousands of MLPs, labels, ablation effects
wsf/load.py        padded arrays, per-neuron tokens, meta-learning splits
wsf/features.py    hand-crafted baseline features
wsf/nst.py         neuron-set transformer, flat-MLP baseline, trainer
scripts/           zoo generation, experiments, figures, tables, validation diagnostics
tests/             unit tests and independent result verification
paper/             LaTeX source and PDF
```

## Limitations

The networks are tiny one-hidden-layer MLPs on 8×8 images. Deeper networks need a full neural-functional architecture. Detectors are trained and tested on the same two attack families; unseen attacks and adaptive attackers are untested. See the paper for the full list.

## AI assistance

This project was developed with AI assistance (Claude, Anthropic).

## License

MIT
