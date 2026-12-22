# Auditing and repairing neural networks directly from their weights

Ishaan Gulati, independent high school student. Part of Organic (organicresearch.dev).

## The question
Can a model that reads another network's raw weights find and remove hidden behavior, such as a backdoor, without knowing the trigger or having the training data? Where does this stop working?

## Why it matters
Behavioral testing only finds failures on inputs someone thinks to try. A backdoored network behaves normally until it sees its trigger. The mechanism is in the weights, so a weight-reading auditor would complement evals. A clear negative result, showing where the approach breaks, would also be useful.

## What exists so far
A public prototype (github.com/ishaan-gulati/weight-forensics), built with AI assistance (Claude, Anthropic):

- 7,200 small MLPs trained on real digit data, half secretly backdoored.
- A permutation-invariant transformer that treats each hidden neuron as a token, trained with ReLU rescaling augmentation.
- Backdoor detection AUROC of 0.885 on hidden widths never seen in training, against 0.782 for the best hand-built forensic baseline.
- Neuron-level localization (Spearman 0.655) and target-class prediction (72%).
- A data-free edit that cuts attack success from 94% to 42% while clean accuracy moves from 89% to 84%.

## Known limits
The networks are tiny and the triggers simple. Small patch triggers are much harder to detect (0.76 AUROC) than blended ones (0.996). The repair is partial. Accuracy prediction is worse than gradient-boosted baselines.

## Plan, 6 to 12 months
1. Move to small CNNs, then small transformers, where the symmetry group is larger. Success: detection on unseen widths beats hand-built statistics.
2. Attack the auditor: train backdoors adaptively to look clean in weight space and measure how far detection falls.
3. Replace the single-weight repair with a learned multi-weight edit. Measure removal and collateral damage.
4. Release the model zoos and a reproducible benchmark.

## What would change my mind
If detection falls to the level of simple weight statistics once networks have convolutions or attention, or if adaptive backdoors evade it at little cost to the attacker, then this approach is not a practical auditing tool, and I would report that.

## Why me
I have a working, tested pipeline and a specific list of its weaknesses. I have also shipped a product solo (Pulse, an App Store paper trading app for teens, 300+ downloads). I am still in high school, so I am looking for research mentorship as much as funding.

## Support sought
Research advice and feedback, help developing the research plan, and compute funding for larger model zoos. A parent or guardian would need to be involved in any funding agreement.
