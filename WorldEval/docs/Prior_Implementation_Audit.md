# Audit of the earlier WorldEval prototype

The original supplied project contained `app.py`, `evaluator.py`, a single HTML dashboard, five unittest cases and a synthetic sample. This revision retains the useful local HTTP architecture, CSV upload contract, independent command comparison, SVG trajectory view, CPU scikit-learn implementation and the original six motion features as a feature ablation.

## Why the previous 100% result was plausible

The earlier benchmark generated moving trajectories using a cardinal velocity of magnitude 0.4–1.3 per step, while stay had zero mean velocity. Independent Gaussian increment noise had standard deviation 0.15; averaging it across 10–30 points makes the directional features easy to separate. Training used seed 42 and 800 episodes; testing used seed 101 and 300 episodes. The inspected feature matrix did not contain the commanded action, and the reproduced feature rows had no exact train/test duplicates.

`experiments/legacy_baseline.py` reproduces the original generation order, six feature definitions and random forest settings. It again obtains 100% synthetic accuracy and macro F1. This supports an explanation based on the simple shared generator and high class separation. It does not prove that every possible leakage source has been ruled out, and it does not establish generalization to real videos or models. The new benchmark has a different and harder data distribution, so the old and new percentages are not a same-data model comparison.

## Corrected limitations

| Earlier limitation | Revision |
|---|---|
| Near-separable fixed cardinal motions | Correlated scene noise, variable speed, rotation, drift and low-signal overlap |
| Only train/test RNG seeds | Four documented disjoint scene partitions plus duplicate trajectory hashes |
| Uncalibrated requested-action probability | Separate temperature calibration and raw/calibrated probability audits |
| Single random forest baseline | Direction rule, logistic regression and random forest, selected using validation only |
| Manually prescribed demo match rates | Six fixed controllers on shared tasks with independent goal/collision outcomes |
| No trajectory reference error | Optional reference coordinates, prefix-error curves, origin-aligned ADE/FDE |
| No confidence reporting | Validation cutoff, explicit abstention flags, coverage and selective accuracy |
| No uncertainty on scores/ranks | Scene/task bootstrap with units documented |
| Five narrow tests | Broader mathematical, schema, leakage and actual HTTP endpoint tests |
| Name overlaps a published system | WorldEval-TTDS display name and explicit attribution/disambiguation |

## Remaining limitations

No raw-video processing, object tracker, learned world-model inference, human labels, external established benchmark execution, task-aware score training or real-robot evaluation is included. A fully rendered browser check is tracked separately from successful HTTP API tests. Windows and Python 3.11 compatibility are documented targets, not tested claims. No automatic GitHub publication or completed ElevenLabs narration is implied.
