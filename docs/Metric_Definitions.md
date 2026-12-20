# Metric definitions and validation protocol

For an episode, let p_0,...,p_T be the observed positions, a the commanded action, and r_0,...,r_T an optional reference. T is the number of increments, not the number of points. All distances below use the synthetic coordinate unit.

## Recognition and learned command score

The classifier receives ten motion-only features: mean x/y displacement, x/y displacement standard deviation, mean step length, net displacement divided by T, path efficiency, step-length standard deviation, mean acceleration magnitude and mean adjacent-direction change. No command, class label, policy ID, scene ID, split or task outcome is in its feature matrix.

A logistic classifier or random forest fits the training groups. Given raw class probabilities p_k, the calibrated probabilities are q_k = exp(log(max(p_k,epsilon))/temperature) divided by the corresponding class sum. One positive scalar temperature minimizes multiclass negative log likelihood on separate calibration groups, bounded between 0.25 and 4 for numerical control. A scalar temperature preserves the predicted class. The learned command score L=q_a lies in [0,1]. It is a calibrated class probability only to the extent supported by calibration checks on comparable data; it is not a probability of task success.

Accuracy, macro precision, macro recall and macro F1 compare the predicted observed action with an independently supplied label. Multiclass Brier is the mean sum over five classes of (q_k−1[y=k])², with range [0,2]. NLL is −mean log(q_y), with range [0,infinity); probabilities are clipped numerically. ECE uses ten fixed equal-width top-confidence bins and is the count-weighted absolute gap between mean confidence and accuracy, with range [0,1]. ECE depends on binning and finite sample size.

Temperature calibration is not claimed to improve every result. For the selected logistic classifier in the executed run, NLL and ECE were slightly worse on the held-out test set after calibration. The raw and calibrated metrics are both retained.

## Geometric score

Let v=(p_T−p_0)/T and s=||v||. For a moving command, let u_a be its unit vector. The geometric score is:

`G = max(0, dot(v,u_a)/max(s,epsilon)) × min(1,s/s_move)`.

The moving scale s_move is the median training net speed of episodes whose latent label is not stay. This combines nonnegative alignment and a saturating movement magnitude, avoiding a high score for a stationary moving command.

For stay, `G = exp(−0.5 × (s/s_stay)²)`, where s_stay is the 95th percentile of training stay net speed. Both scales are clamped away from zero. Both scores lie in [0,1]. These are explicit heuristic diagnostics, not physical laws or calibrated probabilities. Net displacement can miss a detour that returns to the start.

## Score selection and binary command detection

`A = wG + (1−w)L`, for w in {0,0.25,0.5,0.75,1}. Validation selects the weight minimizing binary Brier against the synthetic event `command == latent observed_action`. The output A lies in [0,1], but a mixture with geometry is not automatically a calibrated probability. The selected experiment chose w=0 for both learned models, giving no support for the proposed geometric addition on this dataset.

The binary prediction uses A at least theta. A validation grid from 0.05 to 0.95 selects theta by maximum balanced accuracy, resolving ties toward 0.5. The selected logistic model used theta=0.20. This threshold differs from the classifier confidence threshold and from the exact-label hard match.

Correct command/action pairs make up 124 of 600 test episodes (20.67%); always predicting inconsistency would achieve 79.33% raw accuracy but only 50% balanced accuracy. Consequently report AUROC, balanced accuracy and Brier alongside raw accuracy. Test selection of weights or thresholds is prohibited.

## Coverage and abstention flag

Classifier confidence is c=max_k q_k. Validation chooses the lowest threshold on a 0.01 grid giving at least 90% observed-action accuracy on at least 30 retained cases. This is a prespecified demonstration target, not a finite-sample guarantee. If no candidate succeeds, the tool records the failed target and effectively retains no cases. Report coverage P(c≥threshold) and accuracy conditional on retention. Do not replace errors on excluded cases by correct predictions.

The dashboard keeps every episode in descriptive policy averages and marks low-confidence cases; it does not silently delete them. The separate coverage statistic therefore remains visible. This is classifier uncertainty, not tracker confidence, because no tracker is implemented.

## Trajectory and temporal diagnostics

To remove arbitrary coordinate origins define p'_t=p_t−p_0 and r'_t=r_t−r_0. Then:

* Per-time prefix error: e_t=||p'_t−r'_t||, in [0,infinity).
* Average displacement error: ADE=(1/(T+1)) sum over t=0..T e_t.
* Final displacement error: FDE=e_T.

Error curves display e_t rather than pretending endpoint accuracy captures the entire path. ADE is also the mean accumulated prefix error under uniform sampling. Because t=0 contributes zero, the exact convention matters when comparing other implementations. No reference means unavailable metrics, not perfect zero error.

For moving commands, the temporal violation rate is the fraction of increments whose projection on u_a is negative. For stay, the diagnostic is the fraction of increment magnitudes exceeding the training stay net-speed scale; this is a rough motion alert and not a calibrated temporal correctness label. These two definitions are not interchangeable across action types.

## Policy comparison and uncertainty

Policy means are episode-weighted descriptive summaries. User-uploaded policies can contain different commands or tasks, so the dashboard cannot assume that a high mean indicates a better policy. The controlled experiment separately requires one episode for each of six policies on every one of 60 shared tasks. Spearman correlation and Kendall tau compare mean action scores with independently calculated task success rates.

One thousand bootstrap resamples draw whole scene groups for classifier accuracy/F1 and whole shared task IDs for policy correlations. All policies remain paired in each resampled task. Confidence intervals are 2.5th and 97.5th percentiles. Undefined rank correlations are excluded and counted. Intervals cover these sampled groups/tasks and fixed policies, not new environments or policy classes. A six-policy correlation is descriptive evidence with substantial uncertainty, not an external validity claim.
