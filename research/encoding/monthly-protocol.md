# One-bit encoding across consecutive calibrations

This analysis was specified after the cross-sectional simulations and before calculating transition outcomes. It uses archived calibration snapshots and no new processor jobs.

## Question and comparison

For a fixed input, device, physical three-qubit path and Clifford circuit, how much robustness does last month's optimal one-bit encoding lose relative to optimizing on the current month? The primary quantity is the weighted mean difference in robustness, in the units of the paper. If the paired interval includes zero we will leave the sign unresolved. A positive difference is a value of current calibration information under the model. It is not a net operational gain after measuring or reprogramming a device.

## Design

Match the same ordered path on the same device at calendar months $t-1$ and $t$. Discard missing matches. Do not bridge gaps or require a third month. Match 7,995 path transitions in 36 device/target-month cells to all 144 configurations of 1, 2 or 4 rounds, 3 input positions, 2 edge orders and 8 shared sequences. Use the same equatorial input, total fault probabilities, all seven syndrome partitions and all 14 noise laws as in the existing scan. Report depolarization and pure phase faults separately. The common-bias sweep is a sensitivity analysis.

## Decision rules

For each of $R$, $B$ and $G$, compute both sets of maximizers using the existing tolerance of 512 double-precision machine epsilons against the monthly maximum. A switch is necessary exactly when the sets are disjoint. Reuse a uniformly selected member of the earlier set, taking its exact expectation without drawing a random number. The resource loss is the new maximum minus the new score of that historical choice. Count gaps within tolerance as zero. Report the chance of losing optimality and the best and worst old choices as tie sensitivity. A fixed parity record supplies a calibration-independent baseline. Also evaluate the first maximizer in the published mask order. For $R$, count loss of all magic when the new optimum exceeds one but the reused record does not. Recompute switch rates with an absolute tie tolerance of $10^{-6}$ for comparison with Supplementary Note 4.

## Uncertainty and checks

Average matched physical paths within each device and target month, then target months within devices, and weight devices and configurations equally. Reuse the simulation bootstrap with 2,000 draws, seed 20261227, circular blocks of consecutive target months within device and the same resampled sequence indices throughout. Report pointwise percentile intervals conditional on these devices and noise laws. Keep transitions grouped by target month. Overlapping transitions and repeated circuits share measurements. Verify both endpoint laws independently using direct Pauli character propagation and explicit aggregation over seven partitions. Check constant scores, changing ties, optimality and time ordering. Retain the matching indices, configuration-level cell means, grouped estimates and all transition-level optimal sets and expected losses.
