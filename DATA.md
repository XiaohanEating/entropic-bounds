# Calibration and circuit data

The [data release](https://github.com/XiaohanEating/entropic-bounds/releases/tag/data-v1) accompanies *Entropic bounds on the preservation of entanglement and quantum magic*. The six large files are covered by [DATA.sha256](DATA.sha256) and [three-qubit.sha256](three-qubit.sha256).

## IBM Quantum calibration observations

CharlesCNorton and phanerozoic, [Qiskit Calibration Drift](https://huggingface.co/datasets/phanerozoic/qiskit-calibration-drift/tree/24e364d68772755ee3619b3a0cecbc4f6d8ceec1), [collection code](https://github.com/CharlesCNorton/qiskit-calibration-drift). The original train-00000-of-00001.parquet has SHA-256 7d1006baaaa4dda2ca1d29a487bafcfef18a6f31ba57fb049a5d98c69a736dd3. The calibration fields are redistributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This is a derived selection of fields, with no endorsement implied. Author-generated data and simulation outputs are licensed under [CC BY 4.0](DATA_LICENSE.md). The upstream calibration source retains its own attribution and citation requirements.

The file calibrations.parquet preserves all 39,960,868 rows and ten columns from that snapshot. These are backend, property_family, property, qubit_a, qubit_b, value, unit, is_failure_ceiling, observed_time and calibrated_time. We omit environmental and solar fields, including the separately licensed sunspot column. The two timestamps are UTC. Rows include property families other than gate errors because the latest observation of any property defines each monthly cutoff. SX and CZ records provide gate infidelities. The first and final months are partial. The data were collected by the upstream project. The circuit results derived from them are simulations.

| Backend | Observed during 2026 (UTC) | Records | SX or CZ rows | 3-qubit paths | 4-qubit chains | 4-qubit stars | Matched path transitions |
|---|---|---:|---:|---:|---:|---:|---:|
| ibm_fez | 31 Jan to 18 Dec | 13,609,014 | 1,189,264 | 2,779 | 3,402 | 523 | 2,532 |
| ibm_kingston | 31 Jan to 18 Dec | 12,724,338 | 724,970 | 2,683 | 3,259 | 517 | 2,409 |
| ibm_marrakesh | 31 Jan to 15 Dec | 13,246,081 | 1,194,183 | 2,708 | 3,327 | 506 | 2,461 |
| ibm_torino | 31 Jan to 1 Apr | 381,435 | 275,821 | 801 | 998 | 153 | 593 |

Layout counts refer to eligible layout-months. Transitions match the same device and physical path across adjacent calendar months.

## Three-qubit simulations

The three-qubit.zip archive contains 576 Parquet tables in the pilot and entropy evidence folders. Each study covers local depolarization and phase faults in 144 configurations with 8,971 layout-months per file. Columns with suffixes 0 and 1 refer to the two retained readouts. The paths.csv table determines row order. The later seven-encoding and monthly comparisons are in research/encoding/evidence in the experiment package.

## Four-qubit simulations

The path_depol, path_phase, star_depol and star_phase ZIP files each contain 192 NumPy arrays in NPZ containers, one per circuit configuration. Extract the archives into the repository root to use the saved arrays instead of recomputing them. Each file holds the G, B and R outputs for every layout-month and record, the grouped summaries, the forecast errors, predictions and an independent propagation check. The path and star labels denote four-site chains and stars. The depol and phase labels denote local depolarization and phase faults.

## LogicalQubit measurements

MQ02 is a 24-qubit linear chain. The [official Quantum Cloud page](https://en.logicalqubit.com/product-yunpingtai.html) describes the service. The [LQCloud 0.6.2 release](https://pypi.org/project/lqcloud/0.6.2/) documents MQ02. The measured sample consists of 132 completed tasks. Qubit 19 was the target and qubit 20 the reference. The two 60-setting passes contain 3,072 shots per setting per pass. Before and after the passes, six computational-basis checks each used 1,024 shots. The total is 380,928. Programmed Pauli labels and measured counts support offline regrouping without another hardware run.

## Monthly encoding decisions

The [monthly summary](research/encoding/evidence/monthly/summary.csv) reports rates as fractions and costs in the units of the objective. The suffixes _lo and _hi give pointwise 95% percentile limits from 2,000 resamples. Each configuration and processor receives equal weight, with equal weight for target months within each processor and for matched paths within each target month.

For each objective G, B or R, switch means that the two monthly sets of optimal partitions are disjoint. Among the previous winners, lose_optimum is the fraction that fall below the new optimum and loss is the average shortfall. best_loss, worst_loss and first_loss vary the tie rule. parity_loss uses fixed parity. old_tie records multiple previous winners. switch_1e6 uses an absolute tie tolerance of 0.000001. forced_loss assigns zero outside necessary switches. Dividing it by switch gives conditional_loss. For R, erase_magic measures how often the new optimum retains magic and the reused record loses it. The eta columns give the fractions of Z and ZZ faults for the two gate types.

## Licences

Author-generated data are covered by [CC BY 4.0](DATA_LICENSE.md). Custom analysis code is covered by the root [MIT licence](LICENSE). The third-party RoM Handbook subset remains under its included upstream MIT licence.

## MQ02 count decoding

In the before and after blocks, settings 0 to 5 correspond to 0, 1, 00, 01, 10 and 11. In the early and late passes, each group of 15 settings measures T along three axes, F along three axes and Bell in nine product bases. The groups apply I, Z, X and Y. Bits are ordered target then reference. In the comparisons table B uses the Bell diagonal and Bdirect uses the full matrix. The fitted model endpoints are pred and high. The outer bounds pred_lo and pred_hi include sampling uncertainty. R uses physical projection and rawR uses empirical frequencies.

In robustness.json each pass and the pooled result have separate 95% simultaneous coverage under the stated sampling model. The Bell-only calculation uses the 36 product bases per pass. The teleportation bound characterizes an ideal protocol with the measured two-qubit resources. No teleportation circuit was run. The general channel bounds assume normalized Choi states of the process acting on the direct inputs. The common-channel check compares predictions with independent T and F data. Its arrays use operations I, Z, X, Y and axes X, Y, Z. The pooled intervals separate in six of the 24 components. The discrepancy allowance uses both probes and gives a lower limit of one for direct T storage. The direct measurement separately resolves magic.
