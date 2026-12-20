# Calibration and circuit data

The [data release](https://github.com/XiaohanEating/entropic-bounds/releases/tag/data-v1) accompanies *Entropic bounds on the preservation of entanglement and quantum magic*. The checksums of the five large files are in [DATA.sha256](DATA.sha256).

## IBM Quantum calibration observations

CharlesCNorton and phanerozoic, [Qiskit Calibration Drift](https://huggingface.co/datasets/phanerozoic/qiskit-calibration-drift/tree/24e364d68772755ee3619b3a0cecbc4f6d8ceec1), [collection code](https://github.com/CharlesCNorton/qiskit-calibration-drift). The original train-00000-of-00001.parquet has SHA-256 7d1006baaaa4dda2ca1d29a487bafcfef18a6f31ba57fb049a5d98c69a736dd3. The calibration fields are redistributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This is a derived selection of fields, with no endorsement implied.

The file calibrations.parquet preserves all 39,960,868 rows and ten columns from that snapshot. These are backend, property_family, property, qubit_a, qubit_b, value, unit, is_failure_ceiling, observed_time and calibrated_time. We omit environmental and solar fields, including the separately licensed sunspot column. The two timestamps are UTC. Rows include property families other than gate errors because the latest observation of any property defines each monthly cutoff. SX and CZ records provide gate infidelities. The first and final months are partial. The data were collected by the upstream project. The circuit results derived from them are simulations.

| Backend | Observed during 2026 (UTC) | Records | SX or CZ rows | 3-qubit paths | 4-qubit chains | 4-qubit stars | Matched path transitions |
|---|---|---:|---:|---:|---:|---:|---:|
| ibm_fez | 31 Jan to 18 Dec | 13,609,014 | 1,189,264 | 2,779 | 3,402 | 523 | 2,532 |
| ibm_kingston | 31 Jan to 18 Dec | 12,724,338 | 724,970 | 2,683 | 3,259 | 517 | 2,409 |
| ibm_marrakesh | 31 Jan to 15 Dec | 13,246,081 | 1,194,183 | 2,708 | 3,327 | 506 | 2,461 |
| ibm_torino | 31 Jan to 1 Apr | 381,435 | 275,821 | 801 | 998 | 153 | 593 |

Layout counts refer to eligible layout-months. Transitions match the same device and physical path across adjacent calendar months.

## Four-qubit simulations

The path_depol, path_phase, star_depol and star_phase ZIP files each contain 192 NumPy arrays in NPZ containers, one per circuit configuration. Extract the archives into the repository root to use the saved arrays instead of recomputing them. Each file holds the G, B and R outputs for every layout-month and record, the grouped summaries, the forecast errors, predictions and an independent propagation check. The path and star labels denote four-site chains and stars. The depol and phase labels denote local depolarization and phase faults.

## LogicalQubit measurements

MQ02 is a 24-qubit linear chain. The [official Quantum Cloud page](https://en.logicalqubit.com/product-yunpingtai.html) describes the service. The [LQCloud 0.6.2 release](https://pypi.org/project/lqcloud/0.6.2/) documents MQ02. The measured sample consists of 132 completed tasks. Qubit 19 was the target and qubit 20 the reference. The two 60-setting passes contain 3,072 shots per setting per pass. Before and after the passes, six computational-basis checks each used 1,024 shots. The total is 380,928. Programmed Pauli labels and measured counts support offline regrouping without another hardware run.
