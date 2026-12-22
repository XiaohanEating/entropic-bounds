# Entropic bounds on the preservation of entanglement and quantum magic

This repository accompanies the study of classical error records in a quantum memory. It contains the calculations, circuit settings, anonymized MQ02 measurements, calibration-driven simulations and statistical analyses. The analysis runs offline.

## Licences

Author-generated research data are released under [CC BY 4.0](DATA_LICENSE.md). Custom code is under the root [MIT licence](LICENSE). Upstream calibration data and bundled third-party software keep their original licence terms.

## Citation

For the author-generated calibration and simulation data, cite [data release v1](https://github.com/XiaohanEating/entropic-bounds/releases/tag/data-v1) as Yu, X., Zhao, B., Qi, X., Wang, W., Gao, Y., Luan, T., Chen, Z., An, K. and Shan, Z. (2026), *Calibration and simulation data for Entropic bounds on the preservation of entanglement and quantum magic*, data-v1. The authors’ data are licensed under CC BY 4.0.

For the analysis software and offline verification, cite [reproducibility release v2](https://github.com/XiaohanEating/entropic-bounds/releases/tag/reproducibility-v2). Custom code is licensed under MIT. The repository’s [CITATION.cff](CITATION.cff) provides the software citation metadata. These GitHub releases have versioned URLs and SHA-256 manifests. No DOI has been minted for either release.

## Get the files

* [Experiment package](https://github.com/XiaohanEating/entropic-bounds/releases/tag/reproducibility-v2) contains this repository as experiments.zip, including a file manifest. Extract it to a new directory or clone this repository.
* [Large datasets](https://github.com/XiaohanEating/entropic-bounds/releases/tag/data-v1) contain calibrations.parquet, three-qubit.zip, path_depol.zip, path_phase.zip, star_depol.zip and star_phase.zip. Download these six files to a separate directory for the calibration reconstruction and the individual simulated circuits.
* [Data provenance, coverage and licensing](DATA.md) describes the inputs, units and weighting. [Processor coverage](research/encoding/evidence/devices.csv) records the exact UTC observation windows and matched path counts. MQ02 used qubits 19 and 20. The IBM calibrations parameterize simulations.

## Reproduce the main results

Run the commands from the root of a fresh working copy. Use Python 3.12 with the [pinned analysis dependencies](research/bounds/requirements.txt). The checks were run with Python 3.12.15. The LQCloud library handles circuit formats offline. The scripts do not need a provider account.

~~~sh
python -m pip install -r research/bounds/requirements.txt
python -B research/encoding/verification/replay.py
~~~

The replay verifies SHA256.json, enumerates one-bit encodings, reconstructs both MQ02 passes, checks Bell predictions against direct tomography, computes paired confidence limits, verifies the matched-month decisions, checks certification in the four-qubit study and runs the offline tests. Without the large archives it recalculates the necessary four-qubit outputs from the saved layouts. Use a fresh copy to repeat a manifest check because the analyses write derived tables. Byte comparisons can depend on the numeric libraries and line endings.

To rederive monthly gate states and layouts from all 39,960,868 observations, place the six data files in a directory called data and run the following in a fresh copy. The optional extraction step populates the simulation directories before replay.

~~~sh
python -B verify_data.py data --extract
python -B research/encoding/verification/replay.py
~~~

## Experiment index

| Question | Computation | Results |
|---|---|---|
| Which joint resource values are attainable? | [Polytope and linear programs](research/bounds/theory/geometry.py) | [Geometry](research/bounds/evidence/geometry.json) |
| What can a binary encoder preserve? | [Enumeration](research/encoding/theory/check.py) and [independent audit](research/encoding/theory/independent_audit.py) | [Partitions](research/encoding/evidence/audit/partitions.csv) |
| What does a Bell test certify? | [Circuit simulation](research/bounds/simulation) and [independent checks](research/encoding/simulation/verify.py) | [Width and forecast estimates](research/bounds/evidence/results.json) and [certification](research/encoding/evidence/verification.json) |
| How does the error bias affect one-bit choices? | [Seven partitions](research/encoding/simulation/scan.py) | [Fourteen noise laws](research/encoding/evidence/scan.json) |
| Does a previous optimum still work? | [Study design](research/encoding/monthly-protocol.md), [matching](research/encoding/simulation/monthly.py) and [checks](research/encoding/simulation/check_monthly.py) | [Results](research/encoding/evidence/monthly/summary.csv), [matched indices](research/encoding/evidence/monthly/pairs.csv) and [per-month values](research/encoding/evidence/monthly/device_months.csv) |
| What does the processor show? | [Settings](research/encoding/evidence/probes/settings.json), [layout](research/encoding/evidence/device/selection.json), [measurement code](research/encoding/hardware) | [Counts](research/encoding/evidence/mq02/counts.json), [estimates](research/encoding/evidence/mq02/comparisons.csv) and [paired limits](research/encoding/evidence/mq02/shared.csv) |
| Can the Bell probe represent the storage channel? | [General channel bounds and probe consistency](research/encoding/hardware/nonpauli_confidence.py) | [Bell-only predictions, direct comparisons and discrepancy bounds](research/encoding/evidence/mq02/robustness.json) |
| How often do simulated measurements resolve the contrasts? | [Sampling](research/encoding/hardware/probes.py) and [power](research/encoding/hardware/power.py) | [Trials](research/encoding/evidence/probes) |

The monthly arrays contain masks indexed by configuration, objective and path-month. Bits 0 through 6 correspond to the rows of MASK in scan.py, starting with the least significant bit. The losses array uses the matched transition index in pairs.csv. Its source and target indices start at zero in [paths.csv](research/pilot/evidence/paths.csv). The cube array contains device and target-month means for each configuration, objective and statistic. The keys, cells and configs arrays identify these dimensions.

## Recompute the simulations

~~~sh
python -B research/encoding/simulation/scan.py
python -B research/encoding/simulation/monthly.py
python -B research/encoding/simulation/check_monthly.py
python -B research/encoding/hardware/probes.py
python -B research/encoding/hardware/power.py
~~~

The scan and monthly scripts reuse their per-law arrays after checking the input hashes. To recalculate the full monthly study from gate errors, run monthly.py in a separate working copy with the monthly output directory renamed, then run check_monthly.py. The latter independently checks both endpoint laws even when the arrays are present.

The earlier [pilot](research/pilot) and [entropy](research/entropy) analyses and the four-qubit generation scripts preserve original input and runtime locks. Their historical locks refer to the original upstream file or the original generation environment. The current checks use the ten released calibration fields, the saved layouts and the per-circuit outputs. Keep the historical locks intact in the reference copy.

The bundled [RoM Handbook subset](baseline/RoM-handbook-main) supplies the small stabilizer matrices and solver routine under its [MIT license](baseline/RoM-handbook-main/LICENSE). The study uses the [upstream implementation](https://github.com/quantum-programming/RoM-handbook) for independent comparisons.
