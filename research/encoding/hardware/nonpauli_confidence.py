"""Propagate simultaneous sampling limits through the MQ02 non-Pauli correction."""

from __future__ import annotations

import json
from typing import Callable

import numpy as np

from measure import DEST, chernoff, decode, load, summarize
from probes import VEC, bell_stats, binomial, plans


TAIL = 0.05 / (2 * 132)
INPUT_T = np.array([1.0, 1.0, 0.0]) / np.sqrt(2.0)
BELL_TO_TRANSFER = np.array([1.0, -1.0, 1.0])


def excess(a, dimension):
    """Sharp minimum excess for equal nonzero Bloch components and Bell peak a."""
    fidelity = (2 * np.sqrt(a) - 1) ** 2
    return np.maximum(0., np.sqrt(dimension) * (2 * fidelity - 1) - 1)


def channel_lower(g, b, dimension):
    """G and B refer to Bell-diagonal statistics of normalized Choi states."""
    weight = 4 * g - 1 - 2 * b
    if not (0 <= b <= weight + 1e-12 and weight <= 1 + 1e-12):
        raise ValueError("unphysical Bell summaries")
    if weight <= 0:
        return 1.
    return float(1 + weight * excess((1 + b / weight) / 2, dimension))


def bell_only(counts, n, interval):
    """Use only the 36 two-qubit settings. The two flag weights are fixed by design."""
    bell = counts.copy()
    bell[:, :, :6] = 0
    _, diag, qlo, qhi, _ = bell_stats(bell, n, interval)
    m = plans("T")["entropy"]
    w = m.sum(1)
    al = np.maximum(w / 4, (m @ qlo[0]).max(1))
    ah = np.minimum(w, (m @ qhi[0]).max(1))
    if np.any(al > ah) or al[0] <= .25 or ah[1] >= .25:
        raise ValueError("expected separate majority and no-majority flags")
    peak = (m @ diag[0]).max(1)
    g, b = peak.sum(), 2 * peak[0] - w[0]
    # On this box B increases with the identity peak and 4G-1-2B
    # increases with the other peak. The worst corner is (al[0], ah[1]).
    g0, b0 = al[0] + ah[1], 2 * al[0] - w[0]
    return {
        "bell_diagonal_G_B_fit": [g, b],
        "outer_box_worst_G_B": [g0, b0],
        "conditional_peak_lower": (al / w).tolist(),
        "teleportation_T_lower": float(1 + max(0, 1 + (2 + np.sqrt(2))*b0 - 4*g0)),
        "ideal_choi_assumption": {
            label: {
                "aggregate_fit": channel_lower(g, b, d),
                "aggregate_lower": channel_lower(g0, b0, d),
                "resolved_lower": float(1 + w @ excess(al / w, d)),
            } for label, d in (("T", 2), ("F", 3))
        },
    }


def transfer_check(counts, n, interval):
    """Test a necessary condition for ideal preparation and a common process."""
    a = counts[0, :, 6:].reshape(4, 3, 3, 2, 2)
    marginal = a[..., 0, :].sum(-1)
    parity = a[..., 0, 0] + a[..., 1, 1]
    ml, mh = interval(marginal, n, TAIL)
    cl, ch = interval(parity, n, TAIL)
    # Repeated marginals in different reference bases estimate the same mean.
    u_lo, u_hi = ml.max(2), mh.min(2)
    if (u_lo > u_hi).any():
        raise ValueError("disjoint marginal intervals")
    result = {}
    for j, (probe, vec) in enumerate(VEC.items()):
        r = vec * BELL_TO_TRANSFER
        low = u_lo + np.minimum(cl*r, ch*r).sum(2)
        high = u_hi + np.maximum(cl*r, ch*r).sum(2)
        dl, dh = interval(counts[0, :, 3*j:3*j+3, 0], n, TAIL)
        gap = np.maximum(0, np.maximum(low-dh, dl-high))
        result[probe] = {
            "bell_prediction": np.stack([low, high], axis=2).tolist(),
            "direct": np.stack([dl, dh], axis=2).tolist(),
            "separation": gap.tolist(),
            "disjoint_components": int((gap > 0).sum()),
        }
    return result


def discrepancy_upper(
    counts: np.ndarray,
    shots: int,
    interval: Callable[[np.ndarray, int, float], tuple[np.ndarray, np.ndarray]],
) -> tuple[float, list[dict[str, object]]]:
    """Bound the flagged trace distance using simultaneous sign intervals.

    The direct T-probe Bloch coordinates and the Bell XX, YY and ZZ
    correlations determine the Pauli-twirled output coordinates. All interval
    endpoints use the same familywise error allocation as the manuscript.
    """
    if counts.shape != (1, 4, 15, 4):
        raise ValueError(f"unexpected decoded count shape {counts.shape}")

    t_positive = counts[0, :, 0:3, 0]
    t_low, t_high = interval(t_positive, shots, TAIL)

    bell_positive = (
        counts[0, :, [6, 10, 14], 0]
        + counts[0, :, [6, 10, 14], 3]
    ).T
    bell_low, bell_high = interval(bell_positive, shots, TAIL)

    weights = plans("T")["entropy"]
    t_point = 2.0 * t_positive / shots - 1.0
    bell_point = 2.0 * bell_positive / shots - 1.0
    branches: list[dict[str, object]] = []
    total_upper = 0.0
    for branch_index, branch_weights in enumerate(weights):
        difference_low = np.empty(3, dtype=float)
        difference_high = np.empty(3, dtype=float)
        for axis in range(3):
            direct_coefficient = branch_weights
            model_coefficient = (
                -branch_weights * INPUT_T[axis] * BELL_TO_TRANSFER[axis]
            )
            difference_low[axis] = np.sum(
                direct_coefficient * t_low[:, axis]
                + np.minimum(
                    model_coefficient * bell_low[:, axis],
                    model_coefficient * bell_high[:, axis],
                )
            )
            difference_high[axis] = np.sum(
                direct_coefficient * t_high[:, axis]
                + np.maximum(
                    model_coefficient * bell_low[:, axis],
                    model_coefficient * bell_high[:, axis],
                )
            )

        component_abs_max = np.maximum(
            np.abs(difference_low), np.abs(difference_high)
        )
        branch_upper = float(np.linalg.norm(component_abs_max))
        point_difference = np.sum(
            branch_weights[:, None]
            * (t_point - bell_point * (INPUT_T * BELL_TO_TRANSFER)[None, :]),
            axis=0,
        )
        point_distance = float(np.linalg.norm(point_difference))
        if point_distance > branch_upper + 1e-12:
            raise AssertionError("the confidence box does not contain its point estimate")
        total_upper += branch_upper
        branches.append(
            {
                "index": branch_index,
                "weights_I_Z_X_Y": branch_weights.tolist(),
                "difference_interval_by_bloch_axis": [
                    [float(lo), float(hi)]
                    for lo, hi in zip(difference_low, difference_high, strict=True)
                ],
                "unprojected_point_trace_distance": point_distance,
                "trace_distance_upper": branch_upper,
            }
        )
    return total_upper, branches


def analyse() -> dict[str, object]:
    blocks, _ = decode(load("counts.json"))
    results: dict[str, object] = {}
    for name in ("early", "late", "pooled"):
        if name == "pooled":
            counts = blocks["early"] + blocks["late"]
            shots = 6144
            interval = chernoff
        else:
            counts = blocks[name]
            shots = 3072
            interval = binomial

        pauli_result = summarize(counts, shots, interval)["T"]["entropy"]
        delta_upper, branches = discrepancy_upper(counts, shots, interval)
        pauli_lower = float(pauli_result["pred_lo"])
        allowance = float(np.sqrt(3.0) * delta_upper)
        robust_lower = max(1.0, pauli_lower - allowance)
        results[name] = {
            "simultaneous_confidence": 0.95,
            "tail_probability_per_sign": TAIL,
            "sign_count_in_union_bound": 132,
            "shots_per_setting": shots,
            "pauli_twirled_entropy_lower": pauli_lower,
            "flagged_trace_distance_upper": delta_upper,
            "robustness_allowance_upper": allowance,
            "nonpauli_robustness_lower": robust_lower,
            "strict_magic_certified": robust_lower > 1.0,
            "branches": branches,
            "bell_only": bell_only(counts, shots, interval),
            "common_channel_check_IZXY_by_XYZ": transfer_check(counts, shots, interval),
        }
        np.testing.assert_allclose(results[name]["bell_only"]["teleportation_T_lower"],
                                   pauli_lower, atol=1e-13, rtol=0)
    return results


def main() -> None:
    result = analyse()
    output = DEST / "robustness.json"
    output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    for name, values in result.items():
        print(
            name,
            f"Pauli lower={values['pauli_twirled_entropy_lower']:.6f}",
            f"delta upper={values['flagged_trace_distance_upper']:.6f}",
            f"robust lower={values['nonpauli_robustness_lower']:.6f}",
        )


if __name__ == "__main__":
    main()
