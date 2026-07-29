"""Small self-contained checks for the public BPW code."""

import numpy as np

from bpw import earliest_quality_prefix, evaluate_quality_gate, order_workloads


def test_safe_tail_order_is_deterministic() -> None:
    lower = np.array(
        [[0.01, 0.01], [0.90, 0.90], [0.80, 0.10], [0.85, 0.10]]
    )
    upper = lower.copy()
    upper[2, 1] = 0.90
    proposed = np.array(
        [[False, False], [True, True], [True, False], [True, False]]
    )
    arguments = (
        lower,
        upper,
        np.ones_like(lower),
        np.zeros(4),
        np.ones(4),
        proposed,
    )
    first, trace = order_workloads(
        *arguments,
        anchor=0,
        prefix_shock_cap=0.45,
        certificate_threshold=0.75,
    )
    second, _ = order_workloads(
        *arguments,
        anchor=0,
        prefix_shock_cap=0.45,
        certificate_threshold=0.75,
    )
    assert first == second == [0, 1, 3, 2]
    assert trace[1]["prefix_safety_eligibility"] == "state-aware-safe-tail"


def test_quality_gate_is_non_compensatory() -> None:
    truth = np.array(
        [
            [True, True, False, False],
            [True, False, True, True],
            [False, True, True, False],
            [False, False, False, True],
        ]
    )
    assert not evaluate_quality_gate(truth[:3]).passed
    assert evaluate_quality_gate(truth).passed
    assert earliest_quality_prefix([0, 1, 2, 3], truth) == 4
