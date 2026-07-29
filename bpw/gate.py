"""Direct target verification and the non-compensatory BPW quality gate."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .evidence import COMPONENTS


@dataclass(frozen=True)
class GateResult:
    passed: bool
    witness_counts: tuple[int, ...]
    observed_components: tuple[bool, ...]


def evaluate_quality_gate(
    direct_component_truth: np.ndarray,
    *,
    required_witnesses: int = 2,
) -> GateResult:
    """Require independent direct witnesses for every serving component."""
    truth = np.asarray(direct_component_truth)
    if truth.ndim != 2 or truth.shape[1] != len(COMPONENTS):
        raise ValueError("truth must be workload x component")
    if truth.dtype.kind != "b":
        raise ValueError("direct component truth must be boolean")
    if required_witnesses < 1:
        raise ValueError("required_witnesses must be positive")
    counts = truth.sum(axis=0)
    observed = counts >= required_witnesses
    return GateResult(
        passed=bool(observed.all()),
        witness_counts=tuple(int(value) for value in counts),
        observed_components=tuple(bool(value) for value in observed),
    )


def earliest_quality_prefix(
    frozen_order: list[int] | tuple[int, ...],
    direct_component_truth: np.ndarray,
    *,
    required_witnesses: int = 2,
) -> int | None:
    """Return the smallest executed prefix that passes the quality gate."""
    truth = np.asarray(direct_component_truth)
    order = tuple(int(index) for index in frozen_order)
    if len(set(order)) != len(order):
        raise ValueError("frozen order contains duplicate workloads")
    if any(index < 0 or index >= len(truth) for index in order):
        raise ValueError("frozen order contains an invalid workload index")
    for length in range(1, len(order) + 1):
        result = evaluate_quality_gate(
            truth[np.asarray(order[:length])],
            required_witnesses=required_witnesses,
        )
        if result.passed:
            return length
    return None
