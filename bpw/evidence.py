"""Source-side evidence construction for BPW.

All calibration is fitted on source history.  Target responses are accepted
only by the evaluation path and never feed the frozen proposal order.
"""

from __future__ import annotations

import numpy as np


COMPONENTS = ("scheduler", "prefill", "decode", "kv_cache")


def empirical_cdf(reference: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Transform values with an empirical CDF fitted only on reference."""
    reference = np.asarray(reference, dtype=float).reshape(-1)
    values = np.asarray(values, dtype=float)
    if not len(reference) or not np.isfinite(reference).all():
        raise ValueError("reference must be a non-empty finite array")
    if not np.isfinite(values).all():
        raise ValueError("values must be finite")
    ordered = np.sort(reference)
    return np.searchsorted(ordered, values, side="right") / len(ordered)


def raw_workload_pressures(
    concurrency: np.ndarray,
    input_length: np.ndarray,
    output_length: np.ndarray,
    prefix_reuse: np.ndarray,
) -> np.ndarray:
    """Build scheduler, prefill, decode, and KV-cache pressure coordinates."""
    concurrency = np.asarray(concurrency, dtype=float)
    input_length = np.asarray(input_length, dtype=float)
    output_length = np.asarray(output_length, dtype=float)
    prefix_reuse = np.asarray(prefix_reuse, dtype=float)
    if not (
        concurrency.shape
        == input_length.shape
        == output_length.shape
        == prefix_reuse.shape
    ) or concurrency.ndim != 1:
        raise ValueError("workload attributes must be aligned one-dimensional arrays")
    if (
        not np.isfinite(concurrency).all()
        or not np.isfinite(input_length).all()
        or not np.isfinite(output_length).all()
        or not np.isfinite(prefix_reuse).all()
        or (concurrency <= 0).any()
        or (input_length < 0).any()
        or (output_length < 0).any()
        or ((prefix_reuse < 0) | (prefix_reuse > 1)).any()
    ):
        raise ValueError("invalid workload pressure attributes")
    effective_tokens = (input_length + output_length) * concurrency * (
        1.0 - 0.75 * prefix_reuse
    )
    return np.column_stack(
        [
            np.log1p(concurrency),
            np.log1p(input_length),
            np.log1p(output_length),
            np.log1p(effective_tokens),
        ]
    )


def normalize_workload_pressures(
    raw_pressures: np.ndarray, reference_pressures: np.ndarray
) -> np.ndarray:
    """Apply min-max scaling fitted exclusively on the source reference."""
    raw = np.asarray(raw_pressures, dtype=float)
    reference = np.asarray(reference_pressures, dtype=float)
    if (
        raw.ndim != 2
        or reference.ndim != 2
        or raw.shape[1] != len(COMPONENTS)
        or reference.shape[1] != len(COMPONENTS)
        or not len(reference)
        or not np.isfinite(raw).all()
        or not np.isfinite(reference).all()
    ):
        raise ValueError("pressures must be finite workload-by-component matrices")
    lower = reference.min(axis=0)
    span = np.ptp(reference, axis=0)
    return np.divide(raw - lower, span, out=np.zeros_like(raw), where=span > 0)


def neutral_anchor(pressures: np.ndarray) -> int:
    """Select the response-blind workload with minimum maximum pressure."""
    pressures = np.asarray(pressures, dtype=float)
    if (
        pressures.ndim != 2
        or pressures.shape[1] != len(COMPONENTS)
        or not len(pressures)
        or not np.isfinite(pressures).all()
    ):
        raise ValueError("pressures must be a non-empty four-component matrix")
    order = np.lexsort(
        (np.arange(len(pressures)), pressures.sum(axis=1), pressures.max(axis=1))
    )
    return int(order[0])


def source_calibrated_uplift(
    source_values: np.ndarray,
    anchor_index: int,
    evaluation_values: np.ndarray | None = None,
    evaluation_anchor_index: int | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Compute anchor-relative ECDF uplift without target-response leakage.

    Inputs are environment x workload x configuration x component arrays.
    """
    source = np.asarray(source_values, dtype=float)
    if source.ndim != 4 or source.shape[-1] != len(COMPONENTS):
        raise ValueError("source values must be environment x workload x config x component")
    if not 0 <= anchor_index < source.shape[1] or not np.isfinite(source).all():
        raise ValueError("source values or anchor are invalid")
    evaluation = None
    if evaluation_values is not None:
        evaluation = np.asarray(evaluation_values, dtype=float)
        if (
            evaluation.ndim != 4
            or evaluation.shape[2:] != source.shape[2:]
            or not np.isfinite(evaluation).all()
        ):
            raise ValueError("evaluation values must align with source")
        if evaluation_anchor_index is None:
            evaluation_anchor_index = anchor_index
        if not 0 <= evaluation_anchor_index < evaluation.shape[1]:
            raise ValueError("evaluation anchor is invalid")
    elif evaluation_anchor_index is not None:
        raise ValueError("evaluation anchor requires evaluation values")

    source_rank = np.empty_like(source, dtype=float)
    evaluation_rank = None if evaluation is None else np.empty_like(evaluation)
    for configuration in range(source.shape[2]):
        for component in range(source.shape[3]):
            reference = source[:, :, configuration, component].reshape(-1)
            source_rank[:, :, configuration, component] = empirical_cdf(
                reference, source[:, :, configuration, component]
            )
            if evaluation is not None and evaluation_rank is not None:
                evaluation_rank[:, :, configuration, component] = empirical_cdf(
                    reference, evaluation[:, :, configuration, component]
                )
    source_score = source_rank.max(axis=2)
    source_uplift = source_score - source_score[:, anchor_index : anchor_index + 1]
    if evaluation_rank is None:
        return source_uplift, None
    assert evaluation_anchor_index is not None
    evaluation_score = evaluation_rank.max(axis=2)
    evaluation_uplift = evaluation_score - evaluation_score[
        :, evaluation_anchor_index : evaluation_anchor_index + 1
    ]
    return source_uplift, evaluation_uplift


def robust_component_strength(
    selectivity: np.ndarray,
    source_uplift: np.ndarray,
    pressure_threshold: float = 0.3,
    uplift_threshold: float = 0.5,
) -> np.ndarray:
    """Combine static pressure selectivity and worst-source measured uplift."""
    selectivity = np.asarray(selectivity, dtype=float)
    uplift = np.asarray(source_uplift, dtype=float)
    if (
        selectivity.ndim != 2
        or selectivity.shape[1] != len(COMPONENTS)
        or uplift.ndim != 3
        or uplift.shape[1:] != selectivity.shape
        or not np.isfinite(selectivity).all()
        or not np.isfinite(uplift).all()
        or pressure_threshold <= 0
        or uplift_threshold <= 0
    ):
        raise ValueError("certificate inputs or thresholds are invalid")
    static_ratio = selectivity / pressure_threshold
    dynamic_ratio = np.maximum(uplift, 0.0) / uplift_threshold
    return np.minimum(static_ratio[None, :, :], dynamic_ratio).min(axis=0)
