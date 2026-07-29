"""Frozen, response-blind BPW workload ordering.

The implementation has no historical version imports.  It consolidates the
current certified-core and state-aware persistence-tail policy into one file.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BPWWeights:
    complement: float = 0.25
    conservative_margin: float = 0.15
    hard_negative: float = 0.25
    persistence_gain: float = 1.0
    denominator_shock: float = 1.0
    lookahead_discount: float = 0.25
    cost_exponent: float = 0.5

    def validate(self) -> None:
        values = tuple(self.__dict__.values())
        if not all(np.isfinite(value) and value >= 0 for value in values):
            raise ValueError("all BPW weights must be finite and nonnegative")
        if self.lookahead_discount > 1:
            raise ValueError("lookahead_discount must be in [0, 1]")


def _recall_floor(tp_lower: np.ndarray, fn_upper: np.ndarray) -> np.ndarray:
    denominator = tp_lower + fn_upper
    return np.divide(
        tp_lower,
        denominator,
        out=np.zeros_like(tp_lower, dtype=float),
        where=denominator > 0,
    )


def _validate_inputs(
    lower: np.ndarray,
    upper: np.ndarray,
    margin: np.ndarray,
    risk: np.ndarray,
    cost: np.ndarray,
    proposed: np.ndarray,
    anchor: int,
    prefix_shock_cap: float,
    certificate_threshold: float,
) -> None:
    if lower.ndim != 2 or lower.shape[1] < 1:
        raise ValueError("probability arrays must be candidate x component")
    count = len(lower)
    if (
        upper.shape != lower.shape
        or margin.shape != lower.shape
        or proposed.shape != lower.shape
        or proposed.dtype.kind != "b"
        or risk.shape != (count,)
        or cost.shape != (count,)
        or not 0 <= anchor < count
    ):
        raise ValueError("selector inputs are not aligned")
    if (
        not np.isfinite(lower).all()
        or not np.isfinite(upper).all()
        or np.any((lower < 0) | (lower > 1))
        or np.any((upper < 0) | (upper > 1))
        or np.any(lower > upper)
        or not np.isfinite(margin).all()
        or not np.isfinite(risk).all()
        or np.any((risk < 0) | (risk > 1))
        or not np.isfinite(cost).all()
        or np.any(cost <= 0)
        or not np.isfinite(prefix_shock_cap)
        or not 0 <= prefix_shock_cap <= 1
        or not np.isfinite(certificate_threshold)
        or not 0 <= certificate_threshold <= 1
    ):
        raise ValueError("selector inputs contain invalid values")


def order_workloads(
    probability_lcb: np.ndarray,
    probability_ucb: np.ndarray,
    configuration_min_margin: np.ndarray,
    hard_negative_risk: np.ndarray,
    costs: np.ndarray,
    proposal_positive: np.ndarray,
    *,
    anchor: int,
    prefix_shock_cap: float,
    certificate_threshold: float,
    weights: BPWWeights = BPWWeights(),
) -> tuple[list[int], list[dict[str, object]]]:
    """Construct BPW's frozen workload order.

    The early prefix closes every source-certified component deficit.  The
    remaining tail prioritizes prefix safety, persistence, coverage, and cost.
    No target response is accepted by this function.
    """
    weights.validate()
    lower = np.asarray(probability_lcb, dtype=float)
    upper = np.asarray(probability_ucb, dtype=float)
    margin = np.asarray(configuration_min_margin, dtype=float)
    risk = np.asarray(hard_negative_risk, dtype=float)
    cost = np.asarray(costs, dtype=float)
    proposed = np.asarray(proposal_positive)
    _validate_inputs(
        lower,
        upper,
        margin,
        risk,
        cost,
        proposed,
        anchor,
        prefix_shock_cap,
        certificate_threshold,
    )
    count, dimensions = lower.shape
    certified = proposed & (lower >= certificate_threshold)
    if not certified.any(axis=0).all():
        missing = np.flatnonzero(~certified.any(axis=0)).tolist()
        raise ValueError(f"source-certified diagnostic core is incomplete: {missing}")

    normalized_cost = np.power(
        cost / float(np.median(cost)), weights.cost_exponent
    )
    shock = np.max(np.where(proposed, 0.0, upper), axis=1)
    selected = [anchor]
    certified_coverage = certified[anchor].copy()
    coverage = lower[anchor].copy()
    tp_lower = lower[anchor] * proposed[anchor]
    fn_upper = upper[anchor] * ~proposed[anchor]
    trace: list[dict[str, object]] = []

    def score_item(
        item: int,
        state_coverage: np.ndarray,
        state_tp: np.ndarray,
        state_fn: np.ndarray,
    ) -> tuple[float, dict[str, object], tuple[np.ndarray, np.ndarray, np.ndarray]]:
        current_recall = _recall_floor(state_tp, state_fn)
        next_coverage = np.maximum(state_coverage, lower[item])
        next_tp = state_tp + lower[item] * proposed[item]
        next_fn = state_fn + upper[item] * ~proposed[item]
        next_recall = _recall_floor(next_tp, next_fn)
        discovery = float(next_coverage.min() - state_coverage.min())
        complement = float(
            np.minimum(1.0 - state_coverage, lower[item]).sum() / dimensions
        )
        conservative = float(
            np.minimum(lower[item], np.clip(margin[item], 0.0, 1.0)).min()
        )
        persistence = float(next_recall.min() - current_recall.min())
        denominator_shock = float(
            np.maximum(current_recall - next_recall, 0.0).max()
        )
        raw = (
            discovery
            + weights.complement * complement
            + weights.conservative_margin * conservative
            + weights.persistence_gain * persistence
            - weights.denominator_shock * denominator_shock
            - weights.hard_negative * risk[item]
        )
        score = float(raw / normalized_cost[item])
        detail: dict[str, object] = {
            "immediate_score": score,
            "worst_deficit_reduction": discovery,
            "complementary_gain": complement,
            "configuration_min_margin": conservative,
            "persistence_gain": persistence,
            "denominator_shock": denominator_shock,
            "hard_negative_risk": float(risk[item]),
            "missed_positive_shock": float(shock[item]),
            "prefix_shock_cap": float(prefix_shock_cap),
            "recall_floor_before": current_recall.tolist(),
            "recall_floor_after": next_recall.tolist(),
            "coverage_before": state_coverage.tolist(),
            "coverage_after": next_coverage.tolist(),
            "cost_penalty": float(normalized_cost[item]),
        }
        return score, detail, (next_coverage, next_tp, next_fn)

    # Phase 1: weakest-deficit-first certified core.
    while not certified_coverage.all():
        remaining = [item for item in range(count) if item not in selected]
        adds_missing = [
            item
            for item in remaining
            if np.any(certified[item] & ~certified_coverage)
        ]
        safe_progress = [
            item for item in adds_missing if shock[item] <= prefix_shock_cap
        ]
        if safe_progress:
            eligible = safe_progress
            eligibility = "certified-safe-progress"
        elif adds_missing:
            eligible = adds_missing
            eligibility = "certified-shock-cap-fallback"
        else:  # Completeness was checked above.
            raise RuntimeError("source-certified core cannot make progress")
        scored = []
        for item in eligible:
            score, detail, state = score_item(
                item, coverage, tp_lower, fn_upper
            )
            scored.append((score, item, detail, state))
        _, item, detail, state = max(
            scored, key=lambda row: (round(row[0], 15), -row[1])
        )
        certified_after = certified_coverage | certified[item]
        detail.update(
            {
                "step": len(selected) + 1,
                "selected_index": item,
                "rollout_score": float(detail["immediate_score"]),
                "prefix_safety_eligibility": eligibility,
                "core_complete_before": False,
                "core_complete_after": bool(certified_after.all()),
                "eligible_count": len(eligible),
                "core_mask": "source-certified",
                "certificate_threshold": float(certificate_threshold),
            }
        )
        trace.append(detail)
        selected.append(item)
        certified_coverage = certified_after
        coverage, tp_lower, fn_upper = state

    # Phase 2: state-aware persistence tail.
    while len(selected) < count:
        remaining = [item for item in range(count) if item not in selected]
        safe = [item for item in remaining if shock[item] <= prefix_shock_cap]
        pool = safe if safe else remaining
        minimum_shock = min(float(shock[item]) for item in pool)
        eligible = [
            item
            for item in pool
            if np.isclose(shock[item], minimum_shock, atol=1e-12, rtol=0.0)
        ]
        eligibility = (
            "state-aware-safe-tail" if safe else "state-aware-shock-cap-fallback"
        )
        scored = []
        for item in eligible:
            score, detail, state = score_item(item, coverage, tp_lower, fn_upper)
            future_items = [other for other in eligible if other != item]
            future = (
                max(score_item(other, *state)[0] for other in future_items)
                if future_items and weights.lookahead_discount > 0
                else 0.0
            )
            rollout = score + weights.lookahead_discount * future
            scored.append((rollout, score, item, detail, state))
        rollout, _, item, detail, state = max(
            scored,
            key=lambda row: (round(row[0], 15), round(row[1], 15), -row[2]),
        )
        detail.update(
            {
                "step": len(selected) + 1,
                "selected_index": item,
                "rollout_score": float(rollout),
                "prefix_safety_eligibility": eligibility,
                "core_complete_before": True,
                "core_complete_after": True,
                "eligible_count": len(eligible),
                "tail_minimum_missed_positive_shock": minimum_shock,
                "core_mask": "source-certified",
                "certificate_threshold": float(certificate_threshold),
            }
        )
        trace.append(detail)
        selected.append(item)
        coverage, tp_lower, fn_upper = state
    return selected, trace
