"""Event-level queue evaluation & fast patient-level (`subject_id`) cluster bootstrap.

Implements the unified event-level metrics in `docs/OPTIMIZATION_SPEC.md` §3.1:
- ``event_coverage``       : fraction of distinct mortality events ``S^+`` with at least one
                             triggered action ``a_{s,h} >= 1`` inside their positive 12h window ``P_s``
- ``lead_time_median_h``   : median lead time ``deathtime_s - min{t_{s,h} | h in P_s, a_{s,h} >= 1}``
                             (plus Q25, Q75, IQR, mean)
- ``event_nnr``            : total alerts ``sum 1{a_{s,h} >= 1}`` / captured distinct events
- ``alerts_per_1k``        : actual alerts per 1,000 stay-hours (plus ``reviews_per_1k`` and
                             ``escalations_per_1k`` for D2-Dual)
- ``duplicate_alert_rate`` : fraction of alerts occurring on stays already alerted earlier
- ``bootstrap_event_metrics`` & ``paired_bootstrap_event_delta``:
  1,000-replicate ``subject_id`` cluster bootstrap aggregated at subject level (< 0.5s).

Pure algorithm module (L3 `domain/`): NumPy only, no DB, no UI.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from domain.decision.review_queue import (
    ACTION_ESCALATE,
    ACTION_REVIEW,
    QueueSimulationResult,
)

__all__ = [
    "SubjectEventStats",
    "bootstrap_event_metrics",
    "evaluate_event_queue",
    "paired_bootstrap_event_delta",
]


def _extract_actions(actions_or_result: np.ndarray | QueueSimulationResult) -> np.ndarray:
    if isinstance(actions_or_result, QueueSimulationResult):
        return np.asarray(actions_or_result.actions, dtype=np.int8).reshape(-1)
    return np.asarray(actions_or_result, dtype=np.int8).reshape(-1)


@dataclass(frozen=True)
class SubjectEventStats:
    """Subject-level sufficient statistics enabling sub-0.5s 1,000x cluster bootstrap."""

    n_subjects: int
    unique_subjects: np.ndarray
    n_rows: int
    n_stays: int
    subj_rows: np.ndarray
    subj_alerts: np.ndarray
    subj_reviews: np.ndarray
    subj_escalations: np.ndarray
    subj_alerted_stays: np.ndarray
    subj_events: np.ndarray
    subj_captured: np.ndarray
    # Sorted captured-event lead times and their owning subject index (empty if lead_time_hours is None)
    cap_lead_sorted: np.ndarray
    cap_lead_subj_idx: np.ndarray
    has_lead_time: bool


def _aggregate_subject_stats(
    stay_ids: np.ndarray,
    subject_ids: np.ndarray,
    hour_index: np.ndarray,
    y_death: np.ndarray,
    actions: np.ndarray,
    *,
    lead_time_hours: np.ndarray | None = None,
) -> SubjectEventStats:
    stays = np.asarray(stay_ids).reshape(-1)
    subjs = np.asarray(subject_ids).reshape(-1)
    hours = np.asarray(hour_index, dtype=np.float64).reshape(-1)
    y = np.asarray(y_death, dtype=np.float64).reshape(-1)
    act = _extract_actions(actions)

    n = int(stays.size)
    if n == 0:
        raise ValueError("Input arrays must not be empty")
    if not (subjs.size == hours.size == y.size == act.size == n):
        raise ValueError("Input arrays have mismatched lengths")
    if not np.all(np.isin(y, (0.0, 1.0))):
        raise ValueError("y_death must contain only 0/1 values")
    if not np.all(np.isin(act, (0, 1, 2))):
        raise ValueError("actions must contain only 0/1/2 values")

    lt: np.ndarray | None = None
    if lead_time_hours is not None:
        lt = np.asarray(lead_time_hours, dtype=np.float64).reshape(-1)
        if lt.size != n:
            raise ValueError(f"lead_time_hours length mismatch: {lt.size} vs {n}")

    uniq_subjs, subj_inv = np.unique(subjs, return_inverse=True)
    n_subjs = int(uniq_subjs.size)

    uniq_stays, first_stay_pos, stay_inv = np.unique(
        stays, return_index=True, return_inverse=True
    )
    n_stays = int(uniq_stays.size)
    stay_to_subj = subj_inv[first_stay_pos]

    # Row-level alert counts aggregated by subject
    is_alert = act >= 1
    is_review = act == ACTION_REVIEW
    is_escalate = act == ACTION_ESCALATE

    subj_rows = np.bincount(subj_inv, minlength=n_subjs).astype(np.float64)
    subj_alerts = np.bincount(subj_inv, weights=is_alert, minlength=n_subjs)
    subj_reviews = np.bincount(subj_inv, weights=is_review, minlength=n_subjs)
    subj_escalations = np.bincount(subj_inv, weights=is_escalate, minlength=n_subjs)

    # Stay-level alerted indicator -> aggregate by subject
    stay_any_alert = np.zeros(n_stays, dtype=bool)
    if np.any(is_alert):
        stay_any_alert[stay_inv[is_alert]] = True
    subj_alerted_stays = np.bincount(
        stay_to_subj, weights=stay_any_alert, minlength=n_subjs
    )

    # Positive-event indicators (stay has >= 1 row with y_death == 1)
    pos_mask = y == 1.0
    stay_is_event = np.zeros(n_stays, dtype=bool)
    if np.any(pos_mask):
        stay_is_event[stay_inv[pos_mask]] = True
    subj_events = np.bincount(stay_to_subj, weights=stay_is_event, minlength=n_subjs)

    # Captured-event indicators: stay has >= 1 row with (y_death == 1) & (actions >= 1)
    cap_row_mask = pos_mask & is_alert
    stay_captured = np.zeros(n_stays, dtype=bool)
    cap_lead_sorted = np.empty(0, dtype=np.float64)
    cap_lead_subj_idx = np.empty(0, dtype=np.int64)

    if np.any(cap_row_mask):
        cap_rows = np.flatnonzero(cap_row_mask)
        cap_stays = stay_inv[cap_rows]
        stay_captured[cap_stays] = True

        if lt is not None:
            # Earliest positive alerted hour per captured stay (min hour_index inside P_s)
            cap_hours = hours[cap_rows]
            # Lexicographic sort: stay ascending, hour_index ascending
            order = np.lexsort((cap_hours, cap_stays))
            sorted_stays = cap_stays[order]
            sorted_rows = cap_rows[order]
            first_mask = np.empty(sorted_stays.size, dtype=bool)
            first_mask[0] = True
            if sorted_stays.size > 1:
                first_mask[1:] = sorted_stays[1:] != sorted_stays[:-1]
            first_rows = sorted_rows[first_mask]
            first_stays = sorted_stays[first_mask]
            first_leads = lt[first_rows]
            valid = np.isfinite(first_leads)
            first_leads = first_leads[valid]
            first_subjs = stay_to_subj[first_stays[valid]]

            lead_order = np.argsort(first_leads, kind="mergesort")
            cap_lead_sorted = first_leads[lead_order]
            cap_lead_subj_idx = first_subjs[lead_order].astype(np.int64, copy=False)

    subj_captured = np.bincount(stay_to_subj, weights=stay_captured, minlength=n_subjs)

    return SubjectEventStats(
        n_subjects=n_subjs,
        unique_subjects=uniq_subjs,
        n_rows=n,
        n_stays=n_stays,
        subj_rows=subj_rows,
        subj_alerts=subj_alerts,
        subj_reviews=subj_reviews,
        subj_escalations=subj_escalations,
        subj_alerted_stays=subj_alerted_stays,
        subj_events=subj_events,
        subj_captured=subj_captured,
        cap_lead_sorted=cap_lead_sorted,
        cap_lead_subj_idx=cap_lead_subj_idx,
        has_lead_time=lt is not None,
    )


def _weighted_median_sorted(values: np.ndarray, weights: np.ndarray) -> float:
    """Exact unweighted-equivalent median for sorted values with integer multiplicities."""
    total = int(weights.sum())
    if total <= 0 or values.size == 0:
        return float("nan")
    cs = np.cumsum(weights)
    lo = int(np.searchsorted(cs, (total - 1) // 2, side="right"))
    hi = int(np.searchsorted(cs, total // 2, side="right"))
    return 0.5 * (float(values[lo]) + float(values[hi]))


def _metrics_from_stats(stats: SubjectEventStats, w: np.ndarray | None = None) -> dict[str, float]:
    if w is None:
        tot_rows = float(stats.subj_rows.sum())
        tot_alerts = float(stats.subj_alerts.sum())
        tot_reviews = float(stats.subj_reviews.sum())
        tot_escalations = float(stats.subj_escalations.sum())
        tot_alerted_stays = float(stats.subj_alerted_stays.sum())
        tot_events = float(stats.subj_events.sum())
        tot_captured = float(stats.subj_captured.sum())
        lead_med = (
            float(np.median(stats.cap_lead_sorted))
            if (stats.has_lead_time and stats.cap_lead_sorted.size > 0)
            else float("nan")
        )
    else:
        wf = w.astype(np.float64, copy=False)
        tot_rows = float(np.dot(wf, stats.subj_rows))
        tot_alerts = float(np.dot(wf, stats.subj_alerts))
        tot_reviews = float(np.dot(wf, stats.subj_reviews))
        tot_escalations = float(np.dot(wf, stats.subj_escalations))
        tot_alerted_stays = float(np.dot(wf, stats.subj_alerted_stays))
        tot_events = float(np.dot(wf, stats.subj_events))
        tot_captured = float(np.dot(wf, stats.subj_captured))
        if stats.has_lead_time and stats.cap_lead_sorted.size > 0:
            lead_w = w[stats.cap_lead_subj_idx]
            lead_med = _weighted_median_sorted(stats.cap_lead_sorted, lead_w)
        else:
            lead_med = float("nan")

    scale = 1000.0 / tot_rows if tot_rows > 0 else float("nan")
    cov = tot_captured / tot_events if tot_events > 0 else float("nan")
    nnr = tot_alerts / tot_captured if tot_captured > 0 else float("inf")
    dup_rate = (tot_alerts - tot_alerted_stays) / tot_alerts if tot_alerts > 0 else 0.0

    return {
        "event_coverage": float(cov),
        "event_nnr": float(nnr),
        "alerts_per_1k": float(tot_alerts * scale),
        "reviews_per_1k": float(tot_reviews * scale),
        "escalations_per_1k": float(tot_escalations * scale),
        "duplicate_alert_rate": float(dup_rate),
        "lead_time_median_h": float(lead_med),
    }


def evaluate_event_queue(
    stay_ids: np.ndarray,
    subject_ids: np.ndarray,
    hour_index: np.ndarray,
    y_death: np.ndarray,
    actions: np.ndarray | QueueSimulationResult,
    *,
    lead_time_hours: np.ndarray | None = None,
) -> dict[str, Any]:
    """Evaluate event-level coverage, lead time, Event-NNR, and alert/review/escalation loads."""
    stats = _aggregate_subject_stats(
        stay_ids, subject_ids, hour_index, y_death, _extract_actions(actions),
        lead_time_hours=lead_time_hours,
    )
    m = _metrics_from_stats(stats, w=None)
    n_events = int(round(float(stats.subj_events.sum())))
    n_captured = int(round(float(stats.subj_captured.sum())))
    n_alerts = int(round(float(stats.subj_alerts.sum())))
    n_reviews = int(round(float(stats.subj_reviews.sum())))
    n_escalations = int(round(float(stats.subj_escalations.sum())))
    n_alerted_stays = int(round(float(stats.subj_alerted_stays.sum())))

    lead_median: float | None = None
    lead_q25: float | None = None
    lead_q75: float | None = None
    lead_iqr: float | None = None
    lead_mean: float | None = None
    if stats.has_lead_time and stats.cap_lead_sorted.size > 0:
        lead_median = float(np.median(stats.cap_lead_sorted))
        lead_q25 = float(np.percentile(stats.cap_lead_sorted, 25.0))
        lead_q75 = float(np.percentile(stats.cap_lead_sorted, 75.0))
        lead_iqr = float(lead_q75 - lead_q25)
        lead_mean = float(np.mean(stats.cap_lead_sorted))

    return {
        "n_rows": stats.n_rows,
        "n_stays": stats.n_stays,
        "n_subjects": stats.n_subjects,
        "n_events": n_events,
        "n_captured_events": n_captured,
        "n_missed_events": n_events - n_captured,
        "event_coverage": m["event_coverage"],
        "n_alerts": n_alerts,
        "n_reviews": n_reviews,
        "n_escalations": n_escalations,
        "n_alerted_stays": n_alerted_stays,
        "n_duplicate_alerts": n_alerts - n_alerted_stays,
        "duplicate_alert_rate": m["duplicate_alert_rate"],
        "event_nnr": m["event_nnr"],
        "alerts_per_1k": m["alerts_per_1k"],
        "reviews_per_1k": m["reviews_per_1k"],
        "escalations_per_1k": m["escalations_per_1k"],
        "lead_time_median_h": lead_median,
        "lead_time_q25_h": lead_q25,
        "lead_time_q75_h": lead_q75,
        "lead_time_iqr_h": lead_iqr,
        "lead_time_mean_h": lead_mean,
    }


def _summarize_boot_draws(
    draws: np.ndarray, point_est: float, *, include_p: bool = False
) -> dict[str, Any]:
    finite = draws[np.isfinite(draws)]
    if finite.size == 0:
        out: dict[str, Any] = {
            "point": float(point_est) if np.isfinite(point_est) else None,
            "mean": None,
            "lo": None,
            "hi": None,
            "se": None,
            "n_boot": 0,
            "unit": "subject_id",
        }
        if include_p:
            out["p_two_sided"] = None
        return out

    out = {
        "point": float(point_est) if np.isfinite(point_est) else None,
        "mean": float(np.mean(finite)),
        "lo": float(np.percentile(finite, 2.5)),
        "hi": float(np.percentile(finite, 97.5)),
        "se": float(np.std(finite, ddof=1)) if finite.size > 1 else 0.0,
        "n_boot": int(finite.size),
        "unit": "subject_id",
    }
    if include_p:
        pval = min(1.0, 2.0 * min(float(np.mean(finite <= 0.0)), float(np.mean(finite >= 0.0))))
        pval = max(pval, 1.0 / float(finite.size + 1))
        out["p_two_sided"] = float(pval)
    return out


def bootstrap_event_metrics(
    stay_ids: np.ndarray,
    subject_ids: np.ndarray,
    hour_index: np.ndarray,
    y_death: np.ndarray,
    actions: np.ndarray | QueueSimulationResult,
    *,
    lead_time_hours: np.ndarray | None = None,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, dict[str, Any]]:
    """Compute patient-level (`subject_id`) cluster bootstrap 95% CIs for event queue metrics."""
    if int(n_boot) < 1:
        raise ValueError("n_boot must be >= 1")
    stats = _aggregate_subject_stats(
        stay_ids, subject_ids, hour_index, y_death, _extract_actions(actions),
        lead_time_hours=lead_time_hours,
    )
    point = _metrics_from_stats(stats, w=None)
    keys = [
        "event_coverage",
        "event_nnr",
        "alerts_per_1k",
        "reviews_per_1k",
        "escalations_per_1k",
        "duplicate_alert_rate",
    ]
    if stats.has_lead_time:
        keys.append("lead_time_median_h")

    n_b = int(n_boot)
    n_subj = stats.n_subjects
    rng = np.random.default_rng(int(seed))

    # Vectorized matrix multiply for all additive subject-level statistics
    mat = np.column_stack([
        stats.subj_rows,
        stats.subj_alerts,
        stats.subj_reviews,
        stats.subj_escalations,
        stats.subj_alerted_stays,
        stats.subj_events,
        stats.subj_captured,
    ])  # (n_subj, 7)

    acc = {k: np.empty(n_b, dtype=np.float64) for k in keys}
    has_leads = stats.has_lead_time and stats.cap_lead_sorted.size > 0
    chunk = min(n_b, 250)
    for start in range(0, n_b, chunk):
        end = min(n_b, start + chunk)
        m_c = end - start
        W = np.empty((m_c, n_subj), dtype=np.int64)
        for i in range(m_c):
            draws = rng.integers(0, n_subj, size=n_subj)
            W[i] = np.bincount(draws, minlength=n_subj)

        totals = W.astype(np.float64) @ mat  # (m_c, 7)
        tot_rows = totals[:, 0]
        tot_alerts = totals[:, 1]
        tot_reviews = totals[:, 2]
        tot_escalations = totals[:, 3]
        tot_alerted_stays = totals[:, 4]
        tot_events = totals[:, 5]
        tot_captured = totals[:, 6]

        scale = np.divide(1000.0, tot_rows, out=np.full(m_c, np.nan), where=tot_rows > 0)
        acc["event_coverage"][start:end] = np.divide(
            tot_captured, tot_events, out=np.full(m_c, np.nan), where=tot_events > 0
        )
        acc["event_nnr"][start:end] = np.divide(
            tot_alerts, tot_captured, out=np.full(m_c, np.inf), where=tot_captured > 0
        )
        acc["alerts_per_1k"][start:end] = tot_alerts * scale
        acc["reviews_per_1k"][start:end] = tot_reviews * scale
        acc["escalations_per_1k"][start:end] = tot_escalations * scale
        acc["duplicate_alert_rate"][start:end] = np.divide(
            tot_alerts - tot_alerted_stays, tot_alerts, out=np.zeros(m_c), where=tot_alerts > 0
        )

        if stats.has_lead_time:
            if has_leads:
                for i in range(m_c):
                    acc["lead_time_median_h"][start + i] = _weighted_median_sorted(
                        stats.cap_lead_sorted, W[i, stats.cap_lead_subj_idx]
                    )
            else:
                acc["lead_time_median_h"][start:end] = np.nan

    return {k: _summarize_boot_draws(acc[k], point[k], include_p=False) for k in keys}


def paired_bootstrap_event_delta(
    res_a: np.ndarray | QueueSimulationResult,
    res_b: np.ndarray | QueueSimulationResult,
    stay_ids: np.ndarray,
    subject_ids: np.ndarray,
    hour_index: np.ndarray,
    y_death: np.ndarray,
    *,
    lead_time_hours: np.ndarray | None = None,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, dict[str, Any]]:
    """Paired ``subject_id`` cluster bootstrap difference ``metric(A) - metric(B)``."""
    if int(n_boot) < 1:
        raise ValueError("n_boot must be >= 1")
    stats_a = _aggregate_subject_stats(
        stay_ids, subject_ids, hour_index, y_death, _extract_actions(res_a),
        lead_time_hours=lead_time_hours,
    )
    stats_b = _aggregate_subject_stats(
        stay_ids, subject_ids, hour_index, y_death, _extract_actions(res_b),
        lead_time_hours=lead_time_hours,
    )
    point_a = _metrics_from_stats(stats_a, w=None)
    point_b = _metrics_from_stats(stats_b, w=None)

    keys = [
        "event_coverage",
        "event_nnr",
        "alerts_per_1k",
        "reviews_per_1k",
        "escalations_per_1k",
        "duplicate_alert_rate",
    ]
    if stats_a.has_lead_time:
        keys.append("lead_time_median_h")

    n_b = int(n_boot)
    n_subj = stats_a.n_subjects
    rng = np.random.default_rng(int(seed))

    def _pack(st: SubjectEventStats) -> np.ndarray:
        return np.column_stack([
            st.subj_rows,
            st.subj_alerts,
            st.subj_reviews,
            st.subj_escalations,
            st.subj_alerted_stays,
            st.subj_events,
            st.subj_captured,
        ])

    mat_a = _pack(stats_a)
    mat_b = _pack(stats_b)
    acc = {k: np.empty(n_b, dtype=np.float64) for k in keys}
    has_leads_a = stats_a.has_lead_time and stats_a.cap_lead_sorted.size > 0
    has_leads_b = stats_b.has_lead_time and stats_b.cap_lead_sorted.size > 0

    def _batch_metrics(tot: np.ndarray) -> dict[str, np.ndarray]:
        rows, alerts, revs, escs, astays, evs, cap = [tot[:, j] for j in range(7)]
        m_c = rows.size
        scale = np.divide(1000.0, rows, out=np.full(m_c, np.nan), where=rows > 0)
        return {
            "event_coverage": np.divide(cap, evs, out=np.full(m_c, np.nan), where=evs > 0),
            "event_nnr": np.divide(alerts, cap, out=np.full(m_c, np.inf), where=cap > 0),
            "alerts_per_1k": alerts * scale,
            "reviews_per_1k": revs * scale,
            "escalations_per_1k": escs * scale,
            "duplicate_alert_rate": np.divide(alerts - astays, alerts, out=np.zeros(m_c), where=alerts > 0),
        }

    chunk = min(n_b, 250)
    for start in range(0, n_b, chunk):
        end = min(n_b, start + chunk)
        m_c = end - start
        W = np.empty((m_c, n_subj), dtype=np.int64)
        for i in range(m_c):
            draws = rng.integers(0, n_subj, size=n_subj)
            W[i] = np.bincount(draws, minlength=n_subj)

        wf = W.astype(np.float64)
        ma = _batch_metrics(wf @ mat_a)
        mb = _batch_metrics(wf @ mat_b)
        for k in keys:
            if k == "lead_time_median_h":
                continue
            acc[k][start:end] = ma[k] - mb[k]

        if stats_a.has_lead_time:
            if has_leads_a and has_leads_b:
                for i in range(m_c):
                    la = _weighted_median_sorted(stats_a.cap_lead_sorted, W[i, stats_a.cap_lead_subj_idx])
                    lb = _weighted_median_sorted(stats_b.cap_lead_sorted, W[i, stats_b.cap_lead_subj_idx])
                    acc["lead_time_median_h"][start + i] = la - lb
            else:
                acc["lead_time_median_h"][start:end] = np.nan

    return {
        k: _summarize_boot_draws(acc[k], point_a[k] - point_b[k], include_p=True)
        for k in keys
    }
