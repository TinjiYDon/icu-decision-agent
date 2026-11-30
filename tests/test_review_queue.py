"""Unit tests for state-dependent dynamic review queue (D0/D1/D2/D2-Dual) & event metrics."""

from __future__ import annotations

import numpy as np
import pytest

from domain.decision.event_metrics import (
    bootstrap_event_metrics,
    evaluate_event_queue,
    paired_bootstrap_event_delta,
)
from domain.decision.review_queue import (
    ACTION_ESCALATE,
    ACTION_RELEASE,
    ACTION_REVIEW,
    REASON_FIRST_ALERT,
    REASON_NONE,
    REASON_RISK_JUMP,
    REASON_SILENCE_EXPIRED,
    QueuePolicyConfig,
    calibrate_threshold_for_budget,
    marginal_utility,
    simulate_review_queue,
)


def _mini_5_stay_cohort() -> dict[str, np.ndarray]:
    """Hand-computable 5-stay, 5-hour (25-row) cohort covering all queue mechanisms.

    Stay 1 (subject 10, dies at h=10.0, y=1 for h=1..5):
        probs = [0.60, 0.62, 0.61, 0.60, 0.63]  (persistently high, no jump > 0.15)
        -> Tests D0 repeat-alerting vs D1 silence deduplication & silence expiration!
    Stay 2 (subject 20, dies at h=8.0, y=1 for h=1..5):
        probs = [0.45, 0.50, 0.72, 0.70, 0.90]
        -> First alert at h=1 (0.45), jump +0.27 > 0.15 at h=3 (breaks silence in D2!),
           and escalates (>= 0.80) at h=5!
    Stay 3 (subject 30, dies at h=6.0, y=1 for h=1..5):
        probs = [0.10, 0.15, 0.35, 0.42, 0.50]
        -> Late-rising event: only caught at h=4 (tau=0.40) -> lead time = 6.0 - 4.0 = 2.0h!
    Stay 4 (subject 40, survivor, y=0 for h=1..5):
        probs = [0.50, 0.52, 0.51, 0.49, 0.48]
        -> Persistently false-positive survivor occupying D0 slots across all 5 hours.
    Stay 5 (subject 40, survivor, y=0 for h=1..5; shares subject_id 40 with Stay 4!):
        probs = [0.05, 0.08, 0.10, 0.12, 0.09]
        -> Always below threshold; also tests multi-stay-per-subject clustering.
    """
    stay_defs = [
        (1, 10, 10.0, [1, 1, 1, 1, 1], [0.60, 0.62, 0.61, 0.60, 0.63]),
        (2, 20, 8.0, [1, 1, 1, 1, 1], [0.45, 0.50, 0.72, 0.70, 0.90]),
        (3, 30, 6.0, [1, 1, 1, 1, 1], [0.10, 0.15, 0.35, 0.42, 0.50]),
        (4, 40, np.nan, [0, 0, 0, 0, 0], [0.50, 0.52, 0.51, 0.49, 0.48]),
        (5, 40, np.nan, [0, 0, 0, 0, 0], [0.05, 0.08, 0.10, 0.12, 0.09]),
    ]
    stay_ids, subject_ids, hours, y_death, probs, lead_h = [], [], [], [], [], []
    for sid, subj, death_h, ys, ps in stay_defs:
        for h_idx, (yv, pv) in enumerate(zip(ys, ps), start=1):
            stay_ids.append(sid)
            subject_ids.append(subj)
            hours.append(h_idx)
            y_death.append(yv)
            probs.append(pv)
            lead_h.append(death_h - float(h_idx) if np.isfinite(death_h) else np.nan)
    return {
        "stay_id": np.asarray(stay_ids, dtype=np.int64),
        "subject_id": np.asarray(subject_ids, dtype=np.int64),
        "hour_index": np.asarray(hours, dtype=np.int32),
        "y_death": np.asarray(y_death, dtype=np.int32),
        "probs": np.asarray(probs, dtype=np.float64),
        "lead_time_hours": np.asarray(lead_h, dtype=np.float64),
    }


def _stay_actions(data: dict[str, np.ndarray], res_actions: np.ndarray, sid: int) -> list[int]:
    mask = data["stay_id"] == sid
    order = np.argsort(data["hour_index"][mask])
    return res_actions[mask][order].tolist()


def _stay_reasons(data: dict[str, np.ndarray], res_reasons: np.ndarray, sid: int) -> list[int]:
    mask = data["stay_id"] == sid
    order = np.argsort(data["hour_index"][mask])
    return res_reasons[mask][order].tolist()


# ── 1. Exact hour-by-hour assertions on 5-stay mini cohort ──────────────────


def test_mini_cohort_d0_d1_d2_exact_hour_by_hour():
    data = _mini_5_stay_cohort()
    # Shuffle row order to verify simulator is completely invariant to input row order
    rng = np.random.default_rng(7)
    perm = rng.permutation(len(data["stay_id"]))
    shuf = {k: v[perm] for k, v in data.items()}

    # --- D0: static threshold tau=0.40 ---
    cfg_d0 = QueuePolicyConfig(mode="D0", tau=0.40)
    res_d0 = simulate_review_queue(shuf["stay_id"], shuf["hour_index"], shuf["probs"], cfg_d0)
    assert _stay_actions(shuf, res_d0.actions, 1) == [1, 1, 1, 1, 1]  # 5 alerts
    assert _stay_actions(shuf, res_d0.actions, 2) == [1, 1, 1, 1, 1]  # 5 alerts
    assert _stay_actions(shuf, res_d0.actions, 3) == [0, 0, 0, 1, 1]  # 2 alerts
    assert _stay_actions(shuf, res_d0.actions, 4) == [1, 1, 1, 1, 1]  # 5 alerts
    assert _stay_actions(shuf, res_d0.actions, 5) == [0, 0, 0, 0, 0]  # 0 alerts
    assert res_d0.n_alerts == 17
    assert res_d0.suppressed_mask.sum() == 0

    m_d0 = evaluate_event_queue(
        shuf["stay_id"], shuf["subject_id"], shuf["hour_index"], shuf["y_death"],
        res_d0, lead_time_hours=shuf["lead_time_hours"],
    )
    # Captured stays: 1 (h=1 -> lead 9h), 2 (h=1 -> lead 7h), 3 (h=4 -> lead 2h)
    assert m_d0["n_events"] == 3
    assert m_d0["n_captured_events"] == 3
    assert m_d0["n_missed_events"] == 0
    assert m_d0["event_coverage"] == pytest.approx(1.0)
    assert m_d0["event_nnr"] == pytest.approx(17.0 / 3.0)
    assert m_d0["n_alerted_stays"] == 4
    assert m_d0["n_duplicate_alerts"] == 13
    assert m_d0["duplicate_alert_rate"] == pytest.approx(13.0 / 17.0)
    assert m_d0["lead_time_median_h"] == pytest.approx(7.0)
    assert m_d0["lead_time_mean_h"] == pytest.approx((9.0 + 7.0 + 2.0) / 3.0)
    assert m_d0["lead_time_iqr_h"] == pytest.approx(np.percentile([2.0, 7.0, 9.0], 75) - np.percentile([2.0, 7.0, 9.0], 25))

    # --- D1: silence_hours=2.0 (silences h+1, h+2; expires at h+3), tau=0.40 ---
    cfg_d1 = QueuePolicyConfig(mode="D1", tau=0.40, silence_hours=2.0, jump_delta=float("inf"))
    res_d1 = simulate_review_queue(shuf["stay_id"], shuf["hour_index"], shuf["probs"], cfg_d1)
    assert _stay_actions(shuf, res_d1.actions, 1) == [1, 0, 0, 1, 0]  # alerts at h=1, h=4
    assert _stay_reasons(shuf, res_d1.reasons, 1) == [REASON_FIRST_ALERT, 0, 0, REASON_SILENCE_EXPIRED, 0]
    assert _stay_actions(shuf, res_d1.actions, 2) == [1, 0, 0, 1, 0]  # jump at h=3 ignored by D1
    assert _stay_actions(shuf, res_d1.actions, 3) == [0, 0, 0, 1, 0]  # h=4 alerts, h=5 silenced
    assert _stay_actions(shuf, res_d1.actions, 4) == [1, 0, 0, 1, 0]  # h=1, h=4
    assert _stay_actions(shuf, res_d1.actions, 5) == [0, 0, 0, 0, 0]
    assert res_d1.n_alerts == 7
    assert int(res_d1.suppressed_mask.sum()) == 10  # 17 - 7 suppressed

    m_d1 = evaluate_event_queue(
        shuf["stay_id"], shuf["subject_id"], shuf["hour_index"], shuf["y_death"],
        res_d1, lead_time_hours=shuf["lead_time_hours"],
    )
    assert m_d1["event_coverage"] == pytest.approx(1.0)
    assert m_d1["event_nnr"] == pytest.approx(7.0 / 3.0)  # drastically lower than D0's 17/3!
    assert m_d1["duplicate_alert_rate"] == pytest.approx(3.0 / 7.0)

    # --- D2: silence_hours=2.0, jump_delta=0.15, tau=0.40 ---
    cfg_d2 = QueuePolicyConfig(mode="D2", tau=0.40, silence_hours=2.0, jump_delta=0.15)
    res_d2 = simulate_review_queue(shuf["stay_id"], shuf["hour_index"], shuf["probs"], cfg_d2)
    # Stay 1: no jump > 0.15 -> identical to D1 ([1, 0, 0, 1, 0])
    assert _stay_actions(shuf, res_d2.actions, 1) == [1, 0, 0, 1, 0]
    # Stay 2: h=1 (0.45) first -> h=2 (0.50, +0.05<=0.15) silenced ->
    #         h=3 (0.72, +0.27>0.15) RISK JUMP! resets last_h=3, last_p=0.72 ->
    #         h=4 (0.70) silenced -> h=5 (0.90, +0.18>0.15) RISK JUMP!
    assert _stay_actions(shuf, res_d2.actions, 2) == [1, 0, 1, 0, 1]
    assert _stay_reasons(shuf, res_d2.reasons, 2) == [
        REASON_FIRST_ALERT, REASON_NONE, REASON_RISK_JUMP, REASON_NONE, REASON_RISK_JUMP
    ]
    assert _stay_actions(shuf, res_d2.actions, 3) == [0, 0, 0, 1, 0]
    assert _stay_actions(shuf, res_d2.actions, 4) == [1, 0, 0, 1, 0]
    assert _stay_actions(shuf, res_d2.actions, 5) == [0, 0, 0, 0, 0]
    assert res_d2.n_alerts == 8


def test_mini_cohort_d2_dual_three_zone_separation():
    data = _mini_5_stay_cohort()
    cfg_dual = QueuePolicyConfig(
        mode="D2-Dual", tau=0.40, tau_high=0.70, silence_hours=2.0, jump_delta=0.15
    )
    res = simulate_review_queue(data["stay_id"], data["hour_index"], data["probs"], cfg_dual)

    # Stay 2: h=1 (0.45 -> review=1), h=3 (0.72 -> escalate=2 via risk jump), h=5 (0.90 -> escalate=2 via risk jump)
    assert _stay_actions(data, res.actions, 2) == [
        ACTION_REVIEW, ACTION_RELEASE, ACTION_ESCALATE, ACTION_RELEASE, ACTION_ESCALATE
    ]
    # Stay 1: h=1 (0.60 -> review=1), h=4 (0.60 -> review=1)
    assert _stay_actions(data, res.actions, 1) == [
        ACTION_REVIEW, ACTION_RELEASE, ACTION_RELEASE, ACTION_REVIEW, ACTION_RELEASE
    ]
    assert res.n_reviews == 6
    assert res.n_escalations == 2
    assert res.n_alerts == 8
    assert res.reviews_per_1k + res.escalations_per_1k == pytest.approx(res.alerts_per_1k)

    # Stay-level masks: stay 2 was BOTH reviewed (h=1) and escalated (h=3,5)
    idx_stay2 = int(np.flatnonzero(res.unique_stay_ids == 2)[0])
    idx_stay1 = int(np.flatnonzero(res.unique_stay_ids == 1)[0])
    idx_stay5 = int(np.flatnonzero(res.unique_stay_ids == 5)[0])
    assert bool(res.stay_reviewed[idx_stay2]) is True
    assert bool(res.stay_escalated[idx_stay2]) is True
    assert bool(res.stay_alerted[idx_stay2]) is True
    assert bool(res.stay_reviewed[idx_stay1]) is True
    assert bool(res.stay_escalated[idx_stay1]) is False
    assert bool(res.stay_alerted[idx_stay5]) is False

    m = evaluate_event_queue(
        data["stay_id"], data["subject_id"], data["hour_index"], data["y_death"],
        res, lead_time_hours=data["lead_time_hours"],
    )
    assert m["n_reviews"] == 6
    assert m["n_escalations"] == 2
    assert m["reviews_per_1k"] == pytest.approx(6.0 / 25.0 * 1000.0)
    assert m["escalations_per_1k"] == pytest.approx(2.0 / 25.0 * 1000.0)


def test_d1_releases_budget_for_new_patient_under_same_budget():
    """Demonstrate core clinical gain: under tight budget (4 alerts), D1 covers more events than D0."""
    data = _mini_5_stay_cohort()
    # At 4 alerts out of 25 rows -> 160 alerts/1k:
    # Stay 1 has 5 rows >= 0.60; Stay 2 has 0.90, 0.72, 0.70; Stay 4 has 0.52..0.48; Stay 3 has 0.50, 0.42
    # Under D0 with tau=0.61: Stay 1 (h=2,5 -> 2), Stay 2 (h=3,4,5 -> 3) -> 5 alerts covering 2 events (Stay 3 missed!)
    res_d0 = simulate_review_queue(
        data["stay_id"], data["hour_index"], data["probs"], QueuePolicyConfig(mode="D0", tau=0.61)
    )
    m_d0 = evaluate_event_queue(
        data["stay_id"], data["subject_id"], data["hour_index"], data["y_death"], res_d0
    )
    # Under D1 (silence=inf) with tau=0.45: Stay 1 (h=1), Stay 2 (h=1), Stay 3 (h=5, 0.50), Stay 4 (h=1) -> 4 alerts covering ALL 3 events!
    res_d1 = simulate_review_queue(
        data["stay_id"], data["hour_index"], data["probs"],
        QueuePolicyConfig(mode="D1", tau=0.45, silence_hours=float("inf")),
    )
    m_d1 = evaluate_event_queue(
        data["stay_id"], data["subject_id"], data["hour_index"], data["y_death"], res_d1
    )
    assert res_d1.n_alerts < res_d0.n_alerts
    assert m_d1["event_coverage"] > m_d0["event_coverage"]
    assert m_d1["duplicate_alert_rate"] == pytest.approx(0.0)


# ── 2. Marginal utility exact formula verification ───────────────────────────


def test_marginal_utility_formula_branches():
    p = np.array([0.40, 0.45, 0.70, 0.30, 0.80])
    alerted = np.array([False, True, True, True, True])
    tsa = np.array([np.nan, 2.0, 2.0, 5.0, 5.0])
    last_p = np.array([np.nan, 0.40, 0.40, 0.50, 0.40])

    u = marginal_utility(p, alerted, tsa, last_p, silence_hours=4.0, jump_delta=0.15, rho=0.6)
    expected = np.array([
        0.40,                          # first discovery -> p
        0.0,                           # tsa=2<=4, dp=0.05<=0.15 -> silenced
        0.6 * (0.70 - 0.40) + 0.0,     # tsa=2<=4, dp=0.30>0.15 -> jump only
        0.6 * 0.0 + 0.4 * 0.30,        # tsa=5>4, dp=-0.20<=0 -> expired term only
        0.6 * (0.80 - 0.40) + 0.4 * 0.80,  # tsa=5>4, dp=0.40>0 -> both terms
    ])
    assert np.allclose(u, expected, atol=1e-12)


# ── 3. Budget calibrator accuracy (< 1 alert / 1k stay-hours on dev) ─────────


@pytest.mark.parametrize(
    "template",
    [
        QueuePolicyConfig(mode="D0", tau=0.5),
        QueuePolicyConfig(mode="D1", tau=0.5, silence_hours=4.0, jump_delta=float("inf")),
        QueuePolicyConfig(mode="D2", tau=0.5, silence_hours=4.0, jump_delta=0.10),
        QueuePolicyConfig(mode="D2-Dual", tau=0.2, tau_high=0.6, silence_hours=4.0, jump_delta=0.10),
    ],
)
@pytest.mark.parametrize("target_b", [20.0, 50.0, 100.0])
def test_budget_calibrator_accuracy_under_1_per_1k(template: QueuePolicyConfig, target_b: float):
    rng = np.random.default_rng(123)
    n_stays = 1500
    n_hours = 12
    n = n_stays * n_hours
    stay_ids = np.repeat(np.arange(n_stays, dtype=np.int64), n_hours)
    hours = np.tile(np.arange(1, n_hours + 1, dtype=np.int32), n_stays)
    # Realistic skewed probabilities with stay-level persistence + temporal drift
    base = rng.beta(0.4, 8.0, size=n_stays)
    noise = rng.normal(0.0, 0.05, size=(n_stays, n_hours))
    probs = np.clip(base[:, None] + noise, 1e-5, 1.0 - 1e-5).reshape(-1)
    y = (rng.random(n) < probs * 0.3).astype(np.int32)

    cfg, info = calibrate_threshold_for_budget(
        stay_ids, hours, probs, template, target_b, dev_y=y
    )
    assert info["abs_budget_error"] < 1.0, (
        f"Mode={template.mode} B={target_b}: actual={info['actual_alerts_per_1k']}, err={info['abs_budget_error']}"
    )
    # Re-running with frozen calibrated config reproduces identical alerts_per_1k
    res_check = simulate_review_queue(stay_ids, hours, probs, cfg)
    assert res_check.alerts_per_1k == pytest.approx(info["actual_alerts_per_1k"], abs=1e-12)


def test_budget_calibrator_saturation_on_d1_infinite_silence():
    rng = np.random.default_rng(99)
    n_stays = 400
    n_hours = 12
    stay_ids = np.repeat(np.arange(n_stays, dtype=np.int64), n_hours)
    hours = np.tile(np.arange(1, n_hours + 1, dtype=np.int32), n_stays)
    probs = rng.uniform(0.01, 0.99, size=n_stays * n_hours)
    # Max achievable rate for D1(silence=inf) over 12h is 1000/12 = 83.33 / 1k < 100
    tpl = QueuePolicyConfig(mode="D1", tau=0.5, silence_hours=float("inf"))
    cfg, info = calibrate_threshold_for_budget(stay_ids, hours, probs, tpl, target_alerts_per_1k=100.0)
    assert info["budget_saturated"] is True
    assert cfg.tau == 0.0
    assert info["actual_alerts_per_1k"] == pytest.approx(1000.0 / 12.0, abs=1e-9)


# ── 4. Patient-level (`subject_id`) cluster bootstrap & paired delta ─────────


def test_subject_cluster_bootstrap_and_paired_delta():
    rng = np.random.default_rng(2026)
    n_subj = 200
    # Each subject has 1 or 2 stays, 6 hours each
    stay_ids, subject_ids, hours, y_death, probs, lead_h = [], [], [], [], [], []
    sid = 1
    for u in range(n_subj):
        for _ in range(1 + (u % 2)):
            dies = rng.random() < 0.15
            death_h = float(rng.uniform(3.0, 12.0)) if dies else np.nan
            base_p = float(rng.beta(2.0, 3.0) if dies else rng.beta(0.4, 6.0))
            for h in range(1, 7):
                if dies and h >= death_h:
                    continue
                stay_ids.append(sid)
                subject_ids.append(u)
                hours.append(h)
                yv = int(dies and (0.0 < death_h - h <= 12.0))
                y_death.append(yv)
                probs.append(float(np.clip(base_p + rng.normal(0, 0.08), 1e-4, 1 - 1e-4)))
                lead_h.append(death_h - h if dies else np.nan)
            sid += 1

    stay_arr = np.asarray(stay_ids, dtype=np.int64)
    subj_arr = np.asarray(subject_ids, dtype=np.int64)
    hour_arr = np.asarray(hours, dtype=np.int32)
    y_arr = np.asarray(y_death, dtype=np.int32)
    p_arr = np.asarray(probs, dtype=np.float64)
    lt_arr = np.asarray(lead_h, dtype=np.float64)

    res_d0 = simulate_review_queue(stay_arr, hour_arr, p_arr, QueuePolicyConfig(mode="D0", tau=0.35))
    res_d1 = simulate_review_queue(
        stay_arr, hour_arr, p_arr, QueuePolicyConfig(mode="D1", tau=0.35, silence_hours=4.0)
    )

    boot = bootstrap_event_metrics(
        stay_arr, subj_arr, hour_arr, y_arr, res_d1,
        lead_time_hours=lt_arr, n_boot=300, seed=42,
    )
    for k in ("event_coverage", "event_nnr", "alerts_per_1k", "duplicate_alert_rate", "lead_time_median_h"):
        assert boot[k]["unit"] == "subject_id"
        assert boot[k]["lo"] <= boot[k]["point"] <= boot[k]["hi"]

    delta = paired_bootstrap_event_delta(
        res_d1, res_d0, stay_arr, subj_arr, hour_arr, y_arr,
        lead_time_hours=lt_arr, n_boot=300, seed=42,
    )
    # At identical tau=0.35, D1 strictly reduces alerts_per_1k and duplicate_alert_rate vs D0
    assert delta["alerts_per_1k"]["point"] < 0.0
    assert delta["alerts_per_1k"]["hi"] < 0.0
    assert delta["duplicate_alert_rate"]["hi"] < 0.0
    assert 0.0 < delta["alerts_per_1k"]["p_two_sided"] <= 0.05
