"""Unit tests for survival time coarsening, matched random noise, and multi-DOF policy stability."""

from __future__ import annotations

import numpy as np
import pytest

from domain.decision.policy_stability import (
    analyze_label_coarsening_attribution,
    compute_dev_one_se_bandwidth,
    dynamic_expected_cost,
    evaluate_dynamic_policy_grid,
    extract_epsilon_policy_set,
    pairwise_jaccard_matrix,
    select_lar_dynamic_policy,
    stay_level_jaccard,
    summarize_stay_policy_set,
)
from domain.decision.review_queue import (
    PreparedQueueData,
    QueuePolicyConfig,
)
from domain.labels.time_coarsening import (
    coarsen_survival_labels,
    generate_matched_random_noise,
)
from domain.models.lar_policy import expected_cost as single_hour_expected_cost


# ── 1. Survival time coarsening: superset/subset, monotonicity & datetime64 ──


def test_coarsen_survival_labels_superset_subset_and_nested_monotonicity():
    rng = np.random.default_rng(101)
    n = 3000
    # Calendar-aligned timestamps (hours since midnight)
    pred_h = rng.uniform(0.0, 240.0, size=n)
    # 70% survivors (NaN), 30% deaths scattered around pred_h + [-2, +40]h
    is_dead = rng.random(n) < 0.30
    event_h = np.where(is_dead, pred_h + rng.uniform(0.05, 40.0, size=n), np.nan)

    resolutions = (1.0, 6.0, 12.0, 24.0)
    prev_ov = None
    prev_con = None
    prev_amb = None

    for res in resolutions:
        out_ov = coarsen_survival_labels(pred_h, event_h, resolution_hours=res, horizon_hours=12.0, rule="overlap")
        out_con = coarsen_survival_labels(pred_h, event_h, resolution_hours=res, horizon_hours=12.0, rule="conservative")

        y_ex = out_ov["y_exact"]
        assert np.array_equal(y_ex, out_con["y_exact"])
        # Survivors are strictly 0 and never ambiguous
        assert np.all(out_ov["labels"][~is_dead] == 0)
        assert np.all(out_con["labels"][~is_dead] == 0)
        assert not np.any(out_ov["ambiguous"][~is_dead])
        # Overlap is strict superset of y_exact; conservative is strict subset of y_exact
        assert np.all(out_ov["labels"] >= y_ex)
        assert np.all(out_con["labels"] <= y_ex)
        assert out_ov["n_flips_1_to_0"] == 0
        assert out_con["n_flips_0_to_1"] == 0
        # Ambiguity masks identical between overlap and conservative
        assert np.array_equal(out_ov["ambiguous"], out_con["ambiguous"])
        # Nested resolution monotonicity: 1h | 6h | 12h | 24h
        if prev_ov is not None:
            assert np.all(out_ov["labels"] >= prev_ov)
            assert np.all(out_con["labels"] <= prev_con)
            assert out_ov["ambiguity_rate"] >= prev_amb - 1e-12
            assert np.all(out_ov["ambiguous"] >= prev_amb_mask)
        prev_ov = out_ov["labels"]
        prev_con = out_con["labels"]
        prev_amb = out_ov["ambiguity_rate"]
        prev_amb_mask = out_ov["ambiguous"]


def test_coarsen_survival_labels_datetime64_calendar_day_alignment():
    # Prediction at 2180-03-10 10:00, horizon 12h -> [10:00, 22:00)
    # Death at 2180-03-10 23:30 -> outside exact 12h window, but SAME calendar day [00:00, 24:00)!
    pred_dt = np.array([
        np.datetime64("2180-03-10T10:00:00"),
        np.datetime64("2180-03-10T10:00:00"),
        np.datetime64("2180-03-10T10:00:00"),
    ], dtype="datetime64[us]")
    death_dt = np.array([
        np.datetime64("2180-03-10T23:30:00"),  # same day, outside 12h -> overlap=1, exact=0
        np.datetime64("2180-03-11T00:30:00"),  # next day [24:00,48:00), outside -> overlap=0, exact=0
        np.datetime64("NaT"),                  # survivor -> overlap=0, exact=0
    ], dtype="datetime64[us]")

    out = coarsen_survival_labels(pred_dt, death_dt, resolution_hours=24.0, horizon_hours=12.0, rule="overlap")
    assert out["y_exact"].tolist() == [0, 0, 0]
    assert out["labels"].tolist() == [1, 0, 0]
    assert out["ambiguous"].tolist() == [True, False, False]
    assert out["n_flips_0_to_1"] == 1


# ── 2. Matched-rate random label noise generator ─────────────────────────────


def test_matched_random_noise_exact_flip_counts_and_reproducibility():
    rng = np.random.default_rng(7)
    y_exact = (rng.random(1000) < 0.05).astype(np.int8)
    # Construct coarse label with both 0->1 and 1->0 flips
    y_coarse = y_exact.copy()
    zero_idx = np.flatnonzero(y_exact == 0)
    one_idx = np.flatnonzero(y_exact == 1)
    y_coarse[zero_idx[:40]] = 1
    y_coarse[one_idx[:7]] = 0

    r0_a = generate_matched_random_noise(y_exact, y_coarse, seed=0)
    r0_b = generate_matched_random_noise(y_exact, y_coarse, seed=0)
    r1 = generate_matched_random_noise(y_exact, y_coarse, seed=1)

    assert np.array_equal(r0_a, r0_b)
    assert not np.array_equal(r0_a, r1)
    for r in (r0_a, r1):
        assert int(np.count_nonzero((y_exact == 0) & (r == 1))) == 40
        assert int(np.count_nonzero((y_exact == 1) & (r == 0))) == 7
        assert int(r.sum()) == int(y_coarse.sum())


# ── 3. Dynamic expected cost parity with lar_policy on single-hour cohort ───


def test_dynamic_expected_cost_matches_lar_policy_on_single_hour():
    rng = np.random.default_rng(55)
    n = 500
    p = rng.beta(0.5, 4.0, size=n)
    y = (rng.random(n) < 0.25 * p + 0.02).astype(np.int8)
    stays = np.arange(n, dtype=np.int64)
    tau_low, tau_high = 0.15, 0.45

    # Three-zone actions: 0 if p < tau_low, 1 if tau_low <= p < tau_high, 2 if p >= tau_high
    actions = np.where(p >= tau_high, 2, np.where(p >= tau_low, 1, 0)).astype(np.int8)
    c_dyn = dynamic_expected_cost(stays, y, actions, cost_fn=8.0, cost_fp=1.5, review_cost=0.25)
    c_ref = single_hour_expected_cost(y, p, tau_low, tau_high, cost_fn=8.0, cost_fp=1.5, review_cost=0.25)
    assert c_dyn["expected_cost"] == pytest.approx(c_ref, abs=1e-12)


# ── 4. Hand-crafted attribution criterion: D_cross > D_within vs multiplicity ─


def test_attribution_criterion_separates_coarsening_shift_from_multiplicity():
    """Verify exact stay-level Jaccard, consensus/contested rates, and D_cross vs D_within.

    Constructs a 4-stay, 3-hour test set where three policies A, B, C produce exact known
    stay-level alert sets:
        - Policy A (D0, tau=0.80): alerts stays {0, 1}       (mask = [1, 1, 0, 0])
        - Policy B (D0, tau=0.60): alerts stays {0, 1, 2}    (mask = [1, 1, 1, 0])
        - Policy C (D1, tau=0.40, sil=inf): alerts stays {0, 1, 2, 3} -> Wait, use distinct
          disjoint score regimes so Policy C alerts stays {2, 3}!
    Even simpler: give stay 0 & 1 high risk at h=1,2 (no jump); stay 2 & 3 moderate at h=1
    then jump at h=2 -> actually with explicit thresholds:
        - Stay 0: probs = [0.90, 0.90]
        - Stay 1: probs = [0.85, 0.85]
        - Stay 2: probs = [0.65, 0.65]
        - Stay 3: probs = [0.45, 0.45]
    Then:
        - P1 (tau=0.80): stays {0, 1}           -> [1, 1, 0, 0]
        - P2 (tau=0.60): stays {0, 1, 2}        -> [1, 1, 1, 0]
        - P3 (tau=0.40): stays {0, 1, 2, 3}     -> [1, 1, 1, 1]
    Case 1 (Coarsening shift dominates):
        R_eps(exact) = {P1, P2} -> Jaccard(P1, P2) = 2/3 -> D_within = 1/3.
        R_eps(coarse) = {P3}    -> max Jaccard({P1,P2}, {P3}) = Jaccard(P2, P3) = 3/4 -> D_cross = 1/4 < D_within!
        Wait: let's make R_eps(exact) = {P1} (exact unique optimum, D_within = 0) and
        R_eps(coarse) = {P3} (Jaccard(P1, P3) = 2/4 = 0.5 -> D_cross = 0.5 > D_within = 0.0 -> ATTRIBUTED!).
        AND for a larger epsilon where R_eps(exact) = {P1, P2} (D_within = 1/3) and
        R_eps(coarse) = {P2, P3} (overlap on P2 -> max cross Jaccard = 1.0 -> D_cross = 0.0 <= D_within -> NOT ATTRIBUTED!).
    """
    stay_ids = np.array([0, 0, 1, 1, 2, 2, 3, 3], dtype=np.int64)
    subject_ids = np.array([0, 0, 1, 1, 2, 2, 3, 3], dtype=np.int64)
    hours = np.array([1, 2, 1, 2, 1, 2, 1, 2], dtype=np.int32)
    probs = np.array([0.90, 0.90, 0.85, 0.85, 0.65, 0.65, 0.45, 0.45], dtype=np.float64)
    y_exact = np.array([1, 1, 1, 1, 0, 0, 0, 0], dtype=np.int8)
    y_coarse = np.array([1, 1, 1, 1, 1, 1, 1, 1], dtype=np.int8)

    p1 = QueuePolicyConfig(mode="D0", tau=0.80)
    p2 = QueuePolicyConfig(mode="D0", tau=0.60)
    p3 = QueuePolicyConfig(mode="D0", tau=0.40)

    # Synthetic dev scores crafted so:
    # - Under exact:  P1=10.0, P2=8.0, P3=5.0  -> eps=0 gives {P1}; eps=2 gives {P1, P2}
    # - Under coarse: P1=5.0,  P2=8.5, P3=10.0 -> eps=0 gives {P3}; eps=2 gives {P2, P3}
    exact_recs = [
        {"policy_id": "P1", "config": p1, "feasible": True, "dev_captured_events": 10.0, "dev_expected_cost": 0.1, "dev_duplicate_alert_rate": 0.5},
        {"policy_id": "P2", "config": p2, "feasible": True, "dev_captured_events": 8.0,  "dev_expected_cost": 0.2, "dev_duplicate_alert_rate": 0.5},
        {"policy_id": "P3", "config": p3, "feasible": True, "dev_captured_events": 5.0,  "dev_expected_cost": 0.3, "dev_duplicate_alert_rate": 0.5},
    ]
    coarse_recs = [
        {"policy_id": "P1", "config": p1, "feasible": True, "dev_captured_events": 5.0,  "dev_expected_cost": 0.3, "dev_duplicate_alert_rate": 0.5},
        {"policy_id": "P2", "config": p2, "feasible": True, "dev_captured_events": 8.5,  "dev_expected_cost": 0.2, "dev_duplicate_alert_rate": 0.5},
        {"policy_id": "P3", "config": p3, "feasible": True, "dev_captured_events": 10.0, "dev_expected_cost": 0.1, "dev_duplicate_alert_rate": 0.5},
    ]

    out = analyze_label_coarsening_attribution(
        exact_recs,
        coarse_recs,
        test_stay_ids=stay_ids,
        test_subject_ids=subject_ids,
        test_hours=hours,
        test_probs=probs,
        y_test_exact=y_exact,
        y_test_coarse=y_coarse,
        epsilons=(0.0, 2.0),
        score_key="dev_captured_events",
        higher_is_better=True,
    )

    # Check eps=0: R_ex={P1}, R_co={P3} -> D_within=0, D_cross=1 - 2/4 = 0.5 -> attributed=True
    a0 = out["attribution_by_epsilon"]["eps=0"]
    assert a0["d_within"] == pytest.approx(0.0)
    assert a0["d_cross"] == pytest.approx(0.5)
    assert a0["attributed_to_coarsening"] is True
    assert a0["consensus_rate_exact"] == pytest.approx(2.0 / 4.0)
    assert a0["contested_rate_exact"] == pytest.approx(0.0)

    # Check eps=2: R_ex={P1,P2} (consensus={0,1}, union={0,1,2}, contested={2}), R_co={P2,P3}
    # -> D_within = 1 - 2/3 = 1/3, max_cross_jaccard = 1.0 (P2 in both!) -> D_cross = 0.0 -> attributed=False
    a2 = out["attribution_by_epsilon"]["eps=2"]
    assert a2["consensus_rate_exact"] == pytest.approx(2.0 / 4.0)
    assert a2["contested_rate_exact"] == pytest.approx(1.0 / 3.0)
    assert a2["d_within"] == pytest.approx(1.0 / 3.0)
    assert a2["d_cross"] == pytest.approx(0.0)
    assert a2["attributed_to_coarsening"] is False

    # Check Experiment B stay-level Jaccard between best exact (P1) and best coarse (P3)
    assert out["experiment_b"]["best_policy_stay_jaccard"] == pytest.approx(0.5)


# ── 5. Full synthetic multi-DOF D2 / D2-Dual grid + 1-SE + LAR-Policy ───────


def test_dynamic_policy_grid_one_se_and_lar_policy_end_to_end():
    rng = np.random.default_rng(314)
    n_subj = 300
    n_hours = 6
    stay_ids, subject_ids, hours, pred_h, event_h, probs = [], [], [], [], [], []
    sid = 1
    for u in range(n_subj):
        base_t = float(rng.uniform(0.0, 200.0))
        dies = rng.random() < 0.12
        death_t = base_t + float(rng.uniform(4.0, 28.0)) if dies else np.nan
        base_p = float(rng.beta(1.5, 3.0) if dies else rng.beta(0.3, 6.0))
        for h in range(1, n_hours + 1):
            t_cur = base_t + h
            if dies and t_cur >= death_t:
                continue
            stay_ids.append(sid)
            subject_ids.append(u)
            hours.append(h)
            pred_h.append(t_cur)
            event_h.append(death_t)
            # Slight upward risk trajectory before death
            drift = 0.04 * h if (dies and death_t - t_cur <= 12.0) else 0.0
            probs.append(float(np.clip(base_p + drift + rng.normal(0.0, 0.06), 1e-4, 1.0 - 1e-4)))
        sid += 1

    stay_arr = np.asarray(stay_ids, dtype=np.int64)
    subj_arr = np.asarray(subject_ids, dtype=np.int64)
    hour_arr = np.asarray(hours, dtype=np.int32)
    prob_arr = np.asarray(probs, dtype=np.float64)
    coarse_out = coarsen_survival_labels(pred_h, event_h, resolution_hours=24.0, horizon_hours=12.0, rule="overlap")
    y_ex = coarse_out["y_exact"]
    y_co = coarse_out["labels"]

    # Split 50/50 by subject_id into dev/test
    dev_mask = subj_arr < 150
    test_mask = ~dev_mask

    # Evaluate D2 grid under exact and coarse labels on dev
    sil_grid = (0.0, 2.0, 4.0, float("inf"))
    jmp_grid = (0.10, 0.25, float("inf"))
    prep_dev = PreparedQueueData.from_arrays(stay_arr[dev_mask], hour_arr[dev_mask], prob_arr[dev_mask])
    recs_ex = evaluate_dynamic_policy_grid(
        stay_arr[dev_mask], hour_arr[dev_mask], prob_arr[dev_mask], y_ex[dev_mask],
        budget_per_1k=80.0, space="D2", silence_grid=sil_grid, jump_grid=jmp_grid,
        n_bisect=18, polish_steps=5, prepared_dev=prep_dev,
    )
    recs_co = evaluate_dynamic_policy_grid(
        stay_arr[dev_mask], hour_arr[dev_mask], prob_arr[dev_mask], y_co[dev_mask],
        budget_per_1k=80.0, space="D2", silence_grid=sil_grid, jump_grid=jmp_grid,
        n_bisect=18, polish_steps=5, prepared_dev=prep_dev,
    )
    # 1 (D0) + 3 (D1) + 3*2 (D2) = 10 deduplicated policies
    assert len(recs_ex) == 10
    assert all(r["feasible"] for r in recs_ex)

    # 1-SE bandwidth on dev
    best_ex = max(recs_ex, key=lambda r: r["dev_captured_events"])
    eps_1se = compute_dev_one_se_bandwidth(
        stay_arr[dev_mask], subj_arr[dev_mask], hour_arr[dev_mask], prob_arr[dev_mask], y_ex[dev_mask],
        best_ex["config"], score_key="dev_captured_events", n_boot=100, seed=42, prepared_dev=prep_dev,
    )
    assert eps_1se >= 0.0 and np.isfinite(eps_1se)

    # Attribution on test
    attr = analyze_label_coarsening_attribution(
        recs_ex, recs_co,
        test_stay_ids=stay_arr[test_mask],
        test_subject_ids=subj_arr[test_mask],
        test_hours=hour_arr[test_mask],
        test_probs=prob_arr[test_mask],
        y_test_exact=y_ex[test_mask],
        y_test_coarse=y_co[test_mask],
        epsilons=(0.0, 1.0, 2.0),
        one_se_epsilon=eps_1se,
        n_boot=50,
        seed=42,
    )
    assert "eps_1SE" in attr["attribution_by_epsilon"]
    assert 0.0 <= attr["experiment_b"]["best_policy_stay_jaccard"] <= 1.0
    assert attr["experiment_b"]["paired_bootstrap_delta"] is not None

    # D2-Dual grid + LAR-Policy min-max robust selection
    recs_dual = evaluate_dynamic_policy_grid(
        stay_arr[dev_mask], hour_arr[dev_mask], prob_arr[dev_mask], y_ex[dev_mask],
        budget_per_1k=80.0, space="D2-Dual", silence_grid=(2.0, 4.0), jump_grid=(0.15, float("inf")),
        tau_high_grid=(0.60, 0.80, 0.95), n_bisect=16, polish_steps=3, prepared_dev=prep_dev,
    )
    assert len(recs_dual) > 0
    lar = select_lar_dynamic_policy(
        [r["config"] for r in recs_dual],
        stay_arr[dev_mask], hour_arr[dev_mask], prob_arr[dev_mask],
        y_ex[dev_mask], y_co[dev_mask],
        budget_per_1k=80.0, cost_fn=4.0, cost_fp=1.0, review_cost=0.2, prepared_dev=prep_dev,
    )
    assert lar["feasible"] is True
    assert lar["robust_cost"] == pytest.approx(max(lar["cost_exact"], lar["cost_coarse"]), abs=1e-12)
    assert lar["max_regret"] >= 0.0
    # Verify LAR really minimizes robust_cost among all feasible candidates
    min_rob = min(c["robust_cost"] for c in lar["candidates"] if c["feasible"])
    assert lar["robust_cost"] == pytest.approx(min_rob, abs=1e-12)


def test_pairwise_jaccard_matrix_matches_scalar_helper():
    rng = np.random.default_rng(19)
    A = rng.random((5, 50)) < 0.3
    B = rng.random((4, 50)) < 0.3
    # Include an all-false row to verify empty/empty -> 1.0
    A[0, :] = False
    B[0, :] = False
    mat = pairwise_jaccard_matrix(A, B)
    assert mat.shape == (5, 4)
    for i in range(5):
        for j in range(4):
            assert mat[i, j] == pytest.approx(stay_level_jaccard(A[i], B[j]), abs=1e-12)
