"""Mathematical & functional unit tests for M1a / M1b / M2a event objectives."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pytest
from scipy.special import expit

from domain.models.event_objective import (
    EventSmoothMaxBCEObjective,
    compute_event_weights,
    fit_lgbm_event_model,
    make_event_loss_feval,
)


def _make_multi_event_toy(seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Synthetic multi-stay cohort with varying positive window lengths (1, 2, 4, 6)."""
    rng = np.random.default_rng(seed)
    stay_ids: list[int] = []
    y: list[int] = []
    lead_h: list[float] = []

    # Positive stays with different m_s
    for idx, m_s in enumerate((1, 2, 4, 6, 3)):
        sid = 100 + idx
        # Some earlier negative hours before positive window
        for _ in range(2):
            stay_ids.append(sid)
            y.append(0)
            lead_h.append(15.0)
        for k in range(m_s):
            stay_ids.append(sid)
            y.append(1)
            lead_h.append(float(m_s - k))  # descending lead time in (0, 12]

    # Purely negative stays (NaN lead time for survivors)
    for idx in range(10):
        sid = 200 + idx
        for _ in range(3):
            stay_ids.append(sid)
            y.append(0)
            lead_h.append(np.nan)

    perm = rng.permutation(len(y))
    return (
        np.asarray(stay_ids, dtype=np.int64)[perm],
        np.asarray(y, dtype=np.int32)[perm],
        np.asarray(lead_h, dtype=np.float64)[perm],
    )


# ── 1. M1a / M1b event weights invariants ────────────────────────────────────


def test_m1a_uniform_event_weights_invariants():
    stays, y, _ = _make_multi_event_toy(seed=1)
    w = compute_event_weights(stays, y, mode="uniform")

    assert w.shape == y.shape
    assert np.all(w[y == 0] == 1.0)
    n_pos = int(np.sum(y == 1))
    pos_stays = np.unique(stays[y == 1])
    m_bar = n_pos / len(pos_stays)
    assert abs(float(w[y == 1].sum()) - n_pos) < 1e-10
    for sid in pos_stays:
        mask = (stays == sid) & (y == 1)
        assert float(w[mask].sum()) == pytest.approx(m_bar, abs=1e-10)
        assert np.allclose(w[mask], m_bar / int(mask.sum()), atol=1e-12)


def test_m1b_lead_time_weights_monotone_and_degenerates_at_kappa_zero():
    stays, y, lead_h = _make_multi_event_toy(seed=2)
    w_m1a = compute_event_weights(stays, y, mode="uniform")
    w_k0 = compute_event_weights(stays, y, lead_h, mode="lead_time", kappa=0.0)
    assert np.allclose(w_k0, w_m1a, atol=1e-12)

    w_k2 = compute_event_weights(stays, y, lead_h, mode="lead_time", kappa=2.0, horizon_hours=12.0)
    n_pos = int(np.sum(y == 1))
    pos_stays = np.unique(stays[y == 1])
    m_bar = n_pos / len(pos_stays)
    assert np.all(w_k2[y == 0] == 1.0)
    assert abs(float(w_k2[y == 1].sum()) - n_pos) < 1e-10

    for sid in pos_stays:
        mask = (stays == sid) & (y == 1)
        assert float(w_k2[mask].sum()) == pytest.approx(m_bar, abs=1e-10)
        if int(mask.sum()) >= 2:
            # Larger lead time receives strictly larger weight when kappa > 0
            order = np.argsort(lead_h[mask])
            assert np.all(np.diff(w_k2[mask][order]) > 0.0)


def test_compute_event_weights_validation_and_all_negative():
    stays = np.array([1, 1, 2, 2])
    y_zero = np.array([0, 0, 0, 0])
    assert np.all(compute_event_weights(stays, y_zero, mode="uniform") == 1.0)

    with pytest.raises(ValueError):
        compute_event_weights(stays, np.array([0, 1, 0, 1]), mode="lead_time", kappa=1.0)
    with pytest.raises(ValueError):
        compute_event_weights(stays, np.array([0, 1, 0, 1]), np.array([np.nan, np.nan, 1.0, 2.0]), mode="lead_time", kappa=1.0)
    with pytest.raises(ValueError):
        compute_event_weights(stays, np.array([0, 1, 0, 1]), mode="bad")
    with pytest.raises(ValueError):
        compute_event_weights(stays, np.array([0, 1, 0, 1]), kappa=-0.5)


# ── 2. M2a finite-difference gradient check (< 1e-6) ─────────────────────────


@pytest.mark.parametrize("alpha", [0.2, 0.5, 0.8])
@pytest.mark.parametrize("tau", [0.5, 1.0, 2.0])
def test_m2a_finite_difference_gradcheck(alpha: float, tau: float):
    stays, y, _ = _make_multi_event_toy(seed=10)
    rng = np.random.default_rng(int(alpha * 100 + tau * 10))
    scores = rng.normal(loc=-1.5, scale=2.0, size=y.size)

    obj = EventSmoothMaxBCEObjective(stays, y, alpha=alpha, tau=tau)
    grad, hess = obj.grad_hess(scores, apply_hessian_min=False)

    delta = 1e-6
    num_grad = np.empty_like(scores)
    for i in range(scores.size):
        s_plus = scores.copy()
        s_minus = scores.copy()
        s_plus[i] += delta
        s_minus[i] -= delta
        num_grad[i] = (obj.total_loss(s_plus) - obj.total_loss(s_minus)) / (2.0 * delta)

    max_err = float(np.max(np.abs(grad - num_grad)))
    assert max_err < 1e-6, f"Gradcheck failed for alpha={alpha}, tau={tau}: max_err={max_err}"
    assert np.all(hess > 0.0)


# ── 3. Exact degeneration to standard BCE (alpha=0 and m_s=1) ────────────────


def test_m2a_exact_degeneration_alpha_zero_and_single_row_events():
    stays, y, _ = _make_multi_event_toy(seed=20)
    rng = np.random.default_rng(21)
    scores = rng.normal(loc=-1.0, scale=1.5, size=y.size)

    p = expit(scores)
    bce_loss = float(np.sum(np.where(y == 1, np.logaddexp(0.0, -scores), np.logaddexp(0.0, scores))))
    bce_grad = p - y
    bce_hess = p * (1.0 - p)

    # Case A: alpha == 0 on multi-row events
    obj_a0 = EventSmoothMaxBCEObjective(stays, y, alpha=0.0, tau=1.5)
    g0, h0 = obj_a0.grad_hess(scores, apply_hessian_min=False)
    assert abs(obj_a0.total_loss(scores) - bce_loss) < 1e-12
    assert float(np.max(np.abs(g0 - bce_grad))) < 1e-12
    assert float(np.max(np.abs(h0 - bce_hess))) < 1e-12

    # Case B: m_s == 1 for every event (distinct stay_id per row), arbitrary alpha & tau
    unique_stays = np.arange(y.size, dtype=np.int64)
    obj_m1 = EventSmoothMaxBCEObjective(unique_stays, y, alpha=0.7, tau=2.0)
    g1, h1 = obj_m1.grad_hess(scores, apply_hessian_min=False)
    assert abs(obj_m1.total_loss(scores) - bce_loss) < 1e-12
    assert float(np.max(np.abs(g1 - bce_grad))) < 1e-12
    assert float(np.max(np.abs(h1 - bce_hess))) < 1e-12


# ── 4. Convex MM upper-bound verification ────────────────────────────────────


@pytest.mark.parametrize("tau", [0.5, 1.0, 2.5])
def test_m2a_mm_convex_upper_bound_and_tangency(tau: float):
    stays, y, _ = _make_multi_event_toy(seed=30)
    rng = np.random.default_rng(31)
    anchor = rng.normal(loc=-1.0, scale=1.5, size=y.size)

    obj = EventSmoothMaxBCEObjective(stays, y, alpha=1.0, tau=tau)

    # Exact equality at anchor
    ev_at_anchor = obj.event_losses(anchor)
    mm_at_anchor = obj.mm_surrogate_event_losses(anchor, anchor)
    assert np.allclose(mm_at_anchor, ev_at_anchor, atol=1e-12)

    # First derivative equality at anchor (via central finite difference on MM surrogate)
    grad_anchor, _ = obj.grad_hess(anchor, apply_hessian_min=False)
    delta = 1e-6
    for idx in obj.pos_idx:
        s_p = anchor.copy()
        s_m = anchor.copy()
        s_p[idx] += delta
        s_m[idx] -= delta
        mm_grad_i = obj.m_bar * float(
            np.sum(obj.mm_surrogate_event_losses(s_p, anchor) - obj.mm_surrogate_event_losses(s_m, anchor))
        ) / (2.0 * delta)
        assert abs(mm_grad_i - grad_anchor[idx]) < 1e-6

    # Global upper bound over many random perturbations
    for scale in (0.05, 0.5, 2.0, 6.0):
        perturbed = anchor + rng.normal(0.0, scale, size=y.size)
        ev_true = obj.event_losses(perturbed)
        ev_mm = obj.mm_surrogate_event_losses(perturbed, anchor)
        assert np.all(ev_mm >= ev_true - 1e-12), (
            f"MM upper bound violated at scale={scale}: min diff={float(np.min(ev_mm - ev_true))}"
        )


# ── 5. Extreme-logit numerical stability ─────────────────────────────────────


def test_m2a_extreme_logit_numerical_stability():
    stays, y, _ = _make_multi_event_toy(seed=40)
    obj = EventSmoothMaxBCEObjective(stays, y, alpha=0.5, tau=2.0, hessian_min=1e-6)
    rng = np.random.default_rng(41)
    for scores in (
        np.full(y.size, -30.0),
        np.full(y.size, +30.0),
        rng.choice([-30.0, -15.0, 0.0, 15.0, 30.0], size=y.size),
    ):
        grad, hess = obj.grad_hess(scores, apply_hessian_min=True)
        loss = obj.total_loss(scores)
        assert np.isfinite(loss)
        assert np.all(np.isfinite(grad))
        assert np.all(np.isfinite(hess))
        assert np.all(hess >= 1e-6)


# ── 6. LightGBM training convergence & alpha=0 parity with native binary ─────


def test_lgbm_m2a_training_monotonic_decrease_and_alpha0_parity():
    rng = np.random.default_rng(50)
    n_stays = 80
    hours_per_stay = 5
    n = n_stays * hours_per_stay
    stays = np.repeat(np.arange(n_stays, dtype=np.int64), hours_per_stay)
    X = rng.normal(size=(n, 8)).astype(np.float32)
    stay_risk = rng.normal(loc=-2.5, scale=1.2, size=n_stays)
    # Generate correlated positive events with signal in X[:, 0] and X[:, 1]
    logits = np.repeat(stay_risk, hours_per_stay) + 1.5 * X[:, 0] - 1.0 * X[:, 1]
    y = (rng.random(n) < expit(logits)).astype(np.int32)
    assert y.sum() >= 10

    lgb_params = {
        "learning_rate": 0.1,
        "num_leaves": 7,
        "min_child_samples": 10,
        "subsample": 1.0,
        "colsample_bytree": 1.0,
        "reg_lambda": 1.0,
        "deterministic": True,
        "n_jobs": 1,
    }

    # Check M2a loss strictly decreases over 20 boosting rounds
    obj_eval = EventSmoothMaxBCEObjective(stays, y, alpha=0.5, tau=1.0)
    base_margin = float(np.log(y.mean() / (1.0 - y.mean())))
    init_loss = obj_eval.mean_loss(np.full(n, base_margin))

    mdl_m2a = fit_lgbm_event_model(
        X, y, stays,
        mode="m2a", alpha=0.5, tau=1.0,
        lgb_params=lgb_params, num_boost_round=20, early_stopping_rounds=None, seed=42,
    )
    final_raw = mdl_m2a.predict_raw(X)
    final_prob = mdl_m2a.predict_proba(X)
    final_loss = obj_eval.mean_loss(final_raw)
    assert final_loss < init_loss, f"Expected M2a loss decrease: {init_loss} -> {final_loss}"
    assert np.all((final_prob > 0.0) & (final_prob < 1.0))

    # Check exact parity between M2a(alpha=0.0) and M0(native binary)
    mdl_a0 = fit_lgbm_event_model(
        X, y, stays,
        mode="m2a", alpha=0.0, tau=1.0,
        lgb_params=lgb_params, num_boost_round=10, early_stopping_rounds=None, seed=42,
    )
    mdl_m0 = fit_lgbm_event_model(
        X, y, stays,
        mode="m0",
        lgb_params=lgb_params, num_boost_round=10, early_stopping_rounds=None, seed=42,
    )
    p_a0 = mdl_a0.predict_proba(X)
    p_m0 = mdl_m0.predict_proba(X)
    assert float(np.max(np.abs(p_a0 - p_m0))) < 1e-12

    # Check early stopping with feval + subsampling works cleanly
    mdl_es = fit_lgbm_event_model(
        X[:300], y[:300], stays[:300],
        X_dev=X[300:], y_dev=y[300:], dev_stay_ids=stays[300:],
        mode="m2a", alpha=0.5, tau=1.0,
        lgb_params={**lgb_params, "subsample": 0.8, "subsample_freq": 1},
        num_boost_round=30, early_stopping_rounds=10, seed=42,
    )
    p_es = mdl_es.predict_proba(X[300:])
    assert p_es.shape == (100,)
    assert np.all(np.isfinite(p_es))

    # Verify make_event_loss_feval standalone contract
    feval = make_event_loss_feval(stays, y, alpha=0.5, tau=1.0)
    name, val, higher_better = feval(final_raw, None)
    assert name == "m2a_loss"
    assert val == pytest.approx(final_loss, abs=1e-12)
    assert higher_better is False
