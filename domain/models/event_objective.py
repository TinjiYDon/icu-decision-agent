"""LightGBM event-level objectives for V3 mortality early warning (M1a / M1b / M2a).

Implements Section 3.2 of `docs/OPTIMIZATION_SPEC.md`:
- M1a (`compute_event_weights`, mode="uniform"):
  Event-equalized positive sample weights ``w_{s,h} = m_bar / m_s`` for positive rows
  and ``1.0`` for negative rows, preserving total positive weight ``sum_{y=1} w = N_+``.
- M1b (`compute_event_weights`, mode="lead_time"):
  Lead-time-weighted event normalization ``u_{s,h} = 1 + kappa * (tau_{s,h} / Delta)``,
  ``w_{s,h} = m_bar * u_{s,h} / sum_{h' in P_s} u_{s,h'}`` for positive rows.
  STRICTLY train-only (never call with `lead_time_hours` on dev/test).
- M2a (`EventSmoothMaxBCEObjective`):
  Event-level Smooth-Max (LogSumExp) + BCE hybrid custom objective for LightGBM 4.x
  with exact first-order gradient and strictly positive-definite convex
  Majorization-Minimization (MM) diagonal Hessian, fully vectorized in O(N) per round.
- `make_event_loss_feval` & `fit_lgbm_event_model`:
  Early-stopping evaluation callback and LightGBM 4.6 training helper that injects
  explicit ``init_score = logit(train_pos_rate)`` to avoid custom-objective
  ``boost_from_average`` pitfalls.

Pure algorithm module (L3 `domain/`): no DB, no UI, no filesystem side effects.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
from scipy.special import expit

__all__ = [
    "EventBoostedModel",
    "EventSmoothMaxBCEObjective",
    "compute_event_weights",
    "fit_lgbm_event_model",
    "make_event_loss_feval",
]


def _validate_binary_labels(y: np.ndarray, name: str = "y") -> np.ndarray:
    arr = np.asarray(y, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.all(np.isfinite(arr)) or not np.all(np.isin(arr, (0.0, 1.0))):
        raise ValueError(f"{name} must contain only finite 0/1 labels")
    return arr


def _validate_stay_ids(stay_ids: np.ndarray, n: int) -> np.ndarray:
    arr = np.asarray(stay_ids).reshape(-1)
    if arr.size != n:
        raise ValueError(f"stay_ids length mismatch: {arr.size} vs {n}")
    return arr


def _logit_scalar(p: float, eps: float = 1e-7) -> float:
    pc = float(np.clip(p, eps, 1.0 - eps))
    return float(np.log(pc / (1.0 - pc)))


def compute_event_weights(
    stay_ids: np.ndarray,
    y: np.ndarray,
    lead_time_hours: np.ndarray | None = None,
    *,
    mode: str = "uniform",
    kappa: float = 0.0,
    horizon_hours: float = 12.0,
) -> np.ndarray:
    """Compute M1a (uniform event-normalized) or M1b (lead-time-weighted) sample weights.

    Parameters
    ----------
    stay_ids : array-like of shape (N,)
        ICU stay identifiers grouping rows belonging to the same event.
    y : array-like of shape (N,)
        Binary 0/1 exact 12h mortality labels.
    lead_time_hours : array-like of shape (N,), optional
        Time-to-death ``(deathtime - pred_time) / 3600.0`` in hours, truncated to
        ``(0, horizon_hours]``. Required when ``mode="lead_time"``. NaN is permitted on
        negative (``y == 0``) rows and must be finite on all positive rows.
        STRICTLY for training folds only.
    mode : {"uniform", "lead_time"}, default="uniform"
        ``"uniform"`` implements M1a; ``"lead_time"`` implements M1b.
    kappa : float, default=0.0
        Early-lead preference strength ``kappa >= 0`` for M1b (when ``kappa == 0`` M1b
        degenerates identically to M1a).
    horizon_hours : float, default=12.0
        Prediction window length ``Delta`` in hours (must be > 0).

    Returns
    -------
    np.ndarray of float64, shape (N,)
        Sample weights satisfying ``w[y == 0] == 1.0``,
        ``abs(sum(w[y == 1]) - N_+) < 1e-6``, and ``sum_{h in P_s} w_{s,h} == m_bar``
        for every positive event ``s in S^+``.
    """
    y_arr = _validate_binary_labels(y, "y")
    stays = _validate_stay_ids(stay_ids, y_arr.size)
    if mode not in ("uniform", "lead_time"):
        raise ValueError(f"mode must be 'uniform' or 'lead_time', got {mode!r}")
    kappa_f = float(kappa)
    if not np.isfinite(kappa_f) or kappa_f < 0.0:
        raise ValueError(f"kappa must be finite and >= 0, got {kappa!r}")
    horizon_f = float(horizon_hours)
    if not np.isfinite(horizon_f) or horizon_f <= 0.0:
        raise ValueError(f"horizon_hours must be finite and > 0, got {horizon_hours!r}")

    weights = np.ones(y_arr.size, dtype=np.float64)
    pos_mask = y_arr == 1.0
    n_pos = int(np.count_nonzero(pos_mask))
    if n_pos == 0:
        return weights

    pos_stays = stays[pos_mask]
    uniq_pos, inv = np.unique(pos_stays, return_inverse=True)
    n_events = int(uniq_pos.size)
    m_bar = float(n_pos) / float(n_events)

    if mode == "uniform":
        counts = np.bincount(inv, minlength=n_events).astype(np.float64)
        pos_w = m_bar / counts[inv]
    else:
        if lead_time_hours is None:
            raise ValueError("lead_time_hours is required when mode='lead_time'")
        lt = np.asarray(lead_time_hours, dtype=np.float64).reshape(-1)
        if lt.size != y_arr.size:
            raise ValueError(f"lead_time_hours length mismatch: {lt.size} vs {y_arr.size}")
        lt_pos = lt[pos_mask]
        if not np.all(np.isfinite(lt_pos)):
            raise ValueError("lead_time_hours contains non-finite values on positive rows")
        if np.any(lt_pos < -1e-9):
            raise ValueError("lead_time_hours contains negative values on positive rows")
        tau_pos = np.clip(lt_pos, 0.0, horizon_f)
        u = 1.0 + kappa_f * (tau_pos / horizon_f)
        u_sum = np.bincount(inv, weights=u, minlength=n_events)
        pos_w = m_bar * (u / u_sum[inv])

    weights[pos_mask] = pos_w

    # Hard mathematical invariants from OPTIMIZATION_SPEC.md §3.2
    total_pos_weight = float(weights[pos_mask].sum())
    if abs(total_pos_weight - float(n_pos)) >= 1e-6:
        raise AssertionError(
            f"Positive weight sum invariant violated: {total_pos_weight} vs {n_pos}"
        )
    per_event_sum = np.bincount(inv, weights=weights[pos_mask], minlength=n_events)
    if not np.allclose(per_event_sum, m_bar, rtol=0.0, atol=1e-6):
        raise AssertionError("Per-event positive weight sum invariant violated")

    return weights


class EventSmoothMaxBCEObjective:
    """M2a event-level Smooth-Max (LogSumExp) + BCE hybrid custom objective.

    Loss on raw margin (logit) vector ``s``:

    .. math::
        L_{M2a}(s) = \\sum_{(s,h) \\in N} \\ell^{BCE}_{s,h}
                   + \\sum_{s \\in S^+} \\left[
                       (1 - \\alpha) \\sum_{h \\in P_s} \\ell^{BCE}_{s,h}
                       + \\alpha \\bar{m} \\ell^{ev}_s(s)
                     \\right]

    where ``M_tilde_s = (1 / tau) * log(sum_{h in P_s} exp(tau * s_{s,h}))`` and
    ``ell^{ev}_s(s) = log(1 + exp(-M_tilde_s))``.

    Pre-indexes positive stays once in ``__init__`` so each boosting round executes in
    vectorized O(N) time (< 5 ms on 665k rows).
    """

    def __init__(
        self,
        stay_ids: np.ndarray,
        y: np.ndarray,
        *,
        alpha: float = 0.5,
        tau: float = 1.0,
        hessian_min: float = 1e-6,
    ) -> None:
        y_arr = _validate_binary_labels(y, "y")
        stays = _validate_stay_ids(stay_ids, y_arr.size)
        alpha_f = float(alpha)
        tau_f = float(tau)
        hmin_f = float(hessian_min)
        if not np.isfinite(alpha_f) or not (0.0 <= alpha_f <= 1.0):
            raise ValueError(f"alpha must be finite and in [0, 1], got {alpha!r}")
        if not np.isfinite(tau_f) or tau_f <= 0.0:
            raise ValueError(f"tau must be finite and > 0, got {tau!r}")
        if not np.isfinite(hmin_f) or hmin_f <= 0.0:
            raise ValueError(f"hessian_min must be finite and > 0, got {hessian_min!r}")

        self.alpha = alpha_f
        self.tau = tau_f
        self.hessian_min = hmin_f
        self.n_samples = int(y_arr.size)
        self.pos_mask = y_arr == 1.0
        self.neg_mask = ~self.pos_mask

        raw_pos_idx = np.flatnonzero(self.pos_mask).astype(np.int64)
        self.n_pos = int(raw_pos_idx.size)
        if self.n_pos > 0:
            pos_stays = stays[raw_pos_idx]
            order = np.argsort(pos_stays, kind="mergesort")
            self.pos_idx = raw_pos_idx[order]
            sorted_stays = pos_stays[order]
            change = np.empty(self.n_pos, dtype=bool)
            change[0] = True
            if self.n_pos > 1:
                change[1:] = sorted_stays[1:] != sorted_stays[:-1]
            self.group_starts = np.flatnonzero(change).astype(np.int64)
            self.group_id = np.cumsum(change, dtype=np.int64) - 1
            self.n_events = int(self.group_starts.size)
            self.m_bar = float(self.n_pos) / float(self.n_events)
        else:
            self.pos_idx = np.empty(0, dtype=np.int64)
            self.group_starts = np.empty(0, dtype=np.int64)
            self.group_id = np.empty(0, dtype=np.int64)
            self.n_events = 0
            self.m_bar = 0.0

    def _event_lse_components(
        self, scores: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute numerically stable ``(m_tilde, r, p_ev, one_minus_p_ev)`` on positives."""
        s_pos = scores[self.pos_idx]
        z = self.tau * s_pos
        c = np.maximum.reduceat(z, self.group_starts)
        exp_shifted = np.exp(z - c[self.group_id])
        denom = np.add.reduceat(exp_shifted, self.group_starts)
        r = exp_shifted / denom[self.group_id]
        m_tilde = (c + np.log(denom)) / self.tau
        p_ev = expit(m_tilde)
        one_minus_p_ev = expit(-m_tilde)
        return m_tilde, r, p_ev, one_minus_p_ev

    def _validate_scores(self, scores: np.ndarray) -> np.ndarray:
        s = np.asarray(scores, dtype=np.float64).reshape(-1)
        if s.size != self.n_samples:
            raise ValueError(f"scores length mismatch: {s.size} vs {self.n_samples}")
        return s

    def event_losses(self, scores: np.ndarray) -> np.ndarray:
        """Per-event Smooth-Max negative log-likelihood ``ell^{ev}_s(s)`` of shape ``(|S^+|,)``."""
        s = self._validate_scores(scores)
        if self.n_pos == 0:
            return np.empty(0, dtype=np.float64)
        m_tilde, _, _, _ = self._event_lse_components(s)
        return np.logaddexp(0.0, -m_tilde)

    def mm_surrogate_event_losses(
        self, scores: np.ndarray, anchor_scores: np.ndarray
    ) -> np.ndarray:
        """Convex MM upper-bound proxy ``ell_hat^{MM}_s(s; s^{(k)})`` per positive event."""
        s = self._validate_scores(scores)
        s0 = self._validate_scores(anchor_scores)
        if self.n_pos == 0:
            return np.empty(0, dtype=np.float64)
        m_tilde_0, r_0, _, _ = self._event_lse_components(s0)
        delta_s = s[self.pos_idx] - s0[self.pos_idx]
        lin_shift = np.add.reduceat(r_0 * delta_s, self.group_starts)
        lin_m = m_tilde_0 + lin_shift
        return np.logaddexp(0.0, -lin_m)

    def total_loss(self, scores: np.ndarray) -> float:
        """Exact unnormalized total hybrid loss ``L_{M2a}(s)``."""
        s = self._validate_scores(scores)
        neg_loss = float(np.sum(np.logaddexp(0.0, s[self.neg_mask])))
        if self.n_pos == 0:
            return neg_loss
        s_pos = s[self.pos_idx]
        pos_bce = float(np.sum(np.logaddexp(0.0, -s_pos)))
        ev_loss = float(np.sum(self.event_losses(s)))
        return neg_loss + (1.0 - self.alpha) * pos_bce + self.alpha * self.m_bar * ev_loss

    def mean_loss(self, scores: np.ndarray) -> float:
        """Per-sample mean hybrid loss ``L_{M2a}(s) / N`` (comparable to binary_logloss)."""
        return self.total_loss(scores) / float(self.n_samples)

    def grad_hess(
        self, scores: np.ndarray, *, apply_hessian_min: bool = True
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute exact first-order gradient and convex MM diagonal Hessian."""
        s = self._validate_scores(scores)
        grad = expit(s)
        hess = grad * (1.0 - grad)

        if self.n_pos > 0:
            _, r, p_ev, one_minus_p_ev = self._event_lse_components(s)
            p_pos = grad[self.pos_idx]
            omp_pos = expit(-s[self.pos_idx])
            p_ev_row = p_ev[self.group_id]
            omp_ev_row = one_minus_p_ev[self.group_id]

            grad_pos = (
                -(1.0 - self.alpha) * omp_pos
                - self.alpha * self.m_bar * omp_ev_row * r
            )
            hess_pos = (
                (1.0 - self.alpha) * p_pos * omp_pos
                + self.alpha * self.m_bar * p_ev_row * omp_ev_row * (r * r)
            )
            grad[self.pos_idx] = grad_pos
            hess[self.pos_idx] = hess_pos

        if apply_hessian_min:
            np.maximum(hess, self.hessian_min, out=hess)
        return grad, hess

    def __call__(
        self, preds: np.ndarray, train_data: Any = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """LightGBM 4.x custom objective interface ``objective(preds, train_data)``."""
        return self.grad_hess(preds, apply_hessian_min=True)


def make_event_loss_feval(
    stay_ids: np.ndarray,
    y: np.ndarray,
    *,
    alpha: float = 0.5,
    tau: float = 1.0,
    metric_name: str = "m2a_loss",
) -> Callable[[np.ndarray, Any], tuple[str, float, bool]]:
    """Build a LightGBM ``feval`` callback evaluating mean M2a hybrid loss on dev."""
    evaluator = EventSmoothMaxBCEObjective(stay_ids, y, alpha=alpha, tau=tau)

    def _feval(preds: np.ndarray, eval_data: Any = None) -> tuple[str, float, bool]:
        return metric_name, float(evaluator.mean_loss(preds)), False

    return _feval


@dataclass
class EventBoostedModel:
    """Wrapper around a trained LightGBM Booster preserving explicit ``base_margin``."""

    booster: Any
    base_margin: float
    best_iteration: int
    mode: str
    params: dict[str, Any] = field(default_factory=dict)

    def predict_raw(self, X: np.ndarray, *, num_iteration: int | None = None) -> np.ndarray:
        """Predict raw log-odds including ``base_margin``."""
        n_iter = self.best_iteration if num_iteration is None else num_iteration
        raw = np.asarray(
            self.booster.predict(X, raw_score=True, num_iteration=n_iter),
            dtype=np.float64,
        )
        return raw + self.base_margin

    def predict_proba(self, X: np.ndarray, *, num_iteration: int | None = None) -> np.ndarray:
        """Predict positive-class probability ``sigmoid(raw_score + base_margin)``."""
        return expit(self.predict_raw(X, num_iteration=num_iteration))


def fit_lgbm_event_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    train_stay_ids: np.ndarray,
    *,
    X_dev: np.ndarray | None = None,
    y_dev: np.ndarray | None = None,
    dev_stay_ids: np.ndarray | None = None,
    mode: str = "m2a",
    alpha: float = 0.5,
    tau: float = 1.0,
    kappa: float = 0.0,
    lead_time_train: np.ndarray | None = None,
    horizon_hours: float = 12.0,
    hessian_min: float = 1e-6,
    lgb_params: dict[str, Any] | None = None,
    num_boost_round: int = 800,
    early_stopping_rounds: int | None = 50,
    seed: int = 42,
) -> EventBoostedModel:
    """Train M0 / M1a / M1b / M2a LightGBM model with consistent ``init_score`` handling.

    For ``mode == "m2a"``, explicitly injects ``init_score = logit(mean(y_train))`` into
    both ``dtrain`` and ``ddev`` because LightGBM custom objectives disable
    ``boost_from_average``. Inference via ``EventBoostedModel.predict_proba`` adds back
    ``base_margin`` before applying ``expit``, ensuring exact equivalence to native
    ``binary`` when ``alpha == 0.0``.
    """
    import lightgbm as lgb

    if mode not in ("m0", "m1a", "m1b", "m2a"):
        raise ValueError(f"mode must be one of m0/m1a/m1b/m2a, got {mode!r}")

    y_tr = _validate_binary_labels(y_train, "y_train")
    tr_stays = _validate_stay_ids(train_stay_ids, y_tr.size)

    params: dict[str, Any] = {
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_child_samples": 50,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
        "deterministic": True,
        "seed": int(seed),
        "verbose": -1,
    }
    if lgb_params:
        params.update(lgb_params)
    # Never allow scale_pos_weight under V3 causal specification
    params.pop("scale_pos_weight", None)
    params.pop("is_unbalance", None)

    has_dev = X_dev is not None and y_dev is not None
    if has_dev:
        y_dv = _validate_binary_labels(y_dev, "y_dev")
    else:
        y_dv = None

    callbacks: list[Any] = []
    if has_dev and early_stopping_rounds is not None and early_stopping_rounds > 0:
        callbacks.append(lgb.early_stopping(int(early_stopping_rounds), verbose=False))

    if mode == "m2a":
        base_margin = _logit_scalar(float(np.mean(y_tr)))
        obj = EventSmoothMaxBCEObjective(
            tr_stays, y_tr, alpha=alpha, tau=tau, hessian_min=hessian_min
        )
        dtrain = lgb.Dataset(
            X_train,
            label=y_tr,
            init_score=np.full(y_tr.size, base_margin, dtype=np.float64),
            free_raw_data=False,
        )
        params["objective"] = obj
        params["metric"] = "None"
        valid_sets = None
        feval = None
        if has_dev:
            if dev_stay_ids is None:
                raise ValueError("dev_stay_ids is required when mode='m2a' and X_dev is provided")
            dv_stays = _validate_stay_ids(dev_stay_ids, y_dv.size)  # type: ignore[union-attr]
            ddev = lgb.Dataset(
                X_dev,
                label=y_dv,
                init_score=np.full(y_dv.size, base_margin, dtype=np.float64),  # type: ignore[union-attr]
                reference=dtrain,
                free_raw_data=False,
            )
            valid_sets = [ddev]
            feval = make_event_loss_feval(dv_stays, y_dv, alpha=alpha, tau=tau)  # type: ignore[arg-type]

        booster = lgb.train(
            params,
            dtrain,
            num_boost_round=int(num_boost_round),
            valid_sets=valid_sets,
            feval=feval,
            callbacks=callbacks or None,
        )
        best_iter = int(booster.best_iteration) if booster.best_iteration else int(num_boost_round)
        stored_params = {k: v for k, v in params.items() if not callable(v)}
        stored_params.update({"alpha": float(alpha), "tau": float(tau), "hessian_min": float(hessian_min)})
        return EventBoostedModel(
            booster=booster,
            base_margin=base_margin,
            best_iteration=best_iter,
            mode=mode,
            params=stored_params,
        )

    # Native binary modes: m0 / m1a / m1b
    sample_weight = None
    if mode == "m1a":
        sample_weight = compute_event_weights(tr_stays, y_tr, mode="uniform")
    elif mode == "m1b":
        sample_weight = compute_event_weights(
            tr_stays,
            y_tr,
            lead_time_hours=lead_time_train,
            mode="lead_time",
            kappa=kappa,
            horizon_hours=horizon_hours,
        )

    params["objective"] = "binary"
    params["metric"] = "binary_logloss"
    dtrain = lgb.Dataset(X_train, label=y_tr, weight=sample_weight, free_raw_data=False)
    valid_sets = None
    if has_dev:
        ddev = lgb.Dataset(X_dev, label=y_dv, reference=dtrain, free_raw_data=False)
        valid_sets = [ddev]

    booster = lgb.train(
        params,
        dtrain,
        num_boost_round=int(num_boost_round),
        valid_sets=valid_sets,
        callbacks=callbacks or None,
    )
    best_iter = int(booster.best_iteration) if booster.best_iteration else int(num_boost_round)
    stored_params = dict(params)
    if mode == "m1b":
        stored_params.update({"kappa": float(kappa), "horizon_hours": float(horizon_hours)})
    return EventBoostedModel(
        booster=booster,
        base_margin=0.0,
        best_iteration=best_iter,
        mode=mode,
        params=stored_params,
    )
