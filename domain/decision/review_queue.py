"""State-dependent capacity-constrained dynamic review queue engine (D0 / D1 / D2 / D2-Dual).

Implements Section 3.1 of `docs/OPTIMIZATION_SPEC.md`:
- Causal per-stay state tuple ``z_{s,h} = (I_{s,h}, tau_last_{s,h}, p_last_{s,h})``
  updated strictly forward in time across ``h in H`` (e.g. ``1..12h``).
- Marginal priority utility ``U(p_{s,h}, z_{s,h})`` decoupling displayed calibrated risk
  ``p_{s,h}`` from queue action ``a_{s,h}``.
- Four unified policies:
  * ``D0``      : static direct threshold (``silence_hours=0``, no suppression)
  * ``D1``      : short-term silence deduplication (``silence_hours >= 0``, ``jump_delta=inf``)
  * ``D2``      : silence + risk-jump re-alert (``silence_hours > 0``, ``jump_delta in (0, 1)``)
  * ``D2-Dual`` : three-zone extension (``0=release``, ``1=review``, ``2=escalate``) with
                  ``tau_low = tau <= tau_high``
- Dev-split budget calibrator aligning actual alerts per 1,000 stay-hours to target
  ``B in {20, 50, 100}`` with zero test leakage.

Pure algorithm module (L3 `domain/`): NumPy only, no DB, no UI.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = [
    "ACTION_ESCALATE",
    "ACTION_RELEASE",
    "ACTION_REVIEW",
    "PreparedQueueData",
    "QueuePolicyConfig",
    "QueueSimulationResult",
    "REASON_FIRST_ALERT",
    "REASON_NONE",
    "REASON_RISK_JUMP",
    "REASON_SILENCE_EXPIRED",
    "calibrate_threshold_for_budget",
    "marginal_utility",
    "simulate_review_queue",
]

ACTION_RELEASE: int = 0
ACTION_REVIEW: int = 1
ACTION_ESCALATE: int = 2

REASON_NONE: int = 0
REASON_FIRST_ALERT: int = 1
REASON_SILENCE_EXPIRED: int = 2
REASON_RISK_JUMP: int = 3

VALID_MODES = ("D0", "D1", "D2", "D2-Dual")


@dataclass(frozen=True)
class QueuePolicyConfig:
    """Configuration for a state-dependent review queue policy."""

    mode: str
    tau: float
    tau_high: float | None = None
    silence_hours: float = 0.0
    jump_delta: float = float("inf")
    rho: float = 0.5

    def __post_init__(self) -> None:
        if self.mode not in VALID_MODES:
            raise ValueError(f"mode must be one of {VALID_MODES}, got {self.mode!r}")
        tau_f = float(self.tau)
        if np.isnan(tau_f) or tau_f < 0.0:
            raise ValueError(f"tau must be >= 0 and non-NaN, got {self.tau!r}")
        sil_f = float(self.silence_hours)
        if np.isnan(sil_f) or sil_f < 0.0:
            raise ValueError(f"silence_hours must be >= 0 and non-NaN, got {self.silence_hours!r}")
        jmp_f = float(self.jump_delta)
        if np.isnan(jmp_f) or jmp_f < 0.0:
            raise ValueError(f"jump_delta must be >= 0 and non-NaN, got {self.jump_delta!r}")
        rho_f = float(self.rho)
        if not np.isfinite(rho_f) or not (0.0 <= rho_f <= 1.0):
            raise ValueError(f"rho must be finite and in [0, 1], got {self.rho!r}")
        if self.mode == "D2-Dual":
            if self.tau_high is None:
                raise ValueError("tau_high is required when mode='D2-Dual'")
            th_f = float(self.tau_high)
            if np.isnan(th_f) or th_f < tau_f - 1e-12:
                raise ValueError(f"tau_high ({th_f}) must be >= tau ({tau_f}) for mode='D2-Dual'")
        elif self.tau_high is not None:
            th_f = float(self.tau_high)
            if np.isnan(th_f) or th_f < 0.0:
                raise ValueError(f"tau_high must be >= 0 and non-NaN, got {self.tau_high!r}")

    @property
    def tau_low(self) -> float:
        """Alias for ``tau`` in D2-Dual terminology."""
        return float(self.tau)

    def with_thresholds(
        self, tau: float, tau_high: float | None = None
    ) -> "QueuePolicyConfig":
        """Return a copy with updated threshold(s), preserving mode and dynamics."""
        th = self.tau_high if tau_high is None else tau_high
        return QueuePolicyConfig(
            mode=self.mode,
            tau=float(tau),
            tau_high=float(th) if th is not None else None,
            silence_hours=float(self.silence_hours),
            jump_delta=float(self.jump_delta),
            rho=float(self.rho),
        )


def marginal_utility(
    p: np.ndarray | float,
    alerted: np.ndarray | bool,
    time_since_alert: np.ndarray | float,
    last_alert_p: np.ndarray | float,
    *,
    silence_hours: float,
    jump_delta: float,
    rho: float = 0.5,
) -> np.ndarray:
    """State-dependent marginal priority utility ``U(p_{s,h}, z_{s,h})``.

    Matches `docs/OPTIMIZATION_SPEC.md` §3.1 exactly:
    - First discovery (``alerted == False``): ``p``
    - Silenced (``alerted & (time_since_alert <= silence_hours) & (p - last_alert_p <= jump_delta)``): ``0``
    - Otherwise (silence expired or risk jump):
      ``rho * max(0, p - last_alert_p) + (1 - rho) * p * 1{time_since_alert > silence_hours}``
    """
    sil_h = float(silence_hours)
    j_delta = float(jump_delta)
    rho_f = float(rho)
    if np.isnan(sil_h) or sil_h < 0.0:
        raise ValueError("silence_hours must be >= 0")
    if np.isnan(j_delta) or j_delta < 0.0:
        raise ValueError("jump_delta must be >= 0")
    if not np.isfinite(rho_f) or not (0.0 <= rho_f <= 1.0):
        raise ValueError("rho must be in [0, 1]")

    p_arr, alt_arr, tsa_arr, lp_arr = np.broadcast_arrays(
        np.asarray(p, dtype=np.float64),
        np.asarray(alerted, dtype=bool),
        np.asarray(time_since_alert, dtype=np.float64),
        np.asarray(last_alert_p, dtype=np.float64),
    )

    safe_lp = np.where(alt_arr, lp_arr, 0.0)
    safe_tsa = np.where(alt_arr, tsa_arr, 0.0)
    delta_p = np.where(alt_arr, p_arr - safe_lp, 0.0)
    sil_expired = alt_arr & (safe_tsa > sil_h)
    silenced = alt_arr & (~sil_expired) & (delta_p <= j_delta)

    re_alert = rho_f * np.maximum(0.0, delta_p) + (1.0 - rho_f) * p_arr * sil_expired.astype(
        np.float64
    )
    return np.where(~alt_arr, p_arr, np.where(silenced, 0.0, re_alert))


@dataclass(frozen=True)
class PreparedQueueData:
    """Pre-indexed per-hour slices for sub-2ms repeated queue simulations."""

    n_rows: int
    n_stays: int
    unique_stay_ids: np.ndarray
    stay_inverse: np.ndarray
    unique_hours: np.ndarray
    hour_row_indices: tuple[np.ndarray, ...]
    hour_stay_indices: tuple[np.ndarray, ...]
    hour_probs: tuple[np.ndarray, ...]

    @classmethod
    def from_arrays(
        cls,
        stay_ids: np.ndarray,
        hour_index: np.ndarray,
        probs: np.ndarray,
    ) -> "PreparedQueueData":
        stays = np.asarray(stay_ids).reshape(-1)
        hours = np.asarray(hour_index, dtype=np.float64).reshape(-1)
        p = np.asarray(probs, dtype=np.float64).reshape(-1)
        n = int(stays.size)
        if n == 0:
            raise ValueError("Input arrays must not be empty")
        if hours.size != n or p.size != n:
            raise ValueError(f"Length mismatch: stays={n}, hours={hours.size}, probs={p.size}")
        if not np.all(np.isfinite(hours)):
            raise ValueError("hour_index contains NaN/Inf")
        if not np.all(np.isfinite(p)):
            raise ValueError("probs contains NaN/Inf")

        unique_stays, stay_inv = np.unique(stays, return_inverse=True)
        unique_hours = np.unique(hours)

        # Sort once by hour_index to slice contiguously in O(N log N) instead of H full scans
        order = np.argsort(hours, kind="mergesort")
        sorted_hours = hours[order]
        boundaries = np.searchsorted(sorted_hours, unique_hours, side="left")
        ends = np.append(boundaries[1:], n)

        row_slices: list[np.ndarray] = []
        stay_slices: list[np.ndarray] = []
        prob_slices: list[np.ndarray] = []
        for start, end in zip(boundaries, ends):
            r_idx = order[start:end]
            s_idx = stay_inv[r_idx]
            if s_idx.size > 1:
                s_sorted = np.sort(s_idx)
                if np.any(s_sorted[1:] == s_sorted[:-1]):
                    raise ValueError(
                        f"Duplicate stay_id detected within hour_index={sorted_hours[start]}"
                    )
            row_slices.append(r_idx)
            stay_slices.append(s_idx)
            prob_slices.append(p[r_idx])

        return cls(
            n_rows=n,
            n_stays=int(unique_stays.size),
            unique_stay_ids=unique_stays,
            stay_inverse=stay_inv.astype(np.int64, copy=False),
            unique_hours=unique_hours,
            hour_row_indices=tuple(row_slices),
            hour_stay_indices=tuple(stay_slices),
            hour_probs=tuple(prob_slices),
        )


@dataclass
class QueueSimulationResult:
    """Output of a causal forward review-queue simulation."""

    config: QueuePolicyConfig
    actions: np.ndarray
    reasons: np.ndarray
    suppressed_mask: np.ndarray
    marginal_utilities: np.ndarray
    unique_stay_ids: np.ndarray
    stay_alerted: np.ndarray
    stay_reviewed: np.ndarray
    stay_escalated: np.ndarray
    n_rows: int
    n_alerts: int
    n_reviews: int
    n_escalations: int
    alerts_per_1k: float
    reviews_per_1k: float
    escalations_per_1k: float


def simulate_review_queue(
    stay_ids: np.ndarray | None,
    hour_index: np.ndarray | None,
    probs: np.ndarray | None,
    config: QueuePolicyConfig,
    *,
    prepared: PreparedQueueData | None = None,
    compute_utilities: bool = True,
) -> QueueSimulationResult:
    """Run causal forward simulation across sorted hours for D0 / D1 / D2 / D2-Dual.

    Parameters
    ----------
    stay_ids, hour_index, probs : array-like of shape (N,), optional when ``prepared`` is supplied.
    config : QueuePolicyConfig
        Frozen policy configuration.
    prepared : PreparedQueueData, optional
        Pre-indexed cohort data for fast repeated simulation (bisection / grid search).
    compute_utilities : bool, default=True
        Whether to compute per-row ``marginal_utilities`` array (can skip inside inner
        calibration loops for additional speed).
    """
    if prepared is None:
        if stay_ids is None or hour_index is None or probs is None:
            raise ValueError("Must provide (stay_ids, hour_index, probs) or prepared")
        prep = PreparedQueueData.from_arrays(stay_ids, hour_index, probs)
    else:
        prep = prepared

    n = prep.n_rows
    n_stays = prep.n_stays

    actions = np.zeros(n, dtype=np.int8)
    reasons = np.zeros(n, dtype=np.int8)
    suppressed_mask = np.zeros(n, dtype=bool)
    utilities = np.zeros(n, dtype=np.float64) if compute_utilities else np.empty(0, dtype=np.float64)

    alerted = np.zeros(n_stays, dtype=bool)
    last_alert_h = np.full(n_stays, -np.inf, dtype=np.float64)
    last_alert_p = np.zeros(n_stays, dtype=np.float64)

    stay_reviewed = np.zeros(n_stays, dtype=bool)
    stay_escalated = np.zeros(n_stays, dtype=bool)

    mode = config.mode
    tau = float(config.tau)
    tau_high = float(config.tau_high) if config.tau_high is not None else float("inf")
    sil_h = 0.0 if mode == "D0" else float(config.silence_hours)
    j_delta = 0.0 if mode == "D0" else (float("inf") if mode == "D1" else float(config.jump_delta))
    rho = float(config.rho)
    is_dual = mode == "D2-Dual"

    for h, r_idx, s_idx, p_h in zip(
        prep.unique_hours,
        prep.hour_row_indices,
        prep.hour_stay_indices,
        prep.hour_probs,
    ):
        h_val = float(h)
        alt_h = alerted[s_idx]
        # last_alert_h is initialized to -inf, so h_val - last_alert_h == +inf when ~alt_h
        tsa_h = h_val - last_alert_h[s_idx]
        lp_h = last_alert_p[s_idx]

        if compute_utilities:
            utilities[r_idx] = marginal_utility(
                p_h,
                alt_h,
                tsa_h,
                lp_h,
                silence_hours=sil_h,
                jump_delta=j_delta,
                rho=rho,
            )

        above_tau = p_h >= tau
        if mode == "D0":
            sil_exp_h = alt_h
            jump_h = np.zeros_like(alt_h)
            eligible = np.ones_like(alt_h)
        else:
            sil_exp_h = alt_h & (tsa_h > sil_h)
            jump_h = alt_h & (~sil_exp_h) & ((p_h - lp_h) > j_delta)
            eligible = (~alt_h) | sil_exp_h | jump_h

        triggered = eligible & above_tau
        suppressed_mask[r_idx] = above_tau & (~eligible)

        if np.any(triggered):
            if is_dual:
                esc_h = triggered & (p_h >= tau_high)
                rev_h = triggered & (~esc_h)
                act_h = np.zeros(p_h.size, dtype=np.int8)
                act_h[rev_h] = ACTION_REVIEW
                act_h[esc_h] = ACTION_ESCALATE
                actions[r_idx] = act_h
                if np.any(rev_h):
                    stay_reviewed[s_idx[rev_h]] = True
                if np.any(esc_h):
                    stay_escalated[s_idx[esc_h]] = True
            else:
                act_h = triggered.astype(np.int8)
                actions[r_idx] = act_h
                stay_reviewed[s_idx[triggered]] = True

            # Record trigger reason per triggered row
            rsn_h = np.zeros(p_h.size, dtype=np.int8)
            rsn_h[triggered & (~alt_h)] = REASON_FIRST_ALERT
            rsn_h[triggered & sil_exp_h] = REASON_SILENCE_EXPIRED
            rsn_h[triggered & jump_h] = REASON_RISK_JUMP
            reasons[r_idx] = rsn_h

            # Causal state transition for triggered stays
            trig_stays = s_idx[triggered]
            alerted[trig_stays] = True
            last_alert_h[trig_stays] = h_val
            last_alert_p[trig_stays] = p_h[triggered]

    n_reviews = int(np.count_nonzero(actions == ACTION_REVIEW))
    n_escalations = int(np.count_nonzero(actions == ACTION_ESCALATE))
    n_alerts = n_reviews + n_escalations
    scale = 1000.0 / float(n)

    return QueueSimulationResult(
        config=config,
        actions=actions,
        reasons=reasons,
        suppressed_mask=suppressed_mask,
        marginal_utilities=utilities,
        unique_stay_ids=prep.unique_stay_ids,
        stay_alerted=alerted,
        stay_reviewed=stay_reviewed,
        stay_escalated=stay_escalated,
        n_rows=n,
        n_alerts=n_alerts,
        n_reviews=n_reviews,
        n_escalations=n_escalations,
        alerts_per_1k=float(n_alerts * scale),
        reviews_per_1k=float(n_reviews * scale),
        escalations_per_1k=float(n_escalations * scale),
    )


def _fast_dev_event_coverage(
    actions: np.ndarray,
    pos_stay_inv: np.ndarray,
    pos_row_idx: np.ndarray,
    n_pos_events: int,
) -> float:
    if n_pos_events == 0:
        return 0.0
    trig = actions[pos_row_idx] >= 1
    if not np.any(trig):
        return 0.0
    captured = np.unique(pos_stay_inv[trig]).size
    return float(captured) / float(n_pos_events)


def calibrate_threshold_for_budget(
    dev_stay_ids: np.ndarray | None,
    dev_hours: np.ndarray | None,
    dev_probs: np.ndarray | None,
    policy_template: QueuePolicyConfig,
    target_alerts_per_1k: float,
    *,
    dev_y: np.ndarray | None = None,
    n_bisect: int = 28,
    polish_steps: int = 9,
    prepared: PreparedQueueData | None = None,
) -> tuple[QueuePolicyConfig, dict[str, Any]]:
    """Calibrate threshold ``tau`` strictly on dev to align actual alerts/1k with target ``B``.

    Uses 28-step bisection to lock the threshold interval, followed by a local grid
    polish (handling slight local non-monotonicity in D2 under small ``jump_delta`` and
    small discrete cohorts). Returns ``(calibrated_config, diagnostics_dict)``.
    """
    target = float(target_alerts_per_1k)
    if not np.isfinite(target) or target < 0.0 or target > 1000.0:
        raise ValueError(f"target_alerts_per_1k must be in [0, 1000], got {target_alerts_per_1k!r}")
    if int(n_bisect) < 1:
        raise ValueError("n_bisect must be >= 1")
    if int(polish_steps) < 0:
        raise ValueError("polish_steps must be >= 0")

    prep = (
        PreparedQueueData.from_arrays(dev_stay_ids, dev_hours, dev_probs)  # type: ignore[arg-type]
        if prepared is None
        else prepared
    )

    pos_row_idx: np.ndarray | None = None
    pos_stay_inv: np.ndarray | None = None
    n_pos_events = 0
    if dev_y is not None:
        y_arr = np.asarray(dev_y, dtype=np.float64).reshape(-1)
        if y_arr.size != prep.n_rows:
            raise ValueError(f"dev_y length mismatch: {y_arr.size} vs {prep.n_rows}")
        pos_row_idx = np.flatnonzero(y_arr == 1.0)
        if pos_row_idx.size > 0:
            pos_stay_inv = prep.stay_inverse[pos_row_idx]
            n_pos_events = int(np.unique(pos_stay_inv).size)

    template_tau_high = policy_template.tau_high
    is_dual = policy_template.mode == "D2-Dual"

    def _make_cfg(tau_val: float) -> QueuePolicyConfig:
        if is_dual:
            th = max(float(template_tau_high), float(tau_val))  # type: ignore[arg-type]
            return policy_template.with_thresholds(tau_val, tau_high=th)
        return policy_template.with_thresholds(tau_val)

    def _eval_tau(tau_val: float) -> tuple[QueueSimulationResult, float | None]:
        cfg = _make_cfg(tau_val)
        sim = simulate_review_queue(None, None, None, cfg, prepared=prep, compute_utilities=False)
        cov = (
            _fast_dev_event_coverage(sim.actions, pos_stay_inv, pos_row_idx, n_pos_events)
            if (pos_row_idx is not None and pos_stay_inv is not None)
            else None
        )
        return sim, cov

    # Edge case 1: zero budget -> set tau strictly above maximum probability
    max_p = max(float(np.max(p_h)) for p_h in prep.hour_probs)
    if target == 0.0:
        tau_zero = max(1.0, max_p + 1e-6) if max_p >= 1.0 else 1.0
        sim0, cov0 = _eval_tau(tau_zero)
        cfg0 = sim0.config
        return cfg0, {
            "target_alerts_per_1k": target,
            "actual_alerts_per_1k": sim0.alerts_per_1k,
            "abs_budget_error": abs(sim0.alerts_per_1k - target),
            "n_alerts": sim0.n_alerts,
            "n_reviews": sim0.n_reviews,
            "n_escalations": sim0.n_escalations,
            "n_rows": sim0.n_rows,
            "tau": cfg0.tau,
            "tau_high": cfg0.tau_high,
            "budget_saturated": False,
            "feasible_dual": (not is_dual) or (template_tau_high is not None and cfg0.tau < float(template_tau_high)),
            "dev_event_coverage": cov0,
        }

    # Edge case 2: even tau=0 cannot reach target (e.g., D1 silence=inf at B=100)
    sim_low, cov_low = _eval_tau(0.0)
    if sim_low.alerts_per_1k <= target + 1e-12:
        cfg_low = sim_low.config
        return cfg_low, {
            "target_alerts_per_1k": target,
            "actual_alerts_per_1k": sim_low.alerts_per_1k,
            "abs_budget_error": abs(sim_low.alerts_per_1k - target),
            "n_alerts": sim_low.n_alerts,
            "n_reviews": sim_low.n_reviews,
            "n_escalations": sim_low.n_escalations,
            "n_rows": sim_low.n_rows,
            "tau": cfg_low.tau,
            "tau_high": cfg_low.tau_high,
            "budget_saturated": True,
            "feasible_dual": (not is_dual) or (template_tau_high is not None and cfg_low.tau < float(template_tau_high)),
            "dev_event_coverage": cov_low,
        }

    # Bisection on [0.0, hi_init]
    lo = 0.0
    hi = 1.0 if max_p < 1.0 else (max_p + 1e-6)
    for _ in range(int(n_bisect)):
        mid = 0.5 * (lo + hi)
        sim_m, _ = _eval_tau(mid)
        if sim_m.alerts_per_1k > target:
            lo = mid
        else:
            hi = mid

    # Build local polish candidates around locked bracket [lo, hi]
    candidates: list[float] = [lo, hi]
    if int(polish_steps) > 0:
        is_jump_mode = policy_template.mode in ("D2", "D2-Dual") and np.isfinite(
            policy_template.jump_delta
        )
        rel_span = 0.05 * hi if is_jump_mode else 0.005 * hi
        span = max(min(rel_span, 0.002), 4.0 * (hi - lo), 1e-6)
        left = max(0.0, hi - span)
        right = min(1.0 if max_p < 1.0 else max_p + 1e-6, hi + span)
        candidates.extend(np.linspace(left, right, int(polish_steps)).tolist())

    # Deduplicate while preserving order
    seen: set[float] = set()
    uniq_cands: list[float] = []
    for c in candidates:
        cf = float(c)
        if cf not in seen:
            seen.add(cf)
            uniq_cands.append(cf)

    evaluated: list[tuple[float, QueueSimulationResult, float | None]] = [
        (c, *_eval_tau(c)) for c in uniq_cands
    ]

    compliant = [item for item in evaluated if item[1].alerts_per_1k <= target + 1e-9]
    if compliant:
        # Restrict coverage tie-breaking to candidates strictly matching target budget (within 1.0/1k)
        near_target = [
            item for item in compliant if abs(item[1].alerts_per_1k - target) <= 1.0
        ]
        pool = near_target if near_target else compliant

        def _compliant_key(item: tuple[float, QueueSimulationResult, float | None]) -> tuple[float, float, float]:
            tau_c, sim_c, cov_c = item
            cov_score = float(cov_c) if cov_c is not None else 0.0
            closeness = -abs(sim_c.alerts_per_1k - target)
            return (cov_score, closeness, tau_c) if (cov_c is not None and near_target) else (closeness, cov_score, tau_c)

        best_tau, best_sim, best_cov = max(pool, key=_compliant_key)
    else:
        best_tau, best_sim, best_cov = min(
            evaluated, key=lambda item: (abs(item[1].alerts_per_1k - target), -item[0])
        )

    best_cfg = best_sim.config
    feasible_dual = (not is_dual) or (
        template_tau_high is not None and best_cfg.tau < float(template_tau_high) - 1e-12
    )

    return best_cfg, {
        "target_alerts_per_1k": target,
        "actual_alerts_per_1k": best_sim.alerts_per_1k,
        "abs_budget_error": abs(best_sim.alerts_per_1k - target),
        "n_alerts": best_sim.n_alerts,
        "n_reviews": best_sim.n_reviews,
        "n_escalations": best_sim.n_escalations,
        "n_rows": best_sim.n_rows,
        "tau": best_cfg.tau,
        "tau_high": best_cfg.tau_high,
        "budget_saturated": False,
        "feasible_dual": bool(feasible_dual),
        "dev_event_coverage": best_cov,
    }
