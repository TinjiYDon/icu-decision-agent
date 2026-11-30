"""Multi-DOF epsilon-near-optimal dynamic policy set, attribution, and LAR-Policy engine.

Implements Section 3.3 of `docs/OPTIMIZATION_SPEC.md` over the multi-DOF dynamic review
queue parameter space ``Theta`` (D2 ``(tau(B), T_sil, delta)`` and D2-Dual
``(tau_low, tau_high, T_sil, delta)``), eliminating single-threshold Top-K degeneracy:

- ``evaluate_dynamic_policy_grid``:
  Calibrates thresholds on ``dev`` at budget ``B`` across the multi-DOF grid and scores
  every candidate under a given label vector ``y`` (both event first-capture count and
  event-level expected clinical cost).
- ``compute_dev_one_se_bandwidth``:
  Patient-level (``subject_id``) cluster bootstrap 1-SE bandwidth ``epsilon_1SE`` around
  the dev-optimal policy ``theta*``.
- ``extract_epsilon_policy_set``:
  Extracts ``R_eps(y) = { theta in Theta_feas | J_dev(theta; y) >= J*_dev(y) - eps }``.
- ``analyze_label_coarsening_attribution``:
  Computes stay-level deduplicated review/alert sets ``S_rev(theta) in {0,1}^{N_stays}``,
  consensus & contested sets, ``D_within(eps)`` vs ``D_cross(eps, g)``, attribution verdict
  ``D_cross > D_within``, and LARE Experiment A (evaluation shift) + Experiment B
  (selection transfer evaluated on unified ``y_exact``).
- ``select_lar_dynamic_policy``:
  Multi-DOF min-max robust LAR-Policy selection minimizing
  ``max(cost_exact, cost_coarse)`` with max-regret reporting.

Pure algorithm module (L3 `domain/`): NumPy only, no DB, no UI.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from domain.decision.event_metrics import (
    evaluate_event_queue,
    paired_bootstrap_event_delta,
)
from domain.decision.review_queue import (
    ACTION_ESCALATE,
    ACTION_REVIEW,
    PreparedQueueData,
    QueuePolicyConfig,
    QueueSimulationResult,
    calibrate_threshold_for_budget,
    simulate_review_queue,
)

__all__ = [
    "DEFAULT_D2_JUMP_GRID",
    "DEFAULT_D2_SILENCE_GRID",
    "analyze_label_coarsening_attribution",
    "compute_dev_one_se_bandwidth",
    "dynamic_expected_cost",
    "evaluate_dynamic_policy_grid",
    "extract_epsilon_policy_set",
    "pairwise_jaccard_matrix",
    "select_lar_dynamic_policy",
    "stay_level_jaccard",
    "summarize_stay_policy_set",
]

TOL = 1e-12

DEFAULT_D2_SILENCE_GRID: tuple[float, ...] = (0.0, 2.0, 4.0, 6.0, 12.0, float("inf"))
DEFAULT_D2_JUMP_GRID: tuple[float, ...] = (0.05, 0.10, 0.15, 0.25, float("inf"))


def stay_level_jaccard(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    """Stay-level deduplicated Jaccard similarity; two empty sets yield ``1.0``."""
    a = np.asarray(mask_a, dtype=bool).reshape(-1)
    b = np.asarray(mask_b, dtype=bool).reshape(-1)
    if a.size != b.size:
        raise ValueError(f"mask length mismatch: {a.size} vs {b.size}")
    union = int(np.count_nonzero(a | b))
    if union == 0:
        return 1.0
    return float(np.count_nonzero(a & b) / union)


def pairwise_jaccard_matrix(
    masks_a: np.ndarray, masks_b: np.ndarray | None = None
) -> np.ndarray:
    """Fast vectorized pairwise Jaccard matrix between boolean mask rows ``(M1, K)`` and ``(M2, K)``."""
    a = np.asarray(masks_a, dtype=bool)
    if a.ndim != 2:
        raise ValueError(f"masks_a must be 2D (M, N_stays), got shape {a.shape}")
    b = a if masks_b is None else np.asarray(masks_b, dtype=bool)
    if b.ndim != 2 or b.shape[1] != a.shape[1]:
        raise ValueError(f"masks_b shape mismatch: {b.shape} vs {a.shape}")
    if a.shape[0] == 0 or b.shape[0] == 0:
        return np.empty((a.shape[0], b.shape[0]), dtype=np.float64)

    af = a.astype(np.float64)
    bf = b.astype(np.float64)
    inter = af @ bf.T
    sum_a = af.sum(axis=1)[:, None]
    sum_b = bf.sum(axis=1)[None, :]
    union = sum_a + sum_b - inter
    return np.divide(inter, union, out=np.ones_like(inter), where=union > 0.0)


def _extract_stay_mask(sim: QueueSimulationResult, mask_kind: str = "alerted") -> np.ndarray:
    if mask_kind == "alerted":
        return sim.stay_alerted
    if mask_kind == "reviewed":
        return sim.stay_reviewed
    if mask_kind == "escalated":
        return sim.stay_escalated
    raise ValueError(f"mask_kind must be 'alerted', 'reviewed', or 'escalated', got {mask_kind!r}")


def dynamic_expected_cost(
    stay_ids: np.ndarray,
    y: np.ndarray,
    actions: np.ndarray,
    *,
    cost_fn: float = 4.0,
    cost_fp: float = 1.0,
    review_cost: float = 0.2,
    prepared: PreparedQueueData | None = None,
) -> dict[str, float | int]:
    """Per-stay normalized dynamic expected clinical cost generalizing `lar_policy.expected_cost`.

    .. math::
        \\mathrm{Cost}_{\\mathrm{dyn}}(\\theta; y) = \\frac{1}{|\\mathcal{S}|}
        \\bigl( c_{\\mathrm{FN}} N_{\\mathrm{missed}}(y)
             + c_{\\mathrm{FP}} N_{\\mathrm{FP\\text{-}esc}}(\\theta; y)
             + c_{\\mathrm{rev}} N_{\\mathrm{rev}}(\\theta) \\bigr)

    where ``N_missed(y)`` is the count of distinct positive stays with no alert inside
    their positive window ``P_s(y)``, ``N_FP-esc = count((y == 0) & (actions == 2))``,
    and ``N_rev = count(actions == 1)``. On a single-hour cohort (``|S| == N``) under
    three-zone ``D2-Dual``, this degenerates identically to ``lar_policy.expected_cost``.
    """
    for name, val in (("cost_fn", cost_fn), ("cost_fp", cost_fp), ("review_cost", review_cost)):
        if not np.isfinite(float(val)) or float(val) < 0.0:
            raise ValueError(f"{name} must be finite and >= 0")

    y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
    act = np.asarray(actions, dtype=np.int8).reshape(-1)
    if prepared is not None:
        n_stays = prepared.n_stays
        stay_inv = prepared.stay_inverse
        if y_arr.size != prepared.n_rows or act.size != prepared.n_rows:
            raise ValueError("y/actions length mismatch with prepared data")
    else:
        stays = np.asarray(stay_ids).reshape(-1)
        if not (stays.size == y_arr.size == act.size) or stays.size == 0:
            raise ValueError("stay_ids, y, actions must be non-empty and equal length")
        uniq_stays, stay_inv = np.unique(stays, return_inverse=True)
        n_stays = int(uniq_stays.size)

    pos_mask = y_arr == 1.0
    is_alert = act >= 1
    stay_pos = np.zeros(n_stays, dtype=bool)
    stay_cap = np.zeros(n_stays, dtype=bool)
    if np.any(pos_mask):
        stay_pos[stay_inv[pos_mask]] = True
        cap_mask = pos_mask & is_alert
        if np.any(cap_mask):
            stay_cap[stay_inv[cap_mask]] = True

    n_events = int(np.count_nonzero(stay_pos))
    n_captured = int(np.count_nonzero(stay_cap))
    n_missed = n_events - n_captured
    n_fp_esc = int(np.count_nonzero((~pos_mask) & (act == ACTION_ESCALATE)))
    n_reviews = int(np.count_nonzero(act == ACTION_REVIEW))

    cost = (
        float(cost_fn) * n_missed
        + float(cost_fp) * n_fp_esc
        + float(review_cost) * n_reviews
    ) / float(n_stays)

    return {
        "expected_cost": float(cost),
        "n_stays": n_stays,
        "n_events": n_events,
        "n_captured_events": n_captured,
        "n_missed_events": n_missed,
        "event_coverage": float(n_captured / n_events) if n_events > 0 else float("nan"),
        "n_fp_escalations": n_fp_esc,
        "n_reviews": n_reviews,
    }


def _build_policy_id(cfg: QueuePolicyConfig) -> str:
    sil_s = "inf" if not np.isfinite(cfg.silence_hours) else f"{cfg.silence_hours:g}"
    jmp_s = "inf" if not np.isfinite(cfg.jump_delta) else f"{cfg.jump_delta:g}"
    if cfg.mode == "D2-Dual":
        th_s = f"{cfg.tau_high:.4f}" if cfg.tau_high is not None else "none"
        return f"D2-Dual|sil={sil_s}|jmp={jmp_s}|th={th_s}"
    return f"{cfg.mode}|sil={sil_s}|jmp={jmp_s}"


def evaluate_dynamic_policy_grid(
    dev_stay_ids: np.ndarray,
    dev_hours: np.ndarray,
    dev_probs: np.ndarray,
    dev_y: np.ndarray,
    *,
    budget_per_1k: float = 50.0,
    space: str = "D2",
    silence_grid: Sequence[float] = DEFAULT_D2_SILENCE_GRID,
    jump_grid: Sequence[float] = DEFAULT_D2_JUMP_GRID,
    tau_high_grid: Sequence[float] | None = None,
    max_escalations_per_1k: float | None = None,
    budget_tol: float = 1.0,
    rho: float = 0.5,
    cost_fn: float = 4.0,
    cost_fp: float = 1.0,
    review_cost: float = 0.2,
    n_bisect: int = 24,
    polish_steps: int = 7,
    prepared_dev: PreparedQueueData | None = None,
) -> list[dict[str, Any]]:
    """Enumerate and calibrate the multi-DOF dynamic policy space on ``dev`` under label ``dev_y``.

    Parameters
    ----------
    space : {"D2", "D2-Dual"}, default="D2"
        - ``"D2"``: enumerates ``(T_sil, delta)`` (deduplicating ``T_sil == 0`` to one D0
          candidate and ``delta == inf`` to D1), calibrating ``tau(B)`` on dev.
        - ``"D2-Dual"``: enumerates ``(tau_low(B), tau_high, T_sil, delta)``, calibrating
          ``tau_low`` once per ``(T_sil, delta)`` and sweeping ``tau_high > tau_low``.
    """
    if space not in ("D2", "D2-Dual"):
        raise ValueError(f"space must be 'D2' or 'D2-Dual', got {space!r}")

    prep = (
        PreparedQueueData.from_arrays(dev_stay_ids, dev_hours, dev_probs)
        if prepared_dev is None
        else prepared_dev
    )
    y_arr = np.asarray(dev_y, dtype=np.float64).reshape(-1)
    if y_arr.size != prep.n_rows:
        raise ValueError(f"dev_y length mismatch: {y_arr.size} vs {prep.n_rows}")

    # Build deduplicated (mode, T_sil, delta) dynamics templates
    dynamics: list[tuple[str, float, float]] = []
    seen_dyn: set[tuple[str, float, float]] = set()
    for sil in silence_grid:
        sil_f = float(sil)
        if sil_f == 0.0:
            if space == "D2":
                key = ("D0", 0.0, 0.0)
            else:
                key = ("D2-Dual", 0.0, float("inf"))
            if key not in seen_dyn:
                seen_dyn.add(key)
                dynamics.append(key)
            continue
        for jmp in jump_grid:
            jmp_f = float(jmp)
            if space == "D2":
                mode = "D1" if not np.isfinite(jmp_f) else "D2"
            else:
                mode = "D2-Dual"
            key = (mode, sil_f, jmp_f)
            if key not in seen_dyn:
                seen_dyn.add(key)
                dynamics.append(key)

    records: list[dict[str, Any]] = []

    if space == "D2":
        for mode, sil_f, jmp_f in dynamics:
            tpl = QueuePolicyConfig(
                mode=mode, tau=0.5, silence_hours=sil_f, jump_delta=jmp_f, rho=rho
            )
            cfg, cal_info = calibrate_threshold_for_budget(
                None, None, None, tpl, budget_per_1k,
                dev_y=y_arr, n_bisect=n_bisect, polish_steps=polish_steps, prepared=prep,
            )
            sim = simulate_review_queue(None, None, None, cfg, prepared=prep, compute_utilities=False)
            cost_info = dynamic_expected_cost(
                dev_stay_ids, y_arr, sim.actions,
                cost_fn=cost_fn, cost_fp=cost_fp, review_cost=review_cost, prepared=prep,
            )
            n_alerted_stays = int(np.count_nonzero(sim.stay_alerted))
            dup_rate = (
                float((sim.n_alerts - n_alerted_stays) / sim.n_alerts) if sim.n_alerts > 0 else 0.0
            )
            feasible = bool(sim.alerts_per_1k <= float(budget_per_1k) + float(budget_tol))
            records.append({
                "policy_id": _build_policy_id(cfg),
                "config": cfg,
                "mode": cfg.mode,
                "tau": float(cfg.tau),
                "tau_low": float(cfg.tau),
                "tau_high": None,
                "silence_hours": float(cfg.silence_hours),
                "jump_delta": float(cfg.jump_delta),
                "dev_alerts_per_1k": float(sim.alerts_per_1k),
                "dev_reviews_per_1k": float(sim.reviews_per_1k),
                "dev_escalations_per_1k": float(sim.escalations_per_1k),
                "dev_duplicate_alert_rate": dup_rate,
                "dev_n_events": int(cost_info["n_events"]),
                "dev_captured_events": float(cost_info["n_captured_events"]),
                "dev_missed_events": int(cost_info["n_missed_events"]),
                "dev_event_coverage": float(cost_info["event_coverage"]),
                "dev_expected_cost": float(cost_info["expected_cost"]),
                "dev_neg_cost": -float(cost_info["expected_cost"]),
                "budget_saturated": bool(cal_info["budget_saturated"]),
                "feasible": feasible,
            })
        return records

    # space == "D2-Dual": calibrate tau_low once per (T_sil, delta), then sweep tau_high
    p_all = np.asarray(dev_probs, dtype=np.float64).reshape(-1)
    if tau_high_grid is None:
        # Sensible upper quantiles spanning escalation regimes
        q_vals = np.quantile(p_all, [0.95, 0.97, 0.985, 0.993, 0.997])
        th_grid = sorted({round(float(x), 6) for x in q_vals} | {1.0})
    else:
        th_grid = [float(x) for x in tau_high_grid]

    for _, sil_f, jmp_f in dynamics:
        # Total triggered alerts depend only on (tau_low, T_sil, delta)
        base_mode = "D0" if sil_f == 0.0 else ("D1" if not np.isfinite(jmp_f) else "D2")
        tpl_base = QueuePolicyConfig(
            mode=base_mode, tau=0.5, silence_hours=sil_f, jump_delta=jmp_f, rho=rho
        )
        cal_base, cal_info = calibrate_threshold_for_budget(
            None, None, None, tpl_base, budget_per_1k,
            dev_y=y_arr, n_bisect=n_bisect, polish_steps=polish_steps, prepared=prep,
        )
        tau_low = float(cal_base.tau)

        for th in th_grid:
            if th <= tau_low + 1e-12:
                continue
            cfg = QueuePolicyConfig(
                mode="D2-Dual",
                tau=tau_low,
                tau_high=float(th),
                silence_hours=sil_f,
                jump_delta=jmp_f,
                rho=rho,
            )
            sim = simulate_review_queue(None, None, None, cfg, prepared=prep, compute_utilities=False)
            cost_info = dynamic_expected_cost(
                dev_stay_ids, y_arr, sim.actions,
                cost_fn=cost_fn, cost_fp=cost_fp, review_cost=review_cost, prepared=prep,
            )
            n_alerted_stays = int(np.count_nonzero(sim.stay_alerted))
            dup_rate = (
                float((sim.n_alerts - n_alerted_stays) / sim.n_alerts) if sim.n_alerts > 0 else 0.0
            )
            feasible = bool(sim.alerts_per_1k <= float(budget_per_1k) + float(budget_tol))
            if max_escalations_per_1k is not None:
                feasible = feasible and bool(sim.escalations_per_1k <= float(max_escalations_per_1k) + TOL)
            records.append({
                "policy_id": _build_policy_id(cfg),
                "config": cfg,
                "mode": cfg.mode,
                "tau": tau_low,
                "tau_low": tau_low,
                "tau_high": float(th),
                "silence_hours": sil_f,
                "jump_delta": jmp_f,
                "dev_alerts_per_1k": float(sim.alerts_per_1k),
                "dev_reviews_per_1k": float(sim.reviews_per_1k),
                "dev_escalations_per_1k": float(sim.escalations_per_1k),
                "dev_duplicate_alert_rate": dup_rate,
                "dev_n_events": int(cost_info["n_events"]),
                "dev_captured_events": float(cost_info["n_captured_events"]),
                "dev_missed_events": int(cost_info["n_missed_events"]),
                "dev_event_coverage": float(cost_info["event_coverage"]),
                "dev_expected_cost": float(cost_info["expected_cost"]),
                "dev_neg_cost": -float(cost_info["expected_cost"]),
                "budget_saturated": bool(cal_info["budget_saturated"]),
                "feasible": feasible,
            })

    return records


def extract_epsilon_policy_set(
    records: Sequence[dict[str, Any]],
    epsilon: float,
    *,
    score_key: str = "dev_captured_events",
    higher_is_better: bool = True,
) -> list[dict[str, Any]]:
    """Extract ``R_eps(y) = { theta in Theta_feas | J(theta) >= J* - eps }`` (or ``<= J* + eps``)."""
    eps = float(epsilon)
    if not np.isfinite(eps) or eps < 0.0:
        raise ValueError(f"epsilon must be finite and >= 0, got {epsilon!r}")

    feasible = [r for r in records if bool(r.get("feasible", False))]
    if not feasible:
        return []

    if higher_is_better:
        opt = max(float(r[score_key]) for r in feasible)
        return [r for r in feasible if float(r[score_key]) >= opt - eps - TOL]
    opt = min(float(r[score_key]) for r in feasible)
    return [r for r in feasible if float(r[score_key]) <= opt + eps + TOL]


def compute_dev_one_se_bandwidth(
    dev_stay_ids: np.ndarray,
    dev_subject_ids: np.ndarray,
    dev_hours: np.ndarray,
    dev_probs: np.ndarray,
    dev_y: np.ndarray,
    best_config: QueuePolicyConfig,
    *,
    score_key: str = "dev_captured_events",
    cost_fn: float = 4.0,
    cost_fp: float = 1.0,
    review_cost: float = 0.2,
    n_boot: int = 1000,
    seed: int = 42,
    prepared_dev: PreparedQueueData | None = None,
) -> float:
    """Compute subject-level cluster-bootstrap 1-SE bandwidth ``epsilon_1SE`` on ``dev``.

    - For ``score_key == "dev_captured_events"``: returns ``SE(event_coverage) * N_events``
      (in event-count units, removing nuisance variance from random total event counts).
    - For ``score_key == "dev_event_coverage"``: returns ``SE(event_coverage)``.
    - For ``score_key in ("dev_expected_cost", "dev_neg_cost")``: returns ``SE(expected_cost)``.
    """
    if int(n_boot) < 2:
        raise ValueError("n_boot must be >= 2 for 1-SE estimation")

    prep = (
        PreparedQueueData.from_arrays(dev_stay_ids, dev_hours, dev_probs)
        if prepared_dev is None
        else prepared_dev
    )
    sim = simulate_review_queue(None, None, None, best_config, prepared=prep, compute_utilities=False)
    y_arr = np.asarray(dev_y, dtype=np.float64).reshape(-1)
    subjs = np.asarray(dev_subject_ids).reshape(-1)
    uniq_subjs, subj_inv = np.unique(subjs, return_inverse=True)
    n_subjs = int(uniq_subjs.size)

    # Stay-to-subject mapping aligned with prep.stay_inverse
    first_pos = np.empty(prep.n_stays, dtype=np.int64)
    first_pos[prep.stay_inverse] = np.arange(prep.n_rows, dtype=np.int64)
    stay_to_subj = subj_inv[first_pos]

    pos_mask = y_arr == 1.0
    act = sim.actions
    stay_pos = np.zeros(prep.n_stays, dtype=bool)
    stay_cap = np.zeros(prep.n_stays, dtype=bool)
    if np.any(pos_mask):
        stay_pos[prep.stay_inverse[pos_mask]] = True
        cap_mask = pos_mask & (act >= 1)
        if np.any(cap_mask):
            stay_cap[prep.stay_inverse[cap_mask]] = True

    subj_stays = np.bincount(stay_to_subj, minlength=n_subjs).astype(np.float64)
    subj_events = np.bincount(stay_to_subj, weights=stay_pos, minlength=n_subjs)
    subj_cap = np.bincount(stay_to_subj, weights=stay_cap, minlength=n_subjs)
    subj_missed = subj_events - subj_cap
    subj_fp_esc = np.bincount(subj_inv, weights=(~pos_mask) & (act == ACTION_ESCALATE), minlength=n_subjs)
    subj_rev = np.bincount(subj_inv, weights=(act == ACTION_REVIEW), minlength=n_subjs)

    n_events_total = float(subj_events.sum())
    mat = np.column_stack([subj_stays, subj_events, subj_cap, subj_missed, subj_fp_esc, subj_rev])

    rng = np.random.default_rng(int(seed))
    n_b = int(n_boot)
    vals = np.empty(n_b, dtype=np.float64)
    chunk = min(n_b, 250)
    for start in range(0, n_b, chunk):
        end = min(n_b, start + chunk)
        m_c = end - start
        W = np.empty((m_c, n_subjs), dtype=np.float64)
        for i in range(m_c):
            W[i] = np.bincount(rng.integers(0, n_subjs, size=n_subjs), minlength=n_subjs)
        tot = W @ mat
        if score_key == "dev_captured_events":
            cov = np.divide(tot[:, 2], tot[:, 1], out=np.full(m_c, np.nan), where=tot[:, 1] > 0)
            vals[start:end] = cov * n_events_total
        elif score_key == "dev_event_coverage":
            vals[start:end] = np.divide(tot[:, 2], tot[:, 1], out=np.full(m_c, np.nan), where=tot[:, 1] > 0)
        elif score_key in ("dev_expected_cost", "dev_neg_cost"):
            cost_num = float(cost_fn) * tot[:, 3] + float(cost_fp) * tot[:, 4] + float(review_cost) * tot[:, 5]
            vals[start:end] = np.divide(cost_num, tot[:, 0], out=np.full(m_c, np.nan), where=tot[:, 0] > 0)
        else:
            raise ValueError(f"Unsupported score_key for 1-SE bandwidth: {score_key!r}")

    finite = vals[np.isfinite(vals)]
    if finite.size < 2:
        return 0.0
    return float(np.std(finite, ddof=1))


def summarize_stay_policy_set(
    policy_records: Sequence[dict[str, Any]],
    *,
    prepared_test: PreparedQueueData,
    mask_kind: str = "alerted",
) -> dict[str, Any]:
    """Summarize stay-level deduplicated consensus/contested sets & internal dispersion on ``test``."""
    n_stays = prepared_test.n_stays
    n_pol = len(policy_records)
    if n_pol == 0:
        return {
            "n_policies": 0,
            "n_stays": n_stays,
            "n_consensus_stays": 0,
            "n_union_stays": 0,
            "n_contested_stays": 0,
            "consensus_rate": 0.0,
            "contested_rate": 0.0,
            "contested_share_of_cohort": 0.0,
            "min_within_jaccard": None,
            "d_within": None,
            "stay_masks": np.empty((0, n_stays), dtype=bool),
            "consensus_mask": np.zeros(n_stays, dtype=bool),
            "contested_mask": np.zeros(n_stays, dtype=bool),
            "policy_ids": [],
        }

    masks = np.empty((n_pol, n_stays), dtype=bool)
    policy_ids: list[str] = []
    for i, rec in enumerate(policy_records):
        cfg = rec["config"]
        sim = simulate_review_queue(None, None, None, cfg, prepared=prepared_test, compute_utilities=False)
        masks[i] = _extract_stay_mask(sim, mask_kind=mask_kind)
        policy_ids.append(str(rec.get("policy_id", _build_policy_id(cfg))))

    consensus = np.all(masks, axis=0)
    union = np.any(masks, axis=0)
    contested = union & (~consensus)

    n_cons = int(np.count_nonzero(consensus))
    n_union = int(np.count_nonzero(union))
    n_cont = int(np.count_nonzero(contested))

    jmat = pairwise_jaccard_matrix(masks, masks)
    min_j = float(np.min(jmat))
    d_within = float(1.0 - min_j)

    return {
        "n_policies": n_pol,
        "n_stays": n_stays,
        "n_consensus_stays": n_cons,
        "n_union_stays": n_union,
        "n_contested_stays": n_cont,
        "consensus_rate": float(n_cons / n_stays) if n_stays > 0 else 0.0,
        "contested_rate": float(n_cont / n_union) if n_union > 0 else 0.0,
        "contested_share_of_cohort": float(n_cont / n_stays) if n_stays > 0 else 0.0,
        "min_within_jaccard": min_j,
        "d_within": d_within,
        "stay_masks": masks,
        "consensus_mask": consensus,
        "contested_mask": contested,
        "policy_ids": policy_ids,
    }


def _pick_best_record(
    records: Sequence[dict[str, Any]],
    *,
    score_key: str,
    higher_is_better: bool,
) -> dict[str, Any] | None:
    feasible = [r for r in records if bool(r.get("feasible", False))]
    if not feasible:
        return None
    if higher_is_better:
        # Tie-break by lower expected cost, then lower duplicate rate
        return max(
            feasible,
            key=lambda r: (
                round(float(r[score_key]), 12),
                -round(float(r["dev_expected_cost"]), 12),
                -round(float(r["dev_duplicate_alert_rate"]), 12),
            ),
        )
    return min(
        feasible,
        key=lambda r: (
            round(float(r[score_key]), 12),
            -round(float(r["dev_captured_events"]), 12),
            round(float(r["dev_duplicate_alert_rate"]), 12),
        ),
    )


def analyze_label_coarsening_attribution(
    exact_grid_records: Sequence[dict[str, Any]],
    coarse_grid_records: Sequence[dict[str, Any]],
    *,
    test_stay_ids: np.ndarray,
    test_subject_ids: np.ndarray,
    test_hours: np.ndarray,
    test_probs: np.ndarray,
    y_test_exact: np.ndarray,
    y_test_coarse: np.ndarray,
    epsilons: Sequence[float] = (0.0, 1.0, 2.0, 5.0),
    one_se_epsilon: float | None = None,
    score_key: str = "dev_captured_events",
    higher_is_better: bool = True,
    mask_kind: str = "alerted",
    cost_fn: float = 4.0,
    cost_fp: float = 1.0,
    review_cost: float = 0.2,
    lead_time_test: np.ndarray | None = None,
    n_boot: int = 0,
    seed: int = 42,
    prepared_test: PreparedQueueData | None = None,
) -> dict[str, Any]:
    """Run LARE Experiment A, Experiment B, and ``D_cross vs D_within`` attribution on ``test``.

    - **Experiment A (Evaluation Shift)**: freezes ``theta*_exact`` and compares its
      evaluation under ``y_test_coarse`` vs ``y_test_exact``.
    - **Experiment B (Selection Transfer)**: runs ``theta*_exact`` and ``theta*_coarse``
      on ``test`` and evaluates BOTH against ground-truth ``y_test_exact``, reporting
      ``delta_cov_exact``, ``delta_cost_exact``, stay-level Jaccard, and optional
      patient-level paired bootstrap CI.
    - **Multiplicity Attribution (per ``epsilon``)**: compares
      ``D_within(eps) = 1 - min_{R_eps(exact)} Jaccard`` against
      ``D_cross(eps, g) = 1 - max_{R_eps(exact) x R_eps(coarse)} Jaccard``, setting
      ``attributed_to_coarsening = (D_cross > D_within)``.
    """
    prep_te = (
        PreparedQueueData.from_arrays(test_stay_ids, test_hours, test_probs)
        if prepared_test is None
        else prepared_test
    )
    y_ex = np.asarray(y_test_exact, dtype=np.int8).reshape(-1)
    y_co = np.asarray(y_test_coarse, dtype=np.int8).reshape(-1)

    best_exact = _pick_best_record(
        exact_grid_records, score_key=score_key, higher_is_better=higher_is_better
    )
    best_coarse = _pick_best_record(
        coarse_grid_records, score_key=score_key, higher_is_better=higher_is_better
    )
    if best_exact is None or best_coarse is None:
        raise ValueError("Both exact_grid_records and coarse_grid_records must contain feasible policies")

    sim_ex = simulate_review_queue(
        None, None, None, best_exact["config"], prepared=prep_te, compute_utilities=False
    )
    sim_co = simulate_review_queue(
        None, None, None, best_coarse["config"], prepared=prep_te, compute_utilities=False
    )

    # Experiment A: frozen exact-optimal policy evaluated under exact vs coarse test labels
    eval_a_exact = evaluate_event_queue(
        test_stay_ids, test_subject_ids, test_hours, y_ex, sim_ex, lead_time_hours=lead_time_test
    )
    eval_a_coarse = evaluate_event_queue(
        test_stay_ids, test_subject_ids, test_hours, y_co, sim_ex, lead_time_hours=None
    )
    cost_a_exact = dynamic_expected_cost(
        test_stay_ids, y_ex, sim_ex.actions,
        cost_fn=cost_fn, cost_fp=cost_fp, review_cost=review_cost, prepared=prep_te,
    )
    cost_a_coarse = dynamic_expected_cost(
        test_stay_ids, y_co, sim_ex.actions,
        cost_fn=cost_fn, cost_fp=cost_fp, review_cost=review_cost, prepared=prep_te,
    )
    experiment_a = {
        "policy_id": best_exact["policy_id"],
        "eval_under_exact": eval_a_exact,
        "eval_under_coarse": eval_a_coarse,
        "cost_under_exact": float(cost_a_exact["expected_cost"]),
        "cost_under_coarse": float(cost_a_coarse["expected_cost"]),
        "eval_shift_coverage": float(eval_a_coarse["event_coverage"] - eval_a_exact["event_coverage"]),
        "eval_shift_cost": float(cost_a_coarse["expected_cost"] - cost_a_exact["expected_cost"]),
    }

    # Experiment B: exact-selected vs coarse-selected evaluated on unified ground-truth y_test_exact
    eval_b_coarse_on_exact = evaluate_event_queue(
        test_stay_ids, test_subject_ids, test_hours, y_ex, sim_co, lead_time_hours=lead_time_test
    )
    cost_b_coarse_on_exact = dynamic_expected_cost(
        test_stay_ids, y_ex, sim_co.actions,
        cost_fn=cost_fn, cost_fp=cost_fp, review_cost=review_cost, prepared=prep_te,
    )
    best_jaccard = stay_level_jaccard(
        _extract_stay_mask(sim_ex, mask_kind=mask_kind),
        _extract_stay_mask(sim_co, mask_kind=mask_kind),
    )
    paired_ci = None
    if int(n_boot) > 0:
        paired_ci = paired_bootstrap_event_delta(
            sim_co, sim_ex, test_stay_ids, test_subject_ids, test_hours, y_ex,
            lead_time_hours=lead_time_test, n_boot=int(n_boot), seed=int(seed),
        )
    experiment_b = {
        "exact_policy_id": best_exact["policy_id"],
        "coarse_policy_id": best_coarse["policy_id"],
        "exact_policy_on_y_exact": eval_a_exact,
        "coarse_policy_on_y_exact": eval_b_coarse_on_exact,
        "delta_coverage_coarse_minus_exact": float(
            eval_b_coarse_on_exact["event_coverage"] - eval_a_exact["event_coverage"]
        ),
        "delta_captured_events": int(
            eval_b_coarse_on_exact["n_captured_events"] - eval_a_exact["n_captured_events"]
        ),
        "delta_cost_coarse_minus_exact": float(
            cost_b_coarse_on_exact["expected_cost"] - cost_a_exact["expected_cost"]
        ),
        "best_policy_stay_jaccard": float(best_jaccard),
        "paired_bootstrap_delta": paired_ci,
    }

    # Epsilon-near-optimal attribution across specified tolerances (+ optional 1-SE)
    eps_items: list[tuple[str, float]] = [(f"eps={float(e):g}", float(e)) for e in epsilons]
    if one_se_epsilon is not None:
        eps_items.append(("eps_1SE", float(one_se_epsilon)))

    attribution_by_eps: dict[str, dict[str, Any]] = {}
    for label_key, eps_val in eps_items:
        r_ex = extract_epsilon_policy_set(
            exact_grid_records, eps_val, score_key=score_key, higher_is_better=higher_is_better
        )
        r_co = extract_epsilon_policy_set(
            coarse_grid_records, eps_val, score_key=score_key, higher_is_better=higher_is_better
        )
        sum_ex = summarize_stay_policy_set(r_ex, prepared_test=prep_te, mask_kind=mask_kind)
        sum_co = summarize_stay_policy_set(r_co, prepared_test=prep_te, mask_kind=mask_kind)

        cross_mat = pairwise_jaccard_matrix(sum_ex["stay_masks"], sum_co["stay_masks"])
        max_cross_j = float(np.max(cross_mat)) if cross_mat.size > 0 else 0.0
        d_cross = float(1.0 - max_cross_j)
        d_within = float(sum_ex["d_within"]) if sum_ex["d_within"] is not None else 0.0
        attributed = bool(d_cross > d_within + TOL)

        attribution_by_eps[label_key] = {
            "epsilon": float(eps_val),
            "n_policies_exact": sum_ex["n_policies"],
            "n_policies_coarse": sum_co["n_policies"],
            "consensus_rate_exact": sum_ex["consensus_rate"],
            "contested_rate_exact": sum_ex["contested_rate"],
            "contested_share_of_cohort_exact": sum_ex["contested_share_of_cohort"],
            "consensus_rate_coarse": sum_co["consensus_rate"],
            "contested_rate_coarse": sum_co["contested_rate"],
            "min_within_jaccard": sum_ex["min_within_jaccard"],
            "max_cross_jaccard": max_cross_j,
            "d_within": d_within,
            "d_cross": d_cross,
            "attributed_to_coarsening": attributed,
            "exact_policy_ids": sum_ex["policy_ids"],
            "coarse_policy_ids": sum_co["policy_ids"],
        }

    return {
        "experiment_a": experiment_a,
        "experiment_b": experiment_b,
        "attribution_by_epsilon": attribution_by_eps,
    }


def select_lar_dynamic_policy(
    candidate_configs: Sequence[QueuePolicyConfig],
    dev_stay_ids: np.ndarray,
    dev_hours: np.ndarray,
    dev_probs: np.ndarray,
    y_dev_exact: np.ndarray,
    y_dev_coarse: np.ndarray,
    *,
    budget_per_1k: float | None = None,
    budget_tol: float = 1.0,
    cost_fn: float = 4.0,
    cost_fp: float = 1.0,
    review_cost: float = 0.2,
    prepared_dev: PreparedQueueData | None = None,
) -> dict[str, Any]:
    """Multi-DOF LAR-Policy min-max robust selection minimizing ``max(cost_exact, cost_coarse)``.

    Evaluates the shared feasible dynamic policy set ``Theta_feas`` under both exact and
    coarse labels on ``dev`` and returns the min-max robust policy together with its
    worst-case regret relative to the label-specific optima on the same grid.
    """
    if not candidate_configs:
        raise ValueError("candidate_configs must not be empty")

    prep = (
        PreparedQueueData.from_arrays(dev_stay_ids, dev_hours, dev_probs)
        if prepared_dev is None
        else prepared_dev
    )
    y_ex = np.asarray(y_dev_exact, dtype=np.int8).reshape(-1)
    y_co = np.asarray(y_dev_coarse, dtype=np.int8).reshape(-1)

    rows: list[dict[str, Any]] = []
    for cfg in candidate_configs:
        sim = simulate_review_queue(None, None, None, cfg, prepared=prep, compute_utilities=False)
        feasible = (
            True
            if budget_per_1k is None
            else bool(sim.alerts_per_1k <= float(budget_per_1k) + float(budget_tol))
        )
        c_ex = dynamic_expected_cost(
            dev_stay_ids, y_ex, sim.actions,
            cost_fn=cost_fn, cost_fp=cost_fp, review_cost=review_cost, prepared=prep,
        )
        c_co = dynamic_expected_cost(
            dev_stay_ids, y_co, sim.actions,
            cost_fn=cost_fn, cost_fp=cost_fp, review_cost=review_cost, prepared=prep,
        )
        cost_ex = float(c_ex["expected_cost"])
        cost_co = float(c_co["expected_cost"])
        rows.append({
            "policy_id": _build_policy_id(cfg),
            "config": cfg,
            "feasible": feasible,
            "alerts_per_1k": float(sim.alerts_per_1k),
            "cost_exact": cost_ex,
            "cost_coarse": cost_co,
            "robust_cost": float(max(cost_ex, cost_co)),
            "cov_exact": float(c_ex["event_coverage"]),
            "cov_coarse": float(c_co["event_coverage"]),
        })

    feasible_rows = [r for r in rows if r["feasible"]]
    if not feasible_rows:
        return {
            "feasible": False,
            "selected": None,
            "robust_cost": float("inf"),
            "max_regret": float("inf"),
            "regret_exact": float("inf"),
            "regret_coarse": float("inf"),
            "opt_exact_cost": float("inf"),
            "opt_coarse_cost": float("inf"),
            "candidates": rows,
        }

    opt_exact_row = min(feasible_rows, key=lambda r: (round(r["cost_exact"], 12), r["alerts_per_1k"]))
    opt_coarse_row = min(feasible_rows, key=lambda r: (round(r["cost_coarse"], 12), r["alerts_per_1k"]))
    lar_row = min(
        feasible_rows,
        key=lambda r: (round(r["robust_cost"], 12), round(r["cost_exact"], 12), r["alerts_per_1k"]),
    )

    regret_ex = max(0.0, float(lar_row["cost_exact"] - opt_exact_row["cost_exact"]))
    regret_co = max(0.0, float(lar_row["cost_coarse"] - opt_coarse_row["cost_coarse"]))
    max_reg = max(regret_ex, regret_co)

    return {
        "feasible": True,
        "selected": lar_row,
        "config": lar_row["config"],
        "policy_id": lar_row["policy_id"],
        "robust_cost": float(lar_row["robust_cost"]),
        "cost_exact": float(lar_row["cost_exact"]),
        "cost_coarse": float(lar_row["cost_coarse"]),
        "opt_exact_policy_id": opt_exact_row["policy_id"],
        "opt_coarse_policy_id": opt_coarse_row["policy_id"],
        "opt_exact_cost": float(opt_exact_row["cost_exact"]),
        "opt_coarse_cost": float(opt_coarse_row["cost_coarse"]),
        "regret_exact": float(regret_ex),
        "regret_coarse": float(regret_co),
        "max_regret": float(max_reg),
        "n_feasible": len(feasible_rows),
        "candidates": rows,
    }
