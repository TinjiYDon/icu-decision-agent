"""Stage 3.2: Model x State-Dependent Dynamic Review Queue full cross-matrix & Stop-Loss Gate.

Evaluates:
1. Full 3D cross-matrix: `{M0, M1a, M1b, M2a} x {D0, D1, D2, D2-Dual} x B in {20, 50, 100}`
   with strict dev-only threshold/hyperparameter selection and 1,000x `subject_id` cluster
   bootstrap 95% CIs on `test`.
2. Continuous budget Pareto frontier `B in {10, 20, 30, 50, 75, 100, 150}` / 1k stay-hours.
3. Full `T_sil x delta` sensitivity heatmap at `B = 50` / 1k stay-hours, plus D2-Dual
   secondary deterioration escalation analysis (silence-only vs risk-jump break-through).
4. Paired `subject_id` bootstrap significance tests (`D1/D2 vs D0`, `M1a/M1b/M2a vs M0`) and
   automated Stop-Loss Gate verdict per `docs/ACTION_CHECKLIST.md` §3.2.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

from domain.decision.event_metrics import (
    bootstrap_event_metrics,
    evaluate_event_queue,
    paired_bootstrap_event_delta,
)
from domain.decision.policy_stability import evaluate_dynamic_policy_grid
from domain.decision.review_queue import (
    ACTION_ESCALATE,
    ACTION_REVIEW,
    PreparedQueueData,
    QueuePolicyConfig,
    QueueSimulationResult,
    calibrate_threshold_for_budget,
    simulate_review_queue,
)
from domain.etl.v3_causal_pipeline import DEFAULT_V3_DIR

MODELS: tuple[str, ...] = ("M0", "M1a", "M1b", "M2a")
MAIN_BUDGETS: tuple[float, ...] = (20.0, 50.0, 100.0)
CURVE_BUDGETS: tuple[float, ...] = (10.0, 20.0, 30.0, 50.0, 75.0, 100.0, 150.0)
SILENCE_CANDS: tuple[float, ...] = (2.0, 4.0, 6.0, 12.0, float("inf"))
FINITE_JUMP_CANDS: tuple[float, ...] = (0.05, 0.10, 0.15, 0.25)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _count_post_review_escalations(
    stay_ids: np.ndarray,
    hours: np.ndarray,
    y_death: np.ndarray,
    actions: np.ndarray,
) -> dict[str, int]:
    """Count stays (overall and positive events) first reviewed (a=1) then later escalated (a=2)."""
    order = np.lexsort((hours, stay_ids))
    s_ord = stay_ids[order]
    y_ord = y_death[order]
    a_ord = actions[order]

    boundaries = np.flatnonzero(np.concatenate([[True], s_ord[1:] != s_ord[:-1]]))
    ends = np.append(boundaries[1:], len(s_ord))

    n_total_upg = 0
    n_pos_upg = 0
    for st, en in zip(boundaries, ends):
        act_s = a_ord[st:en]
        rev_pos = np.flatnonzero(act_s == ACTION_REVIEW)
        esc_pos = np.flatnonzero(act_s == ACTION_ESCALATE)
        if rev_pos.size > 0 and esc_pos.size > 0 and int(esc_pos[-1]) > int(rev_pos[0]):
            n_total_upg += 1
            if np.any(y_ord[st:en] == 1):
                n_pos_upg += 1
    return {
        "n_stays_review_then_escalate": n_total_upg,
        "n_pos_events_review_then_escalate": n_pos_upg,
    }


def _select_policies_on_dev(
    stay_dv: np.ndarray,
    hour_dv: np.ndarray,
    prob_dv: np.ndarray,
    y_dv: np.ndarray,
    budget_b: float,
    prep_dv: PreparedQueueData,
) -> dict[str, tuple[QueuePolicyConfig, dict[str, Any]]]:
    """Select D0, D1, D2 (finite jump), D2_fixed(4h,0.10), and D2-Dual strictly on `dev`."""
    selected: dict[str, tuple[QueuePolicyConfig, dict[str, Any]]] = {}

    # 1. D0: static direct baseline
    cfg_d0, info_d0 = calibrate_threshold_for_budget(
        None, None, None, QueuePolicyConfig(mode="D0", tau=0.5),
        target_alerts_per_1k=budget_b, dev_y=y_dv, prepared=prep_dv,
    )
    selected["D0"] = (cfg_d0, {"dev_selection": "static", **info_d0})

    # 2. D1: select best silence_hours in {2, 4, 6, 12, inf} on dev
    d1_recs = evaluate_dynamic_policy_grid(
        stay_dv, hour_dv, prob_dv, y_dv,
        budget_per_1k=budget_b, space="D2",
        silence_grid=SILENCE_CANDS, jump_grid=(float("inf"),),
        prepared_dev=prep_dv,
    )
    best_d1 = max(
        [r for r in d1_recs if r["feasible"]],
        key=lambda r: (
            round(r["dev_captured_events"], 9),
            -round(r["dev_duplicate_alert_rate"], 9),
            -round(r["dev_expected_cost"], 9),
        ),
    )
    selected["D1"] = (
        best_d1["config"],
        {
            "dev_selection": best_d1["policy_id"],
            "dev_captured_events": best_d1["dev_captured_events"],
            "dev_alerts_per_1k": best_d1["dev_alerts_per_1k"],
        },
    )

    # 3. D2: select best (silence_hours, finite jump_delta) on dev
    d2_recs = evaluate_dynamic_policy_grid(
        stay_dv, hour_dv, prob_dv, y_dv,
        budget_per_1k=budget_b, space="D2",
        silence_grid=SILENCE_CANDS, jump_grid=FINITE_JUMP_CANDS,
        prepared_dev=prep_dv,
    )
    best_d2 = max(
        [r for r in d2_recs if r["feasible"]],
        key=lambda r: (
            round(r["dev_captured_events"], 9),
            -round(r["dev_duplicate_alert_rate"], 9),
            -round(r["dev_expected_cost"], 9),
        ),
    )
    selected["D2"] = (
        best_d2["config"],
        {
            "dev_selection": best_d2["policy_id"],
            "dev_captured_events": best_d2["dev_captured_events"],
            "dev_alerts_per_1k": best_d2["dev_alerts_per_1k"],
        },
    )

    # 4. D2_fixed (canonical T_sil=4h, delta=0.10 for fixed-parameter comparison)
    cfg_d2f, info_d2f = calibrate_threshold_for_budget(
        None, None, None,
        QueuePolicyConfig(mode="D2", tau=0.5, silence_hours=4.0, jump_delta=0.10),
        target_alerts_per_1k=budget_b, dev_y=y_dv, prepared=prep_dv,
    )
    selected["D2_fixed"] = (cfg_d2f, {"dev_selection": "D2|sil=4|jmp=0.1", **info_d2f})

    # 5. D2-Dual: select (T_sil, delta, tau_low, tau_high) on dev under escalation cap <= 0.20 * B
    q_highs = sorted(
        {round(float(x), 6) for x in np.quantile(prob_dv, [0.96, 0.98, 0.99, 0.995, 0.998])}
    )
    dual_recs = evaluate_dynamic_policy_grid(
        stay_dv, hour_dv, prob_dv, y_dv,
        budget_per_1k=budget_b, space="D2-Dual",
        silence_grid=(2.0, 4.0, 6.0, 12.0),
        jump_grid=(0.05, 0.10, 0.15, 0.25),
        tau_high_grid=q_highs,
        max_escalations_per_1k=0.20 * budget_b,
        cost_fn=8.0, cost_fp=1.0, review_cost=0.2,
        prepared_dev=prep_dv,
    )
    feas_dual = [r for r in dual_recs if r["feasible"]]
    if not feas_dual:
        # Fallback without escalation cap if cohort quantiles are ultra-tight
        dual_recs = evaluate_dynamic_policy_grid(
            stay_dv, hour_dv, prob_dv, y_dv,
            budget_per_1k=budget_b, space="D2-Dual",
            silence_grid=(4.0,), jump_grid=(0.10,),
            tau_high_grid=[0.30, 0.50, 0.80],
            prepared_dev=prep_dv,
        )
        feas_dual = [r for r in dual_recs if r["feasible"]]
    best_dual = min(
        feas_dual,
        key=lambda r: (round(r["dev_expected_cost"], 9), -round(r["dev_captured_events"], 9)),
    )
    selected["D2-Dual"] = (
        best_dual["config"],
        {
            "dev_selection": best_dual["policy_id"],
            "dev_expected_cost": best_dual["dev_expected_cost"],
            "dev_alerts_per_1k": best_dual["dev_alerts_per_1k"],
            "dev_escalations_per_1k": best_dual["dev_escalations_per_1k"],
        },
    )
    return selected


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 3.2 Model x Dynamic Queue experiments.")
    ap.add_argument("--v3-dir", default=str(DEFAULT_V3_DIR))
    ap.add_argument("--boot", type=int, default=1000)
    args = ap.parse_args()

    t_start = time.perf_counter()
    v3_dir = Path(args.v3_dir)
    q_dir = v3_dir / "stage3" / "queue"
    q_dir.mkdir(parents=True, exist_ok=True)

    preds = pl.read_parquet(v3_dir / "stage3" / "models" / "preds_ablation_v3.parquet")
    aud = pl.read_parquet(v3_dir / "dataset_v3_causal" / "cohort_audit.parquet").select([
        "stay_id", "hour_index", "pred_time", "deathtime",
    ])
    df = preds.join(aud, on=["stay_id", "hour_index"], how="left", maintain_order="left")

    dv = df.filter(pl.col("fold") == "dev")
    te = df.filter(pl.col("fold") == "test")

    stay_dv = dv["stay_id"].to_numpy()
    subj_dv = dv["subject_id"].to_numpy()
    hour_dv = dv["hour_index"].to_numpy()
    y_dv = dv["y_death"].to_numpy().astype(np.int8)

    stay_te = te["stay_id"].to_numpy()
    subj_te = te["subject_id"].to_numpy()
    hour_te = te["hour_index"].to_numpy()
    y_te = te["y_death"].to_numpy().astype(np.int8)
    lt_te = (
        (te["deathtime"] - te["pred_time"]).dt.total_microseconds().to_numpy().astype(np.float64)
        / 3_600_000_000.0
    )

    prob_cols = {m: f"p_{m.lower()}_ens5_platt" for m in MODELS}
    prep_dv_by_m = {
        m: PreparedQueueData.from_arrays(stay_dv, hour_dv, dv[col].to_numpy().astype(np.float64))
        for m, col in prob_cols.items()
    }
    prep_te_by_m = {
        m: PreparedQueueData.from_arrays(stay_te, hour_te, te[col].to_numpy().astype(np.float64))
        for m, col in prob_cols.items()
    }

    # ── 1. Full 3D Cross-Matrix: {M0, M1a, M1b, M2a} x Policies x B in {20,50,100}
    _log("Step 3.2A: Running {M0, M1a, M1b, M2a} x {D0, D1, D2, D2_fixed, D2-Dual} x B={20,50,100}...")
    matrix_rows: list[dict[str, Any]] = []
    test_sims: dict[tuple[str, str, float], QueueSimulationResult] = {}
    dev_ev_cov_b50: dict[tuple[str, str], float] = {}

    for m in MODELS:
        p_dv_m = dv[prob_cols[m]].to_numpy().astype(np.float64)
        prep_dv = prep_dv_by_m[m]
        prep_te = prep_te_by_m[m]

        for b in MAIN_BUDGETS:
            sel_map = _select_policies_on_dev(stay_dv, hour_dv, p_dv_m, y_dv, b, prep_dv)
            for pol_name, (cfg, dev_meta) in sel_map.items():
                # Dev event coverage record for B=50 model selection audit
                if b == 50.0:
                    sim_dv = simulate_review_queue(None, None, None, cfg, prepared=prep_dv, compute_utilities=False)
                    ev_dv = evaluate_event_queue(stay_dv, subj_dv, hour_dv, y_dv, sim_dv)
                    dev_ev_cov_b50[(m, pol_name)] = float(ev_dv["event_coverage"])

                sim_te = simulate_review_queue(None, None, None, cfg, prepared=prep_te, compute_utilities=False)
                test_sims[(m, pol_name, b)] = sim_te

                ev = evaluate_event_queue(
                    stay_te, subj_te, hour_te, y_te, sim_te, lead_time_hours=lt_te
                )
                boot = bootstrap_event_metrics(
                    stay_te, subj_te, hour_te, y_te, sim_te,
                    lead_time_hours=lt_te, n_boot=args.boot, seed=42,
                )
                upg_info = (
                    _count_post_review_escalations(stay_te, hour_te, y_te, sim_te.actions)
                    if pol_name == "D2-Dual"
                    else {"n_stays_review_then_escalate": 0, "n_pos_events_review_then_escalate": 0}
                )

                row = {
                    "model": m,
                    "policy": pol_name,
                    "budget_target": int(b),
                    "selected_config": dev_meta["dev_selection"],
                    "tau": round(cfg.tau, 6),
                    "tau_high": round(cfg.tau_high, 6) if cfg.tau_high is not None else None,
                    "silence_hours": cfg.silence_hours,
                    "jump_delta": cfg.jump_delta,
                    "alerts_per_1k": round(ev["alerts_per_1k"], 3),
                    "reviews_per_1k": round(ev["reviews_per_1k"], 3),
                    "escalations_per_1k": round(ev["escalations_per_1k"], 3),
                    "n_events": ev["n_events"],
                    "n_captured_events": ev["n_captured_events"],
                    "n_missed_events": ev["n_missed_events"],
                    "event_coverage": round(ev["event_coverage"], 5),
                    "event_coverage_lo": round(boot["event_coverage"]["lo"], 5),
                    "event_coverage_hi": round(boot["event_coverage"]["hi"], 5),
                    "lead_median_h": round(ev["lead_time_median_h"], 3),
                    "lead_iqr_h": round(ev["lead_time_iqr_h"], 3),
                    "lead_q25_h": round(ev["lead_time_q25_h"], 3),
                    "lead_q75_h": round(ev["lead_time_q75_h"], 3),
                    "lead_median_lo": round(boot["lead_time_median_h"]["lo"], 3),
                    "lead_median_hi": round(boot["lead_time_median_h"]["hi"], 3),
                    "event_nnr": round(ev["event_nnr"], 3),
                    "event_nnr_lo": round(boot["event_nnr"]["lo"], 3),
                    "event_nnr_hi": round(boot["event_nnr"]["hi"], 3),
                    "duplicate_alert_rate": round(ev["duplicate_alert_rate"], 5),
                    **upg_info,
                }
                matrix_rows.append(row)
            _log(
                f"  [{m} @ B={int(b):3d}] "
                + " | ".join(
                    f"{ r['policy'] }={ r['event_coverage']:.4f}({r['n_captured_events']})"
                    for r in matrix_rows[-len(sel_map):]
                )
            )

    pd.DataFrame(matrix_rows).to_csv(q_dir / "cross_matrix_mdb.csv", index=False)

    # Also compare D1-Dual (no jump) vs D2-Dual (with jump=0.10) on M0 at B=50 to isolate jump escalation gain
    cfg_d2d_b50 = test_sims[("M0", "D2-Dual", 50.0)].config
    cfg_d1d_b50, _ = calibrate_threshold_for_budget(
        None, None, None,
        QueuePolicyConfig(
            mode="D2-Dual",
            tau=cfg_d2d_b50.tau,
            tau_high=cfg_d2d_b50.tau_high,
            silence_hours=cfg_d2d_b50.silence_hours if cfg_d2d_b50.silence_hours > 0 else 4.0,
            jump_delta=float("inf"),
        ),
        target_alerts_per_1k=50.0,
        dev_y=y_dv,
        prepared=prep_dv_by_m["M0"],
    )
    sim_d1d = simulate_review_queue(None, None, None, cfg_d1d_b50, prepared=prep_te_by_m["M0"], compute_utilities=False)
    dual_jump_ablation = {
        "D2_Dual_with_jump": {
            "config": str(cfg_d2d_b50),
            "escalations_per_1k": round(test_sims[("M0", "D2-Dual", 50.0)].escalations_per_1k, 3),
            **_count_post_review_escalations(stay_te, hour_te, y_te, test_sims[("M0", "D2-Dual", 50.0)].actions),
        },
        "D1_Dual_no_jump": {
            "config": str(cfg_d1d_b50),
            "escalations_per_1k": round(sim_d1d.escalations_per_1k, 3),
            **_count_post_review_escalations(stay_te, hour_te, y_te, sim_d1d.actions),
        },
    }

    # ── 2. Continuous Budget Pareto Curve (B = 10..150) ──────────────────────
    _log("Step 3.2B: Computing continuous budget Pareto curves (B = 10..150)...")
    curve_rows: list[dict[str, Any]] = []
    for m in ("M0", "M1a", "M2a"):
        prep_dv = prep_dv_by_m[m]
        prep_te = prep_te_by_m[m]
        for b in CURVE_BUDGETS:
            for pname, tpl in (
                ("D0", QueuePolicyConfig(mode="D0", tau=0.5)),
                ("D1_sil4", QueuePolicyConfig(mode="D1", tau=0.5, silence_hours=4.0, jump_delta=float("inf"))),
                ("D1_sil12", QueuePolicyConfig(mode="D1", tau=0.5, silence_hours=12.0, jump_delta=float("inf"))),
                ("D2_sil4_j10", QueuePolicyConfig(mode="D2", tau=0.5, silence_hours=4.0, jump_delta=0.10)),
            ):
                cfg, _ = calibrate_threshold_for_budget(
                    None, None, None, tpl, target_alerts_per_1k=b, dev_y=y_dv, prepared=prep_dv
                )
                sim = simulate_review_queue(None, None, None, cfg, prepared=prep_te, compute_utilities=False)
                ev = evaluate_event_queue(stay_te, subj_te, hour_te, y_te, sim, lead_time_hours=lt_te)
                curve_rows.append({
                    "model": m,
                    "policy": pname,
                    "budget_target": b,
                    "actual_alerts_per_1k": round(ev["alerts_per_1k"], 3),
                    "event_coverage": round(ev["event_coverage"], 5),
                    "n_captured_events": ev["n_captured_events"],
                    "lead_median_h": round(ev["lead_time_median_h"], 3),
                    "event_nnr": round(ev["event_nnr"], 3),
                    "duplicate_alert_rate": round(ev["duplicate_alert_rate"], 5),
                })
    pd.DataFrame(curve_rows).to_csv(q_dir / "budget_frontier_curve.csv", index=False)

    # ── 3. T_sil x delta Full Sensitivity Heatmap at B = 50 ──────────────────
    _log("Step 3.2C: Computing T_sil x delta sensitivity heatmap at B = 50...")
    heat_rows: list[dict[str, Any]] = []
    for m in ("M0", "M2a"):
        prep_dv = prep_dv_by_m[m]
        prep_te = prep_te_by_m[m]
        for sil in (0.0, 2.0, 4.0, 6.0, 12.0, float("inf")):
            for jmp in (0.05, 0.10, 0.15, 0.25, float("inf")):
                mode = "D0" if sil == 0.0 else ("D1" if not np.isfinite(jmp) else "D2")
                tpl = QueuePolicyConfig(
                    mode=mode, tau=0.5, silence_hours=sil, jump_delta=(0.0 if sil == 0.0 else jmp)
                )
                cfg, cal_i = calibrate_threshold_for_budget(
                    None, None, None, tpl, target_alerts_per_1k=50.0, dev_y=y_dv, prepared=prep_dv
                )
                sim_te = simulate_review_queue(None, None, None, cfg, prepared=prep_te, compute_utilities=False)
                ev_te = evaluate_event_queue(stay_te, subj_te, hour_te, y_te, sim_te, lead_time_hours=lt_te)
                heat_rows.append({
                    "model": m,
                    "mode": mode,
                    "silence_hours": "inf" if not np.isfinite(sil) else sil,
                    "jump_delta": "inf" if not np.isfinite(jmp) else jmp,
                    "tau": round(cfg.tau, 6),
                    "dev_event_coverage": round(float(cal_i["dev_event_coverage"]), 5),
                    "test_alerts_per_1k": round(ev_te["alerts_per_1k"], 3),
                    "test_event_coverage": round(ev_te["event_coverage"], 5),
                    "test_captured_events": ev_te["n_captured_events"],
                    "test_lead_median_h": round(ev_te["lead_time_median_h"], 3),
                    "test_event_nnr": round(ev_te["event_nnr"], 3),
                    "test_duplicate_alert_rate": round(ev_te["duplicate_alert_rate"], 5),
                })
    pd.DataFrame(heat_rows).to_csv(q_dir / "heatmap_tsil_delta.csv", index=False)

    # ── 4. Paired Bootstrap Comparisons & Stop-Loss Gate ─────────────────────
    _log(f"Step 3.2D: Running {args.boot}x subject_id paired bootstrap & Stop-Loss Gate...")
    paired_tests: dict[str, Any] = {}

    # Policy gains within M0 and within M2a across B in {20, 50, 100}
    for m in ("M0", "M2a"):
        for b in MAIN_BUDGETS:
            for p_a, p_b in (("D1", "D0"), ("D2", "D0"), ("D2", "D1"), ("D2_fixed", "D0")):
                key = f"{m}_{p_a}_minus_{p_b}_B{int(b)}"
                d = paired_bootstrap_event_delta(
                    test_sims[(m, p_a, b)],
                    test_sims[(m, p_b, b)],
                    stay_te, subj_te, hour_te, y_te,
                    lead_time_hours=lt_te, n_boot=args.boot, seed=42,
                )
                paired_tests[key] = {
                    metric: d[metric]
                    for metric in ("event_coverage", "event_nnr", "duplicate_alert_rate", "lead_time_median_h")
                }

    # Model objective gains at B in {20, 50, 100} under D0, D1, D2
    for fam in ("M1a", "M1b", "M2a"):
        for pol in ("D0", "D1", "D2", "D2_fixed"):
            for b in MAIN_BUDGETS:
                key = f"{fam}_minus_M0_under_{pol}_B{int(b)}"
                d = paired_bootstrap_event_delta(
                    test_sims[(fam, pol, b)],
                    test_sims[("M0", pol, b)],
                    stay_te, subj_te, hour_te, y_te,
                    lead_time_hours=lt_te, n_boot=args.boot, seed=42,
                )
                paired_tests[key] = {
                    metric: d[metric]
                    for metric in ("event_coverage", "event_nnr", "duplicate_alert_rate", "lead_time_median_h")
                }

    # Automated Stop-Loss Gate evaluation (ACTION_CHECKLIST.md §3.2)
    m2a_vs_m0_d2_b50 = paired_tests["M2a_minus_M0_under_D2_B50"]["event_coverage"]
    m2a_vs_m0_d1_b50 = paired_tests["M2a_minus_M0_under_D1_B50"]["event_coverage"]
    m2a_sig_gain = bool(
        (m2a_vs_m0_d2_b50["point"] > 0.0 and m2a_vs_m0_d2_b50["p_two_sided"] < 0.05)
        or (m2a_vs_m0_d1_b50["point"] > 0.0 and m2a_vs_m0_d1_b50["p_two_sided"] < 0.05)
    )

    # Choose primary model for Stage 3.3 strictly by DEV mean dynamic event coverage at B=50
    dev_scores_33 = {
        m: 0.5 * (dev_ev_cov_b50[(m, "D1")] + dev_ev_cov_b50[(m, "D2")]) for m in MODELS
    }
    primary_model_33 = max(MODELS, key=lambda m: (round(dev_scores_33[m], 6), 1 if m == "M0" else 0))

    stop_loss_verdict = {
        "m2a_vs_m0_d2_b50_delta_cov": m2a_vs_m0_d2_b50,
        "m2a_vs_m0_d1_b50_delta_cov": m2a_vs_m0_d1_b50,
        "m2a_statistically_significant_over_m0": m2a_sig_gain,
        "dev_mean_d1_d2_cov_b50": dev_scores_33,
        "selected_primary_model_for_stage3_3": primary_model_33,
        "framing": (
            "positive_joint_gain"
            if m2a_sig_gain
            else "rigorous_ablation_null_on_objective__primary_gain_from_dynamic_queue_D1_D2"
        ),
    }

    summary = {
        "generated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "n_boot": args.boot,
        "stop_loss_gate": stop_loss_verdict,
        "dual_jump_escalation_ablation_M0_B50": dual_jump_ablation,
        "paired_bootstrap_tests": paired_tests,
        "elapsed_s": round(time.perf_counter() - t_start, 2),
    }
    (q_dir / "queue_summary_v3.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    _log(
        f"Stage 3.2 COMPLETE in {summary['elapsed_s']:.1f}s | "
        f"M2a-M0 (D2, B=50) dCov={m2a_vs_m0_d2_b50['point']:+.4f} (p={m2a_vs_m0_d2_b50['p_two_sided']:.4f}) | "
        f"M0 D1-D0 (B=50) dCov={paired_tests['M0_D1_minus_D0_B50']['event_coverage']['point']:+.4f} "
        f"(p={paired_tests['M0_D1_minus_D0_B50']['event_coverage']['p_two_sided']:.4f}) | "
        f"Primary model for 3.3 -> {primary_model_33}"
    )


if __name__ == "__main__":
    main()
