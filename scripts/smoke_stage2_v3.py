"""Gate 2 end-to-end smoke verification on sealed Stage 1 V3 causal artifacts.

Verifies all 3 Stage 2 pillars end-to-end without running Stage 3 full grid searches:
  2.1 Model layer      : Full-train (665k rows) M1a/M1b weight invariants & M2a fobj
                         round latency + stratified subsample smoke training for
                         M0 / M1a / M1b / M2a + Platt calibration.
  2.2 Decision layer   : Full dev (220.7k) -> test (224.6k) M0 Platt predictions through
                         D0 / D1 / D2 / D2-Dual at B=50/1k, exact lead times, and
                         1,000-replicate subject_id cluster bootstrap + paired delta.
  2.3 Robustness layer : Full dev+test (445.3k) survival coarsening (1h/6h/12h/24h,
                         overlap & conservative), exact y_death parity check, matched
                         random noise, multi-DOF D2 epsilon-near-optimal attribution
                         (D_cross vs D_within, Exp A/B) and D2-Dual LAR-Policy.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from domain.decision.event_metrics import (
    bootstrap_event_metrics,
    evaluate_event_queue,
    paired_bootstrap_event_delta,
)
from domain.decision.policy_stability import (
    analyze_label_coarsening_attribution,
    compute_dev_one_se_bandwidth,
    evaluate_dynamic_policy_grid,
    select_lar_dynamic_policy,
)
from domain.decision.review_queue import (
    PreparedQueueData,
    QueuePolicyConfig,
    calibrate_threshold_for_budget,
    simulate_review_queue,
)
from domain.etl.v3_causal_pipeline import DEFAULT_V3_DIR, assert_no_forbidden_features
from domain.labels.time_coarsening import (
    coarsen_survival_labels,
    generate_matched_random_noise,
)
from domain.models.calibration import ProbabilityCalibrator, point_metrics_v3
from domain.models.event_objective import (
    EventSmoothMaxBCEObjective,
    compute_event_weights,
    fit_lgbm_event_model,
)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run_pillar_21_model_smoke(v3_dir: Path) -> dict[str, Any]:
    _log("=== Pillar 2.1: M1a / M1b / M2a event objective smoke ===")
    manifest = json.loads((v3_dir / "data_manifest_v3.json").read_text(encoding="utf-8"))
    feat_cols: list[str] = manifest["feature_cols"]
    assert_no_forbidden_features(feat_cols)

    aud = pl.read_parquet(v3_dir / "dataset_v3_causal" / "cohort_audit.parquet")
    aud_tr = aud.filter(pl.col("fold") == "train")
    tr_stays_full = aud_tr["stay_id"].to_numpy()
    tr_y_full = aud_tr["y_death"].to_numpy().astype(np.int32)
    tr_lead_full = (
        (aud_tr["deathtime"] - aud_tr["pred_time"]).dt.total_microseconds().to_numpy().astype(np.float64)
        / 3_600_000_000.0
    )

    # 1) Full 665k-row M1a & M1b weight invariant check
    w_m1a = compute_event_weights(tr_stays_full, tr_y_full, mode="uniform")
    w_m1b = compute_event_weights(
        tr_stays_full, tr_y_full, lead_time_hours=tr_lead_full, mode="lead_time", kappa=1.0
    )
    n_pos_full = int(tr_y_full.sum())
    assert abs(float(w_m1a[tr_y_full == 1].sum()) - n_pos_full) < 1e-6
    assert abs(float(w_m1b[tr_y_full == 1].sum()) - n_pos_full) < 1e-6

    # 2) Full 665k-row M2a fobj round latency benchmark
    obj_full = EventSmoothMaxBCEObjective(tr_stays_full, tr_y_full, alpha=0.5, tau=1.0)
    rng = np.random.default_rng(42)
    dummy_scores = rng.normal(-4.5, 1.0, size=tr_y_full.size)
    # Warmup + 10 timed rounds
    obj_full.grad_hess(dummy_scores)
    t0 = time.perf_counter()
    for _ in range(10):
        g, h = obj_full.grad_hess(dummy_scores)
    fobj_ms = (time.perf_counter() - t0) * 1000.0 / 10.0
    assert np.all(np.isfinite(g)) and np.all(np.isfinite(h)) and float(h.min()) >= 1e-6
    _log(
        f"  Full train ({tr_y_full.size:,} rows, {obj_full.n_events:,} events, m_bar={obj_full.m_bar:.2f}): "
        f"M2a grad_hess={fobj_ms:.2f} ms/round"
    )

    # 3) Subject-stratified subsample smoke training (M0 / M1a / M1b / M2a, 40 rounds)
    tr_subjs = aud_tr["subject_id"].unique(maintain_order=True).to_numpy()
    dv_aud = aud.filter(pl.col("fold") == "dev")
    dv_subjs = dv_aud["subject_id"].unique(maintain_order=True).to_numpy()
    sel_tr_subjs = rng.choice(tr_subjs, size=min(4000, tr_subjs.size), replace=False)
    sel_dv_subjs = rng.choice(dv_subjs, size=min(2000, dv_subjs.size), replace=False)

    feats_sub = (
        pl.scan_parquet(v3_dir / "dataset_v3_causal" / "features.parquet")
        .filter(
            (pl.col("fold").is_in(["train", "dev"]))
            & (
                pl.col("subject_id").is_in(sel_tr_subjs.tolist())
                | pl.col("subject_id").is_in(sel_dv_subjs.tolist())
            )
        )
        .collect()
    )
    # Join lead_time_hours strictly for train subsample
    aud_lt = aud_tr.select([
        "stay_id",
        "hour_index",
        ((pl.col("deathtime") - pl.col("pred_time")).dt.total_microseconds() / 3_600_000_000.0).alias(
            "lead_time_hours"
        ),
    ])
    tr_df = feats_sub.filter(pl.col("fold") == "train").join(aud_lt, on=["stay_id", "hour_index"], how="left")
    dv_df = feats_sub.filter(pl.col("fold") == "dev")

    X_tr = tr_df.select(feat_cols).to_numpy().astype(np.float32, copy=False)
    y_tr = tr_df["y_death"].to_numpy().astype(np.int32, copy=False)
    stay_tr = tr_df["stay_id"].to_numpy()
    lt_tr = tr_df["lead_time_hours"].to_numpy().astype(np.float64, copy=False)

    X_dv = dv_df.select(feat_cols).to_numpy().astype(np.float32, copy=False)
    y_dv = dv_df["y_death"].to_numpy().astype(np.int32, copy=False)
    stay_dv = dv_df["stay_id"].to_numpy()

    smoke_lgb = {
        "learning_rate": 0.08,
        "num_leaves": 31,
        "min_child_samples": 30,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
        "n_jobs": 8,
    }

    models_summary: dict[str, Any] = {}
    for label, kwargs in (
        ("M0", {"mode": "m0"}),
        ("M1a", {"mode": "m1a"}),
        ("M1b_k1", {"mode": "m1b", "kappa": 1.0, "lead_time_train": lt_tr}),
        ("M2a_a05_t1", {"mode": "m2a", "alpha": 0.5, "tau": 1.0}),
    ):
        ts = time.perf_counter()
        mdl = fit_lgbm_event_model(
            X_tr, y_tr, stay_tr,
            X_dev=X_dv, y_dev=y_dv, dev_stay_ids=stay_dv,
            lgb_params=smoke_lgb,
            num_boost_round=40,
            early_stopping_rounds=20,
            seed=42,
            **kwargs,
        )
        p_dv_raw = mdl.predict_proba(X_dv)
        assert np.all(np.isfinite(p_dv_raw)) and np.all((p_dv_raw > 0.0) & (p_dv_raw < 1.0))
        cal = ProbabilityCalibrator(method="platt").fit(p_dv_raw, y_dv)
        p_dv_cal = cal.predict(p_dv_raw)
        pm_raw = point_metrics_v3(y_dv, p_dv_raw, budgets=(50,))
        pm_cal = point_metrics_v3(y_dv, p_dv_cal, budgets=(50,))
        elapsed = time.perf_counter() - ts
        models_summary[label] = {
            "best_iter": mdl.best_iteration,
            "elapsed_s": round(elapsed, 2),
            "dev_auprc": pm_raw["auprc"],
            "dev_auroc": pm_raw["auroc"],
            "dev_brier_raw": pm_raw["brier"],
            "dev_brier_platt": pm_cal["brier"],
            "dev_ece_platt": pm_cal["ece15"],
        }
        _log(
            f"  {label:10s}: best_iter={mdl.best_iteration:2d}, dev_AP={pm_raw['auprc']:.4f}, "
            f"dev_AUC={pm_raw['auroc']:.4f}, Brier(Platt)={pm_cal['brier']:.5f} ({elapsed:.1f}s)"
        )

    return {
        "full_train_rows": int(tr_y_full.size),
        "full_train_events": int(obj_full.n_events),
        "full_train_m_bar": round(float(obj_full.m_bar), 4),
        "m2a_fobj_ms_per_round": round(float(fobj_ms), 3),
        "subsample_train_rows": int(X_tr.shape[0]),
        "subsample_dev_rows": int(X_dv.shape[0]),
        "models": models_summary,
    }


def run_pillars_22_and_23_full_m0_smoke(v3_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    _log("=== Pillars 2.2 & 2.3: Full dev/test M0 Platt predictions ===")
    preds = pl.read_parquet(v3_dir / "m0" / "preds_m0_v3_causal.parquet")
    aud = pl.read_parquet(v3_dir / "dataset_v3_causal" / "cohort_audit.parquet").select([
        "stay_id", "hour_index", "pred_time", "deathtime",
    ])
    df = preds.join(aud, on=["stay_id", "hour_index"], how="left")
    assert df["pred_time"].null_count() == 0, "Audit timestamp join failed"

    dv = df.filter(pl.col("fold") == "dev")
    te = df.filter(pl.col("fold") == "test")

    def _unpack(frame: pl.DataFrame) -> dict[str, np.ndarray]:
        pred_t = frame["pred_time"].to_numpy()
        death_t = frame["deathtime"].to_numpy()
        lead_h = (
            (frame["deathtime"] - frame["pred_time"]).dt.total_microseconds().to_numpy().astype(np.float64)
            / 3_600_000_000.0
        )
        return {
            "stay_id": frame["stay_id"].to_numpy(),
            "subject_id": frame["subject_id"].to_numpy(),
            "hour_index": frame["hour_index"].to_numpy(),
            "y_death": frame["y_death"].to_numpy().astype(np.int8),
            "probs": frame["p_m0_ens5_platt"].to_numpy().astype(np.float64),
            "pred_time": pred_t,
            "deathtime": death_t,
            "lead_time_hours": lead_h,
        }

    d_dv = _unpack(dv)
    d_te = _unpack(te)

    prep_dv = PreparedQueueData.from_arrays(d_dv["stay_id"], d_dv["hour_index"], d_dv["probs"])
    prep_te = PreparedQueueData.from_arrays(d_te["stay_id"], d_te["hour_index"], d_te["probs"])

    # ── Pillar 2.2: D0 / D1 / D2 / D2-Dual at B = 50 / 1k stay-hours ────────
    _log("  [2.2] Calibrating D0 / D1 / D2 / D2-Dual on dev (B=50/1k) & evaluating on test...")
    templates = {
        "D0": QueuePolicyConfig(mode="D0", tau=0.5),
        "D1_sil4": QueuePolicyConfig(mode="D1", tau=0.5, silence_hours=4.0, jump_delta=float("inf")),
        "D2_sil4_jmp10": QueuePolicyConfig(mode="D2", tau=0.5, silence_hours=4.0, jump_delta=0.10),
        "D2_Dual_sil4_jmp10_th30": QueuePolicyConfig(
            mode="D2-Dual", tau=0.1, tau_high=0.30, silence_hours=4.0, jump_delta=0.10
        ),
    }

    queue_results: dict[str, Any] = {}
    sim_by_name: dict[str, Any] = {}
    for name, tpl in templates.items():
        cfg, cal_info = calibrate_threshold_for_budget(
            None, None, None, tpl, target_alerts_per_1k=50.0,
            dev_y=d_dv["y_death"], prepared=prep_dv,
        )
        assert cal_info["abs_budget_error"] < 1.0, f"{name} dev calibration error >= 1/1k"

        # Benchmark forward simulation speed on 224.6k test rows
        t_sim = time.perf_counter()
        sim_te = simulate_review_queue(None, None, None, cfg, prepared=prep_te, compute_utilities=False)
        sim_ms = (time.perf_counter() - t_sim) * 1000.0
        sim_by_name[name] = sim_te

        ev_te = evaluate_event_queue(
            d_te["stay_id"], d_te["subject_id"], d_te["hour_index"], d_te["y_death"],
            sim_te, lead_time_hours=d_te["lead_time_hours"],
        )
        queue_results[name] = {
            "tau": round(cfg.tau, 6),
            "tau_high": cfg.tau_high,
            "dev_alerts_per_1k": round(cal_info["actual_alerts_per_1k"], 3),
            "test_sim_ms": round(sim_ms, 2),
            "test_alerts_per_1k": round(ev_te["alerts_per_1k"], 3),
            "test_reviews_per_1k": round(ev_te["reviews_per_1k"], 3),
            "test_escalations_per_1k": round(ev_te["escalations_per_1k"], 3),
            "test_event_coverage": round(ev_te["event_coverage"], 4),
            "test_captured_events": ev_te["n_captured_events"],
            "test_n_events": ev_te["n_events"],
            "test_lead_median_h": round(ev_te["lead_time_median_h"], 3),
            "test_lead_iqr_h": round(ev_te["lead_time_iqr_h"], 3),
            "test_event_nnr": round(ev_te["event_nnr"], 3),
            "test_duplicate_alert_rate": round(ev_te["duplicate_alert_rate"], 4),
        }
        _log(
            f"    {name:24s}: tau={cfg.tau:.4f} | test_B={ev_te['alerts_per_1k']:5.2f}/1k | "
            f"Cov={ev_te['event_coverage']:.4f} ({ev_te['n_captured_events']}/{ev_te['n_events']}) | "
            f"Lead={ev_te['lead_time_median_h']:.2f}h (IQR {ev_te['lead_time_iqr_h']:.2f}h) | "
            f"NNR={ev_te['event_nnr']:.2f} | Dup={ev_te['duplicate_alert_rate']:.3f} ({sim_ms:.2f}ms)"
        )

    # 1,000x subject_id cluster bootstrap benchmark & paired delta (D2 vs D0)
    t_boot = time.perf_counter()
    boot_d2 = bootstrap_event_metrics(
        d_te["stay_id"], d_te["subject_id"], d_te["hour_index"], d_te["y_death"],
        sim_by_name["D2_sil4_jmp10"], lead_time_hours=d_te["lead_time_hours"],
        n_boot=1000, seed=42,
    )
    boot_s = time.perf_counter() - t_boot
    paired_d2_vs_d0 = paired_bootstrap_event_delta(
        sim_by_name["D2_sil4_jmp10"], sim_by_name["D0"],
        d_te["stay_id"], d_te["subject_id"], d_te["hour_index"], d_te["y_death"],
        lead_time_hours=d_te["lead_time_hours"], n_boot=1000, seed=42,
    )
    _log(
        f"    1,000x subject_id bootstrap: {boot_s:.3f}s | "
        f"D2-D0 delta_Cov={paired_d2_vs_d0['event_coverage']['point']:+.4f} "
        f"[{paired_d2_vs_d0['event_coverage']['lo']:+.4f}, {paired_d2_vs_d0['event_coverage']['hi']:+.4f}] "
        f"(p={paired_d2_vs_d0['event_coverage']['p_two_sided']:.4f})"
    )

    pillar_22 = {
        "dev_rows": int(prep_dv.n_rows),
        "test_rows": int(prep_te.n_rows),
        "test_stays": int(prep_te.n_stays),
        "target_budget_per_1k": 50.0,
        "policies": queue_results,
        "bootstrap_1000x_elapsed_s": round(boot_s, 3),
        "d2_bootstrap_ci": {
            k: {m: round(v, 5) if isinstance(v, float) else v for m, v in d.items()}
            for k, d in boot_d2.items()
        },
        "paired_d2_minus_d0": {
            k: {m: round(v, 5) if isinstance(v, float) else v for m, v in d.items()}
            for k, d in paired_d2_vs_d0.items()
        },
    }

    # ── Pillar 2.3: Survival coarsening + Multi-DOF epsilon-near-optimal + LAR ─
    _log("  [2.3] Running survival time coarsening (1h/6h/12h/24h) + multi-DOF attribution...")
    coarsening_summary: dict[str, Any] = {}
    y_dv_coarse_24: np.ndarray | None = None
    y_te_coarse_24: np.ndarray | None = None

    for res_h in (1.0, 6.0, 12.0, 24.0):
        c_dv = coarsen_survival_labels(
            d_dv["pred_time"], d_dv["deathtime"], resolution_hours=res_h, horizon_hours=12.0, rule="overlap"
        )
        c_te = coarsen_survival_labels(
            d_te["pred_time"], d_te["deathtime"], resolution_hours=res_h, horizon_hours=12.0, rule="overlap"
        )
        c_te_con = coarsen_survival_labels(
            d_te["pred_time"], d_te["deathtime"], resolution_hours=res_h, horizon_hours=12.0, rule="conservative"
        )
        # Cross-verify Stage 1 exact label matches coarsen_survival_labels y_exact 100%!
        assert np.array_equal(c_dv["y_exact"], d_dv["y_death"]), "Dev exact label mismatch vs Stage 1!"
        assert np.array_equal(c_te["y_exact"], d_te["y_death"]), "Test exact label mismatch vs Stage 1!"
        assert np.all(c_te["labels"] >= d_te["y_death"])
        assert np.all(c_te_con["labels"] <= d_te["y_death"])

        coarsening_summary[f"{int(res_h)}h"] = {
            "test_n_pos_exact": c_te["n_pos_exact"],
            "test_n_pos_overlap": c_te["n_pos_coarse"],
            "test_n_pos_conservative": c_te_con["n_pos_coarse"],
            "test_ambiguity_rate": round(c_te["ambiguity_rate"], 6),
            "test_overlap_flip_rate": round(c_te["flip_rate"], 6),
        }
        if res_h == 24.0:
            y_dv_coarse_24 = c_dv["labels"]
            y_te_coarse_24 = c_te["labels"]

    assert y_dv_coarse_24 is not None and y_te_coarse_24 is not None
    y_dv_rand_24 = generate_matched_random_noise(d_dv["y_death"], y_dv_coarse_24, seed=0)
    assert int(y_dv_rand_24.sum()) == int(y_dv_coarse_24.sum())

    # Evaluate 26-policy D2 space on dev under exact vs 24h overlap coarse labels
    t_grid = time.perf_counter()
    recs_ex = evaluate_dynamic_policy_grid(
        d_dv["stay_id"], d_dv["hour_index"], d_dv["probs"], d_dv["y_death"],
        budget_per_1k=50.0, space="D2", prepared_dev=prep_dv,
    )
    recs_24 = evaluate_dynamic_policy_grid(
        d_dv["stay_id"], d_dv["hour_index"], d_dv["probs"], y_dv_coarse_24,
        budget_per_1k=50.0, space="D2", prepared_dev=prep_dv,
    )
    grid_s = time.perf_counter() - t_grid

    best_ex = max(recs_ex, key=lambda r: (r["dev_captured_events"], -r["dev_expected_cost"]))
    eps_1se = compute_dev_one_se_bandwidth(
        d_dv["stay_id"], d_dv["subject_id"], d_dv["hour_index"], d_dv["probs"], d_dv["y_death"],
        best_ex["config"], score_key="dev_captured_events", n_boot=500, seed=42, prepared_dev=prep_dv,
    )

    attr_24 = analyze_label_coarsening_attribution(
        recs_ex, recs_24,
        test_stay_ids=d_te["stay_id"],
        test_subject_ids=d_te["subject_id"],
        test_hours=d_te["hour_index"],
        test_probs=d_te["probs"],
        y_test_exact=d_te["y_death"],
        y_test_coarse=y_te_coarse_24,
        epsilons=(0.0, 1.0, 2.0, 5.0),
        one_se_epsilon=eps_1se,
        lead_time_test=d_te["lead_time_hours"],
        n_boot=200,
        seed=42,
        prepared_test=prep_te,
    )

    # Multi-DOF D2-Dual LAR-Policy smoke
    recs_dual = evaluate_dynamic_policy_grid(
        d_dv["stay_id"], d_dv["hour_index"], d_dv["probs"], d_dv["y_death"],
        budget_per_1k=50.0, space="D2-Dual",
        silence_grid=(2.0, 4.0, 6.0, float("inf")),
        jump_grid=(0.10, 0.25, float("inf")),
        tau_high_grid=(0.20, 0.35, 0.50, 0.70),
        prepared_dev=prep_dv,
    )
    lar_dual = select_lar_dynamic_policy(
        [r["config"] for r in recs_dual],
        d_dv["stay_id"], d_dv["hour_index"], d_dv["probs"],
        d_dv["y_death"], y_dv_coarse_24,
        budget_per_1k=50.0, cost_fn=4.0, cost_fp=1.0, review_cost=0.2,
        prepared_dev=prep_dv,
    )
    assert lar_dual["feasible"] is True

    _log(
        f"    D2 grid ({len(recs_ex)} policies x 2 labels): {grid_s:.2f}s | dev 1-SE={eps_1se:.2f} events"
    )
    _log(
        f"    Exp B (24h vs exact): exact_best={attr_24['experiment_b']['exact_policy_id']} vs "
        f"coarse_best={attr_24['experiment_b']['coarse_policy_id']} | "
        f"delta_Cov={attr_24['experiment_b']['delta_coverage_coarse_minus_exact']:+.4f} | "
        f"stay_Jaccard={attr_24['experiment_b']['best_policy_stay_jaccard']:.4f}"
    )
    for ek, av in attr_24["attribution_by_epsilon"].items():
        _log(
            f"      {ek:8s} (eps={av['epsilon']:.2f}): |R_ex|={av['n_policies_exact']:2d}, "
            f"|R_24|={av['n_policies_coarse']:2d}, D_within={av['d_within']:.4f}, "
            f"D_cross={av['d_cross']:.4f}, attributed={av['attributed_to_coarsening']}, "
            f"cons={av['consensus_rate_exact']:.4f}, cont={av['contested_rate_exact']:.4f}"
        )
    _log(
        f"    LAR-Policy (D2-Dual, {lar_dual['n_feasible']} feasible): {lar_dual['policy_id']} | "
        f"robust_cost={lar_dual['robust_cost']:.5f}, max_regret={lar_dual['max_regret']:.5f}"
    )

    pillar_23 = {
        "coarsening_resolutions": coarsening_summary,
        "d2_grid_size": len(recs_ex),
        "d2_grid_elapsed_s": round(grid_s, 2),
        "dev_one_se_events": round(float(eps_1se), 4),
        "experiment_a_24h": {
            "policy_id": attr_24["experiment_a"]["policy_id"],
            "eval_shift_coverage": round(attr_24["experiment_a"]["eval_shift_coverage"], 5),
            "eval_shift_cost": round(attr_24["experiment_a"]["eval_shift_cost"], 6),
        },
        "experiment_b_24h": {
            "exact_policy_id": attr_24["experiment_b"]["exact_policy_id"],
            "coarse_policy_id": attr_24["experiment_b"]["coarse_policy_id"],
            "delta_coverage": round(attr_24["experiment_b"]["delta_coverage_coarse_minus_exact"], 5),
            "delta_captured_events": attr_24["experiment_b"]["delta_captured_events"],
            "best_policy_stay_jaccard": round(attr_24["experiment_b"]["best_policy_stay_jaccard"], 5),
        },
        "attribution_24h": {
            ek: {
                "epsilon": round(av["epsilon"], 4),
                "n_policies_exact": av["n_policies_exact"],
                "n_policies_coarse": av["n_policies_coarse"],
                "d_within": round(av["d_within"], 5),
                "d_cross": round(av["d_cross"], 5),
                "attributed_to_coarsening": av["attributed_to_coarsening"],
                "consensus_rate_exact": round(av["consensus_rate_exact"], 5),
                "contested_rate_exact": round(av["contested_rate_exact"], 5),
            }
            for ek, av in attr_24["attribution_by_epsilon"].items()
        },
        "lar_d2_dual_24h": {
            "policy_id": lar_dual["policy_id"],
            "robust_cost": round(lar_dual["robust_cost"], 6),
            "cost_exact": round(lar_dual["cost_exact"], 6),
            "cost_coarse": round(lar_dual["cost_coarse"], 6),
            "max_regret": round(lar_dual["max_regret"], 6),
            "n_feasible": lar_dual["n_feasible"],
        },
    }
    return pillar_22, pillar_23


def main() -> None:
    t0 = time.perf_counter()
    v3_dir = DEFAULT_V3_DIR
    p21 = run_pillar_21_model_smoke(v3_dir)
    p22, p23 = run_pillars_22_and_23_full_m0_smoke(v3_dir)
    report = {
        "gate": "Gate 2 E2E Smoke (Stage 2)",
        "status": "PASSED",
        "total_elapsed_s": round(time.perf_counter() - t0, 2),
        "pillar_2_1_event_objective": p21,
        "pillar_2_2_review_queue": p22,
        "pillar_2_3_policy_stability": p23,
    }
    out_path = v3_dir / "smoke_stage2_v3.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    _log(f"Gate 2 smoke PASSED in {report['total_elapsed_s']:.2f}s -> {out_path}")


if __name__ == "__main__":
    main()
