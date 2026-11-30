"""Stage 3.3: Multi-resolution controlled time coarsening (LARE), epsilon-near-optimal attribution,
matched-rate random noise controls, real `patients.dod` comparison, and multi-DOF LAR-Policy.

Evaluates on the primary V3 model selected on `dev` in Stage 3.2:
1. Label suite across `dev` (220,685 rows) + `test` (224,595 rows):
   - `exact` (`admissions.deathtime` in `[t, t+12h)`)
   - Controlled survival coarsening `1h / 6h / 12h / 24h` (`overlap` primary + `conservative` sensitivity)
   - Matched-flip-rate uniform random noise (`seed = 0..9` per resolution, mean & SD)
   - Real MIMIC `patients.dod` date-level label from `stays_v3.parquet` (time coarsening + post-discharge source shift)
2. Two decision spaces:
   - Regime A (Quota-pegged dynamic queue `D2` at fixed `B = 50/1k`, maximizing event coverage):
     Tests structural robustness of fixed-quota dynamic queues against label coarsening.
   - Regime B (Capacity-capped cost-driven `D2-Dual` queue `B <= 200/1k` across 4 cost ratios
     `cost_fn : cost_fp : review_cost in {4, 8, 16, 32} : 1 : 0.2`):
     Runs Experiment A (evaluation shift), Experiment B (cross-label selection evaluated on `y_exact`
     with 1,000x `subject_id` paired bootstrap), epsilon-near-optimal attribution (`D_cross vs D_within`,
     consensus & contested rates for `eps` and `eps_1SE`), and multi-DOF `select_lar_dynamic_policy`
     vs single-hour `fit_lar_policy` (at `h = 1`).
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

from domain.decision.event_metrics import evaluate_event_queue
from domain.decision.policy_stability import (
    analyze_label_coarsening_attribution,
    compute_dev_one_se_bandwidth,
    dynamic_expected_cost,
    evaluate_dynamic_policy_grid,
    select_lar_dynamic_policy,
    stay_level_jaccard,
)
from domain.decision.review_queue import (
    PreparedQueueData,
    QueuePolicyConfig,
    calibrate_threshold_for_budget,
    simulate_review_queue,
)
from domain.etl.v3_causal_pipeline import DEFAULT_V3_DIR
from domain.labels.time_coarsening import (
    coarsen_survival_labels,
    generate_matched_random_noise,
)
from domain.models.lar_policy import fit_lar_policy, max_regret as single_hour_max_regret

RESOLUTIONS_H: tuple[float, ...] = (1.0, 6.0, 12.0, 24.0)
COST_FN_GRID: tuple[float, ...] = (4.0, 8.0, 16.0, 32.0)
RANDOM_SEEDS: tuple[int, ...] = tuple(range(10))


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def build_real_dod_12h_labels(
    pred_times_us: np.ndarray,
    dod_dates: np.ndarray,
    y_exact: np.ndarray,
    *,
    horizon_hours: float = 12.0,
) -> dict[str, Any]:
    """Construct date-level `patients.dod` 12h overlap labels `[dod 00:00, dod + 24h) cap [t, t+12h)`."""
    pred_dt = pred_times_us.astype("datetime64[us]")
    dod_d = dod_dates.astype("datetime64[D]")
    has_dod = ~np.isnat(dod_d)

    dod_start = dod_d.astype("datetime64[us]")
    dod_end = (dod_d + np.timedelta64(1, "D")).astype("datetime64[us]")
    win_end = pred_dt + np.timedelta64(int(round(horizon_hours * 3600 * 1_000_000)), "us")

    raw_overlap = np.zeros(pred_dt.size, dtype=np.int8)
    valid = np.flatnonzero(has_dod)
    if valid.size > 0:
        ov = (dod_end[valid] > pred_dt[valid]) & (dod_start[valid] < win_end[valid])
        raw_overlap[valid] = ov.astype(np.int8)

    ye = np.asarray(y_exact, dtype=np.int8).reshape(-1)
    violations = int(np.count_nonzero((ye == 1) & (raw_overlap == 0)))
    labels = np.maximum(ye, raw_overlap)
    flips_01 = int(np.count_nonzero((ye == 0) & (labels == 1)))

    return {
        "labels": labels,
        "raw_overlap": raw_overlap,
        "n_superset_violations_raw": violations,
        "n_pos_exact": int(ye.sum()),
        "n_pos_dod": int(labels.sum()),
        "n_flips_0_to_1": flips_01,
        "flip_rate": float(flips_01 / ye.size),
    }


def _precompute_dual_candidate_pool(
    stay_dv: np.ndarray,
    hour_dv: np.ndarray,
    prob_dv: np.ndarray,
    y_dv_ref: np.ndarray,
    prep_dv: PreparedQueueData,
    *,
    budget_cap_per_1k: float = 200.0,
) -> tuple[list[QueuePolicyConfig], np.ndarray]:
    """Build a rich multi-DOF D2-Dual candidate pool up to `budget_cap_per_1k` on `dev`.

    Precomputes `(M, N_dev)` int8 action matrix once so scoring under any label & cost ratio
    takes milliseconds while maintaining 100% bit-exact parity with `simulate_review_queue`.
    """
    b_levels = (15.0, 25.0, 35.0, 50.0, 75.0, 105.0, 140.0, 180.0)
    dyn_specs = (
        ("D0", 0.0, float("inf")),
        ("D1", 2.0, float("inf")),
        ("D2", 2.0, 0.10),
        ("D1", 4.0, float("inf")),
        ("D2", 4.0, 0.10),
        ("D2", 6.0, 0.15),
        ("D1", 12.0, float("inf")),
        ("D2", float("inf"), 0.15),
        ("D1", float("inf"), float("inf")),
    )
    tau_highs = (0.08, 0.15, 0.25, 0.40, 0.65, 0.90)

    configs: list[QueuePolicyConfig] = []
    actions_list: list[np.ndarray] = []
    seen_keys: set[tuple[float, float, float, float]] = set()

    for b in b_levels:
        for base_mode, sil, jmp in dyn_specs:
            tpl = QueuePolicyConfig(
                mode=base_mode,
                tau=0.5,
                silence_hours=sil,
                jump_delta=(0.0 if sil == 0.0 else jmp),
            )
            cal_cfg, _ = calibrate_threshold_for_budget(
                None, None, None, tpl, target_alerts_per_1k=b,
                dev_y=y_dv_ref, n_bisect=22, polish_steps=5, prepared=prep_dv,
            )
            sim_base = simulate_review_queue(
                None, None, None, cal_cfg, prepared=prep_dv, compute_utilities=False
            )
            if sim_base.alerts_per_1k > budget_cap_per_1k + 1.0:
                continue
            trig = sim_base.actions >= 1
            tau_low = round(float(cal_cfg.tau), 6)

            for th in tau_highs:
                if th <= tau_low + 1e-5:
                    continue
                dedup_k = (tau_low, th, float(sil), float(jmp))
                if dedup_k in seen_keys:
                    continue
                seen_keys.add(dedup_k)

                dual_cfg = QueuePolicyConfig(
                    mode="D2-Dual",
                    tau=float(cal_cfg.tau),
                    tau_high=float(th),
                    silence_hours=float(sil),
                    jump_delta=(float("inf") if sil == 0.0 else float(jmp)),
                )
                act = np.where(trig, np.where(prob_dv >= th, 2, 1), 0).astype(np.int8)
                configs.append(dual_cfg)
                actions_list.append(act)

    # Bit-exact parity sanity check on 3 sampled candidates
    for check_idx in (0, len(configs) // 2, len(configs) - 1):
        sim_chk = simulate_review_queue(
            None, None, None, configs[check_idx], prepared=prep_dv, compute_utilities=False
        )
        assert np.array_equal(sim_chk.actions, actions_list[check_idx]), "Dual action parity mismatch!"

    return configs, np.vstack(actions_list)


def _score_dual_pool_for_label(
    configs: list[QueuePolicyConfig],
    actions_mat: np.ndarray,
    stay_dv: np.ndarray,
    y_dv: np.ndarray,
    prep_dv: PreparedQueueData,
    *,
    cost_fn: float,
    cost_fp: float = 1.0,
    review_cost: float = 0.2,
) -> list[dict[str, Any]]:
    """Vectorized scoring of precomputed D2-Dual pool on `dev` for a given label & cost ratio."""
    y_b = np.asarray(y_dv, dtype=bool).reshape(-1)
    pos_rows = np.flatnonzero(y_b)
    stay_inv = prep_dv.stay_inverse
    n_stays = float(prep_dv.n_stays)
    n_rows = float(prep_dv.n_rows)

    pos_stays = np.unique(stay_inv[pos_rows]) if pos_rows.size > 0 else np.empty(0, dtype=np.int64)
    n_events = int(pos_stays.size)

    records: list[dict[str, Any]] = []
    for idx, cfg in enumerate(configs):
        act = actions_mat[idx]
        if pos_rows.size > 0:
            cap_pos = pos_rows[act[pos_rows] >= 1]
            n_cap = int(np.unique(stay_inv[cap_pos]).size) if cap_pos.size > 0 else 0
        else:
            n_cap = 0
        n_missed = n_events - n_cap
        n_fp_esc = int(np.count_nonzero((~y_b) & (act == 2)))
        n_rev = int(np.count_nonzero(act == 1))
        n_esc = int(np.count_nonzero(act == 2))
        n_alt = n_rev + n_esc
        cost = (cost_fn * n_missed + cost_fp * n_fp_esc + review_cost * n_rev) / n_stays

        sil_s = "inf" if not np.isfinite(cfg.silence_hours) else f"{cfg.silence_hours:g}"
        jmp_s = "inf" if not np.isfinite(cfg.jump_delta) else f"{cfg.jump_delta:g}"
        pid = f"D2-Dual|tau={cfg.tau:.4f}|th={cfg.tau_high:.2f}|sil={sil_s}|jmp={jmp_s}"
        records.append({
            "policy_id": pid,
            "config": cfg,
            "feasible": True,
            "dev_alerts_per_1k": float(1000.0 * n_alt / n_rows),
            "dev_reviews_per_1k": float(1000.0 * n_rev / n_rows),
            "dev_escalations_per_1k": float(1000.0 * n_esc / n_rows),
            "dev_duplicate_alert_rate": 0.0,
            "dev_n_events": n_events,
            "dev_captured_events": float(n_cap),
            "dev_missed_events": n_missed,
            "dev_event_coverage": float(n_cap / n_events) if n_events > 0 else 0.0,
            "dev_expected_cost": float(cost),
            "dev_neg_cost": -float(cost),
        })
    return records


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 3.3 LARE coarsening & epsilon-near-optimal attribution.")
    ap.add_argument("--v3-dir", default=str(DEFAULT_V3_DIR))
    ap.add_argument("--boot", type=int, default=1000)
    args = ap.parse_args()

    t_start = time.perf_counter()
    v3_dir = Path(args.v3_dir)
    l_dir = v3_dir / "stage3" / "lare"
    l_dir.mkdir(parents=True, exist_ok=True)

    q_sum_path = v3_dir / "stage3" / "queue" / "queue_summary_v3.json"
    primary_model = "M0"
    if q_sum_path.is_file():
        q_sum = json.loads(q_sum_path.read_text(encoding="utf-8"))
        primary_model = q_sum["stop_loss_gate"]["selected_primary_model_for_stage3_3"]
    prob_col = f"p_{primary_model.lower()}_ens5_platt"
    _log(f"Using dev-selected primary model `{primary_model}` ({prob_col}) for Stage 3.3 LARE...")

    preds = pl.read_parquet(v3_dir / "stage3" / "models" / "preds_ablation_v3.parquet")
    aud = pl.read_parquet(v3_dir / "dataset_v3_causal" / "cohort_audit.parquet").select([
        "stay_id", "hour_index", "pred_time", "deathtime",
    ])
    stays_dod = pl.read_parquet(v3_dir / "raw_cache" / "stays_v3.parquet").select(["stay_id", "dod"])
    df = (
        preds.join(aud, on=["stay_id", "hour_index"], how="left", maintain_order="left")
        .join(stays_dod, on="stay_id", how="left", maintain_order="left")
    )

    dv = df.filter(pl.col("fold") == "dev")
    te = df.filter(pl.col("fold") == "test")

    def _extract(frame: pl.DataFrame) -> dict[str, np.ndarray]:
        return {
            "stay_id": frame["stay_id"].to_numpy(),
            "subject_id": frame["subject_id"].to_numpy(),
            "hour_index": frame["hour_index"].to_numpy(),
            "y_exact": frame["y_death"].to_numpy().astype(np.int8),
            "probs": frame[prob_col].to_numpy().astype(np.float64),
            "pred_time": frame["pred_time"].to_numpy(),
            "deathtime": frame["deathtime"].to_numpy(),
            "dod": frame["dod"].to_numpy(),
            "lead_time_hours": (
                (frame["deathtime"] - frame["pred_time"]).dt.total_microseconds().to_numpy().astype(np.float64)
                / 3_600_000_000.0
            ),
        }

    d_dv = _extract(dv)
    d_te = _extract(te)
    prep_dv = PreparedQueueData.from_arrays(d_dv["stay_id"], d_dv["hour_index"], d_dv["probs"])
    prep_te = PreparedQueueData.from_arrays(d_te["stay_id"], d_te["hour_index"], d_te["probs"])

    # ── 1. Build Full Label Suite & Label Audit Table ────────────────────────
    _log("Step 3.3A: Constructing controlled coarsening (1h/6h/12h/24h), random noise, and real `dod` labels...")
    labels_dv: dict[str, np.ndarray] = {"exact": d_dv["y_exact"]}
    labels_te: dict[str, np.ndarray] = {"exact": d_te["y_exact"]}
    audit_rows: list[dict[str, Any]] = [
        {
            "label_name": "exact",
            "rule": "exact_12h",
            "dev_pos_rows": int(d_dv["y_exact"].sum()),
            "dev_pos_rate": round(float(d_dv["y_exact"].mean()), 6),
            "test_pos_rows": int(d_te["y_exact"].sum()),
            "test_pos_rate": round(float(d_te["y_exact"].mean()), 6),
            "test_flip_rate": 0.0,
            "test_ambiguity_rate": 0.0,
        }
    ]

    for res_h in RESOLUTIONS_H:
        tag = f"{int(res_h)}h"
        for rule in ("overlap", "conservative"):
            key = f"{tag}_{rule}"
            c_dv = coarsen_survival_labels(
                d_dv["pred_time"], d_dv["deathtime"], resolution_hours=res_h, horizon_hours=12.0, rule=rule
            )
            c_te = coarsen_survival_labels(
                d_te["pred_time"], d_te["deathtime"], resolution_hours=res_h, horizon_hours=12.0, rule=rule
            )
            assert np.array_equal(c_dv["y_exact"], d_dv["y_exact"])
            assert np.array_equal(c_te["y_exact"], d_te["y_exact"])
            labels_dv[key] = c_dv["labels"]
            labels_te[key] = c_te["labels"]
            audit_rows.append({
                "label_name": key,
                "rule": rule,
                "dev_pos_rows": c_dv["n_pos_coarse"],
                "dev_pos_rate": round(float(c_dv["labels"].mean()), 6),
                "test_pos_rows": c_te["n_pos_coarse"],
                "test_pos_rate": round(float(c_te["labels"].mean()), 6),
                "test_flip_rate": round(c_te["flip_rate"], 6),
                "test_ambiguity_rate": round(c_te["ambiguity_rate"], 6),
            })

    dod_dv = build_real_dod_12h_labels(d_dv["pred_time"], d_dv["dod"], d_dv["y_exact"])
    dod_te = build_real_dod_12h_labels(d_te["pred_time"], d_te["dod"], d_te["y_exact"])
    labels_dv["real_dod"] = dod_dv["labels"]
    labels_te["real_dod"] = dod_te["labels"]
    audit_rows.append({
        "label_name": "real_dod",
        "rule": "patients_dod_overlap",
        "dev_pos_rows": dod_dv["n_pos_dod"],
        "dev_pos_rate": round(float(dod_dv["labels"].mean()), 6),
        "test_pos_rows": dod_te["n_pos_dod"],
        "test_pos_rate": round(float(dod_te["labels"].mean()), 6),
        "test_flip_rate": round(dod_te["flip_rate"], 6),
        "test_ambiguity_rate": round(dod_te["flip_rate"], 6),
    })
    pd.DataFrame(audit_rows).to_csv(l_dir / "label_audit_v3.csv", index=False)

    # ── 2. Regime A: Quota-Pegged Dynamic Queue D2 (Fixed B = 50/1k) ─────────
    _log("Step 3.3B: Running Regime A (Quota-pegged D2 space at fixed B = 50/1k)...")
    d2_ex_recs = evaluate_dynamic_policy_grid(
        d_dv["stay_id"], d_dv["hour_index"], d_dv["probs"], d_dv["y_exact"],
        budget_per_1k=50.0, space="D2", prepared_dev=prep_dv,
    )
    best_d2_ex = max(d2_ex_recs, key=lambda r: (r["dev_captured_events"], -r["dev_expected_cost"]))
    eps_1se_d2 = compute_dev_one_se_bandwidth(
        d_dv["stay_id"], d_dv["subject_id"], d_dv["hour_index"], d_dv["probs"], d_dv["y_exact"],
        best_d2_ex["config"], score_key="dev_captured_events", n_boot=args.boot, seed=42, prepared_dev=prep_dv,
    )

    regime_a_rows: list[dict[str, Any]] = []
    for lname in ("1h_overlap", "6h_overlap", "12h_overlap", "24h_overlap", "real_dod"):
        recs_g = evaluate_dynamic_policy_grid(
            d_dv["stay_id"], d_dv["hour_index"], d_dv["probs"], labels_dv[lname],
            budget_per_1k=50.0, space="D2", prepared_dev=prep_dv,
        )
        attr = analyze_label_coarsening_attribution(
            d2_ex_recs, recs_g,
            test_stay_ids=d_te["stay_id"], test_subject_ids=d_te["subject_id"],
            test_hours=d_te["hour_index"], test_probs=d_te["probs"],
            y_test_exact=d_te["y_exact"], y_test_coarse=labels_te[lname],
            epsilons=(0.0, 1.0, 2.0, 5.0), one_se_epsilon=eps_1se_d2,
            score_key="dev_captured_events", higher_is_better=True,
            lead_time_test=d_te["lead_time_hours"], n_boot=args.boot, seed=42,
            prepared_test=prep_te,
        )
        eb = attr["experiment_b"]
        a_1se = attr["attribution_by_epsilon"]["eps_1SE"]
        regime_a_rows.append({
            "regime": "RegimeA_FixedQuota_D2_B50",
            "cost_ratio": "quota_B50",
            "label": lname,
            "flip_rate_test": round(float(np.mean(labels_te[lname] != d_te["y_exact"])), 6),
            "exact_best_policy": eb["exact_policy_id"],
            "coarse_best_policy": eb["coarse_policy_id"],
            "exp_a_eval_shift_cov": round(attr["experiment_a"]["eval_shift_coverage"], 5),
            "exp_b_delta_cov_exact": round(eb["delta_coverage_coarse_minus_exact"], 5),
            "exp_b_delta_cov_lo": round(eb["paired_bootstrap_delta"]["event_coverage"]["lo"], 5),
            "exp_b_delta_cov_hi": round(eb["paired_bootstrap_delta"]["event_coverage"]["hi"], 5),
            "exp_b_delta_cost_exact": round(eb["delta_cost_coarse_minus_exact"], 6),
            "stay_jaccard_best": round(eb["best_policy_stay_jaccard"], 5),
            "d_within_1se": round(a_1se["d_within"], 5),
            "d_cross_1se": round(a_1se["d_cross"], 5),
            "attributed_1se": a_1se["attributed_to_coarsening"],
            "consensus_rate_1se": round(a_1se["consensus_rate_exact"], 5),
            "contested_rate_1se": round(a_1se["contested_rate_exact"], 5),
        })

    # ── 3. Regime B: Cost-Driven Capacity-Capped Multi-DOF D2-Dual Space ─────
    _log("Step 3.3C: Building multi-DOF D2-Dual candidate pool (B <= 200/1k) & running multi-cost attribution...")
    dual_configs, dual_dev_actions = _precompute_dual_candidate_pool(
        d_dv["stay_id"], d_dv["hour_index"], d_dv["probs"], d_dv["y_exact"], prep_dv,
        budget_cap_per_1k=200.0,
    )
    _log(f"  Built {len(dual_configs)} distinct feasible D2-Dual policies on dev.")

    attribution_rows: list[dict[str, Any]] = list(regime_a_rows)
    eps_detail_rows: list[dict[str, Any]] = []
    lar_comparisons: dict[str, Any] = {}

    primary_labels = (
        "1h_overlap",
        "6h_overlap",
        "12h_overlap",
        "24h_overlap",
        "24h_conservative",
        "real_dod",
    )

    for c_fn in COST_FN_GRID:
        cost_tag = f"{int(c_fn)}:1:0.2"
        _log(f"  Evaluating cost ratio {cost_tag}...")
        ex_recs = _score_dual_pool_for_label(
            dual_configs, dual_dev_actions, d_dv["stay_id"], d_dv["y_exact"], prep_dv,
            cost_fn=c_fn, cost_fp=1.0, review_cost=0.2,
        )
        best_ex_rec = min(ex_recs, key=lambda r: (round(r["dev_expected_cost"], 12), r["dev_alerts_per_1k"]))
        eps_1se_cost = compute_dev_one_se_bandwidth(
            d_dv["stay_id"], d_dv["subject_id"], d_dv["hour_index"], d_dv["probs"], d_dv["y_exact"],
            best_ex_rec["config"], score_key="dev_expected_cost",
            cost_fn=c_fn, cost_fp=1.0, review_cost=0.2,
            n_boot=args.boot, seed=42, prepared_dev=prep_dv,
        )
        # Convert clinical event tolerances {0, 1, 2, 5} events into per-stay cost scale (c_fn * k / N_stays_dev)
        ev_cost_unit = float(c_fn) / float(prep_dv.n_stays)
        cost_epsilons = tuple(round(k * ev_cost_unit, 8) for k in (0.0, 1.0, 2.0, 5.0))

        for lname in primary_labels:
            co_recs = _score_dual_pool_for_label(
                dual_configs, dual_dev_actions, d_dv["stay_id"], labels_dv[lname], prep_dv,
                cost_fn=c_fn, cost_fp=1.0, review_cost=0.2,
            )
            attr = analyze_label_coarsening_attribution(
                ex_recs, co_recs,
                test_stay_ids=d_te["stay_id"], test_subject_ids=d_te["subject_id"],
                test_hours=d_te["hour_index"], test_probs=d_te["probs"],
                y_test_exact=d_te["y_exact"], y_test_coarse=labels_te[lname],
                epsilons=cost_epsilons, one_se_epsilon=eps_1se_cost,
                score_key="dev_expected_cost", higher_is_better=False,
                cost_fn=c_fn, cost_fp=1.0, review_cost=0.2,
                lead_time_test=d_te["lead_time_hours"],
                n_boot=(args.boot if c_fn in (4.0, 16.0, 32.0) else 200),
                seed=42,
                prepared_test=prep_te,
            )
            eb = attr["experiment_b"]
            a_1se = attr["attribution_by_epsilon"]["eps_1SE"]

            # Matched-flip-rate uniform random noise control (10 seeds) for 1h/6h/12h/24h overlap
            rand_dcov_mean = None
            rand_dcost_mean = None
            rand_jaccard_mean = None
            if lname.endswith("_overlap"):
                r_dcovs, r_dcosts, r_jacs = [], [], []
                sim_best_ex = simulate_review_queue(
                    None, None, None, best_ex_rec["config"], prepared=prep_te, compute_utilities=False
                )
                ev_best_ex = evaluate_event_queue(
                    d_te["stay_id"], d_te["subject_id"], d_te["hour_index"], d_te["y_exact"], sim_best_ex
                )
                cost_best_ex = dynamic_expected_cost(
                    d_te["stay_id"], d_te["y_exact"], sim_best_ex.actions,
                    cost_fn=c_fn, cost_fp=1.0, review_cost=0.2, prepared=prep_te,
                )["expected_cost"]

                for rseed in RANDOM_SEEDS:
                    y_rand_dv = generate_matched_random_noise(d_dv["y_exact"], labels_dv[lname], seed=rseed)
                    r_recs = _score_dual_pool_for_label(
                        dual_configs, dual_dev_actions, d_dv["stay_id"], y_rand_dv, prep_dv,
                        cost_fn=c_fn, cost_fp=1.0, review_cost=0.2,
                    )
                    best_r = min(r_recs, key=lambda r: (round(r["dev_expected_cost"], 12), r["dev_alerts_per_1k"]))
                    sim_r = simulate_review_queue(
                        None, None, None, best_r["config"], prepared=prep_te, compute_utilities=False
                    )
                    ev_r = evaluate_event_queue(
                        d_te["stay_id"], d_te["subject_id"], d_te["hour_index"], d_te["y_exact"], sim_r
                    )
                    cost_r = dynamic_expected_cost(
                        d_te["stay_id"], d_te["y_exact"], sim_r.actions,
                        cost_fn=c_fn, cost_fp=1.0, review_cost=0.2, prepared=prep_te,
                    )["expected_cost"]
                    r_dcovs.append(float(ev_r["event_coverage"] - ev_best_ex["event_coverage"]))
                    r_dcosts.append(float(cost_r - float(cost_best_ex)))
                    r_jacs.append(stay_level_jaccard(sim_best_ex.stay_alerted, sim_r.stay_alerted))

                rand_dcov_mean = round(float(np.mean(r_dcovs)), 5)
                rand_dcost_mean = round(float(np.mean(r_dcosts)), 6)
                rand_jaccard_mean = round(float(np.mean(r_jacs)), 5)

            attribution_rows.append({
                "regime": "RegimeB_CostDriven_D2Dual",
                "cost_ratio": cost_tag,
                "label": lname,
                "flip_rate_test": round(float(np.mean(labels_te[lname] != d_te["y_exact"])), 6),
                "exact_best_policy": eb["exact_policy_id"],
                "coarse_best_policy": eb["coarse_policy_id"],
                "exp_a_eval_shift_cov": round(attr["experiment_a"]["eval_shift_coverage"], 5),
                "exp_b_delta_cov_exact": round(eb["delta_coverage_coarse_minus_exact"], 5),
                "exp_b_delta_cov_lo": round(eb["paired_bootstrap_delta"]["event_coverage"]["lo"], 5),
                "exp_b_delta_cov_hi": round(eb["paired_bootstrap_delta"]["event_coverage"]["hi"], 5),
                "exp_b_delta_cost_exact": round(eb["delta_cost_coarse_minus_exact"], 6),
                "stay_jaccard_best": round(eb["best_policy_stay_jaccard"], 5),
                "d_within_1se": round(a_1se["d_within"], 5),
                "d_cross_1se": round(a_1se["d_cross"], 5),
                "attributed_1se": a_1se["attributed_to_coarsening"],
                "consensus_rate_1se": round(a_1se["consensus_rate_exact"], 5),
                "contested_rate_1se": round(a_1se["contested_rate_exact"], 5),
                "rand10_mean_delta_cov": rand_dcov_mean,
                "rand10_mean_delta_cost": rand_dcost_mean,
                "rand10_mean_stay_jaccard": rand_jaccard_mean,
            })

            if lname in ("24h_overlap", "real_dod"):
                eps_labels = ("0_ev", "1_ev", "2_ev", "5_ev", "1_SE")
                for elbl, (_, av) in zip(eps_labels, attr["attribution_by_epsilon"].items()):
                    eps_detail_rows.append({
                        "cost_ratio": cost_tag,
                        "label": lname,
                        "tolerance_band": elbl,
                        "epsilon_cost": round(av["epsilon"], 7),
                        "n_policies_exact": av["n_policies_exact"],
                        "n_policies_coarse": av["n_policies_coarse"],
                        "d_within": round(av["d_within"], 5),
                        "d_cross": round(av["d_cross"], 5),
                        "attributed_to_coarsening": av["attributed_to_coarsening"],
                        "consensus_rate_exact": round(av["consensus_rate_exact"], 5),
                        "contested_rate_exact": round(av["contested_rate_exact"], 5),
                    })

        # Multi-DOF Dynamic LAR-Policy vs Legacy Single-Hour (h=1) LAR-Policy on 24h_overlap
        # Score dynamic LAR using already-computed dev costs
        ex_cost_map = [r["dev_expected_cost"] for r in ex_recs]
        co24_recs = _score_dual_pool_for_label(
            dual_configs, dual_dev_actions, d_dv["stay_id"], labels_dv["24h_overlap"], prep_dv,
            cost_fn=c_fn, cost_fp=1.0, review_cost=0.2,
        )
        co_cost_map = [r["dev_expected_cost"] for r in co24_recs]
        rob_costs = [max(ce, cc) for ce, cc in zip(ex_cost_map, co_cost_map)]
        lar_idx = int(np.argmin(rob_costs))
        lar_cfg = dual_configs[lar_idx]
        sim_lar_te = simulate_review_queue(None, None, None, lar_cfg, prepared=prep_te, compute_utilities=False)
        te_lar_ex = dynamic_expected_cost(
            d_te["stay_id"], d_te["y_exact"], sim_lar_te.actions,
            cost_fn=c_fn, cost_fp=1.0, review_cost=0.2, prepared=prep_te,
        )
        te_lar_24 = dynamic_expected_cost(
            d_te["stay_id"], labels_te["24h_overlap"], sim_lar_te.actions,
            cost_fn=c_fn, cost_fp=1.0, review_cost=0.2, prepared=prep_te,
        )

        # Legacy single-hour h=1 LAR-Policy comparison
        h1_dv = d_dv["hour_index"] == 1
        h1_te = d_te["hour_index"] == 1
        old_lar = fit_lar_policy(
            d_dv["probs"][h1_dv],
            labels_dv["24h_overlap"][h1_dv],
            d_dv["y_exact"][h1_dv],
            K=0.20,
            alpha=0.05,
            n_grid=50,
            cost_fn=c_fn,
            cost_fp=1.0,
            review_cost=0.2,
        )
        old_reg_te = single_hour_max_regret(
            d_te["probs"][h1_te],
            labels_te["24h_overlap"][h1_te],
            d_te["y_exact"][h1_te],
            old_lar,
            K=0.20,
            alpha=0.05,
            n_grid=50,
            cost_fn=c_fn,
            cost_fp=1.0,
            review_cost=0.2,
        )

        lar_comparisons[cost_tag] = {
            "dynamic_lar_d2_dual": {
                "policy_id": ex_recs[lar_idx]["policy_id"],
                "dev_robust_cost": round(rob_costs[lar_idx], 6),
                "dev_max_regret": round(
                    max(
                        ex_cost_map[lar_idx] - min(ex_cost_map),
                        co_cost_map[lar_idx] - min(co_cost_map),
                    ),
                    6,
                ),
                "test_cost_exact": round(float(te_lar_ex["expected_cost"]), 6),
                "test_cost_24h": round(float(te_lar_24["expected_cost"]), 6),
                "test_event_coverage_exact": round(float(te_lar_ex["event_coverage"]), 5),
                "test_alerts_per_1k": round(sim_lar_te.alerts_per_1k, 3),
            },
            "legacy_single_hour_h1_lar": {
                "feasible": old_lar.feasible,
                "tau_low": round(old_lar.tau_low, 4),
                "tau_high": round(old_lar.tau_high, 4),
                "dev_robust_cost": round(old_lar.robust_cost, 6) if np.isfinite(old_lar.robust_cost) else None,
                "test_max_regret": round(old_reg_te, 6),
            },
        }

    # Direct API sanity check on `select_lar_dynamic_policy` over a compact subset
    lar_api_check = select_lar_dynamic_policy(
        dual_configs[:20],
        d_dv["stay_id"], d_dv["hour_index"], d_dv["probs"],
        d_dv["y_exact"], labels_dv["24h_overlap"],
        budget_per_1k=200.0, cost_fn=16.0, cost_fp=1.0, review_cost=0.2, prepared_dev=prep_dv,
    )
    assert lar_api_check["feasible"] is True

    pd.DataFrame(attribution_rows).to_csv(l_dir / "lare_exp_ab_attribution.csv", index=False)
    pd.DataFrame(eps_detail_rows).to_csv(l_dir / "epsilon_consensus_table.csv", index=False)
    (l_dir / "lar_policy_comparison.json").write_text(
        json.dumps(
            {
                "generated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
                "primary_model": primary_model,
                "n_dual_candidates": len(dual_configs),
                "dod_raw_superset_violations_test": dod_te["n_superset_violations_raw"],
                "lar_by_cost_ratio": lar_comparisons,
                "elapsed_s": round(time.perf_counter() - t_start, 2),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    _log(f"Stage 3.3 COMPLETE in {time.perf_counter()-t_start:.1f}s -> {l_dir}")
    for r in attribution_rows:
        if r["label"] in ("24h_overlap", "real_dod") or r["cost_ratio"] == "16:1:0.2":
            _log(
                f"  [{r['cost_ratio']:10s} | {r['label']:15s}] "
                f"dCov={r['exp_b_delta_cov_exact']:+.4f} | Jaccard={r['stay_jaccard_best']:.4f} | "
                f"D_within={r['d_within_1se']:.4f} vs D_cross={r['d_cross_1se']:.4f} "
                f"(attr={r['attributed_1se']})"
            )


if __name__ == "__main__":
    main()
