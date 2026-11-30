"""Stage 3.1: Backbone baselines (C0-C3) + LightGBM event-objective ablation (M0 -> M1a -> M1b -> M2a).

Protocol (strictly zero test-split leakage):
1. Same-cohort causal traditional & linear baselines on `dataset_v3_causal`:
   - C0: Train prevalence constant baseline
   - C1: SOFA total score -> Isotonic calibration
   - C2: Rapid bedside scores (`qsofa` + `news2`) -> Logistic Regression
   - C3: Full 382-dim causal feature matrix -> Median impute + Standardize + clip[-8,8] + L2 Logistic
2. Single-seed (`seed=42`) hyperparameter search strictly on `dev` (13 runs):
   - M1a (`mode="uniform"`)
   - M1b (`mode="lead_time"`, `kappa in {0.5, 1.0, 2.0}`)
   - M2a (`EventSmoothMaxBCEObjective`, `alpha in {0.2, 0.5, 0.8} x tau in {0.5, 1.0, 2.0}`)
   Selection criterion on `dev`: mean dynamic queue event coverage at primary budget B=50/1k
   across D1(sil=4h) and D2(sil=4h, delta=0.10) using Platt-calibrated dev probabilities,
   breaking ties by `dev AUPRC` and `dev Brier`.
3. 5-seed ensemble (`seeds = 42..46`) + calibration (`none / platt / isotonic`) +
   1,000-replicate `subject_id` cluster bootstrap & paired comparisons against M0.
4. Checkpoints every single trained model to disk so runs are 100% resumable.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from domain.decision.event_metrics import evaluate_event_queue
from domain.decision.review_queue import (
    PreparedQueueData,
    QueuePolicyConfig,
    calibrate_threshold_for_budget,
    simulate_review_queue,
)
from domain.etl.v3_causal_pipeline import DEFAULT_V3_DIR, assert_no_forbidden_features
from domain.models.calibration import (
    ProbabilityCalibrator,
    SubjectBootBundle,
    delong_auc,
    point_metrics_v3,
)
from domain.models.event_objective import fit_lgbm_event_model

SEEDS: tuple[int, ...] = (42, 43, 44, 45, 46)
KAPPA_GRID: tuple[float, ...] = (0.5, 1.0, 2.0)
ALPHA_GRID: tuple[float, ...] = (0.2, 0.5, 0.8)
TAU_GRID: tuple[float, ...] = (0.5, 1.0, 2.0)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _eval_dev_dynamic_cov_b50(
    prep_dv_stays: np.ndarray,
    prep_dv_subjs: np.ndarray,
    prep_dv_hours: np.ndarray,
    y_dv: np.ndarray,
    p_dv_cal: np.ndarray,
) -> dict[str, float]:
    prep = PreparedQueueData.from_arrays(prep_dv_stays, prep_dv_hours, p_dv_cal)
    out: dict[str, float] = {}
    for key, tpl in (
        ("d0", QueuePolicyConfig(mode="D0", tau=0.5)),
        ("d1_sil4", QueuePolicyConfig(mode="D1", tau=0.5, silence_hours=4.0, jump_delta=float("inf"))),
        ("d2_sil4_j10", QueuePolicyConfig(mode="D2", tau=0.5, silence_hours=4.0, jump_delta=0.10)),
    ):
        cfg, _ = calibrate_threshold_for_budget(
            None, None, None, tpl, target_alerts_per_1k=50.0, dev_y=y_dv, prepared=prep
        )
        sim = simulate_review_queue(None, None, None, cfg, prepared=prep, compute_utilities=False)
        ev = evaluate_event_queue(prep_dv_stays, prep_dv_subjs, prep_dv_hours, y_dv, sim)
        out[key] = float(ev["event_coverage"])
    out["mean_d1_d2"] = 0.5 * (out["d1_sil4"] + out["d2_sil4_j10"])
    return out


def _train_or_load_run(
    ckpt_dir: Path,
    run_tag: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    stay_tr: np.ndarray,
    X_dv: np.ndarray,
    y_dv: np.ndarray,
    stay_dv: np.ndarray,
    X_te: np.ndarray,
    *,
    mode: str,
    seed: int,
    n_jobs: int,
    alpha: float = 0.5,
    tau: float = 1.0,
    kappa: float = 0.0,
    lead_time_tr: np.ndarray | None = None,
    save_booster_path: Path | None = None,
) -> dict[str, Any]:
    ckpt_npz = ckpt_dir / f"{run_tag}.npz"
    ckpt_meta = ckpt_dir / f"{run_tag}.json"
    ckpt_bst = ckpt_dir / f"{run_tag}.booster.txt"
    if ckpt_npz.is_file() and ckpt_meta.is_file():
        meta = json.loads(ckpt_meta.read_text(encoding="utf-8"))
        arrs = np.load(ckpt_npz)
        if save_booster_path is not None and ckpt_bst.is_file() and not save_booster_path.is_file():
            save_booster_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ckpt_bst, save_booster_path)
            save_booster_path.with_suffix(".meta.json").write_text(
                json.dumps(meta, indent=2), encoding="utf-8"
            )
        _log(f"  [ckpt hit] {run_tag} (best_iter={meta['best_iteration']})")
        return {
            "p_dv": arrs["p_dv"].astype(np.float64),
            "p_te": arrs["p_te"].astype(np.float64),
            "best_iteration": int(meta["best_iteration"]),
            "base_margin": float(meta["base_margin"]),
            "elapsed_s": float(meta["elapsed_s"]),
            "booster_ckpt": ckpt_bst,
        }

    t0 = time.perf_counter()
    lgb_params = {
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_child_samples": 50,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
        "deterministic": True,
        "n_jobs": int(n_jobs),
    }
    mdl = fit_lgbm_event_model(
        X_tr,
        y_tr,
        stay_tr,
        X_dev=X_dv,
        y_dev=y_dv,
        dev_stay_ids=stay_dv,
        mode=mode,
        alpha=alpha,
        tau=tau,
        kappa=kappa,
        lead_time_train=lead_time_tr,
        lgb_params=lgb_params,
        num_boost_round=800,
        early_stopping_rounds=50,
        seed=seed,
    )
    p_dv = mdl.predict_proba(X_dv)
    p_te = mdl.predict_proba(X_te)
    elapsed = time.perf_counter() - t0

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    mdl.booster.save_model(str(ckpt_bst))
    np.savez_compressed(
        ckpt_npz,
        p_dv=p_dv.astype(np.float32),
        p_te=p_te.astype(np.float32),
    )
    meta = {
        "run_tag": run_tag,
        "mode": mode,
        "seed": seed,
        "alpha": alpha,
        "tau": tau,
        "kappa": kappa,
        "best_iteration": mdl.best_iteration,
        "base_margin": mdl.base_margin,
        "elapsed_s": round(elapsed, 2),
    }
    ckpt_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    if save_booster_path is not None:
        save_booster_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ckpt_bst, save_booster_path)
        (save_booster_path.with_suffix(".meta.json")).write_text(
            json.dumps(meta, indent=2), encoding="utf-8"
        )

    _log(
        f"  [trained] {run_tag:26s} best_iter={mdl.best_iteration:3d} "
        f"dev_AP={point_metrics_v3(y_dv, p_dv)['auprc']:.4f} ({elapsed:.1f}s)"
    )
    return {
        "p_dv": p_dv,
        "p_te": p_te,
        "best_iteration": mdl.best_iteration,
        "base_margin": mdl.base_margin,
        "elapsed_s": elapsed,
        "booster_ckpt": ckpt_bst,
    }


def _fit_traditional_baselines(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_dv: np.ndarray,
    y_dv: np.ndarray,
    X_te: np.ndarray,
    feat_cols: list[str],
    ckpt_dir: Path,
) -> dict[str, dict[str, np.ndarray]]:
    ckpt_file = ckpt_dir / "traditional_c0_c3.npz"
    if ckpt_file.is_file():
        _log("  [ckpt hit] traditional baselines C0-C3")
        z = np.load(ckpt_file)
        return {
            k: {"p_dv": z[f"{k}_dv"].astype(np.float64), "p_te": z[f"{k}_te"].astype(np.float64)}
            for k in ("C0", "C1", "C2", "C3")
        }

    t0 = time.perf_counter()
    col_idx = {c: i for i, c in enumerate(feat_cols)}
    prev = float(np.mean(y_tr))
    out: dict[str, dict[str, np.ndarray]] = {
        "C0": {
            "p_dv": np.full(len(y_dv), prev, dtype=np.float64),
            "p_te": np.full(X_te.shape[0], prev, dtype=np.float64),
        }
    }

    # C1: SOFA single-score isotonic mapping (matching B1)
    i_sofa = col_idx["sofa_total"]
    sofa_med = float(np.nanmedian(X_tr[:, i_sofa]))
    s_tr = np.where(np.isnan(X_tr[:, i_sofa]), sofa_med, X_tr[:, i_sofa])
    s_dv = np.where(np.isnan(X_dv[:, i_sofa]), sofa_med, X_dv[:, i_sofa])
    s_te = np.where(np.isnan(X_te[:, i_sofa]), sofa_med, X_te[:, i_sofa])
    iso_c1 = IsotonicRegression(out_of_bounds="clip", y_min=1e-5, y_max=1.0 - 1e-5)
    iso_c1.fit(s_tr, y_tr)
    out["C1"] = {
        "p_dv": np.asarray(iso_c1.predict(s_dv), dtype=np.float64),
        "p_te": np.asarray(iso_c1.predict(s_te), dtype=np.float64),
    }

    # C2: Bedside rapid rule scores (qsofa + news2) Logistic Regression (matching B2)
    idx_c2 = [col_idx["qsofa"], col_idx["news2"]]
    med_c2 = np.nanmedian(X_tr[:, idx_c2], axis=0)
    x2_tr = np.where(np.isnan(X_tr[:, idx_c2]), med_c2, X_tr[:, idx_c2]).astype(np.float64)
    x2_dv = np.where(np.isnan(X_dv[:, idx_c2]), med_c2, X_dv[:, idx_c2]).astype(np.float64)
    x2_te = np.where(np.isnan(X_te[:, idx_c2]), med_c2, X_te[:, idx_c2]).astype(np.float64)
    mu2 = x2_tr.mean(axis=0)
    sd2 = np.maximum(x2_tr.std(axis=0), 1e-6)
    lr_c2 = LogisticRegression(C=1.0, solver="lbfgs", max_iter=500)
    lr_c2.fit((x2_tr - mu2) / sd2, y_tr)
    out["C2"] = {
        "p_dv": lr_c2.predict_proba((x2_dv - mu2) / sd2)[:, 1],
        "p_te": lr_c2.predict_proba((x2_te - mu2) / sd2)[:, 1],
    }

    # C3: Full 382-dim L2 Logistic Regression (median impute + standardize + clip[-8,8], C=0.1, matching B3)
    def _prep_full_lr(
        mat: np.ndarray, med: np.ndarray, mu: np.ndarray, sd: np.ndarray
    ) -> np.ndarray:
        res = np.empty(mat.shape, dtype=np.float64)
        for j in range(mat.shape[1]):
            col = mat[:, j]
            filled = np.where(np.isnan(col), med[j], col).astype(np.float64)
            res[:, j] = np.clip((filled - mu[j]) / sd[j], -8.0, 8.0)
        return res

    med_all = np.empty(X_tr.shape[1], dtype=np.float64)
    mu_all = np.empty(X_tr.shape[1], dtype=np.float64)
    sd_all = np.empty(X_tr.shape[1], dtype=np.float64)
    for j in range(X_tr.shape[1]):
        col = X_tr[:, j]
        m = float(np.nanmedian(col))
        filled = np.where(np.isnan(col), m, col).astype(np.float64)
        med_all[j] = m
        mu_all[j] = float(filled.mean())
        sd_all[j] = max(float(filled.std()), 1e-6)

    X3_tr = _prep_full_lr(X_tr, med_all, mu_all, sd_all)
    X3_dv = _prep_full_lr(X_dv, med_all, mu_all, sd_all)
    X3_te = _prep_full_lr(X_te, med_all, mu_all, sd_all)
    try:
        lr_c3 = LogisticRegression(C=0.1, solver="newton-cholesky", max_iter=100)
        lr_c3.fit(X3_tr, y_tr)
    except ValueError:
        lr_c3 = LogisticRegression(C=0.1, solver="lbfgs", max_iter=400)
        lr_c3.fit(X3_tr, y_tr)
    out["C3"] = {
        "p_dv": lr_c3.predict_proba(X3_dv)[:, 1],
        "p_te": lr_c3.predict_proba(X3_te)[:, 1],
    }
    del X3_tr, X3_dv, X3_te

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        ckpt_file,
        C0_dv=out["C0"]["p_dv"].astype(np.float32),
        C0_te=out["C0"]["p_te"].astype(np.float32),
        C1_dv=out["C1"]["p_dv"].astype(np.float32),
        C1_te=out["C1"]["p_te"].astype(np.float32),
        C2_dv=out["C2"]["p_dv"].astype(np.float32),
        C2_te=out["C2"]["p_te"].astype(np.float32),
        C3_dv=out["C3"]["p_dv"].astype(np.float32),
        C3_te=out["C3"]["p_te"].astype(np.float32),
    )
    _log(f"  [trained] traditional baselines C0-C3 in {time.perf_counter()-t0:.1f}s")
    return out


def _full_calibration_eval(
    p_dv_raw: np.ndarray,
    y_dv: np.ndarray,
    p_te_raw: np.ndarray,
    y_te: np.ndarray,
    subj_te: np.ndarray,
    *,
    n_boot: int,
    seed: int = 42,
    cals: tuple[str, ...] = ("none", "platt", "isotonic"),
) -> tuple[dict[str, Any], dict[str, tuple[np.ndarray, np.ndarray]]]:
    metrics_out: dict[str, Any] = {}
    preds_out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for cal_m in cals:
        cal = ProbabilityCalibrator(method=cal_m).fit(p_dv_raw, y_dv)
        p_dv = cal.predict(p_dv_raw)
        p_te = cal.predict(p_te_raw)
        preds_out[cal_m] = (p_dv, p_te)
        dev_m = point_metrics_v3(y_dv, p_dv)
        test_m = point_metrics_v3(y_te, p_te)
        ci = SubjectBootBundle(y_te, p_te).bootstrap(subj_te, n_boot=n_boot, seed=seed)
        metrics_out[cal_m] = {
            "dev": {
                k: dev_m[k]
                for k in ("auprc", "auroc", "brier", "logloss", "ece15", "cal_slope", "cal_intercept")
            },
            "test": test_m,
            "test_ci_95": ci,
        }
    return metrics_out, preds_out


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 3.1 backbone & event objective ablation.")
    ap.add_argument("--v3-dir", default=str(DEFAULT_V3_DIR))
    ap.add_argument("--n-jobs", type=int, default=16)
    ap.add_argument("--boot", type=int, default=1000)
    args = ap.parse_args()

    t_start = time.perf_counter()
    v3_dir = Path(args.v3_dir)
    s3_models_dir = v3_dir / "stage3" / "models"
    ckpt_dir = s3_models_dir / "checkpoints"
    s3_models_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((v3_dir / "data_manifest_v3.json").read_text(encoding="utf-8"))
    feat_cols: list[str] = manifest["feature_cols"]
    assert_no_forbidden_features(feat_cols)

    _log(f"Loading sealed dataset_v3_causal ({len(feat_cols)} features)...")
    df = pl.read_parquet(v3_dir / "dataset_v3_causal" / "features.parquet")
    aud_tr = (
        pl.read_parquet(v3_dir / "dataset_v3_causal" / "cohort_audit.parquet")
        .filter(pl.col("fold") == "train")
        .select([
            "stay_id",
            "hour_index",
            ((pl.col("deathtime") - pl.col("pred_time")).dt.total_microseconds() / 3_600_000_000.0).alias(
                "lead_time_hours"
            ),
        ])
    )

    tr_df = df.filter(pl.col("fold") == "train").join(
        aud_tr, on=["stay_id", "hour_index"], how="left", maintain_order="left"
    )
    dv_df = df.filter(pl.col("fold") == "dev")
    te_df = df.filter(pl.col("fold") == "test")
    del df

    X_tr = tr_df.select(feat_cols).to_numpy().astype(np.float32, copy=False)
    y_tr = tr_df["y_death"].to_numpy().astype(np.int32, copy=False)
    stay_tr = tr_df["stay_id"].to_numpy()
    lt_tr = tr_df["lead_time_hours"].to_numpy().astype(np.float64, copy=False)

    X_dv = dv_df.select(feat_cols).to_numpy().astype(np.float32, copy=False)
    y_dv = dv_df["y_death"].to_numpy().astype(np.int32, copy=False)
    stay_dv = dv_df["stay_id"].to_numpy()
    subj_dv = dv_df["subject_id"].to_numpy()
    hour_dv = dv_df["hour_index"].to_numpy()

    X_te = te_df.select(feat_cols).to_numpy().astype(np.float32, copy=False)
    y_te = te_df["y_death"].to_numpy().astype(np.int32, copy=False)
    stay_te = te_df["stay_id"].to_numpy()
    subj_te = te_df["subject_id"].to_numpy()
    hour_te = te_df["hour_index"].to_numpy()
    del tr_df, dv_df, te_df

    # Verify exact alignment with Stage 1 sealed M0 predictions
    m0_df = pl.read_parquet(v3_dir / "m0" / "preds_m0_v3_causal.parquet")
    m0_dv = m0_df.filter(pl.col("fold") == "dev")
    m0_te = m0_df.filter(pl.col("fold") == "test")
    assert np.array_equal(m0_dv["stay_id"].to_numpy(), stay_dv) and np.array_equal(
        m0_dv["hour_index"].to_numpy(), hour_dv
    ), "M0 dev ordering mismatch!"
    assert np.array_equal(m0_te["stay_id"].to_numpy(), stay_te) and np.array_equal(
        m0_te["hour_index"].to_numpy(), hour_te
    ), "M0 test ordering mismatch!"

    p_m0_s42_dv = m0_dv["p_m0_s42"].to_numpy().astype(np.float64)
    p_m0_s42_te = m0_te["p_m0_s42"].to_numpy().astype(np.float64)
    p_m0_ens_dv = m0_dv["p_m0_ens5"].to_numpy().astype(np.float64)
    p_m0_ens_te = m0_te["p_m0_ens5"].to_numpy().astype(np.float64)

    # ── 1. Traditional & Linear Causal Baselines (C0-C3) ─────────────────────
    _log("Step 3.1A: Fitting/loading same-cohort causal baselines C0-C3...")
    c_preds = _fit_traditional_baselines(X_tr, y_tr, X_dv, y_dv, X_te, feat_cols, ckpt_dir)

    # ── 2. Single-Seed (seed=42) Dev Hyperparameter Search ───────────────────
    _log("Step 3.1B: Running single-seed (seed=42) dev hyperparameter search (M1a / M1b / M2a)...")
    search_rows: list[dict[str, Any]] = []

    def _record_dev_candidate(
        family: str,
        tag: str,
        p_dv_raw: np.ndarray,
        best_iter: int,
        *,
        alpha: float | None = None,
        tau: float | None = None,
        kappa: float | None = None,
    ) -> dict[str, Any]:
        cal_p = ProbabilityCalibrator(method="platt").fit(p_dv_raw, y_dv).predict(p_dv_raw)
        pm_raw = point_metrics_v3(y_dv, p_dv_raw, budgets=(50,))
        pm_platt = point_metrics_v3(y_dv, cal_p, budgets=(50,))
        qcov = _eval_dev_dynamic_cov_b50(stay_dv, subj_dv, hour_dv, y_dv, cal_p)
        row = {
            "family": family,
            "run_tag": tag,
            "alpha": alpha,
            "tau": tau,
            "kappa": kappa,
            "best_iteration": best_iter,
            "dev_auprc": pm_raw["auprc"],
            "dev_auroc": pm_raw["auroc"],
            "dev_brier_raw": pm_raw["brier"],
            "dev_brier_platt": pm_platt["brier"],
            "dev_ece_platt": pm_platt["ece15"],
            "dev_cov_d0_b50": round(qcov["d0"], 6),
            "dev_cov_d1_b50": round(qcov["d1_sil4"], 6),
            "dev_cov_d2_b50": round(qcov["d2_sil4_j10"], 6),
            "dev_mean_dyn_cov_b50": round(qcov["mean_d1_d2"], 6),
        }
        search_rows.append(row)
        return row

    _record_dev_candidate("M0", "m0_s42", p_m0_s42_dv, best_iter=177)

    # M1a seed 42
    r_m1a_42 = _train_or_load_run(
        ckpt_dir, "m1a_seed42", X_tr, y_tr, stay_tr, X_dv, y_dv, stay_dv, X_te,
        mode="m1a", seed=42, n_jobs=args.n_jobs,
        save_booster_path=v3_dir / "m1a" / "models" / "m1a_seed42.txt",
    )
    _record_dev_candidate("M1a", "m1a_seed42", r_m1a_42["p_dv"], r_m1a_42["best_iteration"])

    # M1b grid (seed 42)
    m1b_s42_runs: dict[float, dict[str, Any]] = {}
    m1b_dev_rows: list[dict[str, Any]] = []
    for kap in KAPPA_GRID:
        tag = f"m1b_k{kap:g}_seed42"
        r = _train_or_load_run(
            ckpt_dir, tag, X_tr, y_tr, stay_tr, X_dv, y_dv, stay_dv, X_te,
            mode="m1b", kappa=kap, lead_time_tr=lt_tr, seed=42, n_jobs=args.n_jobs,
        )
        m1b_s42_runs[kap] = r
        m1b_dev_rows.append(_record_dev_candidate("M1b", tag, r["p_dv"], r["best_iteration"], kappa=kap))

    best_m1b_row = max(
        m1b_dev_rows,
        key=lambda r: (r["dev_mean_dyn_cov_b50"], r["dev_auprc"], -r["dev_brier_platt"]),
    )
    best_kappa = float(best_m1b_row["kappa"])
    _log(
        f"  Selected M1b* on dev: kappa={best_kappa} "
        f"(dev_mean_dyn_cov={best_m1b_row['dev_mean_dyn_cov_b50']:.4f}, dev_AP={best_m1b_row['dev_auprc']:.4f})"
    )

    # M2a grid (seed 42)
    m2a_s42_runs: dict[tuple[float, float], dict[str, Any]] = {}
    m2a_dev_rows: list[dict[str, Any]] = []
    for alp in ALPHA_GRID:
        for tau_v in TAU_GRID:
            tag = f"m2a_a{alp:g}_t{tau_v:g}_seed42"
            r = _train_or_load_run(
                ckpt_dir, tag, X_tr, y_tr, stay_tr, X_dv, y_dv, stay_dv, X_te,
                mode="m2a", alpha=alp, tau=tau_v, seed=42, n_jobs=args.n_jobs,
            )
            m2a_s42_runs[(alp, tau_v)] = r
            m2a_dev_rows.append(
                _record_dev_candidate(
                    "M2a", tag, r["p_dv"], r["best_iteration"], alpha=alp, tau=tau_v
                )
            )

    best_m2a_row = max(
        m2a_dev_rows,
        key=lambda r: (r["dev_mean_dyn_cov_b50"], r["dev_auprc"], -r["dev_brier_platt"]),
    )
    best_alpha = float(best_m2a_row["alpha"])
    best_tau = float(best_m2a_row["tau"])
    _log(
        f"  Selected M2a* on dev: alpha={best_alpha}, tau={best_tau} "
        f"(dev_mean_dyn_cov={best_m2a_row['dev_mean_dyn_cov_b50']:.4f}, dev_AP={best_m2a_row['dev_auprc']:.4f})"
    )

    pd.DataFrame(search_rows).to_csv(s3_models_dir / "hyperparam_search_dev.csv", index=False)

    # ── 3. Complete 5-Seed Ensembles (seeds 42..46) for M1a, M1b*, M2a* ──────
    _log("Step 3.1C: Completing 5-seed ensembles (seeds 42..46) for M1a, M1b*, M2a*...")
    for fam_dir_name, run42, dst_name in (
        ("m1b", m1b_s42_runs[best_kappa], "m1b_seed42.txt"),
        ("m2a", m2a_s42_runs[(best_alpha, best_tau)], "m2a_seed42.txt"),
    ):
        dst = v3_dir / fam_dir_name / "models" / dst_name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(run42["booster_ckpt"], dst)
        shutil.copy2(run42["booster_ckpt"].with_suffix("").with_suffix(".json"), dst.with_suffix(".meta.json"))

    ens_runs: dict[str, list[dict[str, Any]]] = {
        "M1a": [r_m1a_42],
        "M1b": [m1b_s42_runs[best_kappa]],
        "M2a": [m2a_s42_runs[(best_alpha, best_tau)]],
    }

    for s in SEEDS[1:]:
        ens_runs["M1a"].append(
            _train_or_load_run(
                ckpt_dir, f"m1a_seed{s}", X_tr, y_tr, stay_tr, X_dv, y_dv, stay_dv, X_te,
                mode="m1a", seed=s, n_jobs=args.n_jobs,
                save_booster_path=v3_dir / "m1a" / "models" / f"m1a_seed{s}.txt",
            )
        )
        ens_runs["M1b"].append(
            _train_or_load_run(
                ckpt_dir, f"m1b_k{best_kappa:g}_seed{s}", X_tr, y_tr, stay_tr, X_dv, y_dv, stay_dv, X_te,
                mode="m1b", kappa=best_kappa, lead_time_tr=lt_tr, seed=s, n_jobs=args.n_jobs,
                save_booster_path=v3_dir / "m1b" / "models" / f"m1b_seed{s}.txt",
            )
        )
        ens_runs["M2a"].append(
            _train_or_load_run(
                ckpt_dir, f"m2a_a{best_alpha:g}_t{best_tau:g}_seed{s}",
                X_tr, y_tr, stay_tr, X_dv, y_dv, stay_dv, X_te,
                mode="m2a", alpha=best_alpha, tau=best_tau, seed=s, n_jobs=args.n_jobs,
                save_booster_path=v3_dir / "m2a" / "models" / f"m2a_seed{s}.txt",
            )
        )

    del X_tr, X_dv, X_te

    p_ens: dict[str, dict[str, np.ndarray]] = {
        "M0": {"p_dv": p_m0_ens_dv, "p_te": p_m0_ens_te},
    }
    p_s42: dict[str, dict[str, np.ndarray]] = {
        "M0": {"p_dv": p_m0_s42_dv, "p_te": p_m0_s42_te},
        "M1a": {"p_dv": ens_runs["M1a"][0]["p_dv"], "p_te": ens_runs["M1a"][0]["p_te"]},
        "M1b": {"p_dv": ens_runs["M1b"][0]["p_dv"], "p_te": ens_runs["M1b"][0]["p_te"]},
        "M2a": {"p_dv": ens_runs["M2a"][0]["p_dv"], "p_te": ens_runs["M2a"][0]["p_te"]},
    }
    for fam in ("M1a", "M1b", "M2a"):
        p_ens[fam] = {
            "p_dv": np.mean([r["p_dv"] for r in ens_runs[fam]], axis=0),
            "p_te": np.mean([r["p_te"] for r in ens_runs[fam]], axis=0),
        }

    # ── 4. Calibration Evaluation + 1,000x subject_id Bootstrap + Paired ─────
    _log(f"Step 3.1D: Evaluating calibration + {args.boot}x subject_id bootstrap & paired tests...")
    baselines_eval: dict[str, Any] = {}
    for bname in ("C0", "C1", "C2", "C3"):
        cals_b = ("none",) if bname in ("C0", "C1") else ("none", "platt")
        m_b, _ = _full_calibration_eval(
            c_preds[bname]["p_dv"], y_dv, c_preds[bname]["p_te"], y_te, subj_te,
            n_boot=args.boot, seed=42, cals=cals_b,
        )
        baselines_eval[bname] = m_b

    single_eval: dict[str, Any] = {}
    ens_eval: dict[str, Any] = {}
    calibrated_preds: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}

    for fam in ("M0", "M1a", "M1b", "M2a"):
        s_m, _ = _full_calibration_eval(
            p_s42[fam]["p_dv"], y_dv, p_s42[fam]["p_te"], y_te, subj_te,
            n_boot=args.boot, seed=42, cals=("none", "platt"),
        )
        single_eval[fam] = s_m
        e_m, e_p = _full_calibration_eval(
            p_ens[fam]["p_dv"], y_dv, p_ens[fam]["p_te"], y_te, subj_te,
            n_boot=args.boot, seed=42, cals=("none", "platt", "isotonic"),
        )
        ens_eval[fam] = e_m
        calibrated_preds[fam] = e_p

    # Paired subject-level comparisons on Platt-calibrated 5-seed ensembles
    bb_m0 = SubjectBootBundle(y_te, calibrated_preds["M0"]["platt"][1])
    bb_c3 = SubjectBootBundle(y_te, c_preds["C3"]["p_te"])
    paired_vs_m0: dict[str, Any] = {
        "M0_minus_C3": {
            "auprc": bb_m0.paired_delta(bb_c3, subj_te, metric="auprc", n_boot=args.boot, seed=42),
            "auroc": bb_m0.paired_delta(bb_c3, subj_te, metric="auroc", n_boot=args.boot, seed=42),
            "brier": bb_m0.paired_delta(bb_c3, subj_te, metric="brier", n_boot=args.boot, seed=42),
            "delong": delong_auc(y_te, calibrated_preds["M0"]["platt"][1], c_preds["C3"]["p_te"]),
        }
    }
    for fam in ("M1a", "M1b", "M2a"):
        p_te_f = calibrated_preds[fam]["platt"][1]
        bb_f = SubjectBootBundle(y_te, p_te_f)
        paired_vs_m0[f"{fam}_minus_M0"] = {
            "auprc": bb_f.paired_delta(bb_m0, subj_te, metric="auprc", n_boot=args.boot, seed=42),
            "auroc": bb_f.paired_delta(bb_m0, subj_te, metric="auroc", n_boot=args.boot, seed=42),
            "brier": bb_f.paired_delta(bb_m0, subj_te, metric="brier", n_boot=args.boot, seed=42),
            "ece15": bb_f.paired_delta(bb_m0, subj_te, metric="ece15", n_boot=args.boot, seed=42),
            "delong": delong_auc(y_te, p_te_f, calibrated_preds["M0"]["platt"][1]),
        }

    # Historical bridge slice h in {1, 2, 4, 6}
    mask_1246 = np.isin(hour_te, [1, 2, 4, 6])
    bridge_1246: dict[str, Any] = {}
    for name, vec in (
        ("C1_SOFA", c_preds["C1"]["p_te"]),
        ("C2_NEWS2_qSOFA", c_preds["C2"]["p_te"]),
        ("C3_LR382", c_preds["C3"]["p_te"]),
        ("M0_ens5_platt", calibrated_preds["M0"]["platt"][1]),
        ("M1a_ens5_platt", calibrated_preds["M1a"]["platt"][1]),
        ("M1b_ens5_platt", calibrated_preds["M1b"]["platt"][1]),
        ("M2a_ens5_platt", calibrated_preds["M2a"]["platt"][1]),
    ):
        pm = point_metrics_v3(y_te[mask_1246], vec[mask_1246], budgets=(50,))
        bridge_1246[name] = {k: v for k, v in pm.items() if k != "reliability_bins"}

    # ── 5. Save Unified Prediction Parquet & Per-Family Artifacts ────────────
    def _build_split_frame(
        fold_name: str,
        stays: np.ndarray,
        subjs: np.ndarray,
        hours: np.ndarray,
        ys: np.ndarray,
        idx_pos: int,
    ) -> pd.DataFrame:
        cols: dict[str, Any] = {
            "stay_id": stays,
            "subject_id": subjs,
            "hour_index": hours,
            "fold": fold_name,
            "y_death": ys,
            "p_c1_sofa": c_preds["C1"]["p_dv" if idx_pos == 0 else "p_te"].astype(np.float32),
            "p_c2_rules": c_preds["C2"]["p_dv" if idx_pos == 0 else "p_te"].astype(np.float32),
            "p_c3_lr": c_preds["C3"]["p_dv" if idx_pos == 0 else "p_te"].astype(np.float32),
        }
        for fam in ("M0", "M1a", "M1b", "M2a"):
            low = fam.lower()
            cols[f"p_{low}_s42"] = p_s42[fam]["p_dv" if idx_pos == 0 else "p_te"].astype(np.float32)
            cols[f"p_{low}_ens5_raw"] = calibrated_preds[fam]["none"][idx_pos].astype(np.float32)
            cols[f"p_{low}_ens5_platt"] = calibrated_preds[fam]["platt"][idx_pos].astype(np.float32)
            cols[f"p_{low}_ens5_iso"] = calibrated_preds[fam]["isotonic"][idx_pos].astype(np.float32)
        return pd.DataFrame(cols)

    preds_all = pd.concat(
        [
            _build_split_frame("dev", stay_dv, subj_dv, hour_dv, y_dv, 0),
            _build_split_frame("test", stay_te, subj_te, hour_te, y_te, 1),
        ],
        ignore_index=True,
    )
    preds_all.to_parquet(s3_models_dir / "preds_ablation_v3.parquet", index=False)

    # Also write per-family summaries to artifacts/v3/{m1a,m1b,m2a}/ matching METRICS_LEDGER paths
    for fam, selected_cfg in (
        ("M1a", {"mode": "uniform"}),
        ("M1b", {"mode": "lead_time", "kappa": best_kappa}),
        ("M2a", {"mode": "m2a", "alpha": best_alpha, "tau": best_tau}),
    ):
        fdir = v3_dir / fam.lower()
        fdir.mkdir(parents=True, exist_ok=True)
        (fdir / f"metrics_{fam.lower()}_v3.json").write_text(
            json.dumps(
                {
                    "family": fam,
                    "selected_hyperparams": selected_cfg,
                    "dataset_sha256": manifest["files"]["features_parquet"]["sha256"],
                    "seeds": list(SEEDS),
                    "best_iterations": [r["best_iteration"] for r in ens_runs[fam]],
                    "single_seed42": single_eval[fam],
                    "ensemble_5seed": ens_eval[fam],
                    "paired_vs_M0_platt": paired_vs_m0[f"{fam}_minus_M0"],
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    # Build compact CSV summary table for METRICS_LEDGER §3.1
    table_rows: list[dict[str, Any]] = []
    for bname, label in (
        ("C0", "C0 Prevalence Constant"),
        ("C1", "C1 SOFA (Isotonic)"),
        ("C2", "C2 NEWS2+qSOFA (LR)"),
        ("C3", "C3 Full 382-dim L2-LR"),
    ):
        cal_k = "platt" if "platt" in baselines_eval[bname] else "none"
        tm = baselines_eval[bname][cal_k]["test"]
        ci = baselines_eval[bname][cal_k]["test_ci_95"]
        table_rows.append({
            "model": label,
            "calibration": cal_k,
            "auprc": tm["auprc"],
            "auprc_lo": ci["auprc"]["lo"],
            "auprc_hi": ci["auprc"]["hi"],
            "auroc": tm["auroc"],
            "auroc_lo": ci["auroc"]["lo"],
            "auroc_hi": ci["auroc"]["hi"],
            "brier": tm["brier"],
            "ece15": tm["ece15"],
            "cal_slope": tm["cal_slope"],
        })

    for fam in ("M0", "M1a", "M1b", "M2a"):
        for cal_k in ("none", "platt", "isotonic"):
            tm = ens_eval[fam][cal_k]["test"]
            ci = ens_eval[fam][cal_k]["test_ci_95"]
            table_rows.append({
                "model": f"{fam}_ens5",
                "calibration": cal_k,
                "auprc": tm["auprc"],
                "auprc_lo": ci["auprc"]["lo"],
                "auprc_hi": ci["auprc"]["hi"],
                "auroc": tm["auroc"],
                "auroc_lo": ci["auroc"]["lo"],
                "auroc_hi": ci["auroc"]["hi"],
                "brier": tm["brier"],
                "ece15": tm["ece15"],
                "cal_slope": tm["cal_slope"],
            })
    pd.DataFrame(table_rows).to_csv(s3_models_dir / "table_3_1_backbone.csv", index=False)

    full_report = {
        "generated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "dataset_sha256": manifest["files"]["features_parquet"]["sha256"],
        "n_jobs": args.n_jobs,
        "n_boot": args.boot,
        "selected_hyperparams": {
            "M1b_best_kappa": best_kappa,
            "M2a_best_alpha": best_alpha,
            "M2a_best_tau": best_tau,
            "dev_search_table": search_rows,
        },
        "traditional_baselines": baselines_eval,
        "single_seed42": single_eval,
        "ensemble_5seed": ens_eval,
        "paired_comparisons_platt": paired_vs_m0,
        "slice_hours_1_2_4_6": bridge_1246,
        "elapsed_s": round(time.perf_counter() - t_start, 2),
    }
    (s3_models_dir / "metrics_models_v3.json").write_text(
        json.dumps(full_report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    _log(f"Stage 3.1 COMPLETE in {full_report['elapsed_s']:.1f}s -> {s3_models_dir}")

    # Console digest
    for fam in ("M0", "M1a", "M1b", "M2a"):
        tm = ens_eval[fam]["platt"]["test"]
        ci = ens_eval[fam]["platt"]["test_ci_95"]
        _log(
            f"  {fam:4s} (5-seed + Platt): Test AUPRC={tm['auprc']:.4f} "
            f"[{ci['auprc']['lo']:.4f}, {ci['auprc']['hi']:.4f}] | "
            f"AUROC={tm['auroc']:.4f} | Brier={tm['brier']:.6f} | ECE={tm['ece15']:.6f}"
        )
    for k, d in paired_vs_m0.items():
        ap_d = d["auprc"]
        _log(
            f"  Paired {k:14s}: dAUPRC={ap_d['delta_mean']:+.4f} "
            f"[{ap_d['lo']:+.4f}, {ap_d['hi']:+.4f}] (p={ap_d['p_two_sided']:.4f})"
        )


if __name__ == "__main__":
    main()
