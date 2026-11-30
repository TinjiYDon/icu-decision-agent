"""Train and evaluate V3 M0 strong baseline (single-seed + 5-seed ensemble + calibration).

Evaluates strictly on the sealed `dataset_v3_causal` (strict `storetime <= t`, in-ICU survival,
zero discharge ICD, 60/20/20 `subject_id` split, uniform `H = 1..12h`), plus sensitivity check on
`dataset_v3_coalesce` (`COALESCE(storetime, charttime) <= t`) and a `{1,2,4,6}` hour slice.
All uncertainty intervals use 1,000-replicate `subject_id` cluster bootstrap.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl

from domain.etl.v3_causal_pipeline import DEFAULT_V3_DIR, assert_no_forbidden_features
from domain.models.calibration import (
    ProbabilityCalibrator,
    SubjectBootBundle,
    point_metrics_v3,
)

SEEDS = (42, 43, 44, 45, 46)
M0_LGB_PARAMS: dict[str, Any] = {
    "objective": "binary",
    "metric": "binary_logloss",
    "n_estimators": 800,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_child_samples": 50,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "deterministic": True,
    "n_jobs": 16,
    "verbose": -1,
}


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _train_single_m0(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_dv: np.ndarray,
    y_dv: np.ndarray,
    X_te: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, lgb.LGBMClassifier]:
    params = dict(M0_LGB_PARAMS)
    params["random_state"] = seed
    model = lgb.LGBMClassifier(**params)
    model.fit(
        X_tr,
        y_tr,
        eval_set=[(X_dv, y_dv)],
        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
    )
    p_dv = model.predict_proba(X_dv)[:, 1]
    p_te = model.predict_proba(X_te)[:, 1]
    return p_dv, p_te, model


def _evaluate_model_with_calibration(
    p_dv_raw: np.ndarray,
    y_dv: np.ndarray,
    p_te_raw: np.ndarray,
    y_te: np.ndarray,
    subj_te: np.ndarray,
    *,
    n_boot: int,
    seed: int = 42,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for cal_method in ("none", "platt", "isotonic"):
        cal = ProbabilityCalibrator(method=cal_method).fit(p_dv_raw, y_dv)
        p_dv = cal.predict(p_dv_raw)
        p_te = cal.predict(p_te_raw)
        dev_m = point_metrics_v3(y_dv, p_dv)
        test_m = point_metrics_v3(y_te, p_te)
        ci = SubjectBootBundle(y_te, p_te).bootstrap(subj_te, n_boot=n_boot, seed=seed)
        out[cal_method] = {
            "dev": {k: dev_m[k] for k in ("auprc", "auroc", "brier", "logloss", "ece15", "cal_slope", "cal_intercept")},
            "test": test_m,
            "test_ci_95": ci,
        }
    return out


def run_m0_for_dataset(
    out_dir: Path,
    dataset_stem: str,
    manifest_name: str,
    *,
    seeds: tuple[int, ...] = SEEDS,
    n_boot: int = 1000,
    save_models_dir: Path | None = None,
) -> tuple[dict[str, Any], pd.DataFrame]:
    t0 = time.time()
    manifest = json.loads((out_dir / manifest_name).read_text(encoding="utf-8"))
    feat_cols: list[str] = manifest["feature_cols"]
    assert_no_forbidden_features(feat_cols)

    pq_path = out_dir / dataset_stem / "features.parquet"
    _log(f"[{dataset_stem}] loading {pq_path} ({len(feat_cols)} features)...")
    df = pl.read_parquet(pq_path)

    tr_df = df.filter(pl.col("fold") == "train")
    dv_df = df.filter(pl.col("fold") == "dev")
    te_df = df.filter(pl.col("fold") == "test")
    del df

    X_tr = tr_df.select(feat_cols).to_numpy().astype(np.float32, copy=False)
    y_tr = tr_df["y_death"].to_numpy().astype(np.int32, copy=False)
    X_dv = dv_df.select(feat_cols).to_numpy().astype(np.float32, copy=False)
    y_dv = dv_df["y_death"].to_numpy().astype(np.int32, copy=False)
    X_te = te_df.select(feat_cols).to_numpy().astype(np.float32, copy=False)
    y_te = te_df["y_death"].to_numpy().astype(np.int32, copy=False)

    subj_te = te_df["subject_id"].to_numpy()
    stay_te = te_df["stay_id"].to_numpy()
    hour_te = te_df["hour_index"].to_numpy()
    subj_dv = dv_df["subject_id"].to_numpy()
    stay_dv = dv_df["stay_id"].to_numpy()
    hour_dv = dv_df["hour_index"].to_numpy()
    del tr_df, dv_df, te_df

    dv_preds: list[np.ndarray] = []
    te_preds: list[np.ndarray] = []
    best_iters: list[int] = []
    first_model: lgb.LGBMClassifier | None = None

    for idx, s in enumerate(seeds):
        ts = time.time()
        p_dv, p_te, mdl = _train_single_m0(X_tr, y_tr, X_dv, y_dv, X_te, seed=s)
        dv_preds.append(p_dv)
        te_preds.append(p_te)
        best_iters.append(int(mdl.best_iteration_ or M0_LGB_PARAMS["n_estimators"]))
        if idx == 0:
            first_model = mdl
        if save_models_dir is not None:
            save_models_dir.mkdir(parents=True, exist_ok=True)
            mdl.booster_.save_model(str(save_models_dir / f"m0_seed{s}.txt"))
        _log(
            f"[{dataset_stem}] seed={s} best_iter={best_iters[-1]} "
            f"dev_AP={point_metrics_v3(y_dv, p_dv)['auprc']:.4f} "
            f"test_AP={point_metrics_v3(y_te, p_te)['auprc']:.4f} ({time.time()-ts:.1f}s)"
        )

    p_dv_s42, p_te_s42 = dv_preds[0], te_preds[0]
    p_dv_ens = np.mean(dv_preds, axis=0)
    p_te_ens = np.mean(te_preds, axis=0)

    _log(f"[{dataset_stem}] evaluating calibration + {n_boot}x subject_id bootstrap...")
    eval_single = _evaluate_model_with_calibration(p_dv_s42, y_dv, p_te_s42, y_te, subj_te, n_boot=n_boot, seed=42)
    eval_ens = _evaluate_model_with_calibration(p_dv_ens, y_dv, p_te_ens, y_te, subj_te, n_boot=n_boot, seed=42)

    # Hour-slice {1,2,4,6} comparison against historical B5/B7 window
    mask_1246 = np.isin(hour_te, [1, 2, 4, 6])
    slice_1246 = {
        "n_rows": int(mask_1246.sum()),
        "n_pos": int(y_te[mask_1246].sum()),
        "m0_single_raw": {
            k: v
            for k, v in point_metrics_v3(y_te[mask_1246], p_te_s42[mask_1246]).items()
            if k != "reliability_bins"
        },
        "m0_ens5_raw": {
            k: v
            for k, v in point_metrics_v3(y_te[mask_1246], p_te_ens[mask_1246]).items()
            if k != "reliability_bins"
        },
    }

    # Per-hour test AUPRC / AUROC / Brier for M0 ensemble
    per_hour_test: dict[str, dict[str, Any]] = {}
    for h in sorted(np.unique(hour_te)):
        mh = hour_te == h
        pm = point_metrics_v3(y_te[mh], p_te_ens[mh], budgets=(50,))
        per_hour_test[str(int(h))] = {
            "n": pm["n"],
            "n_pos": pm["n_pos"],
            "prevalence": pm["prevalence"],
            "auprc": pm["auprc"],
            "auroc": pm["auroc"],
            "brier": pm["brier"],
            "ece15": pm["ece15"],
        }

    # Feature importance (top 30 by gain from seed 42)
    top_feats: list[dict[str, Any]] = []
    if first_model is not None:
        gains = first_model.booster_.feature_importance(importance_type="gain")
        order = np.argsort(-gains)
        for i in order[:30]:
            top_feats.append({"feature": feat_cols[int(i)], "gain": round(float(gains[int(i)]), 2)})

    # Build dev+test prediction frame for downstream Stage 2/3 reuse
    platt_ens = ProbabilityCalibrator(method="platt").fit(p_dv_ens, y_dv)
    iso_ens = ProbabilityCalibrator(method="isotonic").fit(p_dv_ens, y_dv)
    preds_df = pd.concat([
        pd.DataFrame({
            "stay_id": stay_dv, "subject_id": subj_dv, "hour_index": hour_dv,
            "fold": "dev", "y_death": y_dv,
            "p_m0_s42": p_dv_s42.astype(np.float32),
            "p_m0_ens5": p_dv_ens.astype(np.float32),
            "p_m0_ens5_platt": platt_ens.predict(p_dv_ens).astype(np.float32),
            "p_m0_ens5_iso": iso_ens.predict(p_dv_ens).astype(np.float32),
        }),
        pd.DataFrame({
            "stay_id": stay_te, "subject_id": subj_te, "hour_index": hour_te,
            "fold": "test", "y_death": y_te,
            "p_m0_s42": p_te_s42.astype(np.float32),
            "p_m0_ens5": p_te_ens.astype(np.float32),
            "p_m0_ens5_platt": platt_ens.predict(p_te_ens).astype(np.float32),
            "p_m0_ens5_iso": iso_ens.predict(p_te_ens).astype(np.float32),
        }),
    ], ignore_index=True)

    result = {
        "dataset": dataset_stem,
        "dataset_sha256": manifest["files"]["features_parquet"]["sha256"],
        "lab_mode": manifest["lab_mode"],
        "n_features": len(feat_cols),
        "seeds": list(seeds),
        "best_iterations": best_iters,
        "lgb_params": M0_LGB_PARAMS,
        "n_boot": n_boot,
        "m0_single_seed42": eval_single,
        "m0_ensemble_5seed": eval_ens,
        "slice_hours_1_2_4_6": slice_1246,
        "per_hour_test_ens5": per_hour_test,
        "top_30_features_gain": top_feats,
        "elapsed_s": round(time.time() - t0, 2),
    }
    return result, preds_df


def main() -> None:
    ap = argparse.ArgumentParser(description="Train & evaluate V3 M0 causal strong baseline.")
    ap.add_argument("--v3-dir", default=str(DEFAULT_V3_DIR))
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--skip-sensitivity", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.v3_dir)
    m0_dir = out_dir / "m0"
    m0_dir.mkdir(parents=True, exist_ok=True)

    primary_res, primary_preds = run_m0_for_dataset(
        out_dir,
        "dataset_v3_causal",
        "data_manifest_v3.json",
        seeds=SEEDS,
        n_boot=args.boot,
        save_models_dir=m0_dir / "models",
    )
    primary_preds.to_parquet(m0_dir / "preds_m0_v3_causal.parquet", index=False)

    sensitivity_res = None
    paired_storetime_vs_coalesce = None
    if not args.skip_sensitivity and (out_dir / "dataset_v3_coalesce" / "features.parquet").is_file():
        sensitivity_res, sens_preds = run_m0_for_dataset(
            out_dir,
            "dataset_v3_coalesce",
            "data_manifest_dataset_v3_coalesce.json",
            seeds=(42,),
            n_boot=args.boot,
            save_models_dir=None,
        )
        sens_preds.to_parquet(m0_dir / "preds_m0_v3_coalesce.parquet", index=False)

        # Paired subject-level bootstrap: strict_storetime (seed 42) vs coalesce_storetime (seed 42)
        te_p = primary_preds[primary_preds["fold"] == "test"].sort_values(["stay_id", "hour_index"])
        te_s = sens_preds[sens_preds["fold"] == "test"].sort_values(["stay_id", "hour_index"])
        assert len(te_p) == len(te_s) and (te_p["stay_id"].values == te_s["stay_id"].values).all()
        bb_strict = SubjectBootBundle(te_p["y_death"].values, te_p["p_m0_s42"].values)
        bb_coal = SubjectBootBundle(te_s["y_death"].values, te_s["p_m0_s42"].values)
        paired_storetime_vs_coalesce = {
            "auprc_delta_strict_minus_coalesce": bb_strict.paired_delta(
                bb_coal, te_p["subject_id"].values, metric="auprc", n_boot=args.boot, seed=42
            ),
            "brier_delta_strict_minus_coalesce": bb_strict.paired_delta(
                bb_coal, te_p["subject_id"].values, metric="brier", n_boot=args.boot, seed=42
            ),
        }

    report = {
        "generated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "primary_strict_storetime": primary_res,
        "sensitivity_coalesce_storetime": sensitivity_res,
        "paired_strict_vs_coalesce": paired_storetime_vs_coalesce,
    }
    (m0_dir / "metrics_m0_v3.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    _log(f"Saved M0 baseline report -> {m0_dir / 'metrics_m0_v3.json'}")

    # Compact console summary
    s42_raw = primary_res["m0_single_seed42"]["none"]["test"]
    s42_ci = primary_res["m0_single_seed42"]["none"]["test_ci_95"]
    ens_raw = primary_res["m0_ensemble_5seed"]["none"]["test"]
    ens_ci = primary_res["m0_ensemble_5seed"]["none"]["test_ci_95"]
    ens_platt = primary_res["m0_ensemble_5seed"]["platt"]["test"]
    ens_iso = primary_res["m0_ensemble_5seed"]["isotonic"]["test"]
    print(
        json.dumps(
            {
                "M0_single_raw": {
                    "auprc": f"{s42_raw['auprc']:.4f} [{s42_ci['auprc']['lo']:.4f}, {s42_ci['auprc']['hi']:.4f}]",
                    "auroc": f"{s42_raw['auroc']:.4f} [{s42_ci['auroc']['lo']:.4f}, {s42_ci['auroc']['hi']:.4f}]",
                    "brier": s42_raw["brier"],
                    "ece15": s42_raw["ece15"],
                },
                "M0_ens5_raw": {
                    "auprc": f"{ens_raw['auprc']:.4f} [{ens_ci['auprc']['lo']:.4f}, {ens_ci['auprc']['hi']:.4f}]",
                    "auroc": f"{ens_raw['auroc']:.4f} [{ens_ci['auroc']['lo']:.4f}, {ens_ci['auroc']['hi']:.4f}]",
                    "brier": ens_raw["brier"],
                    "ece15": ens_raw["ece15"],
                },
                "M0_ens5_platt": {"auprc": ens_platt["auprc"], "brier": ens_platt["brier"], "ece15": ens_platt["ece15"]},
                "M0_ens5_iso": {"auprc": ens_iso["auprc"], "brier": ens_iso["brier"], "ece15": ens_iso["ece15"]},
                "paired_strict_vs_coalesce": paired_storetime_vs_coalesce,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
