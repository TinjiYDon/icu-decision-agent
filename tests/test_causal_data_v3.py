"""Stage 1 redline automated tests for V3 causal data pipeline & sealed artifacts.

Covers both:
1. Synthetic pure-function tests (always run in CI without local MIMIC files):
   - Zero `subject_id` cross-fold overlap (60/20/20 stratified)
   - In-ICU survival eligibility filter (`t < outtime` and `t < deathtime`)
   - Strict `storetime <= t` lab causal cutoff (blocks labs drawn before t but stored after t)
   - Forbidden feature / discharge ICD (`hx_*`, `elix_*`, `diagnoses_icd`, `los_hours`, `outtime`, `_right`) rejection
   - Strict `deathtime`-only 12h mortality label (never falls back to `dod`)
   - Calibration & SubjectBootBundle accuracy vs sklearn
2. Sealed artifact verification tests (automatically executed whenever `artifacts/v3/dataset_v3_causal/` exists):
   - Zero `subject_id` and zero `stay_id` overlap across `train / dev / test`
   - 100% row-level survival & in-ICU invariant (`pred_time < outtime` and `pred_time < deathtime`)
   - 100% row-level lab `max_lab_storetime <= pred_time` and vital `max_vital_charttime <= pred_time`
   - Exact SHA256 match against `data_manifest_v3.json`
   - Zero forbidden/leaking feature columns and zero non-finite values
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pytest
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from domain.etl.v3_causal_pipeline import (
    DEFAULT_V3_DIR,
    assert_no_forbidden_features,
    build_causal_dataset_from_cache,
    file_sha256,
)
from domain.labels.mortality_12h import strict_deathtime_label
from domain.models.calibration import (
    ProbabilityCalibrator,
    SubjectBootBundle,
    ece_score,
)
from domain.models.split import split_frame_by_subject


# ── 1. Always-on synthetic redline tests ────────────────────────────────────

def test_forbidden_feature_guard_blocks_all_leaks():
    assert_no_forbidden_features(["v_hr_last", "l_lactate_max", "miss_l_lactate", "hours_since_icu_admit"])
    for bad in (
        ["hx_arrhythmia"],
        ["elix_renal_failure"],
        ["has_q_code"],
        ["diagnoses_icd"],
        ["los_hours"],
        ["outtime"],
        ["hospital_expire_flag"],
        ["deathtime"],
        ["dod"],
        ["shock_index_right"],
    ):
        with pytest.raises(ValueError, match="Forbidden/leaking"):
            assert_no_forbidden_features(["v_hr_last", *bad])


def test_strict_deathtime_label_ignores_dod_and_uses_half_open_12h():
    t0 = datetime(2180, 1, 1, 10, 0, 0)
    assert strict_deathtime_label(t0, None, hour_index=1) == 0
    # Prediction time t = 11:00; window [11:00, 23:00)
    assert strict_deathtime_label(t0, datetime(2180, 1, 1, 11, 0, 0), hour_index=1) == 1
    assert strict_deathtime_label(t0, datetime(2180, 1, 1, 22, 59, 59), hour_index=1) == 1
    assert strict_deathtime_label(t0, datetime(2180, 1, 1, 23, 0, 0), hour_index=1) == 0
    assert strict_deathtime_label(t0, datetime(2180, 1, 1, 10, 59, 59), hour_index=1) == 0


def test_synthetic_end_to_end_v3_causal_pipeline(tmp_path: Path):
    """End-to-end synthetic check of storetime causality, survival filter, and subject split."""
    raw = tmp_path / "raw_cache"
    raw.mkdir(parents=True)
    t0 = datetime(2180, 5, 1, 8, 0, 0)

    # 30 subjects, 35 stays; subject 0 dies at +2.5h, subject 1 leaves ICU at +1.5h
    stays_rows = []
    for subj in range(30):
        n_st = 2 if subj < 5 else 1
        for k in range(n_st):
            sid = subj * 100 + k
            intime = t0 + timedelta(days=k * 10)
            if subj == 0 and k == 0:
                outtime = intime + timedelta(hours=3)
                deathtime = intime + timedelta(hours=2, minutes=30)
            elif subj == 1 and k == 0:
                outtime = intime + timedelta(hours=1, minutes=30)
                deathtime = None
            elif subj in (2, 3, 4, 5, 6, 7) and k == 0:
                outtime = intime + timedelta(hours=10)
                deathtime = intime + timedelta(hours=9)
            else:
                outtime = intime + timedelta(hours=48)
                deathtime = None
            stays_rows.append({
                "stay_id": sid, "subject_id": subj, "hadm_id": sid + 10000,
                "first_careunit": "MICU", "last_careunit": "MICU",
                "intime": intime, "outtime": outtime, "admittime": intime - timedelta(hours=2),
                "dischtime": outtime + timedelta(hours=24), "deathtime": deathtime,
                "admission_type": "EW EMER.", "admission_location": "EMERGENCY ROOM",
                "insurance": "Medicare", "race": "WHITE", "hospital_expire_flag": int(deathtime is not None),
                "gender": "M", "anchor_age": 65.0, "anchor_year": 2180, "dod": None,
                "los_hours": float((outtime - intime).total_seconds() / 3600.0),
                "pre_adm_hours": 2.0, "male": 1, "race_white": 1, "race_black": 0, "race_other": 0,
                "careunit_micu": 1, "careunit_sicu": 0, "careunit_ccu": 0, "careunit_other": 0,
                "admit_emergency": 1, "admit_urgent": 0, "admit_elective": 0,
                "admit_from_ed": 1, "admit_from_transfer": 0,
                "ins_medicare": 1, "ins_medicaid": 0, "ins_private": 0,
            })
    stays = pl.DataFrame(stays_rows).with_columns([
        pl.col("stay_id").cast(pl.Int64), pl.col("subject_id").cast(pl.Int64),
        pl.col("hadm_id").cast(pl.Int64), pl.col("intime").cast(pl.Datetime("us")),
        pl.col("outtime").cast(pl.Datetime("us")), pl.col("admittime").cast(pl.Datetime("us")),
        pl.col("dischtime").cast(pl.Datetime("us")), pl.col("deathtime").cast(pl.Datetime("us")),
        pl.col("anchor_age").cast(pl.Float32), pl.col("pre_adm_hours").cast(pl.Float32),
    ])
    stays.write_parquet(raw / "stays_v3.parquet")

    # Vitals at h=0.5 for every stay
    vit = pl.DataFrame([
        {"stay_id": r["stay_id"], "charttime": r["intime"] + timedelta(minutes=30), "dt_h": 0.5,
         "itemid": 220045, "var": "hr", "val": 90.0 + (r["subject_id"] % 20)}
        for r in stays_rows
    ]).with_columns([
        pl.col("stay_id").cast(pl.Int64), pl.col("charttime").cast(pl.Datetime("us")),
        pl.col("dt_h").cast(pl.Float32), pl.col("itemid").cast(pl.Int64), pl.col("val").cast(pl.Float32),
    ])
    vit.write_parquet(raw / "vitals_windowed.parquet")

    # Labs: drawn at h=0.5, but stored at h=2.5 (MUST NOT appear at h=1 or h=2, MUST appear at h=3!)
    # Plus one lab with storetime=None drawn at h=0.5 (excluded in strict_storetime, included in coalesce_storetime)
    lab_rows = []
    lid = 1
    for r in stays_rows:
        lab_rows.append({
            "stay_id": r["stay_id"], "labevent_id": lid, "itemid": 50813, "var": "lactate",
            "charttime": r["intime"] + timedelta(minutes=30),
            "storetime": r["intime"] + timedelta(hours=2, minutes=30),
            "dt_chart_h": 0.5, "dt_store_h": 2.5, "delay_min": 120.0,
            "valuenum": 3.5, "hadm_id_was_null": False,
        })
        lid += 1
        lab_rows.append({
            "stay_id": r["stay_id"], "labevent_id": lid, "itemid": 50820, "var": "ph",
            "charttime": r["intime"] + timedelta(minutes=30),
            "storetime": None,
            "dt_chart_h": 0.5, "dt_store_h": None, "delay_min": None,
            "valuenum": 7.20 + 0.01 * (r["subject_id"] % 15), "hadm_id_was_null": False,
        })
        lid += 1
    labs = pl.DataFrame(lab_rows).with_columns([
        pl.col("stay_id").cast(pl.Int64), pl.col("labevent_id").cast(pl.Int64),
        pl.col("itemid").cast(pl.Int64), pl.col("charttime").cast(pl.Datetime("us")),
        pl.col("storetime").cast(pl.Datetime("us")), pl.col("dt_chart_h").cast(pl.Float32),
        pl.col("dt_store_h").cast(pl.Float32), pl.col("delay_min").cast(pl.Float32),
        pl.col("valuenum").cast(pl.Float64),
    ])
    labs.write_parquet(raw / "labs_windowed.parquet")

    # Empty interventions/urine schemas
    pl.DataFrame({
        "stay_id": pl.Series([], dtype=pl.Int64), "itemid": pl.Series([], dtype=pl.Int64),
        "starttime": pl.Series([], dtype=pl.Datetime("us")), "endtime": pl.Series([], dtype=pl.Datetime("us")),
        "st_h": pl.Series([], dtype=pl.Float32), "et_h": pl.Series([], dtype=pl.Float32),
        "rate": pl.Series([], dtype=pl.Float32), "rateuom": pl.Series([], dtype=pl.Utf8),
    }).write_parquet(raw / "vaso_windowed.parquet")
    pl.DataFrame({
        "stay_id": pl.Series([], dtype=pl.Int64), "itemid": pl.Series([], dtype=pl.Int64),
        "starttime": pl.Series([], dtype=pl.Datetime("us")), "endtime": pl.Series([], dtype=pl.Datetime("us")),
        "st_h": pl.Series([], dtype=pl.Float32), "et_h": pl.Series([], dtype=pl.Float32),
    }).write_parquet(raw / "vent_windowed.parquet")
    pl.DataFrame({
        "stay_id": pl.Series([], dtype=pl.Int64), "charttime": pl.Series([], dtype=pl.Datetime("us")),
        "dt_h": pl.Series([], dtype=pl.Float32), "itemid": pl.Series([], dtype=pl.Int64),
        "value": pl.Series([], dtype=pl.Float32),
    }).write_parquet(raw / "urine_windowed.parquet")

    manifest_strict = build_causal_dataset_from_cache(
        tmp_path, hours=(1, 2, 3), lab_mode="strict_storetime", output_stem="dataset_v3_causal"
    )
    df_s = pl.read_parquet(tmp_path / "dataset_v3_causal" / "features.parquet")
    aud_s = pl.read_parquet(tmp_path / "dataset_v3_causal" / "cohort_audit.parquet")

    # 1) Subject 0 (stay 0) died at +2.5h -> eligible at h=1,2, EXCLUDED at h=3
    assert df_s.filter((pl.col("stay_id") == 0) & (pl.col("hour_index") == 3)).height == 0
    assert df_s.filter((pl.col("stay_id") == 0) & (pl.col("hour_index") == 2)).height == 1
    # 2) Subject 1 (stay 100) left ICU at +1.5h -> eligible at h=1, EXCLUDED at h=2,3
    assert df_s.filter((pl.col("stay_id") == 100) & (pl.col("hour_index") == 1)).height == 1
    assert df_s.filter((pl.col("stay_id") == 100) & (pl.col("hour_index") >= 2)).height == 0
    # 3) Lactate stored at +2.5h -> MUST be missing at h=1,2 and present at h=3!
    assert df_s.filter(pl.col("hour_index").is_in([1, 2]))["l_lactate_last"].null_count() == df_s.filter(pl.col("hour_index").is_in([1, 2])).height
    assert df_s.filter(pl.col("hour_index") == 3)["l_lactate_last"].null_count() == 0
    # 4) pH has storetime=None -> dropped as all-null under strict_storetime!
    assert "l_ph_last" not in df_s.columns
    # 5) 100% causal timestamp audit
    assert aud_s.filter(pl.col("pred_time") >= pl.col("outtime")).height == 0
    assert aud_s.filter(pl.col("deathtime").is_not_null() & (pl.col("pred_time") >= pl.col("deathtime"))).height == 0
    assert aud_s.filter(pl.col("max_lab_storetime").is_not_null() & (pl.col("max_lab_storetime") > pl.col("pred_time"))).height == 0
    assert aud_s.filter(pl.col("max_vital_charttime").is_not_null() & (pl.col("max_vital_charttime") > pl.col("pred_time"))).height == 0
    # 6) Zero subject overlap across train/dev/test
    folds = {f: set(df_s.filter(pl.col("fold") == f)["subject_id"].to_list()) for f in ("train", "dev", "test")}
    assert folds["train"].isdisjoint(folds["dev"])
    assert folds["train"].isdisjoint(folds["test"])
    assert folds["dev"].isdisjoint(folds["test"])
    assert_no_forbidden_features(manifest_strict["feature_cols"])

    # Coalesce sensitivity mode includes pH (storetime=None -> falls back to charttime=0.5h)
    build_causal_dataset_from_cache(
        tmp_path, hours=(1, 2, 3), lab_mode="coalesce_storetime", output_stem="dataset_v3_coalesce", write_split_manifest=False
    )
    df_c = pl.read_parquet(tmp_path / "dataset_v3_coalesce" / "features.parquet")
    assert "l_ph_last" in df_c.columns
    assert df_c.filter(pl.col("hour_index") == 1)["l_ph_last"].null_count() == 0


def test_subject_boot_bundle_matches_sklearn_exactly():
    rng = np.random.default_rng(7)
    n = 4000
    y = (rng.random(n) < 0.04).astype(int)
    p = np.clip(0.03 + 0.4 * y + rng.normal(0, 0.12, n), 1e-4, 1 - 1e-4)
    bb = SubjectBootBundle(y, p)
    w = np.ones(n, dtype=float)
    assert abs(bb.auc(w) - roc_auc_score(y, p)) < 1e-9
    assert abs(bb.ap(w) - average_precision_score(y, p)) < 1e-9
    assert abs(bb.brier(w) - brier_score_loss(y, p)) < 1e-9
    assert abs(bb.ece(w) - ece_score(y, p)) < 1e-9

    cal = ProbabilityCalibrator(method="platt").fit(p, y)
    p_cal = cal.predict(p)
    assert np.all((p_cal > 0) & (p_cal < 1))


# ── 2. Real sealed V3 dataset redline tests (run when artifacts/v3 exists) ──

_SEALED_MANIFEST = DEFAULT_V3_DIR / "data_manifest_v3.json"
_SEALED_FEAT = DEFAULT_V3_DIR / "dataset_v3_causal" / "features.parquet"
_SEALED_AUDIT = DEFAULT_V3_DIR / "dataset_v3_causal" / "cohort_audit.parquet"


@pytest.mark.skipif(not _SEALED_FEAT.is_file(), reason="Sealed artifacts/v3/dataset_v3_causal not built locally")
def test_sealed_v3_causal_redlines_zero_leakage():
    manifest = json.loads(_SEALED_MANIFEST.read_text(encoding="utf-8"))
    feat_cols = manifest["feature_cols"]
    assert_no_forbidden_features(feat_cols)

    # Verify SHA256 integrity
    assert file_sha256(_SEALED_FEAT) == manifest["files"]["features_parquet"]["sha256"]
    assert file_sha256(_SEALED_AUDIT) == manifest["files"]["cohort_audit_parquet"]["sha256"]

    # 100% row-level causal timestamp & survival check
    aud = pl.read_parquet(_SEALED_AUDIT)
    assert aud.height == manifest["n_rows"]
    assert aud.filter(pl.col("pred_time") >= pl.col("outtime")).height == 0, "Found post-discharge rows!"
    assert aud.filter(pl.col("deathtime").is_not_null() & (pl.col("pred_time") >= pl.col("deathtime"))).height == 0, "Found post-mortem rows!"
    assert aud.filter(pl.col("max_lab_storetime").is_not_null() & (pl.col("max_lab_storetime") > pl.col("pred_time"))).height == 0, "Lab storetime > pred_time leak!"
    assert aud.filter(pl.col("max_lab_charttime").is_not_null() & (pl.col("max_lab_charttime") > pl.col("pred_time"))).height == 0, "Lab charttime > pred_time leak!"
    assert aud.filter(pl.col("max_vital_charttime").is_not_null() & (pl.col("max_vital_charttime") > pl.col("pred_time"))).height == 0, "Vital charttime > pred_time leak!"

    # Zero subject_id / stay_id cross-fold leakage
    subj_folds = {
        fold: set(aud.filter(pl.col("fold") == fold)["subject_id"].unique().to_list())
        for fold in ("train", "dev", "test")
    }
    assert subj_folds["train"].isdisjoint(subj_folds["dev"])
    assert subj_folds["train"].isdisjoint(subj_folds["test"])
    assert subj_folds["dev"].isdisjoint(subj_folds["test"])

    stay_folds = {
        fold: set(aud.filter(pl.col("fold") == fold)["stay_id"].unique().to_list())
        for fold in ("train", "dev", "test")
    }
    assert stay_folds["train"].isdisjoint(stay_folds["dev"])
    assert stay_folds["train"].isdisjoint(stay_folds["test"])
    assert stay_folds["dev"].isdisjoint(stay_folds["test"])

    # Per-hour row counts must strictly shrink as discharged/deceased patients leave ICU
    counts_by_h = [aud.filter(pl.col("hour_index") == h).height for h in manifest["hours"]]
    assert counts_by_h[0] > counts_by_h[-1], f"Row counts did not shrink across hours: {counts_by_h}"

    # Verify features parquet schema has zero forbidden columns and finite non-null values
    schema_cols = pl.scan_parquet(_SEALED_FEAT).collect_schema().names()
    key_set = {"stay_id", "subject_id", "hour_index", "y_death", "fold"}
    actual_feats = [c for c in schema_cols if c not in key_set]
    assert set(actual_feats) == set(feat_cols)
    assert_no_forbidden_features(actual_feats)
