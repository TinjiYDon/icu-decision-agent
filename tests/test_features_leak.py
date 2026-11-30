from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from data_access.mimic_repo import fetch_elixhauser, fetch_genetic_flags
from domain.features.build import (
    FEATURE_COLS,
    WAVE_A_FULL_COLS,
    is_eligible_at_hour,
    row_to_features,
)
from domain.models.split import split_frame_by_stay, split_frame_by_subject
from infra.config import load_yaml


def test_feature_cols_have_no_leakage():
    denied = {"hospital_expire_flag", "los_hours", "dod", "outtime", "deathtime", "diagnoses_icd"}
    assert denied.isdisjoint(set(FEATURE_COLS))
    assert denied.isdisjoint(set(WAVE_A_FULL_COLS))
    assert not any(c.startswith(("elix_", "hx_", "has_")) for c in WAVE_A_FULL_COLS)
    cfg = load_yaml("features.yaml")
    assert set(FEATURE_COLS) == set(cfg["allowed"])
    assert denied.issubset(set(cfg["denied"]))


def test_diagnoses_icd_extractors_permanently_disabled():
    with pytest.raises(RuntimeError, match="diagnoses_icd"):
        fetch_elixhauser()
    with pytest.raises(RuntimeError, match="diagnoses_icd"):
        fetch_genetic_flags()


def test_row_to_features_updates_pre_icu_labs_and_preserves_missing_gcs():
    feat = row_to_features(
        {"anchor_age": 65, "gender": "M", "first_careunit": "MICU"},
        pre_icu_labs={"lactate": 1.4, "bun": 18.0},
        first_icu_labs={"lactate": 4.2},
        gcs_total=None,
    )
    assert feat["lab_lactate"] == 4.2
    assert feat["lab_bun"] == 18.0
    assert feat["gcs_total"] is None


def test_is_eligible_at_hour_filters_discharged_and_deceased():
    row = {
        "intime": datetime(2180, 1, 1, 10, 0, 0),
        "outtime": datetime(2180, 1, 1, 15, 0, 0),
        "deathtime": datetime(2180, 1, 1, 13, 30, 0),
    }
    assert is_eligible_at_hour(row, 1) is True
    assert is_eligible_at_hour(row, 3) is True
    assert is_eligible_at_hour(row, 4) is False   # t=14:00 >= deathtime 13:30
    assert is_eligible_at_hour(row, 5) is False   # t=15:00 >= outtime 15:00


def test_subject_split_60_20_20_zero_overlap():
    rows = []
    for subj in range(100):
        for stay_off in (0, 1):
            sid = subj * 10 + stay_off
            for h in (1, 2, 3):
                y = 1 if (subj < 20 and stay_off == 1 and h >= 2) else 0
                rows.append({"subject_id": subj, "stay_id": sid, "hour_index": h, "label": y})
    df = pd.DataFrame(rows)
    tr, dv, te, meta = split_frame_by_subject(df, seed=42)
    assert set(tr["subject_id"]).isdisjoint(set(dv["subject_id"]))
    assert set(tr["subject_id"]).isdisjoint(set(te["subject_id"]))
    assert set(dv["subject_id"]).isdisjoint(set(te["subject_id"]))
    assert meta["n_subjects"] == {"train": 60, "dev": 20, "test": 20}
    assert np.isclose(meta["subject_positive_rate"]["train"], 0.20)
    assert np.isclose(meta["subject_positive_rate"]["dev"], 0.20)
    assert np.isclose(meta["subject_positive_rate"]["test"], 0.20)


def test_row_to_features_careunit():
    feat = row_to_features(
        {"anchor_age": 70, "gender": "F", "first_careunit": "Medical Intensive Care Unit (MICU)"}
    )
    assert feat["gender_m"] == 0
    assert feat["careunit_micu"] == 1
    assert "los_hours" not in feat
    assert "hospital_expire_flag" not in feat


def test_split_three_folds_disjoint():
    rows = []
    for i in range(100):
        rows.append({"stay_id": i, "label": i % 2, "anchor_age": 60, "gender_m": 1,
                     "careunit_micu": 1, "careunit_sicu": 0, "careunit_ccu": 0, "careunit_other": 0})
    df = pd.DataFrame(rows)
    train, val, test, meta = split_frame_by_stay(df, seed=42)
    ids = (
        set(train["stay_id"]),
        set(val["stay_id"]),
        set(test["stay_id"]),
    )
    assert ids[0].isdisjoint(ids[1]) and ids[0].isdisjoint(ids[2]) and ids[1].isdisjoint(ids[2])
    n = len(df)
    assert abs(len(ids[0]) / n - 0.7) < 0.08
    assert abs(len(ids[1]) / n - 0.1) < 0.08
    assert abs(len(ids[2]) / n - 0.2) < 0.08
    assert meta["seed"] == 42
    assert meta["stratified"] is True
    assert meta["n_stays"] == {"train": 70, "val": 10, "test": 20}
    assert meta["positive_rate"] == {"train": 0.5, "val": 0.5, "test": 0.5}


def test_split_is_reproducible_and_stratified_for_imbalanced_labels():
    df = pd.DataFrame(
        {
            "stay_id": range(1000),
            "label": [1] * 23 + [0] * 977,
        }
    )
    first = split_frame_by_stay(df, seed=42)
    second = split_frame_by_stay(df, seed=42)

    assert first[3]["assignment"] == second[3]["assignment"]
    rates = first[3]["positive_rate"]
    assert max(rates.values()) - min(rates.values()) < 0.006
    assert sum(v["positive"] for v in first[3]["class_counts"].values()) == 23


def test_split_rejects_conflicting_labels_for_same_stay():
    df = pd.DataFrame({"stay_id": [1, 1, 2, 3], "label": [0, 1, 0, 1]})
    with pytest.raises(ValueError, match="conflicting labels"):
        split_frame_by_stay(df, seed=42)


def test_s2_split_keeps_multi_hour_stay_together():
    """Same stay at different hours may have different labels; fold by stay_id."""
    rows = []
    for sid in range(100):
        for h in (0, 1, 2):
            # max(label) per stay = 1 for sid<20 → enough for stratified split
            rows.append({"stay_id": sid, "hour_index": h, "label": 1 if sid < 20 and h >= 1 else 0})
    df = pd.DataFrame(rows)
    train, val, test, meta = split_frame_by_stay(df, seed=42)
    assert set(train["stay_id"]).isdisjoint(set(val["stay_id"]))
    assert set(train["stay_id"]).isdisjoint(set(test["stay_id"]))
    for fold in (train, val, test):
        counts = fold.groupby("stay_id")["hour_index"].nunique()
        assert (counts == 3).all()
    assert meta["n_stays"]["train"] + meta["n_stays"]["val"] + meta["n_stays"]["test"] == 100
