"""Unit & artifact-integrity tests for Stage 3 experiments (3.1 Models / 3.2 Queue / 3.3 LARE)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from domain.etl.v3_causal_pipeline import DEFAULT_V3_DIR
from scripts.run_stage3_lare_v3 import build_real_dod_12h_labels


def test_build_real_dod_12h_labels_overlap_and_survivor_handling():
    pred_times = np.array([
        np.datetime64("2180-06-10T08:00:00"),  # window [08:00, 20:00) on 06-10
        np.datetime64("2180-06-10T15:00:00"),  # window [15:00, 03:00+1d) spans 06-10 & 06-11
        np.datetime64("2180-06-10T08:00:00"),  # window [08:00, 20:00) on 06-10, dod on 06-11 -> no overlap
        np.datetime64("2180-06-10T08:00:00"),  # survivor NaT
    ], dtype="datetime64[us]")
    dod = np.array([
        np.datetime64("2180-06-10"),
        np.datetime64("2180-06-11"),
        np.datetime64("2180-06-11"),
        np.datetime64("NaT"),
    ], dtype="datetime64[D]")
    y_exact = np.array([0, 0, 0, 0], dtype=np.int8)

    out = build_real_dod_12h_labels(pred_times, dod, y_exact, horizon_hours=12.0)
    assert out["labels"].tolist() == [1, 1, 0, 0]
    assert out["n_flips_0_to_1"] == 2
    assert out["n_superset_violations_raw"] == 0
    assert out["flip_rate"] == pytest.approx(0.5)


_S3_DIR: Path = DEFAULT_V3_DIR / "stage3"


@pytest.mark.skipif(
    not (_S3_DIR / "lare" / "lar_policy_comparison.json").is_file(),
    reason="Stage 3 artifacts not generated locally",
)
def test_stage3_artifacts_integrity_and_invariants():
    # 1) 3.1 Backbone & objective ablation artifacts
    m_json = json.loads((_S3_DIR / "models" / "metrics_models_v3.json").read_text(encoding="utf-8"))
    t31 = pd.read_csv(_S3_DIR / "models" / "table_3_1_backbone.csv")
    assert len(t31) == 16
    assert set(["M0_ens5", "M1a_ens5", "M1b_ens5", "M2a_ens5"]).issubset(set(t31["model"]))
    for fam in ("m1a", "m1b", "m2a"):
        assert (DEFAULT_V3_DIR / fam / f"metrics_{fam}_v3.json").is_file()
        for s in (42, 43, 44, 45, 46):
            assert (DEFAULT_V3_DIR / fam / "models" / f"{fam}_seed{s}.txt").is_file()
    assert m_json["n_boot"] == 1000

    # 2) 3.2 Dynamic review queue cross-matrix invariants
    q_df = pd.read_csv(_S3_DIR / "queue" / "cross_matrix_mdb.csv")
    assert len(q_df) == 60  # 4 models * 5 policies * 3 budgets
    # Every test budget transfer from dev calibration stays tightly aligned with target B
    assert np.all(np.abs(q_df["alerts_per_1k"] - q_df["budget_target"]) < 2.5)
    assert np.all((q_df["event_coverage_lo"] <= q_df["event_coverage"]) & (q_df["event_coverage"] <= q_df["event_coverage_hi"]))

    # 3) 3.3 LARE coarsening & attribution invariants
    la_df = pd.read_csv(_S3_DIR / "lare" / "label_audit_v3.csv")
    ov = la_df[la_df["label_name"].isin(["1h_overlap", "6h_overlap", "12h_overlap", "24h_overlap"])]
    assert list(ov["test_flip_rate"]) == sorted(ov["test_flip_rate"])
    assert list(ov["test_ambiguity_rate"]) == sorted(ov["test_ambiguity_rate"])

    lar_json = json.loads((_S3_DIR / "lare" / "lar_policy_comparison.json").read_text(encoding="utf-8"))
    assert lar_json["dod_raw_superset_violations_test"] == 0
    assert set(lar_json["lar_by_cost_ratio"]) == {"4:1:0.2", "8:1:0.2", "16:1:0.2", "32:1:0.2"}
