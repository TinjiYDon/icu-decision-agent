"""V3 strict-causal MIMIC-IV data pipeline (DB-free, streaming Polars + PyArrow).

Fixes all Stage 1 redline issues:
1. Zero discharge-coded `diagnoses_icd` (`hx_*` / `elix_*` / `has_*`) features.
2. Strict lab availability `storetime <= t` (primary) plus `COALESCE(storetime, charttime) <= t`
   sensitivity mode, accompanied by a full empirical `storetime` latency/nullness audit.
3. Per-hour in-ICU survival eligibility filter: `t < outtime` and `(deathtime IS NULL OR t < deathtime)`.
4. Uniform hourly prediction grid `H = {1, 2, ..., 12}` (eliminating h=0->1 information-arrival artifacts
   while allowing `{1,2,4,6}` slicing for direct comparison against historical V2b B5/B7).
5. Includes Fahrenheit temperature `223761` -> Celsius conversion, complete 3-component GCS total
   (preserving missingness as NaN, never 0), zero `_right` join collisions, explicit missingness flags
   `miss_*` and observation recency `hsince`, and strict NaN preservation (never zero-fill).
6. Patient-level 60/20/20 stratified split by `subject_id` (seed=42) and exact `admissions.deathtime`
   12h mortality label (never falling back to date-level `dod`).
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pv
import pyarrow.parquet as pq

from domain.models.split import save_subject_split_manifest, split_frame_by_subject

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_V3_DIR = ROOT / "artifacts" / "v3"
DEFAULT_LOCAL_MIMIC = Path(r"D:\QQ\mimic-iv-3.1.zip\mimic-iv-3.1\mimic-iv-3.1")

V3_HOURS: tuple[int, ...] = tuple(range(1, 13))
LOOKBACK_HOURS: float = 24.0
HORIZON_HOURS: float = 12.0
MAX_WINDOW_POST_HOURS: float = 24.0
SEED: int = 42

# ── Redline forbidden feature guards ────────────────────────────────────────
FORBIDDEN_FEATURE_COLS: frozenset[str] = frozenset({
    "hospital_expire_flag",
    "los_hours",
    "dod",
    "outtime",
    "deathtime",
    "dischtime",
    "diagnoses_icd",
    "y_death",
    "y_dod",
    "label",
    "fold",
    "subject_id",
    "hadm_id",
    "intime",
    "admittime",
    "max_lab_storetime",
    "max_lab_charttime",
    "max_vital_charttime",
})
FORBIDDEN_FEATURE_PREFIXES: tuple[str, ...] = ("hx_", "elix_", "has_")
FORBIDDEN_FEATURE_SUFFIXES: tuple[str, ...] = ("_right",)

# ── Clinical itemid whitelists ──────────────────────────────────────────────
VITAL_ITEM_MAP: dict[int, str] = {
    220045: "hr",
    220210: "rr",
    224690: "rr",
    220277: "spo2",
    223762: "temp_c",
    223761: "temp_f",  # Fahrenheit — missing in legacy experiments/etl/build_tables.py!
    220050: "sbp",
    220179: "sbp",
    220051: "dbp",
    220180: "dbp",
    220052: "map",
    220181: "map",
    220739: "gcs_eye",
    223900: "gcs_verbal",
    223901: "gcs_motor",
    223835: "fio2",
    220339: "peep",
    223849: "ventmode",
    226732: "o2dev",
    226512: "weight",
    224639: "weight",
}

VITAL_VARS: tuple[str, ...] = (
    "hr", "rr", "spo2", "temp", "sbp", "dbp", "map",
    "gcs", "gcs_eye", "gcs_verbal", "gcs_motor",
    "fio2", "peep", "ventmode", "o2dev", "weight",
)

LAB_ITEM_MAP: dict[int, str] = {
    50813: "lactate", 52442: "lactate", 53154: "lactate",
    50912: "creatinine", 52546: "creatinine",
    51006: "bun", 52647: "bun",
    50971: "potassium", 52610: "potassium",
    50983: "sodium", 52623: "sodium",
    50882: "bicarbonate",
    50885: "bilirubin", 53089: "bilirubin",
    51265: "platelets", 53189: "platelets",
    51301: "wbc", 51755: "wbc", 51300: "wbc",
    51222: "hemoglobin", 50811: "hemoglobin",
    51221: "hematocrit",
    50931: "glucose",
    50821: "po2",
    50818: "pco2",
    50820: "ph",
    50902: "chloride",
    50960: "magnesium",
    50893: "calcium",
    51237: "inr",
    51275: "pt",
    50862: "albumin",
    50878: "ast",
    50861: "alt",
    50863: "alp",
    51002: "troponin",
    50963: "bnp",
}

LAB_VARS: tuple[str, ...] = (
    "lactate", "creatinine", "bun", "potassium", "sodium", "bicarbonate",
    "bilirubin", "platelets", "wbc", "hemoglobin", "hematocrit", "glucose",
    "po2", "pco2", "ph", "chloride", "magnesium", "calcium", "inr", "pt",
    "albumin", "ast", "alt", "alp", "troponin", "bnp",
)

TREND_VARS: tuple[str, ...] = (
    "hr", "sbp", "map", "rr", "spo2", "temp", "lactate", "creatinine", "ph",
)

VASO_ITEMS: tuple[int, ...] = (221906, 221289, 221662, 221653, 222315, 221749)
VENT_PROC_ITEMS: tuple[int, ...] = (225792, 225794)
UO_ITEMS: tuple[int, ...] = (
    226559, 226560, 226561, 226584, 226563, 226564, 226565,
    226567, 226557, 226558, 227489,  # excludes 227488 GU Irrigant Volume In
)

STATIC_FEATURE_COLS: tuple[str, ...] = (
    "anchor_age", "male", "race_white", "race_black", "race_other",
    "pre_adm_hours",
    "careunit_micu", "careunit_sicu", "careunit_ccu", "careunit_other",
    "admit_emergency", "admit_urgent", "admit_elective",
    "admit_from_ed", "admit_from_transfer",
    "ins_medicare", "ins_medicaid", "ins_private",
)


def resolve_mimic_root(explicit: str | Path | None = None) -> Path:
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    env_val = os.environ.get("MIMIC_CSV_ROOT")
    if env_val:
        candidates.append(Path(env_val))
    candidates.append(DEFAULT_LOCAL_MIMIC)
    for c in candidates:
        if (c / "icu" / "icustays.csv.gz").is_file() and (c / "hosp" / "labevents.csv.gz").is_file():
            return c
    raise FileNotFoundError(
        f"MIMIC-IV v3.1 csv.gz directory not found. Checked: {[str(c) for c in candidates]}"
    )


def assert_no_forbidden_features(feature_cols: list[str] | tuple[str, ...]) -> None:
    bad: list[str] = []
    for col in feature_cols:
        low = col.lower()
        if low in FORBIDDEN_FEATURE_COLS:
            bad.append(col)
        elif any(low.startswith(p) for p in FORBIDDEN_FEATURE_PREFIXES):
            bad.append(col)
        elif any(low.endswith(s) for s in FORBIDDEN_FEATURE_SUFFIXES):
            bad.append(col)
    if bad:
        raise ValueError(f"Forbidden/leaking feature columns detected: {sorted(bad)}")


def _display_path(p: Path) -> str:
    try:
        return str(p.relative_to(ROOT))
    except ValueError:
        return str(p)


def file_sha256(path: Path, chunk_size: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ── Step 1: Build Stays Metadata ────────────────────────────────────────────
def build_stays_v3(mimic_root: Path, out_dir: Path) -> tuple[pl.DataFrame, dict[str, Any]]:
    t0 = time.time()
    raw_dir = out_dir / "raw_cache"
    raw_dir.mkdir(parents=True, exist_ok=True)

    ic = (
        pl.read_csv(mimic_root / "icu" / "icustays.csv.gz", try_parse_dates=True)
        .sort(["stay_id", "intime"])
        .unique(subset=["stay_id"], keep="first")
    )
    ad = (
        pl.read_csv(mimic_root / "hosp" / "admissions.csv.gz", try_parse_dates=True)
        .unique(subset=["hadm_id"], keep="first")
    )
    pt = (
        pl.read_csv(mimic_root / "hosp" / "patients.csv.gz", try_parse_dates=True)
        .unique(subset=["subject_id"], keep="first")
    )

    df = (
        ic.select(["stay_id", "subject_id", "hadm_id", "first_careunit", "last_careunit", "intime", "outtime", "los"])
        .join(
            ad.select([
                "hadm_id", "admittime", "dischtime", "deathtime",
                "admission_type", "admission_location", "insurance", "race", "hospital_expire_flag",
            ]),
            on="hadm_id",
            how="left",
        )
        .join(pt.select(["subject_id", "gender", "anchor_age", "anchor_year", "dod"]), on="subject_id", how="left")
    )

    null_out_ids = sorted(df.filter(pl.col("outtime").is_null())["stay_id"].to_list())
    if null_out_ids:
        df = df.with_columns(
            pl.coalesce([
                pl.col("outtime"),
                (pl.col("intime").dt.epoch("us") + (pl.col("los") * 86400e6).cast(pl.Int64)).cast(pl.Datetime("us")),
                pl.col("dischtime"),
            ]).alias("outtime")
        )

    df = df.drop_nulls(["intime", "outtime"])
    df = df.with_columns([
        pl.col("stay_id").cast(pl.Int64),
        pl.col("subject_id").cast(pl.Int64),
        pl.col("hadm_id").cast(pl.Int64),
        pl.col("intime").cast(pl.Datetime("us")),
        pl.col("outtime").cast(pl.Datetime("us")),
        pl.col("admittime").cast(pl.Datetime("us")),
        pl.col("dischtime").cast(pl.Datetime("us")),
        pl.col("deathtime").cast(pl.Datetime("us")),
        pl.col("anchor_age").cast(pl.Float32),
        ((pl.col("outtime") - pl.col("intime")).dt.total_seconds() / 3600.0).cast(pl.Float32).alias("los_hours"),
        ((pl.col("intime") - pl.col("admittime")).dt.total_seconds() / 3600.0).cast(pl.Float32).alias("pre_adm_hours"),
        (pl.col("gender") == "M").cast(pl.Int8).alias("male"),
        pl.col("race").fill_null("").str.to_uppercase().str.contains("WHITE").cast(pl.Int8).alias("race_white"),
        pl.col("race").fill_null("").str.to_uppercase().str.contains("BLACK").cast(pl.Int8).alias("race_black"),
        pl.col("first_careunit").fill_null("").str.to_uppercase().str.contains("MICU").cast(pl.Int8).alias("careunit_micu"),
        pl.col("first_careunit").fill_null("").str.to_uppercase().str.contains("SICU").cast(pl.Int8).alias("careunit_sicu"),
        (
            pl.col("first_careunit").fill_null("").str.to_uppercase().str.contains("CCU")
            | pl.col("first_careunit").fill_null("").str.to_uppercase().str.contains("CVICU")
            | pl.col("first_careunit").fill_null("").str.to_uppercase().str.contains("CORONARY")
        ).cast(pl.Int8).alias("careunit_ccu"),
        pl.col("admission_type").fill_null("").is_in(["EW EMER.", "DIRECT EMER."]).cast(pl.Int8).alias("admit_emergency"),
        (pl.col("admission_type").fill_null("") == "URGENT").cast(pl.Int8).alias("admit_urgent"),
        pl.col("admission_type").fill_null("").is_in(["ELECTIVE", "SURGICAL SAME DAY ADMISSION"]).cast(pl.Int8).alias("admit_elective"),
        pl.col("admission_location").fill_null("").str.to_uppercase().str.contains("EMERGENCY ROOM").cast(pl.Int8).alias("admit_from_ed"),
        pl.col("admission_location").fill_null("").str.to_uppercase().str.contains("TRANSFER").cast(pl.Int8).alias("admit_from_transfer"),
        (pl.col("insurance").fill_null("") == "Medicare").cast(pl.Int8).alias("ins_medicare"),
        (pl.col("insurance").fill_null("") == "Medicaid").cast(pl.Int8).alias("ins_medicaid"),
        (pl.col("insurance").fill_null("") == "Private").cast(pl.Int8).alias("ins_private"),
    ]).with_columns([
        ((pl.col("race_white") + pl.col("race_black")) == 0).cast(pl.Int8).alias("race_other"),
        ((pl.col("careunit_micu") + pl.col("careunit_sicu") + pl.col("careunit_ccu")) == 0).cast(pl.Int8).alias("careunit_other"),
    ]).drop("los").sort("stay_id")

    stays_path = raw_dir / "stays_v3.parquet"
    df.write_parquet(stays_path, compression="zstd")
    meta = {
        "n_stays": int(df.height),
        "n_subjects": int(df["subject_id"].n_unique()),
        "n_hadm": int(df["hadm_id"].n_unique()),
        "outtime_fallback_count": len(null_out_ids),
        "outtime_fallback_stay_ids": null_out_ids,
        "elapsed_s": round(time.time() - t0, 2),
    }
    _log(f"stays_v3 ready: {meta['n_stays']} stays, {meta['n_subjects']} subjects ({meta['elapsed_s']}s)")
    return df, meta


# ── Step 2a: Streaming labevents extraction + storetime empirical audit ─────
def _stream_labs_worker(mimic_root_str: str, stays_path_str: str, out_dir_str: str) -> dict[str, Any]:
    """Single streaming pass over hosp/labevents.csv.gz:
    1. Counts full-library whitelist rows and storetime IS NULL rows per itemid.
    2. Extracts all ICU-subject whitelist labs with valuenum IS NOT NULL to temp parquet.
    3. Joins to stays within [intime - 24h, intime + 24h] & charttime < outtime,
       preserving BOTH `charttime` and `storetime`.
    4. Computes full empirical storetime latency/nullness audit JSON.
    """
    t0 = time.time()
    mimic_root = Path(mimic_root_str)
    out_dir = Path(out_dir_str)
    raw_dir = out_dir / "raw_cache"
    stays = pl.read_parquet(
        stays_path_str,
        columns=["stay_id", "subject_id", "hadm_id", "intime", "outtime"],
    )
    valid_subjects = pa.array(stays["subject_id"].unique().to_list(), type=pa.int64())
    lab_ids_arr = pa.array(sorted(LAB_ITEM_MAP.keys()), type=pa.int64())

    tmp_subj_pq = raw_dir / "_labs_icu_subj.parquet"
    writer: pq.ParquetWriter | None = None

    full_total: dict[int, int] = {i: 0 for i in LAB_ITEM_MAP}
    full_null_st: dict[int, int] = {i: 0 for i in LAB_ITEM_MAP}
    full_nonnull_val: dict[int, int] = {i: 0 for i in LAB_ITEM_MAP}
    total_scanned = 0
    kept_rows = 0

    reader = pv.open_csv(
        mimic_root / "hosp" / "labevents.csv.gz",
        read_options=pv.ReadOptions(block_size=64 * 1024 * 1024),
        convert_options=pv.ConvertOptions(
            include_columns=[
                "labevent_id", "subject_id", "hadm_id", "itemid",
                "charttime", "storetime", "valuenum", "valueuom",
            ],
            column_types={
                "labevent_id": pa.int64(),
                "subject_id": pa.int64(),
                "hadm_id": pa.int64(),
                "itemid": pa.int64(),
                "valuenum": pa.float64(),
                "charttime": pa.string(),
                "storetime": pa.string(),
                "valueuom": pa.string(),
            },
            null_values=["", "NA", "NULL"],
            strings_can_be_null=True,
        ),
    )

    batch_idx = 0
    for batch in reader:
        batch_idx += 1
        total_scanned += batch.num_rows
        mask_item = pc.is_in(batch.column("itemid"), value_set=lab_ids_arr)
        sub = batch.filter(mask_item)
        if sub.num_rows == 0:
            continue

        # Full-library audit counts per itemid
        df_sub = pl.from_arrow(sub)
        agg = df_sub.group_by("itemid").agg([
            pl.len().alias("n"),
            pl.col("storetime").is_null().sum().alias("n_null_st"),
            pl.col("valuenum").is_not_null().sum().alias("n_val"),
        ])
        for iid, n_r, n_ns, n_v in agg.iter_rows():
            ii = int(iid)
            full_total[ii] += int(n_r)
            full_null_st[ii] += int(n_ns)
            full_nonnull_val[ii] += int(n_v)

        # Keep ICU-subject rows with non-null valuenum
        mask_keep = pc.and_(
            pc.is_in(sub.column("subject_id"), value_set=valid_subjects),
            pc.is_valid(sub.column("valuenum")),
        )
        keep_batch = sub.filter(mask_keep)
        if keep_batch.num_rows > 0:
            if writer is None:
                writer = pq.ParquetWriter(tmp_subj_pq, keep_batch.schema, compression="zstd")
            writer.write_batch(keep_batch)
            kept_rows += keep_batch.num_rows

        if batch_idx % 80 == 0:
            _log(f"[labs] scanned {total_scanned/1e6:.1f}M rows, kept {kept_rows/1e6:.2f}M ({time.time()-t0:.1f}s)")

    if writer is not None:
        writer.close()
    _log(f"[labs] stream done: scanned {total_scanned/1e6:.2f}M rows -> {kept_rows/1e6:.2f}M ICU-subject rows ({time.time()-t0:.1f}s)")

    # Join to stays and filter causal window [intime - 24h, intime + 24h] & charttime < outtime
    # Match same hadm_id OR pre-admission ED labs (hadm_id IS NULL) within window
    t1 = time.time()
    labs_lf = (
        pl.scan_parquet(tmp_subj_pq)
        .with_columns([
            pl.col("charttime").str.to_datetime("%Y-%m-%d %H:%M:%S", strict=False).alias("charttime"),
            pl.col("storetime").str.to_datetime("%Y-%m-%d %H:%M:%S", strict=False).alias("storetime"),
            pl.col("itemid").replace_strict(LAB_ITEM_MAP, return_dtype=pl.Utf8).alias("var"),
        ])
        .filter(pl.col("charttime").is_not_null())
        .join(stays.lazy(), on="subject_id", how="inner", suffix="_stay")
        .filter(
            (pl.col("hadm_id").is_null() | (pl.col("hadm_id") == pl.col("hadm_id_stay")))
            & (pl.col("charttime") >= pl.col("intime") - pl.duration(hours=int(LOOKBACK_HOURS)))
            & (pl.col("charttime") <= pl.col("intime") + pl.duration(hours=int(MAX_WINDOW_POST_HOURS)))
            & (pl.col("charttime") < pl.col("outtime"))
        )
        .with_columns([
            pl.col("hadm_id").is_null().alias("hadm_id_was_null"),
            ((pl.col("charttime") - pl.col("intime")).dt.total_seconds() / 3600.0).cast(pl.Float32).alias("dt_chart_h"),
            ((pl.col("storetime") - pl.col("intime")).dt.total_seconds() / 3600.0).cast(pl.Float32).alias("dt_store_h"),
            ((pl.col("storetime") - pl.col("charttime")).dt.total_seconds() / 60.0).cast(pl.Float32).alias("delay_min"),
        ])
        .select([
            "stay_id", "labevent_id", "itemid", "var",
            "charttime", "storetime", "dt_chart_h", "dt_store_h", "delay_min",
            "valuenum", "hadm_id_was_null",
        ])
    )
    labs_df = labs_lf.collect(engine="streaming").unique(subset=["stay_id", "labevent_id"], keep="first")
    if tmp_subj_pq.exists():
        tmp_subj_pq.unlink()

    labs_out = raw_dir / "labs_windowed.parquet"
    labs_df.write_parquet(labs_out, compression="zstd")
    _log(f"[labs] windowed parquet written: {labs_df.height} rows ({time.time()-t1:.1f}s)")

    # Build empirical storetime audit report
    d_lab = (
        pl.read_csv(mimic_root / "hosp" / "d_labitems.csv.gz", infer_schema_length=0)
        .select([pl.col("itemid").cast(pl.Int64), "label", "fluid", "category"])
        .unique("itemid", keep="first")
    )
    d_lab_map = {int(r[0]): {"label": r[1], "fluid": r[2], "category": r[3]} for r in d_lab.iter_rows()}

    # Per-itemid ICU-windowed stats
    item_audit: list[dict[str, Any]] = []
    for iid in sorted(LAB_ITEM_MAP):
        sub = labs_df.filter(pl.col("itemid") == iid)
        n_win = int(sub.height)
        n_null = int(sub["storetime"].null_count()) if n_win else 0
        n_hadm_null = int(sub["hadm_id_was_null"].sum()) if n_win else 0
        nonnull_delays = sub.filter(pl.col("delay_min").is_not_null())["delay_min"].to_numpy()
        n_neg = int((nonnull_delays < 0).sum()) if len(nonnull_delays) else 0
        qdict: dict[str, float | None] = {}
        if len(nonnull_delays) > 0:
            for q in (10, 25, 50, 75, 90, 95, 99):
                qdict[f"p{q}_min"] = round(float(np.quantile(nonnull_delays, q / 100.0)), 2)
            qdict["mean_min"] = round(float(np.mean(nonnull_delays)), 2)
        else:
            for q in (10, 25, 50, 75, 90, 95, 99):
                qdict[f"p{q}_min"] = None
            qdict["mean_min"] = None
        info = d_lab_map.get(iid, {})
        item_audit.append({
            "itemid": iid,
            "var": LAB_ITEM_MAP[iid],
            "label": info.get("label"),
            "fluid": info.get("fluid"),
            "category": info.get("category"),
            "full_library_rows": full_total[iid],
            "full_library_nonnull_val_rows": full_nonnull_val[iid],
            "full_library_storetime_null_rows": full_null_st[iid],
            "full_library_storetime_null_rate": round(full_null_st[iid] / max(full_total[iid], 1), 6),
            "icu_window_rows": n_win,
            "icu_window_storetime_null_rows": n_null,
            "icu_window_storetime_null_rate": round(n_null / max(n_win, 1), 6),
            "icu_window_hadm_null_rows": n_hadm_null,
            "icu_window_hadm_null_rate": round(n_hadm_null / max(n_win, 1), 6),
            "icu_window_negative_delay_rows": n_neg,
            "icu_window_negative_delay_rate": round(n_neg / max(len(nonnull_delays), 1), 6),
            "delay_quantiles": qdict,
        })

    # Per-variable aggregated audit
    var_audit: list[dict[str, Any]] = []
    for var in LAB_VARS:
        sub = labs_df.filter(pl.col("var") == var)
        n_win = int(sub.height)
        n_null = int(sub["storetime"].null_count()) if n_win else 0
        nonnull_delays = sub.filter(pl.col("delay_min").is_not_null())["delay_min"].to_numpy()
        n_neg = int((nonnull_delays < 0).sum()) if len(nonnull_delays) else 0
        n_gt_60 = int((nonnull_delays > 60.0).sum()) if len(nonnull_delays) else 0
        n_gt_120 = int((nonnull_delays > 120.0).sum()) if len(nonnull_delays) else 0
        var_audit.append({
            "var": var,
            "itemids": [k for k, v in LAB_ITEM_MAP.items() if v == var],
            "icu_window_rows": n_win,
            "stays_covered_charttime": int(sub["stay_id"].n_unique()) if n_win else 0,
            "stays_covered_strict_storetime": int(sub.filter(pl.col("storetime").is_not_null())["stay_id"].n_unique()) if n_win else 0,
            "storetime_null_rows": n_null,
            "storetime_null_rate": round(n_null / max(n_win, 1), 6),
            "negative_delay_rows": n_neg,
            "delay_gt_60m_rate": round(n_gt_60 / max(len(nonnull_delays), 1), 6),
            "delay_gt_120m_rate": round(n_gt_120 / max(len(nonnull_delays), 1), 6),
            "p50_min": round(float(np.quantile(nonnull_delays, 0.50)), 2) if len(nonnull_delays) else None,
            "p90_min": round(float(np.quantile(nonnull_delays, 0.90)), 2) if len(nonnull_delays) else None,
            "p99_min": round(float(np.quantile(nonnull_delays, 0.99)), 2) if len(nonnull_delays) else None,
        })

    all_delays = labs_df.filter(pl.col("delay_min").is_not_null())["delay_min"].to_numpy()
    overall = {
        "generated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "source": str(mimic_root / "hosp" / "labevents.csv.gz"),
        "window": f"charttime in [intime-{int(LOOKBACK_HOURS)}h, intime+{int(MAX_WINDOW_POST_HOURS)}h] & charttime < outtime",
        "total_labevents_scanned": int(total_scanned),
        "whitelist_itemids": len(LAB_ITEM_MAP),
        "whitelist_vars": len(LAB_VARS),
        "icu_window_rows": int(labs_df.height),
        "icu_window_storetime_null_rows": int(labs_df["storetime"].null_count()),
        "icu_window_storetime_null_rate": round(float(labs_df["storetime"].null_count()) / max(labs_df.height, 1), 6),
        "icu_window_hadm_null_rows": int(labs_df["hadm_id_was_null"].sum()),
        "icu_window_hadm_null_rate": round(float(labs_df["hadm_id_was_null"].sum()) / max(labs_df.height, 1), 6),
        "icu_window_negative_delay_rows": int((all_delays < 0).sum()),
        "icu_window_delay_p10_min": round(float(np.quantile(all_delays, 0.10)), 2) if len(all_delays) else None,
        "icu_window_delay_p25_min": round(float(np.quantile(all_delays, 0.25)), 2) if len(all_delays) else None,
        "icu_window_delay_p50_min": round(float(np.quantile(all_delays, 0.50)), 2) if len(all_delays) else None,
        "icu_window_delay_p75_min": round(float(np.quantile(all_delays, 0.75)), 2) if len(all_delays) else None,
        "icu_window_delay_p90_min": round(float(np.quantile(all_delays, 0.90)), 2) if len(all_delays) else None,
        "icu_window_delay_p95_min": round(float(np.quantile(all_delays, 0.95)), 2) if len(all_delays) else None,
        "icu_window_delay_p99_min": round(float(np.quantile(all_delays, 0.99)), 2) if len(all_delays) else None,
        "icu_window_delay_gt_60m_rate": round(float((all_delays > 60.0).mean()), 6) if len(all_delays) else None,
        "icu_window_delay_gt_120m_rate": round(float((all_delays > 120.0).mean()), 6) if len(all_delays) else None,
        "elapsed_s": round(time.time() - t0, 2),
    }

    audit_payload = {"overall": overall, "by_var": var_audit, "by_itemid": item_audit}
    audit_path = out_dir / "storetime_audit.json"
    audit_path.write_text(json.dumps(audit_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    _log(
        f"[labs] audit saved: null_storetime={overall['icu_window_storetime_null_rate']*100:.2f}%, "
        f"delay P50={overall['icu_window_delay_p50_min']}m / P90={overall['icu_window_delay_p90_min']}m / "
        f"P99={overall['icu_window_delay_p99_min']}m ({overall['elapsed_s']}s)"
    )
    return overall


# ── Step 2b: Streaming chartevents extraction (including Fahrenheit 223761) ─
def _stream_vitals_worker(mimic_root_str: str, stays_path_str: str, out_dir_str: str) -> dict[str, Any]:
    t0 = time.time()
    mimic_root = Path(mimic_root_str)
    out_dir = Path(out_dir_str)
    raw_dir = out_dir / "raw_cache"
    stays = pl.read_parquet(stays_path_str, columns=["stay_id", "intime", "outtime"])
    valid_stays = pa.array(stays["stay_id"].to_list(), type=pa.int64())
    vital_ids_arr = pa.array(sorted(VITAL_ITEM_MAP.keys()), type=pa.int64())
    presence_ids_arr = pa.array([223849, 226732], type=pa.int64())

    tmp_vit_pq = raw_dir / "_vitals_whitelist.parquet"
    writer: pq.ParquetWriter | None = None
    total_scanned = 0
    kept_rows = 0

    reader = pv.open_csv(
        mimic_root / "icu" / "chartevents.csv.gz",
        read_options=pv.ReadOptions(block_size=64 * 1024 * 1024),
        convert_options=pv.ConvertOptions(
            include_columns=["stay_id", "charttime", "itemid", "valuenum", "valueuom"],
            column_types={
                "stay_id": pa.int64(),
                "itemid": pa.int64(),
                "valuenum": pa.float64(),
                "charttime": pa.string(),
                "valueuom": pa.string(),
            },
            null_values=["", "NA", "NULL"],
            strings_can_be_null=True,
        ),
    )

    batch_idx = 0
    for batch in reader:
        batch_idx += 1
        total_scanned += batch.num_rows
        mask = pc.and_(
            pc.is_in(batch.column("itemid"), value_set=vital_ids_arr),
            pc.is_in(batch.column("stay_id"), value_set=valid_stays),
        )
        sub = batch.filter(mask)
        if sub.num_rows == 0:
            continue
        # Keep rows with valid valuenum OR categorical presence items (ventmode/o2dev)
        mask_val = pc.or_(
            pc.is_valid(sub.column("valuenum")),
            pc.is_in(sub.column("itemid"), value_set=presence_ids_arr),
        )
        sub = sub.filter(mask_val)
        if sub.num_rows > 0:
            if writer is None:
                writer = pq.ParquetWriter(tmp_vit_pq, sub.schema, compression="zstd")
            writer.write_batch(sub)
            kept_rows += sub.num_rows
        if batch_idx % 120 == 0:
            _log(f"[vitals] scanned {total_scanned/1e6:.1f}M rows, kept {kept_rows/1e6:.2f}M ({time.time()-t0:.1f}s)")

    if writer is not None:
        writer.close()
    _log(f"[vitals] stream done: scanned {total_scanned/1e6:.2f}M rows -> {kept_rows/1e6:.2f}M rows ({time.time()-t0:.1f}s)")

    t1 = time.time()
    vit_lf = (
        pl.scan_parquet(tmp_vit_pq)
        .with_columns([
            pl.col("charttime").str.to_datetime("%Y-%m-%d %H:%M:%S", strict=False).alias("charttime"),
            pl.col("itemid").replace_strict(VITAL_ITEM_MAP, return_dtype=pl.Utf8).alias("raw_var"),
        ])
        .filter(pl.col("charttime").is_not_null())
        .join(stays.lazy(), on="stay_id", how="inner")
        .filter(
            (pl.col("charttime") >= pl.col("intime") - pl.duration(hours=int(LOOKBACK_HOURS)))
            & (pl.col("charttime") <= pl.col("intime") + pl.duration(hours=int(MAX_WINDOW_POST_HOURS)))
            & (pl.col("charttime") < pl.col("outtime"))
        )
        .with_columns([
            # Unit conversions & physiological cleaning:
            # 1) Fahrenheit 223761 -> Celsius
            # 2) Presence items (ventmode/o2dev) -> 1.0
            # 3) FiO2 percentage (>1.5) -> fraction [0.21, 1.0]
            pl.when(pl.col("raw_var") == "temp_f")
            .then((pl.col("valuenum") - 32.0) * 5.0 / 9.0)
            .when(pl.col("raw_var").is_in(["ventmode", "o2dev"]))
            .then(pl.lit(1.0))
            .when((pl.col("raw_var") == "fio2") & (pl.col("valuenum") > 1.5))
            .then(pl.col("valuenum") / 100.0)
            .otherwise(pl.col("valuenum"))
            .cast(pl.Float32)
            .alias("val"),
            pl.when(pl.col("raw_var").is_in(["temp_c", "temp_f"]))
            .then(pl.lit("temp"))
            .otherwise(pl.col("raw_var"))
            .alias("var"),
            ((pl.col("charttime") - pl.col("intime")).dt.total_seconds() / 3600.0).cast(pl.Float32).alias("dt_h"),
        ])
        .filter(
            pl.col("val").is_not_null()
            & pl.col("val").is_finite()
            & ~((pl.col("var") == "temp") & ((pl.col("val") < 25.0) | (pl.col("val") > 45.0)))
            & ~((pl.col("var") == "fio2") & ((pl.col("val") < 0.21) | (pl.col("val") > 1.0)))
            & ~((pl.col("var") == "spo2") & ((pl.col("val") <= 0.0) | (pl.col("val") > 100.0)))
            & ~((pl.col("var") == "hr") & ((pl.col("val") <= 0.0) | (pl.col("val") > 300.0)))
            & ~((pl.col("var") == "rr") & ((pl.col("val") < 0.0) | (pl.col("val") > 100.0)))
            & ~((pl.col("var") == "sbp") & ((pl.col("val") <= 0.0) | (pl.col("val") > 350.0)))
            & ~((pl.col("var") == "dbp") & ((pl.col("val") < 0.0) | (pl.col("val") > 250.0)))
            & ~((pl.col("var") == "map") & ((pl.col("val") <= 0.0) | (pl.col("val") > 300.0)))
        )
        .select(["stay_id", "charttime", "dt_h", "itemid", "var", "val"])
    )
    vit_df = vit_lf.collect(engine="streaming")
    if tmp_vit_pq.exists():
        tmp_vit_pq.unlink()

    # Compute complete 3-component GCS total at exact timestamp (n_comp == 3 -> valid 3..15)
    # Keep individual gcs_eye/gcs_verbal/gcs_motor rows as well!
    gcs_total = (
        vit_df.filter(pl.col("var").is_in(["gcs_eye", "gcs_verbal", "gcs_motor"]))
        .group_by(["stay_id", "charttime", "dt_h"])
        .agg([
            pl.col("val").sum().cast(pl.Float32).alias("val"),
            pl.col("var").n_unique().alias("n_comp"),
        ])
        .filter((pl.col("n_comp") == 3) & (pl.col("val") >= 3.0) & (pl.col("val") <= 15.0))
        .select([
            "stay_id", "charttime", "dt_h",
            pl.lit(0, dtype=pl.Int64).alias("itemid"),
            pl.lit("gcs").alias("var"),
            "val",
        ])
    )
    vit_df = pl.concat([vit_df, gcs_total], how="vertical")

    temp_f_rows = int(vit_df.filter(pl.col("itemid") == 223761).height)
    temp_c_rows = int(vit_df.filter(pl.col("itemid") == 223762).height)
    temp_stays = int(vit_df.filter(pl.col("var") == "temp")["stay_id"].n_unique())

    vit_out = raw_dir / "vitals_windowed.parquet"
    vit_df.write_parquet(vit_out, compression="zstd")
    meta = {
        "total_chartevents_scanned": int(total_scanned),
        "windowed_rows": int(vit_df.height),
        "stays_covered": int(vit_df["stay_id"].n_unique()),
        "temp_f_223761_rows": temp_f_rows,
        "temp_c_223762_rows": temp_c_rows,
        "temp_stays_covered": temp_stays,
        "gcs_complete_rows": int(gcs_total.height),
        "elapsed_s": round(time.time() - t0, 2),
        "window_elapsed_s": round(time.time() - t1, 2),
    }
    _log(
        f"[vitals] windowed parquet written: {meta['windowed_rows']} rows, "
        f"temp_f(223761)={temp_f_rows} / temp_c(223762)={temp_c_rows}, "
        f"temp_stays={temp_stays} ({meta['elapsed_s']}s)"
    )
    return meta


# ── Step 2c: Interventions & Urine (vasopressors, ventilation, outputevents) ─
def extract_interventions_v3(mimic_root: Path, stays: pl.DataFrame, out_dir: Path) -> dict[str, Any]:
    t0 = time.time()
    raw_dir = out_dir / "raw_cache"
    st_win = stays.select(["stay_id", "intime", "outtime"])

    # 1) Vasopressors from inputevents.csv.gz
    iv = (
        pl.scan_csv(
            mimic_root / "icu" / "inputevents.csv.gz",
            infer_schema_length=0,
            encoding="utf8-lossy",
        )
        .select(["stay_id", "starttime", "endtime", "itemid", "rate", "rateuom", "amount"])
        .with_columns([
            pl.col("stay_id").cast(pl.Int64, strict=False),
            pl.col("itemid").cast(pl.Int64, strict=False),
            pl.col("rate").cast(pl.Float64, strict=False),
            pl.col("amount").cast(pl.Float64, strict=False),
            pl.col("starttime").str.to_datetime("%Y-%m-%d %H:%M:%S", strict=False),
            pl.col("endtime").str.to_datetime("%Y-%m-%d %H:%M:%S", strict=False),
        ])
        .filter(pl.col("itemid").is_in(list(VASO_ITEMS)) & pl.col("starttime").is_not_null())
        .join(st_win.lazy(), on="stay_id", how="inner")
        .filter(
            (pl.col("starttime") >= pl.col("intime") - pl.duration(hours=int(LOOKBACK_HOURS)))
            & (pl.col("starttime") <= pl.col("intime") + pl.duration(hours=int(MAX_WINDOW_POST_HOURS)))
            & (pl.col("starttime") < pl.col("outtime"))
        )
        .with_columns([
            ((pl.col("starttime") - pl.col("intime")).dt.total_seconds() / 3600.0).cast(pl.Float32).alias("st_h"),
            ((pl.col("endtime") - pl.col("intime")).dt.total_seconds() / 3600.0).cast(pl.Float32).alias("et_h"),
            pl.col("rate").cast(pl.Float32),
        ])
        .select(["stay_id", "itemid", "starttime", "endtime", "st_h", "et_h", "rate", "rateuom"])
        .collect(engine="streaming")
    )
    iv.write_parquet(raw_dir / "vaso_windowed.parquet", compression="zstd")

    # 2) Ventilation procedures from procedureevents.csv.gz
    pv_df = (
        pl.scan_csv(
            mimic_root / "icu" / "procedureevents.csv.gz",
            infer_schema_length=0,
            encoding="utf8-lossy",
        )
        .select(["stay_id", "starttime", "endtime", "itemid"])
        .with_columns([
            pl.col("stay_id").cast(pl.Int64, strict=False),
            pl.col("itemid").cast(pl.Int64, strict=False),
            pl.col("starttime").str.to_datetime("%Y-%m-%d %H:%M:%S", strict=False),
            pl.col("endtime").str.to_datetime("%Y-%m-%d %H:%M:%S", strict=False),
        ])
        .filter(pl.col("itemid").is_in(list(VENT_PROC_ITEMS)) & pl.col("starttime").is_not_null())
        .join(st_win.lazy(), on="stay_id", how="inner")
        .filter(
            (pl.col("starttime") >= pl.col("intime") - pl.duration(hours=int(LOOKBACK_HOURS)))
            & (pl.col("starttime") <= pl.col("intime") + pl.duration(hours=int(MAX_WINDOW_POST_HOURS)))
            & (pl.col("starttime") < pl.col("outtime"))
        )
        .with_columns([
            ((pl.col("starttime") - pl.col("intime")).dt.total_seconds() / 3600.0).cast(pl.Float32).alias("st_h"),
            ((pl.col("endtime") - pl.col("intime")).dt.total_seconds() / 3600.0).cast(pl.Float32).alias("et_h"),
        ])
        .select(["stay_id", "itemid", "starttime", "endtime", "st_h", "et_h"])
        .collect(engine="streaming")
    )
    pv_df.write_parquet(raw_dir / "vent_windowed.parquet", compression="zstd")

    # 3) Urine output from outputevents.csv.gz (excludes irrigant 227488)
    uo = (
        pl.scan_csv(
            mimic_root / "icu" / "outputevents.csv.gz",
            infer_schema_length=0,
            encoding="utf8-lossy",
        )
        .select(["stay_id", "charttime", "itemid", "value"])
        .with_columns([
            pl.col("stay_id").cast(pl.Int64, strict=False),
            pl.col("itemid").cast(pl.Int64, strict=False),
            pl.col("value").cast(pl.Float32, strict=False),
            pl.col("charttime").str.to_datetime("%Y-%m-%d %H:%M:%S", strict=False),
        ])
        .filter(pl.col("itemid").is_in(list(UO_ITEMS)) & pl.col("charttime").is_not_null() & pl.col("value").is_not_null())
        .join(st_win.lazy(), on="stay_id", how="inner")
        .filter(
            (pl.col("charttime") >= pl.col("intime") - pl.duration(hours=int(LOOKBACK_HOURS)))
            & (pl.col("charttime") <= pl.col("intime") + pl.duration(hours=int(MAX_WINDOW_POST_HOURS)))
            & (pl.col("charttime") < pl.col("outtime"))
        )
        .with_columns(
            ((pl.col("charttime") - pl.col("intime")).dt.total_seconds() / 3600.0).cast(pl.Float32).alias("dt_h")
        )
        .select(["stay_id", "charttime", "dt_h", "itemid", "value"])
        .collect(engine="streaming")
    )
    uo.write_parquet(raw_dir / "urine_windowed.parquet", compression="zstd")

    meta = {
        "vaso_rows": int(iv.height),
        "vent_rows": int(pv_df.height),
        "urine_rows": int(uo.height),
        "elapsed_s": round(time.time() - t0, 2),
    }
    _log(f"[interventions] vaso={iv.height}, vent={pv_df.height}, urine={uo.height} ({meta['elapsed_s']}s)")
    return meta


# ── Step 3: Per-hour strictly causal feature + label assembly ───────────────
def _stats_long(
    d: pl.DataFrame,
    vars_list: tuple[str, ...],
    prefix: str,
    h: float,
    time_col: str = "dt_h",
) -> pl.DataFrame:
    """Compute last, mean, min, max, delta (last - first), count, hsince per (stay_id, var)."""
    if d.height == 0:
        return pl.DataFrame({"stay_id": pl.Series([], dtype=pl.Int64)})

    g = (
        d.group_by(["stay_id", "var"])
        .agg([
            pl.col("val").sort_by(time_col).last().alias("last"),
            pl.col("val").sort_by(time_col).first().alias("first"),
            pl.col("val").mean().alias("mean"),
            pl.col("val").min().alias("min"),
            pl.col("val").max().alias("max"),
            pl.col("val").len().cast(pl.Float32).alias("count"),
            (pl.lit(float(h)) - pl.col(time_col).max()).cast(pl.Float32).alias("hsince"),
        ])
        .with_columns(
            pl.when(pl.col("count") >= 2.0)
            .then((pl.col("last") - pl.col("first")).cast(pl.Float32))
            .otherwise(None)
            .alias("delta")
        )
    )

    out: pl.DataFrame | None = None
    for stat in ("last", "mean", "min", "max", "delta", "count", "hsince"):
        w = g.pivot(on="var", index="stay_id", values=stat)
        rename_map = {c: f"{prefix}{c}_{stat}" for c in w.columns if c != "stay_id"}
        w = w.rename(rename_map)
        out = w if out is None else out.join(w, on="stay_id", how="full", coalesce=True)
    assert out is not None
    return out


def _trend_long(d: pl.DataFrame, h: float, time_col: str = "dt_h") -> pl.DataFrame:
    """6-hour OLS slope over [h-6, h], requiring >= 3 points."""
    e = d.filter((pl.col(time_col) >= float(h) - 6.0) & pl.col("var").is_in(list(TREND_VARS)))
    if e.height == 0:
        return pl.DataFrame({"stay_id": pl.Series([], dtype=pl.Int64)})
    g = (
        e.group_by(["stay_id", "var"])
        .agg([
            pl.col("val").len().cast(pl.Float64).alias("n"),
            pl.col(time_col).cast(pl.Float64).sum().alias("sx"),
            pl.col("val").cast(pl.Float64).sum().alias("sy"),
            (pl.col(time_col).cast(pl.Float64) * pl.col("val").cast(pl.Float64)).sum().alias("sxy"),
            (pl.col(time_col).cast(pl.Float64) ** 2).sum().alias("sxx"),
        ])
        .with_columns((pl.col("n") * pl.col("sxx") - pl.col("sx") ** 2).alias("denom"))
        .with_columns(
            pl.when((pl.col("n") >= 3.0) & (pl.col("denom") > 1e-9))
            .then(((pl.col("n") * pl.col("sxy") - pl.col("sx") * pl.col("sy")) / pl.col("denom")).cast(pl.Float32))
            .otherwise(None)
            .alias("slope")
        )
    )
    w = g.pivot(on="var", index="stay_id", values="slope")
    return w.rename({c: f"tr_{c}_slope" for c in w.columns if c != "stay_id"})


def _compute_clinical_scores(f: pl.DataFrame) -> pl.DataFrame:
    """Compute causal SOFA, qSOFA, SIRS, NEWS2, P/F, S/F, shock index from wide per-hour frame."""
    np.seterr(divide="ignore", invalid="ignore")
    n = f.height

    def col_np(name: str) -> np.ndarray:
        if name in f.columns:
            return f[name].to_numpy().astype(np.float64, copy=False)
        return np.full(n, np.nan, dtype=np.float64)

    fio2 = col_np("v_fio2_last")
    fio2 = np.where((fio2 >= 0.21) & (fio2 <= 1.0), fio2, np.nan)
    po2 = col_np("l_po2_min")
    spo2_min = col_np("v_spo2_min")
    vent = np.nan_to_num(col_np("vent_active"), nan=0.0)

    pf = np.where(np.isfinite(po2) & np.isfinite(fio2) & (fio2 > 0), po2 / fio2, np.nan)
    sf = np.where(np.isfinite(spo2_min) & np.isfinite(fio2) & (fio2 > 0), spo2_min / fio2, np.nan)

    resp_pf = np.select([~np.isfinite(pf), pf >= 400, pf >= 300, pf >= 200, pf >= 100], [np.nan, 0, 1, 2, 3], default=4)
    resp_sf = np.select([~np.isfinite(sf), sf >= 512, sf >= 357, sf >= 214, sf >= 89], [np.nan, 0, 1, 2, 3], default=4)
    resp = np.where(np.isfinite(resp_pf), resp_pf, resp_sf)
    resp = np.where((resp >= 3) & (vent == 0), np.minimum(resp, 2), resp)
    resp = np.nan_to_num(resp, nan=0.0)

    plt_ = col_np("l_platelets_min")
    coag = np.select([~np.isfinite(plt_), plt_ >= 150, plt_ >= 100, plt_ >= 50, plt_ >= 20], [0, 0, 1, 2, 3], default=4)
    bili = col_np("l_bilirubin_max")
    liver = np.select([~np.isfinite(bili), bili < 1.2, bili < 2.0, bili < 6.0, bili < 12.0], [0, 0, 1, 2, 3], default=4)

    mp = col_np("v_map_min")
    vaso = np.nan_to_num(col_np("vaso_active"), nan=0.0)
    rate = np.nan_to_num(col_np("vaso_rate_max"), nan=0.0)
    cardio = np.select([~np.isfinite(mp), mp >= 70, mp < 70], [0, 0, 1], default=1)
    cardio = np.where(vaso > 0, np.where(rate > 0.2, 4, 3), cardio)

    gcs_min = col_np("v_gcs_min")
    cns = np.select([~np.isfinite(gcs_min), gcs_min >= 15, gcs_min >= 13, gcs_min >= 10, gcs_min >= 6], [0, 0, 1, 2, 3], default=4)

    cr = col_np("l_creatinine_max")
    uo = col_np("uo_24h")
    renal = np.select([~np.isfinite(cr), cr < 1.2, cr < 2.0, cr < 3.5, cr < 5.0], [0, 0, 1, 2, 3], default=4)
    renal = np.where(np.isfinite(uo) & (uo < 200), 4, np.where(np.isfinite(uo) & (uo < 500), 3, renal))
    sofa_total = resp + coag + liver + cardio + cns + renal

    rr = col_np("v_rr_last")
    spo2 = col_np("v_spo2_last")
    sbp = col_np("v_sbp_last")
    hr = col_np("v_hr_last")
    temp = col_np("v_temp_last")
    gcs_last = col_np("v_gcs_last")
    wbc = col_np("l_wbc_max")
    pco2 = col_np("l_pco2_max")

    supp_o2 = (
        (np.nan_to_num(fio2, nan=0.21) > 0.215)
        | (np.nan_to_num(col_np("v_o2dev_count"), nan=0.0) > 0)
        | (vent > 0)
    ).astype(np.float32)

    qsofa = (
        np.where(np.isfinite(rr) & (rr >= 22), 1.0, 0.0)
        + np.where(np.isfinite(sbp) & (sbp <= 100), 1.0, 0.0)
        + np.where(np.isfinite(gcs_last) & (gcs_last < 15), 1.0, 0.0)
    )
    sirs = (
        np.where(np.isfinite(temp) & ((temp > 38.0) | (temp < 36.0)), 1.0, 0.0)
        + np.where(np.isfinite(hr) & (hr > 90.0), 1.0, 0.0)
        + np.where((np.isfinite(rr) & (rr > 20.0)) | (np.isfinite(pco2) & (pco2 < 32.0)), 1.0, 0.0)
        + np.where(np.isfinite(wbc) & ((wbc > 12.0) | (wbc < 4.0)), 1.0, 0.0)
    )

    news_rr = np.select([~np.isfinite(rr), rr <= 8, rr <= 11, rr <= 20, rr <= 24], [0, 3, 1, 0, 2], default=3)
    news_spo2 = np.select([~np.isfinite(spo2), spo2 <= 91, spo2 <= 93, spo2 <= 95], [0, 3, 2, 1], default=0)
    news_sbp = np.select([~np.isfinite(sbp), sbp <= 90, sbp <= 100, sbp <= 110, sbp <= 219], [0, 3, 2, 1, 0], default=3)
    news_hr = np.select([~np.isfinite(hr), hr <= 40, hr <= 50, hr <= 90, hr <= 110, hr <= 130], [0, 3, 1, 0, 1, 2], default=3)
    news_temp = np.select([~np.isfinite(temp), temp <= 35, temp <= 36, temp <= 38, temp <= 39], [0, 3, 1, 0, 1], default=2)
    news_cns = np.where(np.isfinite(gcs_last) & (gcs_last < 15), 3.0, 0.0)
    news2 = news_rr + news_spo2 + news_sbp + news_hr + news_temp + news_cns + 2.0 * supp_o2

    shock_index = np.where(np.isfinite(hr) & np.isfinite(sbp) & (sbp > 0), hr / sbp, np.nan)
    hr_range = col_np("v_hr_max") - col_np("v_hr_min")
    sbp_range = col_np("v_sbp_max") - col_np("v_sbp_min")
    temp_range = col_np("v_temp_max") - col_np("v_temp_min")

    return pl.DataFrame({
        "sofa_resp": resp.astype(np.float32),
        "sofa_coag": coag.astype(np.float32),
        "sofa_liver": liver.astype(np.float32),
        "sofa_cardio": cardio.astype(np.float32),
        "sofa_cns": cns.astype(np.float32),
        "sofa_renal": renal.astype(np.float32),
        "sofa_total": sofa_total.astype(np.float32),
        "pf_ratio": pf.astype(np.float32),
        "sf_ratio": sf.astype(np.float32),
        "qsofa": qsofa.astype(np.float32),
        "sirs": sirs.astype(np.float32),
        "news2": news2.astype(np.float32),
        "shock_index": shock_index.astype(np.float32),
        "supp_o2": supp_o2.astype(np.float32),
        "hr_range": hr_range.astype(np.float32),
        "sbp_range": sbp_range.astype(np.float32),
        "temp_range": temp_range.astype(np.float32),
    })


def build_causal_dataset_from_cache(
    out_dir: Path,
    *,
    hours: tuple[int, ...] = V3_HOURS,
    lab_mode: str = "strict_storetime",
    output_stem: str = "dataset_v3_causal",
    write_split_manifest: bool = True,
) -> dict[str, Any]:
    """Assemble per-hour strictly causal dataset from `raw_cache/*.parquet`.

    `lab_mode`:
      - `"strict_storetime"` (V3 primary): requires `storetime IS NOT NULL AND storetime <= t AND charttime <= t`.
      - `"coalesce_storetime"` (V3 sensitivity): uses `COALESCE(storetime, charttime) <= t AND charttime <= t`.
    """
    if lab_mode not in ("strict_storetime", "coalesce_storetime"):
        raise ValueError(f"Unsupported lab_mode: {lab_mode}")

    t0 = time.time()
    raw_dir = out_dir / "raw_cache"
    stays = pl.read_parquet(raw_dir / "stays_v3.parquet")
    vit = pl.read_parquet(raw_dir / "vitals_windowed.parquet")
    lab = pl.read_parquet(raw_dir / "labs_windowed.parquet")
    iv = pl.read_parquet(raw_dir / "vaso_windowed.parquet")
    pv_df = pl.read_parquet(raw_dir / "vent_windowed.parquet")
    uo = pl.read_parquet(raw_dir / "urine_windowed.parquet")

    max_h = float(max(hours))
    vit = vit.filter((pl.col("dt_h") >= -LOOKBACK_HOURS) & (pl.col("dt_h") <= max_h))
    if lab_mode == "strict_storetime":
        lab = (
            lab.filter(pl.col("storetime").is_not_null())
            .with_columns([
                pl.max_horizontal("dt_chart_h", "dt_store_h").alias("dt_avail_h"),
                pl.col("valuenum").cast(pl.Float32).alias("val"),
            ])
            .filter((pl.col("dt_chart_h") >= -LOOKBACK_HOURS) & (pl.col("dt_avail_h") <= max_h))
        )
    else:
        lab = (
            lab.with_columns([
                pl.coalesce([pl.col("storetime"), pl.col("charttime")]).alias("eff_storetime"),
                pl.coalesce([pl.col("dt_store_h"), pl.col("dt_chart_h")]).alias("eff_dt_store_h"),
                pl.col("valuenum").cast(pl.Float32).alias("val"),
            ])
            .with_columns(pl.max_horizontal("dt_chart_h", "eff_dt_store_h").alias("dt_avail_h"))
            .filter((pl.col("dt_chart_h") >= -LOOKBACK_HOURS) & (pl.col("dt_avail_h") <= max_h))
        )

    st_static = stays.select(["stay_id", *STATIC_FEATURE_COLS])
    hour_frames: list[pl.DataFrame] = []
    audit_frames: list[pl.DataFrame] = []
    per_hour_stats: dict[str, dict[str, Any]] = {}

    for h in hours:
        th = time.time()
        # 1) Strict in-ICU & alive eligibility filter at t = intime + h
        elig = (
            stays.with_columns((pl.col("intime") + pl.duration(hours=h)).alias("pred_time"))
            .filter(
                (pl.col("pred_time") < pl.col("outtime"))
                & (pl.col("deathtime").is_null() | (pl.col("pred_time") < pl.col("deathtime")))
            )
            .with_columns(
                (
                    pl.col("deathtime").is_not_null()
                    & (pl.col("deathtime") >= pl.col("pred_time"))
                    & (pl.col("deathtime") < (pl.col("pred_time") + pl.duration(hours=int(HORIZON_HOURS))))
                )
                .cast(pl.Int8)
                .alias("y_death")
            )
            .select(["stay_id", "subject_id", "hadm_id", "intime", "outtime", "deathtime", "dod", "pred_time", "y_death"])
        )
        elig_ids = elig.select("stay_id")

        # 2) Causal slices <= h restricted to eligible stays
        dv = vit.filter(pl.col("dt_h") <= float(h)).join(elig_ids, on="stay_id", how="semi")
        dl = lab.filter(pl.col("dt_avail_h") <= float(h)).join(elig_ids, on="stay_id", how="semi")

        # Audit max timestamps actually consumed per (stay_id, h)
        aud_v = dv.group_by("stay_id").agg(pl.col("charttime").max().alias("max_vital_charttime"))
        st_col_aud = "storetime" if lab_mode == "strict_storetime" else "eff_storetime"
        aud_l = dl.group_by("stay_id").agg([
            pl.col(st_col_aud).max().alias("max_lab_storetime"),
            pl.col("charttime").max().alias("max_lab_charttime"),
        ])
        aud = (
            elig.select(["stay_id", "subject_id", "intime", "outtime", "deathtime", "pred_time", "y_death"])
            .with_columns(pl.lit(int(h), dtype=pl.Int32).alias("hour_index"))
            .join(aud_v, on="stay_id", how="left")
            .join(aud_l, on="stay_id", how="left")
        )
        audit_frames.append(aud)

        # 3) Vital & lab window stats + 6h trends
        fv = _stats_long(dv, VITAL_VARS, "v_", float(h), time_col="dt_h")
        fl = _stats_long(dl, LAB_VARS, "l_", float(h), time_col="dt_chart_h")
        trend_in = pl.concat([
            dv.select(["stay_id", "dt_h", "var", "val"]),
            dl.filter(pl.col("var").is_in(list(TREND_VARS))).select([
                "stay_id", pl.col("dt_chart_h").alias("dt_h"), "var", "val",
            ]),
        ], how="vertical")
        ftr = _trend_long(trend_in, float(h), time_col="dt_h")

        # 4) Vasopressors, ventilation, rolling 24h urine strictly <= h
        ivh = iv.filter(pl.col("st_h") <= float(h)).join(elig_ids, on="stay_id", how="semi")
        vaso = ivh.group_by("stay_id").agg([
            pl.len().cast(pl.Float32).alias("vaso_any"),
            pl.col("rate").max().cast(pl.Float32).alias("vaso_rate_max"),
            pl.col("rate").sort_by("st_h").last().cast(pl.Float32).alias("vaso_rate_last"),
            (pl.col("et_h").is_null() | (pl.col("et_h") > float(h))).any().cast(pl.Float32).alias("vaso_active"),
        ])

        pvh = pv_df.filter(pl.col("st_h") <= float(h)).join(elig_ids, on="stay_id", how="semi")
        vent = pvh.group_by("stay_id").agg(
            (pl.col("et_h").is_null() | (pl.col("et_h") > float(h))).any().cast(pl.Float32).alias("vent_active")
        )

        uoh = uo.filter((pl.col("dt_h") >= float(h) - 24.0) & (pl.col("dt_h") <= float(h))).join(
            elig_ids, on="stay_id", how="semi"
        )
        urine = uoh.group_by("stay_id").agg([
            pl.col("value").sum().cast(pl.Float32).alias("uo_24h"),
            pl.len().cast(pl.Float32).alias("uo_n"),
        ])

        f = (
            elig.select(["stay_id", "subject_id", "y_death"])
            .with_columns([
                pl.lit(int(h), dtype=pl.Int32).alias("hour_index"),
                pl.lit(float(h), dtype=pl.Float32).alias("hours_since_icu_admit"),
            ])
            .join(fv, on="stay_id", how="left")
            .join(fl, on="stay_id", how="left")
            .join(ftr, on="stay_id", how="left")
            .join(vaso, on="stay_id", how="left")
            .join(vent, on="stay_id", how="left")
            .join(urine, on="stay_id", how="left")
        )

        # Explicit missingness indicators m_{s,h,j} (1 = unobserved, 0 = observed)
        miss_exprs: list[pl.Expr] = []
        for v in VITAL_VARS:
            c = f"v_{v}_count"
            if c in f.columns:
                miss_exprs.append(pl.col(c).is_null().cast(pl.Float32).alias(f"miss_v_{v}"))
            else:
                miss_exprs.append(pl.lit(1.0, dtype=pl.Float32).alias(f"miss_v_{v}"))
        for lv in LAB_VARS:
            c = f"l_{lv}_count"
            if c in f.columns:
                miss_exprs.append(pl.col(c).is_null().cast(pl.Float32).alias(f"miss_l_{lv}"))
            else:
                miss_exprs.append(pl.lit(1.0, dtype=pl.Float32).alias(f"miss_l_{lv}"))
        f = f.with_columns(miss_exprs)

        # Urine rate (mL/kg/h) using weight (fallback 80 kg only when weight missing, urine remains NaN if missing)
        if "v_weight_last" in f.columns:
            wt_expr = pl.col("v_weight_last").fill_null(80.0).clip(30.0, 250.0)
        else:
            wt_expr = pl.lit(80.0)
        f = f.with_columns((pl.col("uo_24h") / (wt_expr * 24.0)).cast(pl.Float32).alias("uo_rate"))

        # Clinical scores
        scores_df = _compute_clinical_scores(f)
        f = f.hstack(scores_df)

        # Total observation density
        cnt_cols = [c for c in f.columns if c.endswith("_count") and (c.startswith("v_") or c.startswith("l_"))]
        if cnt_cols:
            f = f.with_columns(
                pl.sum_horizontal([pl.col(c).fill_null(0.0) for c in cnt_cols]).cast(pl.Float32).alias("n_obs_total")
            )

        hour_frames.append(f)
        pos_h = int(elig["y_death"].sum())
        per_hour_stats[str(h)] = {
            "n_rows": int(elig.height),
            "n_pos": pos_h,
            "pos_rate": round(pos_h / max(elig.height, 1), 6),
        }
        _log(f"[{lab_mode}] h={h:2d}: n={elig.height:,} pos={pos_h} ({100*pos_h/max(elig.height,1):.3f}%) ({time.time()-th:.1f}s)")

    del vit, lab, iv, pv_df, uo
    full_df = pl.concat(hour_frames, how="diagonal_relaxed").join(st_static, on="stay_id", how="left")
    del hour_frames
    audit_df = pl.concat(audit_frames, how="vertical").sort(["stay_id", "hour_index"])
    del audit_frames

    # Clean non-finite -> null, drop all-null/constant feature cols (keeping keys)
    key_cols = ["stay_id", "subject_id", "hour_index", "y_death"]
    candidate_feats = [c for c in full_df.columns if c not in key_cols]
    drop_cols: list[str] = []
    for c in candidate_feats:
        if full_df[c].null_count() == full_df.height or full_df[c].n_unique() <= 1:
            drop_cols.append(c)
    if drop_cols:
        full_df = full_df.drop(drop_cols)
    feature_cols = [c for c in full_df.columns if c not in key_cols]
    assert_no_forbidden_features(feature_cols)

    full_df = full_df.with_columns([
        pl.col("stay_id").cast(pl.Int64),
        pl.col("subject_id").cast(pl.Int64),
        pl.col("hour_index").cast(pl.Int32),
        pl.col("y_death").cast(pl.Int8),
        *[
            pl.when(pl.col(c).cast(pl.Float32).is_finite())
            .then(pl.col(c).cast(pl.Float32))
            .otherwise(None)
            .alias(c)
            for c in feature_cols
        ],
    ]).sort(["stay_id", "hour_index"])

    # Subject-level 60/20/20 split (use canonical manifest if already exists or generate for primary)
    split_path = out_dir / "split_manifest_subject_v3.json"
    if write_split_manifest or not split_path.is_file():
        split_in = full_df.select(["subject_id", "stay_id", "hour_index", pl.col("y_death").alias("label")]).to_pandas()
        _, _, _, split_manifest = split_frame_by_subject(
            split_in,
            subject_col="subject_id",
            stay_col="stay_id",
            label_col="label",
            train_ratio=0.6,
            val_ratio=0.2,
            test_ratio=0.2,
            seed=SEED,
        )
        save_subject_split_manifest(split_manifest, path=split_path)
    else:
        split_manifest = json.loads(split_path.read_text(encoding="utf-8"))

    # Attach fold column cleanly from subject assignment
    assign_df = pl.DataFrame({
        "subject_id": [int(k) for k in split_manifest["assignment"].keys()],
        "fold": list(split_manifest["assignment"].values()),
    })
    full_df = full_df.join(assign_df, on="subject_id", how="inner")
    audit_df = audit_df.join(assign_df, on="subject_id", how="inner")

    # Write sealed outputs
    ds_dir = out_dir / output_stem
    ds_dir.mkdir(parents=True, exist_ok=True)
    features_pq = ds_dir / "features.parquet"
    audit_pq = ds_dir / "cohort_audit.parquet"
    full_df.write_parquet(features_pq, compression="zstd")
    audit_df.write_parquet(audit_pq, compression="zstd")

    # Event-level summary
    ev = full_df.group_by(["stay_id", "fold"]).agg(pl.col("y_death").max().alias("ev_pos"))
    fold_summary: dict[str, dict[str, Any]] = {}
    for fold in ("train", "dev", "test"):
        sub = full_df.filter(pl.col("fold") == fold)
        sub_ev = ev.filter(pl.col("fold") == fold)
        n_r = int(sub.height)
        n_p = int(sub["y_death"].sum())
        n_ev = int(sub_ev["ev_pos"].sum())
        fold_summary[fold] = {
            "n_subjects": int(sub["subject_id"].n_unique()),
            "n_stays": int(sub["stay_id"].n_unique()),
            "n_rows": n_r,
            "n_pos_rows": n_p,
            "row_pos_rate": round(n_p / max(n_r, 1), 6),
            "n_pos_events": n_ev,
            "event_pos_rate": round(n_ev / max(int(sub_ev.height), 1), 6),
        }

    manifest = {
        "version": "dataset_v3_causal",
        "lab_mode": lab_mode,
        "generated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "seed": SEED,
        "hours": list(hours),
        "horizon_hours": HORIZON_HOURS,
        "lookback_hours": LOOKBACK_HOURS,
        "causal_rules": {
            "diagnoses_icd_excluded": True,
            "lab_availability": "storetime IS NOT NULL AND storetime <= t AND charttime <= t"
            if lab_mode == "strict_storetime"
            else "COALESCE(storetime, charttime) <= t AND charttime <= t",
            "in_icu_survival_filter": "t < outtime AND (deathtime IS NULL OR t < deathtime)",
            "label_definition": "I{admissions.deathtime in [t, t + 12h)} (no dod fallback)",
            "split_unit": "subject_id (60/20/20 stratified, seed=42)",
            "missing_value_policy": "preserved as null/NaN (never zero-filled)",
        },
        "n_rows": int(full_df.height),
        "n_stays": int(full_df["stay_id"].n_unique()),
        "n_subjects": int(full_df["subject_id"].n_unique()),
        "n_pos_rows": int(full_df["y_death"].sum()),
        "row_pos_rate": round(float(full_df["y_death"].mean() or 0.0), 6),
        "n_pos_events": int(ev["ev_pos"].sum()),
        "n_features": len(feature_cols),
        "n_dropped_constant_or_null": len(drop_cols),
        "dropped_cols": drop_cols,
        "feature_cols": feature_cols,
        "feature_groups": {
            "vitals": sum(1 for c in feature_cols if c.startswith("v_")),
            "labs": sum(1 for c in feature_cols if c.startswith("l_")),
            "missing_flags": sum(1 for c in feature_cols if c.startswith("miss_")),
            "trends": sum(1 for c in feature_cols if c.startswith("tr_")),
            "scores_derived": sum(
                1 for c in feature_cols
                if c.startswith(("sofa_", "pf_", "sf_", "qsofa", "sirs", "news2", "shock_", "supp_", "hr_", "sbp_", "temp_", "n_obs"))
            ),
            "interventions_urine": sum(1 for c in feature_cols if c.startswith(("vaso_", "vent_", "uo_"))),
            "static": sum(1 for c in feature_cols if c in STATIC_FEATURE_COLS),
        },
        "per_hour": per_hour_stats,
        "folds": fold_summary,
        "files": {
            "features_parquet": {
                "path": _display_path(features_pq),
                "bytes": features_pq.stat().st_size,
                "sha256": file_sha256(features_pq),
            },
            "cohort_audit_parquet": {
                "path": _display_path(audit_pq),
                "bytes": audit_pq.stat().st_size,
                "sha256": file_sha256(audit_pq),
            },
            "split_manifest": {
                "path": _display_path(split_path),
                "bytes": split_path.stat().st_size,
                "sha256": file_sha256(split_path),
            },
        },
        "elapsed_s": round(time.time() - t0, 2),
    }

    manifest_name = "data_manifest_v3.json" if output_stem == "dataset_v3_causal" else f"data_manifest_{output_stem}.json"
    manifest_path = out_dir / manifest_name
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    _log(
        f"[{output_stem}] sealed: {manifest['n_rows']:,} rows, {manifest['n_stays']:,} stays, "
        f"{manifest['n_subjects']:,} subjects, {manifest['n_pos_events']:,} unique death events, "
        f"{manifest['n_features']} features, sha256={manifest['files']['features_parquet']['sha256'][:12]} "
        f"({manifest['elapsed_s']}s)"
    )
    return manifest


def run_full_v3_pipeline(
    mimic_root: Path | None = None,
    out_dir: Path = DEFAULT_V3_DIR,
    *,
    hours: tuple[int, ...] = V3_HOURS,
    build_sensitivity: bool = True,
    reuse_raw_cache: bool = False,
    parallel_stream: bool = True,
) -> dict[str, Any]:
    """Run complete DB-free Stage 1 V3 causal extraction, storetime audit, and dataset sealing."""
    t_all = time.time()
    mroot = resolve_mimic_root(mimic_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = out_dir / "raw_cache"
    raw_dir.mkdir(parents=True, exist_ok=True)

    _log(f"Starting V3 causal pipeline | mimic_root={mroot} | out_dir={out_dir}")
    stays_path = raw_dir / "stays_v3.parquet"
    if reuse_raw_cache and stays_path.is_file():
        stays = pl.read_parquet(stays_path)
        stays_meta = {"n_stays": int(stays.height), "n_subjects": int(stays["subject_id"].n_unique()), "reused": True}
        _log(f"Reusing stays_v3.parquet ({stays.height} stays)")
    else:
        stays, stays_meta = build_stays_v3(mroot, out_dir)

    need_labs = not (reuse_raw_cache and (raw_dir / "labs_windowed.parquet").is_file() and (out_dir / "storetime_audit.json").is_file())
    need_vitals = not (reuse_raw_cache and (raw_dir / "vitals_windowed.parquet").is_file())

    labs_meta: dict[str, Any] = {}
    vitals_meta: dict[str, Any] = {}
    if need_labs and need_vitals and parallel_stream:
        _log("Launching parallel streaming scans: labevents.csv.gz + chartevents.csv.gz ...")
        with ProcessPoolExecutor(max_workers=2) as pool:
            f_lab = pool.submit(_stream_labs_worker, str(mroot), str(stays_path), str(out_dir))
            f_vit = pool.submit(_stream_vitals_worker, str(mroot), str(stays_path), str(out_dir))
            labs_meta = f_lab.result()
            vitals_meta = f_vit.result()
    else:
        if need_labs:
            labs_meta = _stream_labs_worker(str(mroot), str(stays_path), str(out_dir))
        if need_vitals:
            vitals_meta = _stream_vitals_worker(str(mroot), str(stays_path), str(out_dir))

    need_iv = not (
        reuse_raw_cache
        and (raw_dir / "vaso_windowed.parquet").is_file()
        and (raw_dir / "vent_windowed.parquet").is_file()
        and (raw_dir / "urine_windowed.parquet").is_file()
    )
    if need_iv:
        iv_meta = extract_interventions_v3(mroot, stays, out_dir)
    else:
        iv_meta = {"reused": True}

    primary_manifest = build_causal_dataset_from_cache(
        out_dir,
        hours=hours,
        lab_mode="strict_storetime",
        output_stem="dataset_v3_causal",
        write_split_manifest=True,
    )

    sens_manifest = None
    if build_sensitivity:
        sens_manifest = build_causal_dataset_from_cache(
            out_dir,
            hours=hours,
            lab_mode="coalesce_storetime",
            output_stem="dataset_v3_coalesce",
            write_split_manifest=False,
        )

    summary = {
        "total_elapsed_s": round(time.time() - t_all, 1),
        "stays": stays_meta,
        "labs_audit": labs_meta,
        "vitals": vitals_meta,
        "interventions": iv_meta,
        "primary_manifest_path": _display_path(out_dir / "data_manifest_v3.json"),
        "primary_sha256": primary_manifest["files"]["features_parquet"]["sha256"],
        "sensitivity_sha256": sens_manifest["files"]["features_parquet"]["sha256"] if sens_manifest else None,
    }
    _log(f"V3 causal pipeline completed in {summary['total_elapsed_s']}s")
    return summary
