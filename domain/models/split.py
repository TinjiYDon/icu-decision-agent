"""Train / val / test split by stay_id (no val+test merge)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

from infra.config import load_yaml

ROOT = Path(__file__).resolve().parents[2]
ARTIFACT_DIR = ROOT / "artifacts" / "models"
V3_ARTIFACT_DIR = ROOT / "artifacts" / "v3"


def split_frame_by_stay(
    df: pd.DataFrame,
    *,
    stay_col: str = "stay_id",
    label_col: str = "label",
    seed: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Return train, val, test frames and manifest meta.

    Ratios from configs/labels.yaml split (default 0.7/0.1/0.2).
    Stratify on label when possible at stay level.
    """
    missing = {stay_col, label_col}.difference(df.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    cfg = load_yaml("labels.yaml").get("split", {})
    train_r = float(cfg.get("train", 0.7))
    val_r = float(cfg.get("val", 0.1))
    test_r = float(cfg.get("test", 0.2))
    total = train_r + val_r + test_r
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"split ratios must sum to 1, got {total}")
    seed = int(cfg.get("seed", 42) if seed is None else seed)

    # S2 multi-hour: labels may differ by hour_index for the same stay.
    # Split at stay level; stratify on max(label) so all hours of a stay stay together.
    if "hour_index" in df.columns:
        key_counts = df.groupby([stay_col, "hour_index"], dropna=False)[label_col].nunique(dropna=False)
        conflicting = key_counts[key_counts > 1]
        if not conflicting.empty:
            raise ValueError(f"{len(conflicting)} stay/hour pairs have conflicting labels")
        stays = (
            df.groupby(stay_col, dropna=False)[label_col]
            .max()
            .reset_index()
        )
    else:
        label_counts = df.groupby(stay_col, dropna=False)[label_col].nunique(dropna=False)
        conflicting = label_counts[label_counts > 1]
        if not conflicting.empty:
            raise ValueError(f"{len(conflicting)} stays have conflicting labels")
        stays = df[[stay_col, label_col]].drop_duplicates(stay_col).reset_index(drop=True)

    if stays[label_col].isna().any():
        raise ValueError("labels must not be null")
    unexpected_labels = set(stays[label_col].unique()).difference({0, 1})
    if unexpected_labels:
        raise ValueError(f"labels must be binary 0/1, got {sorted(unexpected_labels)}")
    n = len(stays)
    if n < 3:
        raise ValueError("at least 3 unique stays are required for train/val/test split")
    n_train = int(round(n * train_r))
    n_val = int(round(n * val_r))
    n_train = max(1, min(n_train, n - 2))
    n_val = max(1, min(n_val, n - n_train - 1))
    n_test = n - n_train - n_val

    class_counts = stays[label_col].value_counts()
    can_stratify = (
        len(class_counts) > 1
        and int(class_counts.min()) >= 3
        and min(n_train, n_val, n_test) >= len(class_counts)
    )
    if can_stratify:
        outer = StratifiedShuffleSplit(
            n_splits=1,
            train_size=n_train,
            test_size=n_val + n_test,
            random_state=seed,
        )
        train_idx, holdout_idx = next(outer.split(stays[[stay_col]], stays[label_col]))
        holdout = stays.iloc[holdout_idx].reset_index(drop=True)
        inner = StratifiedShuffleSplit(
            n_splits=1,
            train_size=n_val,
            test_size=n_test,
            random_state=seed + 1,
        )
        val_rel, test_rel = next(inner.split(holdout[[stay_col]], holdout[label_col]))
        train_ids = set(stays.iloc[train_idx][stay_col].tolist())
        val_ids = set(holdout.iloc[val_rel][stay_col].tolist())
        test_ids = set(holdout.iloc[test_rel][stay_col].tolist())
    else:
        shuffled = stays.sample(frac=1.0, random_state=seed).reset_index(drop=True)
        train_ids = set(shuffled.iloc[:n_train][stay_col].tolist())
        val_ids = set(shuffled.iloc[n_train : n_train + n_val][stay_col].tolist())
        test_ids = set(shuffled.iloc[n_train + n_val :][stay_col].tolist())

    train_df = df[df[stay_col].isin(train_ids)].copy()
    val_df = df[df[stay_col].isin(val_ids)].copy()
    test_df = df[df[stay_col].isin(test_ids)].copy()

    # Disjoint check
    assert train_ids.isdisjoint(val_ids) and train_ids.isdisjoint(test_ids) and val_ids.isdisjoint(test_ids)

    frames = {
        "train": train_df[[stay_col, label_col]].drop_duplicates(stay_col),
        "val": val_df[[stay_col, label_col]].drop_duplicates(stay_col),
        "test": test_df[[stay_col, label_col]].drop_duplicates(stay_col),
    }
    split_class_counts = {
        name: {
            "negative": int((frame[label_col] == 0).sum()),
            "positive": int((frame[label_col] == 1).sum()),
        }
        for name, frame in frames.items()
    }
    positive_rate = {
        name: float(frame[label_col].mean()) if len(frame) else None
        for name, frame in frames.items()
    }
    manifest = {
        "seed": seed,
        "stratified": can_stratify,
        "ratios": {"train": train_r, "val": val_r, "test": test_r},
        "n_stays": {"train": len(train_ids), "val": len(val_ids), "test": len(test_ids)},
        "class_counts": split_class_counts,
        "positive_rate": positive_rate,
        "assignment": {
            **{str(s): "train" for s in train_ids},
            **{str(s): "val" for s in val_ids},
            **{str(s): "test" for s in test_ids},
        },
    }
    return train_df, val_df, test_df, manifest


def save_split_manifest(manifest: dict[str, Any], name: str = "split_manifest_mortality_12h.json") -> Path:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    path = ARTIFACT_DIR / name
    # Store compact assignment
    slim = {
        "seed": manifest["seed"],
        "stratified": manifest.get("stratified", False),
        "ratios": manifest["ratios"],
        "n_stays": manifest["n_stays"],
        "class_counts": manifest.get("class_counts", {}),
        "positive_rate": manifest.get("positive_rate", {}),
        "assignment": manifest["assignment"],
    }
    path.write_text(json.dumps(slim, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def load_split_assignment(
    name: str = "split_manifest_mortality_12h.json",
) -> dict[int, str] | None:
    """Load stay_id → {train,val,test} from LGBM (or prior) split manifest."""
    path = ARTIFACT_DIR / name
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    raw = data.get("assignment") or {}
    out: dict[int, str] = {}
    for k, v in raw.items():
        try:
            out[int(k)] = str(v)
        except (TypeError, ValueError):
            continue
    return out or None


def split_frame_by_subject(
    df: pd.DataFrame,
    *,
    subject_col: str = "subject_id",
    stay_col: str = "stay_id",
    label_col: str = "label",
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    test_ratio: float = 0.2,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """V3 patient-level stratified 60/20/20 split by `subject_id`.

    All hospital admissions, ICU stays, and prediction hours belonging to the same
    `subject_id` are assigned to the same fold (`train`, `dev`, or `test`), stratified
    by whether the patient ever had `label == 1`.
    Returns `(train_df, dev_df, test_df, manifest)`.
    """
    missing = {subject_col, label_col}.difference(df.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    total = float(train_ratio) + float(val_ratio) + float(test_ratio)
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"split ratios must sum to 1, got {total}")

    if stay_col in df.columns and "hour_index" in df.columns:
        key_counts = df.groupby([stay_col, "hour_index"], dropna=False)[label_col].nunique(dropna=False)
        conflicting = key_counts[key_counts > 1]
        if not conflicting.empty:
            raise ValueError(f"{len(conflicting)} stay/hour pairs have conflicting labels")

    if df[subject_col].isna().any():
        raise ValueError("subject_id must not be null")
    if df[label_col].isna().any():
        raise ValueError("labels must not be null")
    unexpected = set(df[label_col].unique()).difference({0, 1})
    if unexpected:
        raise ValueError(f"labels must be binary 0/1, got {sorted(unexpected)}")

    subj = (
        df.groupby(subject_col, dropna=False)[label_col]
        .max()
        .reset_index()
        .sort_values(subject_col)
        .reset_index(drop=True)
    )
    n = len(subj)
    if n < 3:
        raise ValueError("at least 3 unique subjects are required for train/dev/test split")

    rng = np.random.default_rng(int(seed))
    train_ids: set[int] = set()
    dev_ids: set[int] = set()
    test_ids: set[int] = set()

    class_counts = subj[label_col].value_counts()
    can_stratify = len(class_counts) > 1 and int(class_counts.min()) >= 3

    if can_stratify:
        for cls in (0, 1):
            part = subj[subj[label_col] == cls][subject_col].to_numpy()
            perm = rng.permutation(len(part))
            part = part[perm]
            m = len(part)
            m_tr = max(1, min(int(round(m * train_ratio)), m - 2))
            m_dv = max(1, min(int(round(m * val_ratio)), m - m_tr - 1))
            train_ids.update(int(x) for x in part[:m_tr])
            dev_ids.update(int(x) for x in part[m_tr : m_tr + m_dv])
            test_ids.update(int(x) for x in part[m_tr + m_dv :])
    else:
        part = subj[subject_col].to_numpy()
        part = part[rng.permutation(n)]
        n_tr = max(1, min(int(round(n * train_ratio)), n - 2))
        n_dv = max(1, min(int(round(n * val_ratio)), n - n_tr - 1))
        train_ids.update(int(x) for x in part[:n_tr])
        dev_ids.update(int(x) for x in part[n_tr : n_tr + n_dv])
        test_ids.update(int(x) for x in part[n_tr + n_dv :])

    assert train_ids.isdisjoint(dev_ids) and train_ids.isdisjoint(test_ids) and dev_ids.isdisjoint(test_ids)

    train_df = df[df[subject_col].isin(train_ids)].copy()
    dev_df = df[df[subject_col].isin(dev_ids)].copy()
    test_df = df[df[subject_col].isin(test_ids)].copy()

    if stay_col in df.columns:
        tr_st, dv_st, te_st = set(train_df[stay_col]), set(dev_df[stay_col]), set(test_df[stay_col])
        assert tr_st.isdisjoint(dv_st) and tr_st.isdisjoint(te_st) and dv_st.isdisjoint(te_st)

    subj_map = dict(zip(subj[subject_col].astype(int), subj[label_col].astype(int)))
    fold_ids = {"train": sorted(train_ids), "dev": sorted(dev_ids), "test": sorted(test_ids)}
    subj_class_counts = {
        fold: {
            "negative": sum(1 for sid in ids if subj_map[sid] == 0),
            "positive": sum(1 for sid in ids if subj_map[sid] == 1),
        }
        for fold, ids in fold_ids.items()
    }
    subj_pos_rate = {
        fold: (subj_class_counts[fold]["positive"] / len(ids) if ids else None)
        for fold, ids in fold_ids.items()
    }
    n_stays = (
        {
            "train": int(train_df[stay_col].nunique()),
            "dev": int(dev_df[stay_col].nunique()),
            "test": int(test_df[stay_col].nunique()),
        }
        if stay_col in df.columns
        else None
    )
    manifest: dict[str, Any] = {
        "version": "v3_subject_60_20_20",
        "unit": subject_col,
        "seed": int(seed),
        "stratified": can_stratify,
        "ratios": {"train": float(train_ratio), "dev": float(val_ratio), "test": float(test_ratio)},
        "n_subjects": {fold: len(ids) for fold, ids in fold_ids.items()},
        "n_stays": n_stays,
        "n_rows": {"train": len(train_df), "dev": len(dev_df), "test": len(test_df)},
        "subject_class_counts": subj_class_counts,
        "subject_positive_rate": subj_pos_rate,
        "subject_ids": fold_ids,
        "assignment": {
            **{str(s): "train" for s in fold_ids["train"]},
            **{str(s): "dev" for s in fold_ids["dev"]},
            **{str(s): "test" for s in fold_ids["test"]},
        },
    }
    return train_df, dev_df, test_df, manifest


def save_subject_split_manifest(
    manifest: dict[str, Any],
    path: Path | None = None,
) -> Path:
    out_path = path or (V3_ARTIFACT_DIR / "split_manifest_subject_v3.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_path
