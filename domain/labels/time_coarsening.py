"""结局时间记录精度：受控粗化标签（D1 的纯函数部分）。

动机：MIMIC 的 `dod` 是日期级记录，`deathtime` 是时间戳；两者不仅有精度差异，
还有来源/覆盖差异（dod 含院外死亡）。主实验应在**同一批有精确时刻**的病例上
人为把事件时间粗化到 1h/6h/12h/24h，再重新判定 12h 窗标签，避免把来源差异
当成时间精度差异。

本模块只做“给定精确事件时间 + 预测时刻 + 分辨率 → 粗化标签”的纯函数：
- 事件时间区间完全落在预测窗 `(t, t+h]` 内 → 1；
- 完全落在窗外 → 0；
- 跨越窗口边界 → `None`（不可确定，不能强行记 0/1）。
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

__all__ = [
    "coarse_interval",
    "coarse_label",
    "coarsen_labels",
    "coarsen_survival_labels",
    "generate_matched_random_noise",
]


def _num(value: float, what: str) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{what} 必须是数值") from exc
    if not math.isfinite(out):
        raise ValueError(f"{what} 必须是有限数值")
    return out


def coarse_interval(event_time: float, resolution_hours: float) -> tuple[float, float]:
    """事件时间所在的粗化区间 `[start, end)`（按分辨率向下取整）。"""
    t = _num(event_time, "event_time")
    res = _num(resolution_hours, "resolution_hours")
    if res <= 0:
        raise ValueError("resolution_hours 必须 > 0")
    start = math.floor(t / res) * res
    return float(start), float(start + res)


def coarse_label(
    event_time: float,
    prediction_time: float,
    *,
    horizon_hours: float = 12.0,
    resolution_hours: float = 24.0,
) -> float | None:
    """单例粗化标签：1=确定在窗内，0=确定在窗外，None=跨边界不可确定。

    预测窗为 `[prediction_time, prediction_time + horizon_hours)`（与 12h 标签同口径）。
    粗化区间与窗口的重叠关系：
    - 区间完全在窗内 → 1；
    - 区间完全在窗外 → 0；
    - 其余（跨边界）→ None。
    """
    t = _num(prediction_time, "prediction_time")
    h = _num(horizon_hours, "horizon_hours")
    if h <= 0:
        raise ValueError("horizon_hours 必须 > 0")
    start, end = coarse_interval(event_time, resolution_hours)
    window_start = t
    window_end = t + h
    if end <= window_start or start >= window_end:
        return 0.0
    if start >= window_start and end <= window_end:
        return 1.0
    return None


def coarsen_labels(
    event_times: Sequence[float],
    prediction_times: Sequence[float],
    *,
    horizon_hours: float = 12.0,
    resolution_hours: float = 24.0,
) -> dict:
    """批量粗化：返回 `labels`（float，跨边界为 NaN）、`ambiguous` 掩码与统计。

    返回值：
    - `labels`: (n,) float，1/0/NaN；
    - `ambiguous`: (n,) bool，True 表示跨边界；
    - `n_ambiguous`: 跨边界数量；
    - `ambiguity_rate`: 跨边界比例；
    - `resolution_hours` / `horizon_hours`: 口径回显。
    """
    events = np.asarray(list(event_times), dtype=float).reshape(-1)
    preds = np.asarray(list(prediction_times), dtype=float).reshape(-1)
    if events.size == 0:
        raise ValueError("event_times 不能为空")
    if events.size != preds.size:
        raise ValueError(f"长度不一致: {events.size} vs {preds.size}")
    if not np.all(np.isfinite(events)) or not np.all(np.isfinite(preds)):
        raise ValueError("event_times / prediction_times 含 NaN/Inf")
    labels = np.full(events.size, np.nan, dtype=float)
    amb = np.zeros(events.size, dtype=bool)
    for i, (e, p) in enumerate(zip(events, preds)):
        value = coarse_label(
            float(e), float(p),
            horizon_hours=horizon_hours,
            resolution_hours=resolution_hours,
        )
        if value is None:
            amb[i] = True
        else:
            labels[i] = value
    return {
        "labels": labels,
        "ambiguous": amb,
        "n_ambiguous": int(np.count_nonzero(amb)),
        "ambiguity_rate": float(np.mean(amb)),
        "resolution_hours": float(resolution_hours),
        "horizon_hours": float(horizon_hours),
    }


def _to_hours_array(values: Sequence[float] | np.ndarray, *, allow_nan: bool, name: str) -> np.ndarray:
    """Convert numeric hours or numpy datetime64 timestamps into float64 epoch hours."""
    arr = np.asarray(values)
    if arr.size == 0:
        raise ValueError(f"{name} 不能为空")
    if np.issubdtype(arr.dtype, np.datetime64):
        us = arr.astype("datetime64[us]")
        is_nat = np.isnat(us)
        out = us.astype(np.int64).astype(np.float64) / 3_600_000_000.0
        out = np.where(is_nat, np.nan, out).reshape(-1)
    else:
        out = np.asarray(arr, dtype=np.float64).reshape(-1)
    if np.any(np.isinf(out)):
        raise ValueError(f"{name} 含 Inf")
    if not allow_nan and not np.all(np.isfinite(out)):
        raise ValueError(f"{name} 含 NaN")
    return out


def coarsen_survival_labels(
    pred_times_h: Sequence[float] | np.ndarray,
    event_times_h: Sequence[float] | np.ndarray,
    *,
    resolution_hours: float,
    horizon_hours: float = 12.0,
    rule: str = "overlap",
) -> dict:
    """Vectorized V3 survival-cohort time coarsening supporting NaN/NaT survivors.

    Aligns each finite event time ``e`` onto the calendar-aligned bucket
    ``[floor(e / res) * res, floor(e / res) * res + res)`` (when inputs are UTC/calendar
    epoch hours or ``datetime64``, ``resolution_hours=24.0`` aligns strictly to midnight
    00:00, isomorphic to MIMIC ``dod`` date-level granularity).

    Parameters
    ----------
    pred_times_h : array-like of float hours or datetime64, shape (N,)
        Prediction timestamps ``t`` (must be finite).
    event_times_h : array-like of float hours or datetime64, shape (N,)
        Exact event (death) timestamps ``T_s``; ``NaN`` / ``NaT`` denotes survivors
        (always labeled 0, never ambiguous).
    resolution_hours : float
        Coarsening bucket width ``Delta_g > 0`` (e.g. ``1.0, 6.0, 12.0, 24.0``).
    horizon_hours : float, default=12.0
        Prediction horizon ``Delta > 0`` for half-open window ``[t, t + Delta)``.
    rule : {"overlap", "conservative"}, default="overlap"
        - ``"overlap"`` (primary): 1 iff coarse bucket intersects ``[t, t + Delta)``
          (guaranteed superset of ``y_exact``).
        - ``"conservative"`` (sensitivity): 1 iff coarse bucket lies strictly inside
          ``[t, t + Delta)`` (guaranteed subset of ``y_exact``).
    """
    res = _num(resolution_hours, "resolution_hours")
    if res <= 0.0:
        raise ValueError("resolution_hours 必须 > 0")
    h = _num(horizon_hours, "horizon_hours")
    if h <= 0.0:
        raise ValueError("horizon_hours 必须 > 0")
    if rule not in ("overlap", "conservative"):
        raise ValueError(f"rule 必须是 'overlap' 或 'conservative'，得到 {rule!r}")

    preds = _to_hours_array(pred_times_h, allow_nan=False, name="pred_times_h")
    events = _to_hours_array(event_times_h, allow_nan=True, name="event_times_h")
    if preds.size != events.size:
        raise ValueError(f"长度不一致: {preds.size} vs {events.size}")

    has_event = np.isfinite(events)
    win_start = preds
    win_end = preds + h

    # Exact half-open window [t, t + H)
    y_exact = np.zeros(preds.size, dtype=np.int8)
    if np.any(has_event):
        e_valid = events[has_event]
        ws_valid = win_start[has_event]
        we_valid = win_end[has_event]
        y_exact[has_event] = ((e_valid >= ws_valid) & (e_valid < we_valid)).astype(np.int8)

        b_start = np.floor(e_valid / res) * res
        b_end = b_start + res
        outside = (b_end <= ws_valid) | (b_start >= we_valid)
        inside = (b_start >= ws_valid) & (b_end <= we_valid)
        amb_valid = (~outside) & (~inside)

        ambiguous = np.zeros(preds.size, dtype=bool)
        ambiguous[has_event] = amb_valid

        labels = np.zeros(preds.size, dtype=np.int8)
        if rule == "overlap":
            labels[has_event] = (~outside).astype(np.int8)
        else:
            labels[has_event] = inside.astype(np.int8)
    else:
        ambiguous = np.zeros(preds.size, dtype=bool)
        labels = np.zeros(preds.size, dtype=np.int8)

    flips_01 = int(np.count_nonzero((y_exact == 0) & (labels == 1)))
    flips_10 = int(np.count_nonzero((y_exact == 1) & (labels == 0)))
    n_flips = flips_01 + flips_10
    n_amb = int(np.count_nonzero(ambiguous))
    n = int(preds.size)

    return {
        "labels": labels,
        "y_exact": y_exact,
        "ambiguous": ambiguous,
        "n_ambiguous": n_amb,
        "ambiguity_rate": float(n_amb / n),
        "n_flips": n_flips,
        "n_flips_0_to_1": flips_01,
        "n_flips_1_to_0": flips_10,
        "flip_rate": float(n_flips / n),
        "n_pos_exact": int(np.count_nonzero(y_exact == 1)),
        "n_pos_coarse": int(np.count_nonzero(labels == 1)),
        "resolution_hours": float(res),
        "horizon_hours": float(h),
        "rule": rule,
    }


def generate_matched_random_noise(
    y_exact: Sequence[int | float] | np.ndarray,
    y_coarse: Sequence[int | float] | np.ndarray,
    *,
    seed: int = 0,
) -> np.ndarray:
    """Generate time-independent uniform random label noise matching exact 0->1 and 1->0 flip counts.

    Used in Stage 3 to contrast structured temporal coarsening against matched-rate
    random label corruption (supports reproducible ``seed = 0..9``).
    """
    ye = np.asarray(y_exact, dtype=np.float64).reshape(-1)
    yc = np.asarray(y_coarse, dtype=np.float64).reshape(-1)
    if ye.size == 0:
        raise ValueError("y_exact 不能为空")
    if ye.size != yc.size:
        raise ValueError(f"长度不一致: {ye.size} vs {yc.size}")
    if not np.all(np.isin(ye, (0.0, 1.0))) or not np.all(np.isin(yc, (0.0, 1.0))):
        raise ValueError("y_exact / y_coarse 只接受 0/1 标签")

    ye_i = ye.astype(np.int8)
    yc_i = yc.astype(np.int8)
    n_01 = int(np.count_nonzero((ye_i == 0) & (yc_i == 1)))
    n_10 = int(np.count_nonzero((ye_i == 1) & (yc_i == 0)))

    rng = np.random.default_rng(int(seed))
    y_rand = ye_i.copy()
    if n_01 > 0:
        zero_idx = np.flatnonzero(ye_i == 0)
        chosen = rng.choice(zero_idx, size=n_01, replace=False)
        y_rand[chosen] = 1
    if n_10 > 0:
        one_idx = np.flatnonzero(ye_i == 1)
        chosen = rng.choice(one_idx, size=n_10, replace=False)
        y_rand[chosen] = 0
    return y_rand
