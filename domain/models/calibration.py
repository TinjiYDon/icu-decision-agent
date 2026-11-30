"""V3 probability calibration and evaluation utilities (Platt / Isotonic / Brier / ECE / patient bootstrap).

All calibrators are strictly fitted on the `dev` split and evaluated once on `test`.
Uncertainty intervals use 1,000-replicate patient-level (`subject_id`) cluster bootstrap.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import stats
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score


def safe_logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    arr = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(arr / (1.0 - arr))


def ece_score(y: np.ndarray, p: np.ndarray, n_bins: int = 15) -> float:
    y_arr = np.asarray(y, dtype=np.float64)
    p_arr = np.clip(np.asarray(p, dtype=np.float64), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p_arr, edges[1:-1], right=False), 0, n_bins - 1)
    n = len(p_arr)
    if n == 0:
        return float("nan")
    ece = 0.0
    for b in range(n_bins):
        mask = idx == b
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(p_arr[mask].mean()) - float(y_arr[mask].mean()))
    return float(ece)


def reliability_curve(y: np.ndarray, p: np.ndarray, n_bins: int = 15) -> list[dict[str, Any]]:
    y_arr = np.asarray(y, dtype=np.float64)
    p_arr = np.clip(np.asarray(p, dtype=np.float64), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p_arr, edges[1:-1], right=False), 0, n_bins - 1)
    bins: list[dict[str, Any]] = []
    for b in range(n_bins):
        mask = idx == b
        cnt = int(mask.sum())
        bins.append({
            "bin": b,
            "lower": round(float(edges[b]), 4),
            "upper": round(float(edges[b + 1]), 4),
            "count": cnt,
            "mean_pred": round(float(p_arr[mask].mean()), 6) if cnt else None,
            "obs_rate": round(float(y_arr[mask].mean()), 6) if cnt else None,
        })
    return bins


def calibration_slope_intercept(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    y_arr = np.asarray(y, dtype=np.int32)
    if len(np.unique(y_arr)) < 2:
        return float("nan"), float("nan")
    x = safe_logit(p).reshape(-1, 1)
    lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
    lr.fit(x, y_arr)
    return float(lr.intercept_[0]), float(lr.coef_[0, 0])


@dataclass
class ProbabilityCalibrator:
    """Calibrator fitted strictly on `dev` probabilities: `none`, `platt`, or `isotonic`."""

    method: str = "none"
    _model: Any = None

    def fit(self, p_dev: np.ndarray, y_dev: np.ndarray) -> "ProbabilityCalibrator":
        p_arr = np.clip(np.asarray(p_dev, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        y_arr = np.asarray(y_dev, dtype=np.int32)
        if self.method == "none":
            self._model = None
        elif self.method == "platt":
            lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
            lr.fit(safe_logit(p_arr).reshape(-1, 1), y_arr)
            self._model = lr
        elif self.method == "isotonic":
            ir = IsotonicRegression(out_of_bounds="clip", y_min=1e-5, y_max=1.0 - 1e-5)
            ir.fit(p_arr, y_arr)
            self._model = ir
        else:
            raise ValueError(f"Unknown calibration method: {self.method}")
        return self

    def predict(self, p: np.ndarray) -> np.ndarray:
        p_arr = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        if self.method == "none" or self._model is None:
            return p_arr
        if self.method == "platt":
            return self._model.predict_proba(safe_logit(p_arr).reshape(-1, 1))[:, 1]
        if self.method == "isotonic":
            return np.asarray(self._model.predict(p_arr), dtype=np.float64)
        raise ValueError(f"Unknown calibration method: {self.method}")


def budget_sensitivity(y: np.ndarray, p: np.ndarray, budget_per_1000: float) -> dict[str, Any]:
    y_arr = np.asarray(y, dtype=np.float64)
    p_arr = np.asarray(p, dtype=np.float64)
    n = len(y_arr)
    k = max(1, int(round(budget_per_1000 / 1000.0 * n)))
    order = np.argsort(-p_arr, kind="mergesort")
    tau = float(p_arr[order[min(k - 1, n - 1)]])
    alert = p_arr >= tau
    tp = float(y_arr[alert].sum())
    fp = float((1.0 - y_arr[alert]).sum())
    pos = float(y_arr.sum())
    sens = tp / pos if pos > 0 else float("nan")
    ppv = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
    return {
        "budget_per_1000": float(budget_per_1000),
        "n_alert": int(alert.sum()),
        "alert_rate": round(float(alert.mean()), 6),
        "threshold": round(tau, 6),
        "sensitivity": round(sens, 6) if np.isfinite(sens) else None,
        "ppv": round(ppv, 6) if np.isfinite(ppv) else None,
        "nnr": round(1.0 / ppv, 3) if np.isfinite(ppv) and ppv > 0 else None,
        "tp": int(tp),
        "fp": int(fp),
    }


def point_metrics_v3(
    y: np.ndarray,
    p: np.ndarray,
    *,
    budgets: tuple[int, ...] = (20, 50, 100),
    n_bins: int = 15,
) -> dict[str, Any]:
    y_arr = np.asarray(y, dtype=np.int32)
    p_arr = np.clip(np.asarray(p, dtype=np.float64), 0.0, 1.0)
    icpt, slope = calibration_slope_intercept(y_arr, p_arr)
    return {
        "n": int(len(y_arr)),
        "n_pos": int(y_arr.sum()),
        "prevalence": round(float(y_arr.mean()), 6),
        "auprc": round(float(average_precision_score(y_arr, p_arr)), 6),
        "auroc": round(float(roc_auc_score(y_arr, p_arr)), 6),
        "brier": round(float(brier_score_loss(y_arr, p_arr)), 6),
        "logloss": round(float(log_loss(y_arr, np.clip(p_arr, 1e-6, 1.0 - 1e-6))), 6),
        "ece15": round(ece_score(y_arr, p_arr, n_bins=n_bins), 6),
        "cal_intercept": round(icpt, 4) if np.isfinite(icpt) else None,
        "cal_slope": round(slope, 4) if np.isfinite(slope) else None,
        "budgets": [budget_sensitivity(y_arr, p_arr, b) for b in budgets],
        "reliability_bins": reliability_curve(y_arr, p_arr, n_bins=n_bins),
    }


class SubjectBootBundle:
    """Fast O(n)-per-replicate patient-level (`subject_id`) cluster bootstrap."""

    def __init__(self, y: np.ndarray, p: np.ndarray, n_bins: int = 15):
        self.y = np.asarray(y, dtype=np.float64)
        self.p = np.clip(np.asarray(p, dtype=np.float64), 0.0, 1.0)
        n = len(self.y)
        self.n = n
        o = np.argsort(self.p, kind="mergesort")
        self.o_asc = o
        ps, ys = self.p[o], self.y[o]
        self.ps, self.ys = ps, ys
        gid = np.zeros(n, dtype=np.int64)
        if n > 1:
            gid[1:] = np.cumsum(ps[1:] != ps[:-1])
        self.gid = gid
        self.ng = int(gid[-1]) + 1 if n else 0
        self.first = np.searchsorted(gid, np.arange(self.ng), side="left")
        self.psd = ps[::-1]
        self.ysd = ys[::-1]
        gid_desc = gid[::-1]
        self.gid_rev = (gid_desc[0] - gid_desc) if n else np.zeros(0, dtype=np.int64)
        self.nbin = n_bins
        edges = np.linspace(0.0, 1.0, n_bins + 1)
        self.bin = np.clip(np.digitize(self.p, edges[1:-1], right=False), 0, n_bins - 1)

    def auc(self, w: np.ndarray) -> float:
        wa = w[self.o_asc]
        wp, wn = wa * self.ys, wa * (1.0 - self.ys)
        Wp, Wn = wp.sum(), wn.sum()
        if Wp <= 0 or Wn <= 0:
            return float("nan")
        g_neg = np.bincount(self.gid, weights=wn, minlength=self.ng)
        below = (np.cumsum(wn)[self.first] - wn[self.first])[self.gid]
        return float((wp * (below + 0.5 * g_neg[self.gid])).sum() / (Wp * Wn))

    def ap(self, w: np.ndarray) -> float:
        wd = w[self.o_asc][::-1]
        wp, wn = wd * self.ysd, wd * (1.0 - self.ysd)
        tp = np.cumsum(np.bincount(self.gid_rev, weights=wp, minlength=self.ng))
        fp = np.cumsum(np.bincount(self.gid_rev, weights=wn, minlength=self.ng))
        Wp = tp[-1]
        if Wp <= 0:
            return float("nan")
        prec = tp / np.maximum(tp + fp, 1e-12)
        rec = tp / Wp
        drec = np.diff(np.concatenate([[0.0], rec]))
        return float((drec * prec).sum())

    def brier(self, w: np.ndarray) -> float:
        return float((w * (self.p - self.y) ** 2).sum() / w.sum())

    def ece(self, w: np.ndarray) -> float:
        W = w.sum()
        wb = np.bincount(self.bin, weights=w, minlength=self.nbin)
        mb = np.bincount(self.bin, weights=w * self.p, minlength=self.nbin)
        yb = np.bincount(self.bin, weights=w * self.y, minlength=self.nbin)
        m = wb > 0
        return float((wb[m] / W * np.abs(mb[m] / wb[m] - yb[m] / wb[m])).sum())

    def bootstrap(
        self,
        subject_ids: np.ndarray,
        *,
        n_boot: int = 1000,
        seed: int = 42,
    ) -> dict[str, dict[str, float]]:
        sids = np.asarray(subject_ids)
        uniq, inv = np.unique(sids, return_inverse=True)
        n_subj = len(uniq)
        rng = np.random.default_rng(seed)
        metrics = ("auprc", "auroc", "brier", "ece15")
        acc = {k: np.empty(n_boot, dtype=np.float64) for k in metrics}
        for b in range(n_boot):
            draws = rng.integers(0, n_subj, n_subj)
            w = np.bincount(draws, minlength=n_subj).astype(np.float64)[inv]
            acc["auprc"][b] = self.ap(w)
            acc["auroc"][b] = self.auc(w)
            acc["brier"][b] = self.brier(w)
            acc["ece15"][b] = self.ece(w)
        out: dict[str, dict[str, float]] = {}
        for k in metrics:
            v = acc[k][np.isfinite(acc[k])]
            out[k] = {
                "mean": round(float(v.mean()), 6),
                "lo": round(float(np.percentile(v, 2.5)), 6),
                "hi": round(float(np.percentile(v, 97.5)), 6),
                "se": round(float(v.std(ddof=1)), 6),
                "n_boot": int(len(v)),
                "unit": "subject_id",
            }
        return out

    def paired_delta(
        self,
        other: "SubjectBootBundle",
        subject_ids: np.ndarray,
        *,
        metric: str = "auprc",
        n_boot: int = 1000,
        seed: int = 42,
    ) -> dict[str, float]:
        fn_map = {"auprc": "ap", "auroc": "auc", "brier": "brier", "ece15": "ece"}
        fn_a = getattr(self, fn_map[metric])
        fn_b = getattr(other, fn_map[metric])
        sids = np.asarray(subject_ids)
        uniq, inv = np.unique(sids, return_inverse=True)
        n_subj = len(uniq)
        rng = np.random.default_rng(seed)
        diffs = np.empty(n_boot, dtype=np.float64)
        for b in range(n_boot):
            draws = rng.integers(0, n_subj, n_subj)
            w = np.bincount(draws, minlength=n_subj).astype(np.float64)[inv]
            diffs[b] = fn_a(w) - fn_b(w)
        diffs = diffs[np.isfinite(diffs)]
        pval = min(1.0, 2.0 * min(float((diffs <= 0).mean()), float((diffs >= 0).mean())))
        pval = max(pval, 1.0 / (len(diffs) + 1))
        return {
            "metric": metric,
            "delta_mean": round(float(diffs.mean()), 6),
            "lo": round(float(np.percentile(diffs, 2.5)), 6),
            "hi": round(float(np.percentile(diffs, 97.5)), 6),
            "p_two_sided": round(float(pval), 6),
            "n_boot": int(len(diffs)),
        }


def delong_auc(y: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> dict[str, float]:
    y_arr = np.asarray(y, dtype=int)
    p1_arr = np.asarray(p1, dtype=float)
    p2_arr = np.asarray(p2, dtype=float)
    pos, neg = y_arr == 1, y_arr == 0
    m, n = int(pos.sum()), int(neg.sum())
    if m == 0 or n == 0:
        return {"auc1": float("nan"), "auc2": float("nan"), "z": float("nan"), "p": float("nan")}

    def midrank(x: np.ndarray) -> np.ndarray:
        order = np.argsort(x, kind="mergesort")
        xs = x[order]
        ranks = np.empty(len(x), dtype=float)
        i, n_ = 0, len(xs)
        while i < n_:
            j = i
            while j + 1 < n_ and xs[j + 1] == xs[i]:
                j += 1
            ranks[order[i : j + 1]] = (i + j) / 2.0 + 1.0
            i = j + 1
        return ranks

    def placement(p: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        tx, ty, tz = midrank(p[pos]), midrank(p[neg]), midrank(p)
        auc = float((tz[pos].sum() - m * (m + 1) / 2.0) / (m * n))
        return auc, (tz[pos] - tx) / n, 1.0 - (tz[neg] - ty) / m

    a1, v10_1, v01_1 = placement(p1_arr)
    a2, v10_2, v01_2 = placement(p2_arr)
    cov = np.cov(np.vstack([v10_1, v10_2])) / m + np.cov(np.vstack([v01_1, v01_2])) / n
    var = float(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1])
    if var <= 0.0:
        return {"auc1": a1, "auc2": a2, "z": 0.0, "p": 1.0}
    z = float((a1 - a2) / np.sqrt(var))
    p = float(2.0 * stats.norm.sf(abs(z)))
    return {"auc1": round(a1, 6), "auc2": round(a2, 6), "z": round(z, 4), "p": p}
