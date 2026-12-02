"""Official SemEval-2012 Task 6 evaluation metrics and confidence intervals."""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats


def pearson_r(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    """Compute Pearson correlation, returning 0.0 for constant arrays."""
    gold = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    gold_centered = gold - gold.mean()
    pred_centered = pred - pred.mean()
    denom = float(np.sqrt(np.dot(gold_centered, gold_centered) * np.dot(pred_centered, pred_centered)))
    return float(np.dot(gold_centered, pred_centered) / denom) if denom > 0.0 else 0.0


def spearman_r(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    """Compute Spearman rank correlation, returning 0.0 for constant arrays."""
    gold = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    if np.std(gold) == 0.0 or np.std(pred) == 0.0:
        return 0.0
    stat = float(scipy_stats.spearmanr(gold, pred).statistic)
    return 0.0 if np.isnan(stat) else stat


def rmse(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    """Compute root mean squared error between gold and predicted scores."""
    diff = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean(diff * diff)))


def least_squares_normalize(gold: Sequence[float], pred: Sequence[float]) -> np.ndarray:
    """Apply the per-dataset ALLnorm linear fit x' = b1*x + b2 minimizing squared error."""
    pred_arr = np.asarray(pred, dtype=float)
    gold_arr = np.asarray(gold, dtype=float)
    pred_centered = pred_arr - pred_arr.mean()
    denom = float(np.dot(pred_centered, pred_centered))
    if denom == 0.0:
        return np.full_like(pred_arr, float(gold_arr.mean()))
    slope = float(np.dot(pred_centered, gold_arr - gold_arr.mean())) / denom
    return slope * pred_centered + float(gold_arr.mean())


def evaluate_predictions(
    gold_by_domain: Mapping[str, Sequence[float]],
    pred_by_domain: Mapping[str, Sequence[float]],
    domains: Sequence[str] | None = None,
) -> dict[str, float]:
    """Compute ALL, ALLnorm, size-weighted Mean, and per-domain Pearson correlations."""
    target_domains = list(domains or gold_by_domain.keys())
    golds = [np.asarray(gold_by_domain[domain], dtype=float) for domain in target_domains]
    preds = [np.nan_to_num(np.asarray(pred_by_domain[domain], dtype=float)) for domain in target_domains]
    per_domain = {domain: pearson_r(g, p) for domain, g, p in zip(target_domains, golds, preds)}
    sizes = np.array([len(g) for g in golds], dtype=float)
    gold_all = np.concatenate(golds)
    pred_all = np.concatenate(preds)
    norm_all = np.concatenate([least_squares_normalize(g, p) for g, p in zip(golds, preds)])
    return {
        "ALL": pearson_r(gold_all, pred_all),
        "ALLnorm": pearson_r(gold_all, norm_all),
        "Mean": float(np.dot([per_domain[d] for d in target_domains], sizes) / sizes.sum()),
        **per_domain,
    }


def fisher_z_ci(r: float, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Compute the (1 - alpha) confidence interval for Pearson r via Fisher's z-transform."""
    if n <= 3:
        return (-1.0, 1.0)
    clipped_r = float(np.clip(r, -0.999999, 0.999999))
    z_score = float(np.arctanh(clipped_r))
    std_err = 1.0 / np.sqrt(n - 3)
    quantile = float(scipy_stats.norm.ppf(1.0 - alpha / 2.0))
    return float(np.tanh(z_score - quantile * std_err)), float(np.tanh(z_score + quantile * std_err))


def steiger_dependent_r_test(r_ab: float, r_ac: float, r_bc: float, n: int) -> float:
    """Compute the two-sided Steiger (1980) p-value comparing two dependent correlations."""
    if n <= 3 or r_bc >= 1.0 - 1e-12:
        return 1.0
    r_ab_c = float(np.clip(r_ab, -0.999999, 0.999999))
    r_ac_c = float(np.clip(r_ac, -0.999999, 0.999999))
    r_bc_c = float(np.clip(r_bc, -0.999999, 0.999999))
    mean_r2 = 0.5 * (r_ab_c**2 + r_ac_c**2)
    if mean_r2 >= 1.0 - 1e-12:
        return 1.0
    factor = min((1.0 - r_bc_c) / (2.0 * (1.0 - mean_r2)), 1.0)
    h_val = (1.0 - factor * mean_r2) / (1.0 - mean_r2)
    denom = 2.0 * (1.0 - r_bc_c) * h_val
    if denom <= 0.0:
        return 1.0
    z_stat = (np.arctanh(r_ab_c) - np.arctanh(r_ac_c)) * np.sqrt((n - 3) / denom)
    return float(2.0 * scipy_stats.norm.sf(abs(z_stat)))


def _rows_pearson(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Compute row-wise Pearson correlation for batched 2D bootstrap matrices."""
    yc = y - y.mean(axis=1, keepdims=True)
    xc = x - x.mean(axis=1, keepdims=True)
    denom = np.sqrt((yc**2).sum(axis=1) * (xc**2).sum(axis=1))
    return np.divide((yc * xc).sum(axis=1), denom, out=np.zeros(len(y)), where=denom > 0)


def paired_bootstrap_all(
    gold_by_domain: Mapping[str, Sequence[float]],
    pred_a: Mapping[str, Sequence[float]],
    pred_b: Mapping[str, Sequence[float]],
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, float]:
    """Run a stratified within-domain paired bootstrap test on ALL(pred_a) - ALL(pred_b)."""
    domains = list(gold_by_domain)
    gold_all = np.concatenate([np.asarray(gold_by_domain[d], dtype=float) for d in domains])
    pred_a_all = np.concatenate([np.nan_to_num(np.asarray(pred_a[d], dtype=float)) for d in domains])
    pred_b_all = np.concatenate([np.nan_to_num(np.asarray(pred_b[d], dtype=float)) for d in domains])
    offsets = np.cumsum([0] + [len(gold_by_domain[d]) for d in domains])
    rng = np.random.default_rng(seed)

    deltas: list[np.ndarray] = []
    for start in range(0, n_boot, 250):
        batch = min(250, n_boot - start)
        indices = np.hstack([rng.integers(lo, hi, size=(batch, hi - lo)) for lo, hi in zip(offsets[:-1], offsets[1:])])
        deltas.append(_rows_pearson(gold_all[indices], pred_a_all[indices]) - _rows_pearson(gold_all[indices], pred_b_all[indices]))
    delta_dist = np.concatenate(deltas)
    two_sided_p = min(1.0, 2.0 * min(float((delta_dist <= 0.0).mean()), float((delta_dist >= 0.0).mean())))
    return {
        "delta": pearson_r(gold_all, pred_a_all) - pearson_r(gold_all, pred_b_all),
        "ci_low": float(np.quantile(delta_dist, 0.025)),
        "ci_high": float(np.quantile(delta_dist, 0.975)),
        "p_value": float(max(two_sided_p, 1.0 / n_boot)),
    }


def _metrics_row(label: str, gold: np.ndarray, pred: np.ndarray) -> dict[str, object]:
    """Build one summary row with Pearson, 95% Fisher CI, Spearman, and RMSE."""
    r_val = pearson_r(gold, pred)
    ci_low, ci_high = fisher_z_ci(r_val, len(gold))
    return {
        "dataset": label,
        "n": len(gold),
        "pearson": r_val,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "spearman": spearman_r(gold, pred),
        "rmse": rmse(gold, pred),
    }


def detailed_report(
    gold_by_domain: Mapping[str, Sequence[float]],
    pred_by_domain: Mapping[str, Sequence[float]],
) -> pd.DataFrame:
    """Summarize per-domain and pooled ALL Pearson (with 95% CI), Spearman, and RMSE."""
    domains = list(gold_by_domain)
    golds = [np.asarray(gold_by_domain[d], dtype=float) for d in domains]
    preds = [np.nan_to_num(np.asarray(pred_by_domain[d], dtype=float)) for d in domains]
    rows = [_metrics_row(domain, g, p) for domain, g, p in zip(domains, golds, preds)]
    rows.append(_metrics_row("ALL", np.concatenate(golds), np.concatenate(preds)))
    return pd.DataFrame(rows)


def score_official_runs(
    gold_by_domain: Mapping[str, Sequence[float]],
    runs: Mapping[str, Mapping[str, Sequence[float]]],
) -> pd.DataFrame:
    """Re-score every official run using evaluate_predictions, sorted descending by ALL."""
    n_pairs = sum(len(values) for values in gold_by_domain.values())
    rows: list[dict[str, object]] = []
    for run_name, predictions in runs.items():
        metrics = evaluate_predictions(gold_by_domain, predictions)
        ci_low, ci_high = fisher_z_ci(metrics["ALL"], n_pairs)
        rows.append({"run": run_name, **metrics, "ALL_ci_low": ci_low, "ALL_ci_high": ci_high})
    if not rows:
        cols = ["run", "ALL", "ALLnorm", "Mean", *gold_by_domain.keys(), "ALL_ci_low", "ALL_ci_high", "ALL_rank"]
        return pd.DataFrame(columns=cols)
    scored = pd.DataFrame(rows).sort_values("ALL", ascending=False, ignore_index=True)
    scored["ALL_rank"] = np.arange(1, len(scored) + 1)
    return scored
