"""EDA, ablation tables, SemEval-2012 leaderboard plots, importance, and error analysis."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import (
    FIGURES_DIR,
    GROUP_PREFIXES,
    PROJECT_ROOT,
    RESULTS_DIR,
    SHORT_NAMES,
    TENTH_PARTICIPANT_ALL_PEARSON,
    TEST_DATASETS,
    feature_group,
)
from src.evaluation import fisher_z_ci, pearson_r

_WORD_RE = re.compile(r"\w+")

PALETTE: list[str] = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
DATASET_COLORS: dict[str, str] = {dataset: PALETTE[i] for i, dataset in enumerate(TEST_DATASETS)}
SHORT_TO_DATASET: dict[str, str] = {short: full for full, short in SHORT_NAMES.items()}
INK, INK_2, MUTED, GRID = "#0b0b0b", "#52514e", "#a3a29c", "#e4e3df"
GROUP_LABELS: dict[str, str] = {
    "lexical": "Lexical",
    "syn_delex": "Syntax (delex.)",
    "syn_dep": "Dependencies",
    "semantic": "WordNet / WSD",
    "ner": "NER",
    "lsa": "LSA (train-only)",
}
_LATEX_ESCAPES: dict[str, str] = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\^{}",
}


def set_style() -> None:
    """Configure a clean Matplotlib style for inline figures and saved PDFs."""
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 220,
            "font.size": 10,
            "axes.edgecolor": MUTED,
            "axes.labelcolor": INK_2,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.titlecolor": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def save_fig(fig: plt.Figure, name: str, out_dir: Path | None = None) -> Path | None:
    """Save a Matplotlib figure as both PDF and PNG when the output directory exists."""
    out = Path(out_dir or FIGURES_DIR)
    if not out.parent.exists():  # Keep figures inline only when run outside the repo.
        return None
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(out / f"{name}.png", bbox_inches="tight")
    return out / f"{name}.pdf"


def _style_heatmap_axes(ax: plt.Axes, xlabels: Sequence[str], ylabels: Sequence[str]) -> None:
    """Apply clean gridless styling and tick labels to a matrix heatmap Axes."""
    ax.set_xticks(range(len(xlabels)), xlabels)
    ax.set_yticks(range(len(ylabels)), ylabels)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)


# --------------------------------------------------------------------------- EDA


def _tok(text: str) -> list[str]:
    """Tokenize text into lowercased alphanumeric words for EDA statistics."""
    return _WORD_RE.findall(text.lower())


def eda_summary(meta: pd.DataFrame) -> pd.DataFrame:
    """Summarize pair counts, score moments, lengths, identical pairs, and OOV rate per dataset."""
    train_meta = meta[meta.split == "train"]
    train_vocab = {tok for sent in pd.concat([train_meta.s1, train_meta.s2]) for tok in _tok(sent)}
    rows: list[dict[str, Any]] = []
    for (split, dataset), group in meta.groupby(["split", "dataset"], sort=False):
        sent_tokens = [_tok(sent) for sent in pd.concat([group.s1, group.s2])]
        flat_tokens = [tok for seq in sent_tokens for tok in seq]
        oov_rate = float(np.mean([tok not in train_vocab for tok in flat_tokens])) if split != "train" and flat_tokens else 0.0
        rows.append(
            {
                "split": split,
                "dataset": SHORT_NAMES[dataset],
                "pairs": len(group),
                "score_mean": group.score.mean(),
                "score_std": group.score.std(),
                "tokens_per_sent": float(np.mean([len(seq) for seq in sent_tokens])),
                "identical_pairs": int((group.s1.str.lower().str.strip() == group.s2.str.lower().str.strip()).sum()),
                "score_5_share": (group.score >= 4.99).mean(),
                "oov_vs_train": oov_rate,
            }
        )
    return pd.DataFrame(rows)


def plot_score_distributions(meta: pd.DataFrame) -> plt.Figure:
    """Plot gold similarity violin distributions for every train and test dataset."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), gridspec_kw={"width_ratios": [3, 5]}, sharey=True)
    for ax, split in zip(axes, ("train", "test-gold")):
        sub = meta[meta.split == split]
        datasets = list(dict.fromkeys(sub.dataset))
        parts = ax.violinplot([sub[sub.dataset == d].score for d in datasets], showmedians=True, widths=0.8)
        for body, dataset in zip(parts["bodies"], datasets):
            body.set_facecolor(DATASET_COLORS[dataset])
            body.set_edgecolor("white")
            body.set_alpha(0.75)
        for key in ("cbars", "cmins", "cmaxes", "cmedians"):
            parts[key].set_color(INK_2)
            parts[key].set_linewidth(1)
        for idx, dataset in enumerate(datasets, start=1):
            ax.text(idx, 5.35, f"μ={sub[sub.dataset == dataset].score.mean():.2f}", ha="center", color=INK_2, fontsize=9)
        ax.set_xticks(range(1, len(datasets) + 1), [SHORT_NAMES[d] for d in datasets])
        ax.set_title("Train" if split == "train" else "Test")
        ax.set_ylim(-0.3, 5.7)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Gold similarity")
    fig.suptitle("Gold score distributions differ strongly by domain", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return fig


def plot_length_shift(meta: pd.DataFrame) -> plt.Figure:
    """Plot horizontal token-length boxplots across train and test domains."""
    fig, ax = plt.subplots(figsize=(7, 3.2))
    order: list[tuple[str, str]] = []
    lengths: list[list[int]] = []
    for (split, dataset), sub in meta.groupby(["split", "dataset"], sort=False):
        order.append((split, dataset))
        lengths.append([len(_tok(sent)) for sent in pd.concat([sub.s1, sub.s2])])

    boxplot = ax.boxplot(lengths, vert=False, patch_artist=True, widths=0.6, showfliers=False)
    for patch, (split, dataset) in zip(boxplot["boxes"], order):
        patch.set_facecolor(DATASET_COLORS[dataset])
        patch.set_alpha(0.85 if split == "train" else 0.45)
        patch.set_edgecolor("white")
    for key in ("whiskers", "caps", "medians"):
        for line in boxplot[key]:
            line.set_color(INK_2)
    yticks = [f"{'train' if sp == 'train' else 'test'} · {SHORT_NAMES[ds]}" for sp, ds in order]
    ax.set_yticks(range(1, len(order) + 1), yticks)
    ax.invert_yaxis()
    ax.set_xlabel("Tokens per sentence")
    ax.set_title("Sentence length: SMTeuroparl shrinks from train to test", loc="left")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- leaderboard


def plot_leaderboard(
    scored: pd.DataFrame, ours: Mapping[str, float], n: int = 3108, highlight: Sequence[str] = ()
) -> plt.Figure:
    """Plot all official SemEval-2012 runs ranked by ALL with 95% Fisher CIs and our systems."""
    rows = [(row.run, row.ALL, "official") for row in scored.itertuples()]
    rows += [(name, val, "ours") for name, val in ours.items()]
    df = pd.DataFrame(rows, columns=["run", "ALL", "kind"]).sort_values("ALL", ignore_index=True)

    fig, ax = plt.subplots(figsize=(10, 4.2))
    cis = np.array([fisher_z_ci(val, n) for val in df.ALL])
    named = {
        "00-baseline/task6-tokencos": "Baseline (0.3110)",
        "yeh/task6-SRIUBC-SYSTEM2": "10th: SRIUBC-2 (0.7562)",
        "jan_snajder/task6-takelab-syntax": "TakeLab-syntax (0.8138)",
        "baer/task6-UKP-run2_plus_postprocessing_smt_twsi": "UKP-run2, 1st (0.8239)",
        **{run: run for run in highlight},
    }
    labelled: list[tuple[int, float, str, bool]] = []
    for idx, row in df.iterrows():
        is_ours = row.kind == "ours"
        color = PALETTE[1] if is_ours else (PALETTE[0] if row.run in named else MUTED)
        ax.vlines(idx, cis[idx, 0], cis[idx, 1], color=color, lw=1.6 if is_ours else 1.0, alpha=0.9)
        ax.plot(idx, row.ALL, "o", ms=7 if is_ours or row.run in named else 4, color=color, mec="white", mew=1.2)
        if is_ours or row.run in named:
            labelled.append((idx, row.ALL, row.run if is_ours else named[row.run], is_ours))

    # Stagger callout annotations downward so adjacent leaderboard labels do not collide.
    prev_y = np.inf
    for idx, y_val, label, is_ours in sorted(labelled, key=lambda item: -item[1]):
        text_y = min(y_val, prev_y - 0.055)
        prev_y = text_y
        ax.annotate(
            label,
            (idx, y_val),
            xytext=(len(df) * 0.62 if y_val > 0.5 else idx + 4, text_y),
            textcoords="data",
            ha="right" if y_val > 0.5 else "left",
            va="center",
            fontsize=8.5,
            color=INK if is_ours else INK_2,
            fontweight="bold" if is_ours else "normal",
            arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.7, shrinkA=2, shrinkB=4),
        )
    ax.axhline(TENTH_PARTICIPANT_ALL_PEARSON, color=MUTED, lw=0.8, ls="--")
    ax.set_xticks([])
    ax.set_xlim(-1, len(df) + 1)
    ax.set_ylabel("ALL (Pearson, 95% CI)")
    ax.set_xlabel(f"{len(scored)} official SemEval-2012 runs, sorted by ALL")
    ax.set_title("Official leaderboard re-scored with our evaluator, with our systems inserted", loc="left")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- ablation / protocol plots


def ablation_pivot(ablation: pd.DataFrame, metric: str = "ALL") -> pd.DataFrame:
    """Pivot the long ablation DataFrame into a feature-set by strategy/protocol matrix."""
    ordered_cols = list(dict.fromkeys(ablation.sort_values(["strategy", "protocol"], kind="stable").column))
    ordered_cols = (
        [col for col in ordered_cols if "·" not in col]
        + [col for col in ordered_cols if "unified" in col]
        + [col for col in ordered_cols if "specialized" in col]
    )
    pivoted = ablation.pivot(index="features", columns="column", values=metric)
    return pivoted.reindex(index=list(dict.fromkeys(ablation.features)), columns=ordered_cols)


def plot_ablation_heatmap(
    pv: pd.DataFrame,
    pvals: pd.DataFrame | None = None,
    title: str = "Test ALL by feature set and strategy (≈: not significantly below the best, paired bootstrap p ≥ .05)",
) -> plt.Figure:
    """Plot the ablation matrix heatmap with optional paired-bootstrap significance markers."""
    fig, ax = plt.subplots(figsize=(13.5, 3.9))
    vals = pv.to_numpy(dtype=float)
    vmax = float(np.nanmax(vals))
    im = ax.imshow(vals, cmap="Blues", vmin=float(np.nanmin(vals)) - 0.05, vmax=vmax, aspect="auto")
    best_coord = np.unravel_index(int(np.nanargmax(vals)), vals.shape)

    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            val = vals[i, j]
            marker = ""
            if pvals is not None:
                pval = float(pvals.iloc[i, j])
                marker = "★" if (i, j) == best_coord else ("≈" if pval >= 0.05 else "")
            ax.text(
                j, i, f"{val:.3f}{marker}", ha="center", va="center", fontsize=8,
                color="white" if val > vmax - 0.12 else INK,
            )

    xlabels = [
        col.replace(" · ", "\n")
        .replace("S1 plain (best measure)", "S1 plain\n(best)")
        .replace("S2 unweighted avg", "S2 avg\n(top-10)")
        .replace("S2 NNLS-weighted avg", "S2 NNLS\nweights")
        for col in pv.columns
    ]
    _style_heatmap_axes(ax, xlabels, list(pv.index))
    ax.tick_params(axis="x", labelsize=8)
    ax.set_title(title, loc="left", fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01)
    fig.tight_layout()
    return fig


def plot_nnls_weights(weights: pd.Series, top: int = 15) -> plt.Figure:
    """Plot horizontal bars of the top NNLS-weighted similarity measures colored by group."""
    top_weights = weights.head(top)[::-1]
    fig, ax = plt.subplots(figsize=(6.5, 0.28 * len(top_weights) + 0.9))
    group_color = {group: PALETTE[idx] for idx, group in enumerate(GROUP_PREFIXES)}
    groups_of_bars = [feature_group(name) for name in top_weights.index]
    colors = [group_color[group] for group in groups_of_bars]

    ax.barh(range(len(top_weights)), top_weights.to_numpy(), color=colors, edgecolor="white", height=0.75)
    ax.set_yticks(range(len(top_weights)), top_weights.index, fontsize=8)
    for idx, val in enumerate(top_weights.to_numpy()):
        ax.text(val + 0.003, idx, f"{val:.2f}", va="center", fontsize=7.5, color=INK_2)

    present_groups = set(groups_of_bars)
    handles = [plt.Rectangle((0, 0), 1, 1, color=group_color[g]) for g in GROUP_PREFIXES if g in present_groups]
    labels = [GROUP_LABELS[g] for g in GROUP_PREFIXES if g in present_groups]
    ax.legend(handles, labels, fontsize=7.5, loc="lower right")
    ax.set_xlabel("share of total NNLS weight")
    ax.set_title("Strategy 2: learned non-negative weights (top measures)", loc="left")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


def plot_protocol_comparison(runs: Sequence[Any], metric_domains: Sequence[str] = TEST_DATASETS) -> plt.Figure:
    """Compare per-dataset, ALL, and Mean Pearson scores across domain protocols."""
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    bar_height = 0.8 / max(1, len(runs))
    labels = [SHORT_NAMES[d] for d in metric_domains] + ["ALL", "Mean"]
    for idx, run in enumerate(runs):
        vals = [run.scores[d] for d in metric_domains] + [run.scores["ALL"], run.scores["Mean"]]
        y_pos = np.arange(len(labels)) + idx * bar_height - 0.4 + bar_height / 2.0
        ax.barh(y_pos, vals, height=bar_height * 0.9, color=PALETTE[idx], label=run.name, edgecolor="white", linewidth=1)
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.set_xlim(0.3, 0.95)
    ax.set_xlabel("Pearson r (test)")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.set_title("Domain protocol: per-dataset and pooled scores", loc="left")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


def plot_calibration(test_df: pd.DataFrame, runs: Sequence[Any]) -> plt.Figure:
    """Plot predicted vs gold scatter panels per dataset showing mean-calibration offsets."""
    fig, axes = plt.subplots(len(runs), len(TEST_DATASETS), figsize=(13, 2.7 * len(runs)), sharex=True, sharey=True)
    axes_2d = np.atleast_2d(axes)
    for row_idx, run in enumerate(runs):
        for col_idx, dataset in enumerate(TEST_DATASETS):
            ax = axes_2d[row_idx, col_idx]
            gold = test_df[test_df.dataset == dataset].score.to_numpy()
            pred = run.predictions[dataset]
            ax.scatter(gold, pred, s=6, alpha=0.35, color=DATASET_COLORS[dataset], linewidths=0)
            ax.plot([0, 5], [0, 5], color=MUTED, lw=0.8)
            ax.plot([gold.mean()], [pred.mean()], "D", color=INK, ms=5)
            ax.text(
                0.1, 4.6, f"r={pearson_r(gold, pred):.3f}\nΔμ={pred.mean() - gold.mean():+.2f}",
                fontsize=8, color=INK_2, va="top",
            )
            if row_idx == 0:
                ax.set_title(SHORT_NAMES[dataset])
            if col_idx == 0:
                ax.set_ylabel(f"{run.name}\npredicted", fontsize=8.5)
            if row_idx == len(runs) - 1:
                ax.set_xlabel("gold")
    fig.suptitle("Calibration per dataset (◆ = mean prediction vs mean gold)", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return fig


def plot_cv_vs_test(cv: pd.DataFrame, test_scores: pd.DataFrame) -> plt.Figure:
    """Compare 10-fold specialized CV, leave-one-domain-out CV, and test ALL by regressor."""
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    merged = cv.merge(test_scores, on="model")
    width = 0.25
    x_pos = np.arange(len(merged))
    series = [
        ("kfold_specialized_ALL", "10-fold CV (train, specialized)"),
        ("lodo_ALL", "Leave-one-domain-out (train)"),
        ("test_ALL", "Test ALL (specialized)"),
    ]
    for idx, (col, label) in enumerate(series):
        ax.bar(x_pos + (idx - 1) * width, merged[col], width=width * 0.92, color=PALETTE[idx], label=label, edgecolor="white")
    ax.set_xticks(x_pos, merged.model)
    ax.set_ylabel("ALL")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False)
    ax.set_title("In-domain CV predicts test; cross-domain transfer collapses", loc="left")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- importance & errors


def group_permutation_importance(
    models: Mapping[str | None, Any],
    test_df: pd.DataFrame,
    cols: list[str],
    protocol: Mapping[str, str | None],
    n_repeats: int = 5,
    seed: int = 0,
) -> pd.DataFrame:
    """Measure per-dataset Pearson drop when all features of a group are jointly permuted."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    for dataset in TEST_DATASETS:
        sub = test_df[test_df.dataset == dataset]
        if sub.empty:
            continue
        x = sub[cols].to_numpy()
        est = models[protocol[dataset]]
        base_r = pearson_r(sub.score, est.predict(x))
        for group, prefix in GROUP_PREFIXES.items():
            idx = [k for k, col in enumerate(cols) if col.startswith(prefix)]
            if not idx:
                continue
            drops: list[float] = []
            for _ in range(n_repeats):
                x_perm = x.copy()
                perm = rng.permutation(len(x_perm))
                x_perm[:, idx] = x_perm[perm][:, idx]
                drops.append(base_r - pearson_r(sub.score, est.predict(x_perm)))
            rows.append({"dataset": SHORT_NAMES[dataset], "group": GROUP_LABELS[group], "drop": float(np.mean(drops))})
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).pivot(index="group", columns="dataset", values="drop")


def plot_importance(pv: pd.DataFrame) -> plt.Figure:
    """Plot a heatmap of group permutation importance drops across test datasets."""
    ordered = pv[[SHORT_NAMES[d] for d in TEST_DATASETS]]
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    vals = ordered.to_numpy(dtype=float)
    im = ax.imshow(np.clip(vals, 0.0, None), cmap="Blues", aspect="auto")
    threshold = 0.6 * float(np.nanmax(vals))
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            ax.text(
                j, i, f"{vals[i, j]:.3f}", ha="center", va="center", fontsize=8.5,
                color="white" if vals[i, j] > threshold else INK,
            )
    _style_heatmap_axes(ax, list(ordered.columns), list(ordered.index))
    ax.set_title("Group permutation importance (drop in Pearson r)", loc="left")
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.01)
    fig.tight_layout()
    return fig


def error_table(test_df: pd.DataFrame, run: Any, k: int = 4) -> pd.DataFrame:
    """Return the k largest absolute prediction errors per test dataset."""
    rows: list[dict[str, Any]] = []
    for dataset in TEST_DATASETS:
        sub = test_df[test_df.dataset == dataset].reset_index(drop=True)
        errs = run.predictions[dataset] - sub.score.to_numpy()
        for idx in np.argsort(-np.abs(errs))[:k]:
            rows.append(
                {
                    "dataset": SHORT_NAMES[dataset],
                    "gold": sub.score[idx],
                    "pred": run.predictions[dataset][idx],
                    "error": errs[idx],
                    "s1": sub.s1[idx],
                    "s2": sub.s2[idx],
                }
            )
    return pd.DataFrame(rows)


ERROR_CAUSES: dict[str, Callable[[Any], bool]] = {
    "negation mismatch": lambda r: r.syn_dep_neg_mismatch > 0,
    "number mismatch": lambda r: r.lex_num_log > 0 and r.lex_num_overlap < 1,
    "antonym conflict": lambda r: r.sem_antonym_conflicts > 0,
    "same meaning / low overlap": lambda r: r.error < 0 and r.lex_lemma1_dice < 0.4,
    "high overlap / different content": lambda r: r.error > 0 and r.lex_lemma1_dice >= 0.6,
    "OnWN gloss style": lambda r: r.dataset == "surprise.OnWN",
    "MT disfluency (over-rated MT)": lambda r: r.dataset.startswith(("SMT", "surprise.SMT")) and r.error > 0,
}


def error_causes(test_df: pd.DataFrame, run: Any, k: int = 50) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tag the k worst pairs of each test set with heuristic error-cause symptoms."""
    tagged_rows: list[dict[str, Any]] = []
    for dataset in TEST_DATASETS:
        sub = test_df[test_df.dataset == dataset].reset_index(drop=True).copy()
        sub["pred"] = run.predictions[dataset]
        sub["error"] = sub.pred - sub.score
        worst = sub.reindex(sub.error.abs().sort_values(ascending=False).index[:k])
        for row in worst.itertuples():
            causes = [name for name, pred_fn in ERROR_CAUSES.items() if pred_fn(row)]
            tagged_rows.append(
                {
                    "dataset": SHORT_NAMES[dataset],
                    "gold": row.score,
                    "pred": row.pred,
                    "error": row.error,
                    "causes": ", ".join(causes) or "other",
                    "s1": row.s1,
                    "s2": row.s2,
                }
            )
    tagged = pd.DataFrame(tagged_rows)
    counts = (
        tagged.assign(cause=tagged.causes.str.split(", "))
        .explode("cause")
        .pivot_table(index="cause", columns="dataset", values="gold", aggfunc="count", fill_value=0)
    )
    counts = counts.reindex(columns=[SHORT_NAMES[d] for d in TEST_DATASETS], fill_value=0)
    return tagged, counts.loc[counts.sum(axis=1).sort_values(ascending=False).index]


def plot_error_causes(counts: pd.DataFrame, k: int) -> plt.Figure:
    """Plot stacked horizontal bar counts of heuristic error tags across datasets."""
    fig, ax = plt.subplots(figsize=(8, 3.3))
    left = np.zeros(len(counts), dtype=float)
    for col in counts.columns:
        dataset_key = SHORT_TO_DATASET.get(col, col)
        ax.barh(
            range(len(counts)),
            counts[col],
            left=left,
            color=DATASET_COLORS[dataset_key],
            label=col,
            edgecolor="white",
            linewidth=1,
        )
        left += counts[col].to_numpy(dtype=float)
    ax.set_yticks(range(len(counts)), counts.index, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel(f"# of the {k} worst pairs per test set carrying the tag")
    ax.legend(fontsize=8, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    ax.set_title("Error causes (heuristic tags; a pair can carry several)", loc="left")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


def entity_coverage(meta: pd.DataFrame, parses: Mapping[str, Any]) -> pd.DataFrame:
    """Compute test-set named-entity density and share of entities seen during training."""
    train_meta = meta[meta.split == "train"]
    train_ents = {
        text for sent in pd.concat([train_meta.s1, train_meta.s2]) for text, _ in parses[sent].ents
    }
    rows: list[dict[str, Any]] = []
    for dataset, group in meta[meta.split == "test-gold"].groupby("dataset", sort=False):
        ents = [text for sent in pd.concat([group.s1, group.s2]) for text, _ in parses[sent].ents]
        rows.append(
            {
                "dataset": SHORT_NAMES[dataset],
                "entities": len(ents),
                "entities_per_sent": len(ents) / (2 * len(group)),
                "seen_in_train": float(np.mean([ent in train_ents for ent in ents])) if ents else np.nan,
            }
        )
    return pd.DataFrame(rows).set_index("dataset")


def ner_agreement(
    parses: Mapping[str, Any], sentences: Sequence[str], nltk_fn: Callable[[Any], frozenset[tuple[str, str]]]
) -> pd.Series:
    """Measure sentence-level entity presence and string agreement between spaCy NER and NLTK ne_chunk."""
    unique_sents = list(dict.fromkeys(sentences))
    total = len(unique_sents)
    if total == 0:
        return pd.Series(
            {
                "sentences": 0,
                "both find entities": 0.0,
                "only spaCy": 0.0,
                "only NLTK": 0.0,
                "entity-set Jaccard ≥ .5": 0.0,
                "agree | both find": 0.0,
            }
        )

    spacy_ner_labels = {"PERSON", "ORG", "GPE", "LOC", "FAC", "NORP"}
    both = only_spacy = only_nltk = agree = 0
    for sent in unique_sents:
        spacy_ents = {text for text, label in parses[sent].ents if label in spacy_ner_labels}
        nltk_ents = {text for text, _ in nltk_fn(parses[sent])}
        both += int(bool(spacy_ents) and bool(nltk_ents))
        only_spacy += int(bool(spacy_ents) and not nltk_ents)
        only_nltk += int(bool(nltk_ents) and not spacy_ents)
        union = spacy_ents | nltk_ents
        agree += int(bool(union) and len(spacy_ents & nltk_ents) / len(union) >= 0.5)
    return pd.Series(
        {
            "sentences": total,
            "both find entities": both / total,
            "only spaCy": only_spacy / total,
            "only NLTK": only_nltk / total,
            "entity-set Jaccard ≥ .5": agree / total,
            "agree | both find": agree / both if both else 0.0,
        }
    )


def error_by_bucket(test_df: pd.DataFrame, run: Any) -> pd.DataFrame:
    """Compute mean signed error (pred - gold) per gold-score bucket across test datasets."""
    rows: list[dict[str, Any]] = []
    for dataset in TEST_DATASETS:
        sub = test_df[test_df.dataset == dataset]
        errs = run.predictions[dataset] - sub.score.to_numpy()
        buckets = pd.cut(sub.score, [-0.01, 1, 2, 3, 4, 5], labels=["0-1", "1-2", "2-3", "3-4", "4-5"])
        for bucket, vals in pd.Series(errs, index=sub.index).groupby(buckets, observed=False):
            rows.append({"dataset": SHORT_NAMES[dataset], "bucket": bucket, "mean_error": vals.mean(), "n": len(vals)})
    return pd.DataFrame(rows).pivot(index="bucket", columns="dataset", values="mean_error")


def official_comparison(scored: pd.DataFrame, ours: Mapping[str, Mapping[str, float]]) -> pd.DataFrame:
    """Rank each of our systems among the official runs on ALL, ALLnorm, Mean and every test dataset."""
    rows: list[dict[str, Any]] = []
    for metric in ("ALL", "ALLnorm", "Mean", *TEST_DATASETS):
        best = scored.loc[scored[metric].idxmax()]
        row: dict[str, Any] = {"metric": SHORT_NAMES.get(metric, metric), "best official": best[metric], "best run": best.run}
        for name, scores in ours.items():
            row[name] = scores[metric]
            row[f"{name} rank"] = int((scored[metric] > scores[metric]).sum()) + 1
        rows.append(row)
    return pd.DataFrame(rows).set_index("metric")


# --------------------------------------------------------------------------- exports


def write_slide_macros(values: Mapping[str, float | str], path: Path | None = None) -> Path:
    """Write LaTeX \\newcommand definitions so Beamer slides reflect the latest run metrics."""
    out_path = Path(path or PROJECT_ROOT / "slides" / "results.tex")
    lines = ["% Auto-generated by src.analysis -- do not edit by hand."]
    for key, val in values.items():
        macro_name = re.sub(r"[^A-Za-z]", "", key)
        formatted = f"{val:.4f}" if isinstance(val, (float, np.floating)) else str(val)
        lines.append(f"\\newcommand{{\\{macro_name}}}{{{formatted}}}")
    out_path.write_text("\n".join(lines) + "\n")
    return out_path


def latex_escape(text: str) -> str:
    """Escape LaTeX special characters in arbitrary sentence text."""
    return "".join(_LATEX_ESCAPES.get(ch, ch) for ch in text)


def write_error_slide(
    errs: pd.DataFrame, path: Path | None = None, per_dataset: int = 1, max_chars: int = 95
) -> Path:
    """Generate the Beamer error-analysis frame showing top error examples per test set."""
    out_path = Path(path or PROJECT_ROOT / "slides" / "errors.tex")

    def _clip(text: str) -> str:
        """Truncate and LaTeX-escape text to fit within max_chars."""
        if len(text) <= max_chars:
            return latex_escape(text)
        return latex_escape(text[: max_chars - 1].rstrip()) + r"\ldots{}"

    rows: list[str] = []
    for dataset, group in errs.groupby("dataset", sort=False):
        for row in group.head(per_dataset).itertuples():
            rows.append(
                f"\\textbf{{{dataset}}} & {row.gold:.1f} & {row.pred:.1f} & "
                f"\\parbox[t]{{0.70\\textwidth}}{{\\footnotesize {_clip(row.s1)}\\\\ \\color{{ink2}}{_clip(row.s2)}}}\\\\[0.35em]"
            )
    body = "\n".join(rows)
    tex = (
        "% Auto-generated by src.analysis.write_error_slide\n"
        "\\begin{frame}{Error analysis: largest error per test set}\n\\small\n"
        "\\begin{tabular}{@{}l c c l@{}}\n\\toprule\nset & gold & pred & pair \\\\\n\\midrule\n"
        f"{body}\n\\bottomrule\n\\end{{tabular}}\n\\vspace{{0.3em}}\n\n"
        "\\footnotesize Patterns: regression to the mean; shared attribution frame with different content (MSRpar); "
        "same meaning in different words (MSRvid, OnWN); unnormalised formats (times, codes); disfluent MT that "
        "shares many words but is rated low.\n\\end{frame}\n"
    )
    out_path.write_text(tex)
    return out_path


def save_results(name: str, obj: Any) -> Path | None:
    """Persist a DataFrame as CSV or a general object as JSON inside results/."""
    if not RESULTS_DIR.parent.exists():
        return None
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if isinstance(obj, pd.DataFrame):
        out_path = RESULTS_DIR / f"{name}.csv"
        obj.to_csv(out_path, index=True)
    else:
        out_path = RESULTS_DIR / f"{name}.json"
        out_path.write_text(json.dumps(obj, indent=2, default=float))
    return out_path
