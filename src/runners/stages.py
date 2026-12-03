"""Experiment stages ported from the former notebook; each reads/writes RunContext and declares its dependencies."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline

from src.analysis import (
    _tok,
    ablation_pivot,
    eda_summary,
    entity_coverage,
    error_by_bucket,
    error_causes,
    error_table,
    group_permutation_importance,
    ner_agreement,
    official_comparison,
    plot_ablation_heatmap,
    plot_calibration,
    plot_cv_vs_test,
    plot_error_causes,
    plot_importance,
    plot_leaderboard,
    plot_length_shift,
    plot_nnls_weights,
    plot_protocol_comparison,
    plot_score_distributions,
    set_style,
    write_error_slide,
    write_slide_macros,
)
from src.config import DOMAIN_PROTOCOL, RESULTS_DIR, SHORT_NAMES, TEST_DATASETS, TRAIN_DATASETS, feature_group
from src.data import load_official_submissions, load_official_table, load_trial, official_run_key
from src.evaluation import fisher_z_ci, paired_bootstrap_all, pearson_r, score_official_runs, steiger_dependent_r_test
from src.features_lexical import extract_lexical_features, fit_lexical_resources
from src.features_semantic import extract_semantic_features, fit_semantic_resources, nltk_entities
from src.features_syntactic import extract_syntactic_features
from src.models import (
    FULL_GROUPS,
    TestRun,
    ablation_increments,
    ablation_study,
    average_measures,
    constant_domain_mean_baseline,
    feature_columns,
    fit_domain_models,
    model_selection_cv,
    plain_measures,
    representation_matrices,
    run_matrix,
    run_router,
    run_specialized,
    run_unified,
    runs_frame,
    select_final_system,
    view_ablation,
)
from src.preprocessing import build_or_load_parse_cache
from src.runners.context import RunContext, show

BASELINE_RUN = "00-baseline/task6-tokencos"
UKP_RUN = "baer/task6-UKP-run2_plus_postprocessing_smt_twsi"
TAKELAB_RUN = "jan_snajder/task6-takelab-syntax"
TENTH_RUN = "yeh/task6-SRIUBC-SYSTEM2"
S3_MODELS: tuple[str, ...] = ("ridge", "loglin", "svr", "gbdt", "stack")
INCREMENT_COLUMNS: tuple[str, ...] = ("S3 SVR · unified", "S3 SVR · specialized")
EXAMPLE_FEATURES: tuple[str, ...] = (
    "lex_word1_dice",
    "lex_softcard_dice",
    "lex_tfidf_char_cos",
    "syn_delex_pos1_mjac",
    "syn_dep_root_lemma_match",
    "sem_mihalcea_wup",
    "sem_glao",
    "sem_hypernym_overlap",
)


def _metric_macros(prefix: str, run: TestRun) -> dict[str, float]:
    base = {f"{prefix}{k}": run.scores[k] for k in ("ALL", "ALLnorm", "Mean")}
    return base | {f"{prefix}{SHORT_NAMES[d]}": run.scores[d] for d in TEST_DATASETS}


def run_verify(ctx: RunContext) -> None:
    """Re-score all official runs and check them against Table 1 of the task paper."""
    official = load_official_submissions()
    scored = score_official_runs(ctx.gold, official)
    paper = load_official_table()
    paper["key"] = paper.run.map(official_run_key)
    matched = paper.merge(scored.assign(key=scored.run.map(official_run_key)), on="key", suffixes=("_paper", "_ours"))
    max_diffs = {
        col: round(float((matched[f"{col}_paper"] - matched[f"{col}_ours"]).abs().max()), 5)
        for col in ["ALL", "ALLnorm", "Mean", *TEST_DATASETS]
    }
    print(f"{len(matched)} official runs matched; max |paper - ours| per column: {max_diffs}")
    refs = [BASELINE_RUN, TENTH_RUN, TAKELAB_RUN, UKP_RUN]
    show("reference runs", scored.set_index("run").loc[refs, ["ALL_rank", "ALL", "ALLnorm", "Mean", *TEST_DATASETS]])
    ctx.state.update(official=official, scored=scored)


def run_eda(ctx: RunContext) -> None:
    """Score/length distributions and the train→test length-shift test."""
    meta = ctx.meta
    set_style()
    eda = eda_summary(meta)
    show("EDA summary", eda)
    ctx.save_figure(plot_score_distributions(meta), "eda_scores")
    ctx.save_figure(plot_length_shift(meta), "eda_lengths")

    for domain in TRAIN_DATASETS:
        tr = meta[(meta.split == "train") & (meta.dataset == domain)]
        te = meta[(meta.split == "test-gold") & (meta.dataset == domain)]
        tr_lens = np.array([len(_tok(s)) for s in pd.concat([tr.s1, tr.s2])])
        te_lens = np.array([len(_tok(s)) for s in pd.concat([te.s1, te.s2])])
        p_val = mannwhitneyu(tr_lens, te_lens).pvalue
        print(f"{domain:12s} median tokens train={np.median(tr_lens):.0f} test={np.median(te_lens):.0f}  Mann-Whitney p={p_val:.2g}")
    ctx.save_table("eda", eda)


def run_example(ctx: RunContext) -> None:
    """Statement slide 3: train-fitted features for the trial pairs (one per score 5..0), incl. bird/birdie."""
    trial = load_trial()
    trial_parses = build_or_load_parse_cache(trial.sentences1 + trial.sentences2)
    pairs = [(trial_parses[a], trial_parses[b]) for a, b in zip(trial.sentences1, trial.sentences2)]
    feats = pd.concat(
        [
            extract_lexical_features(pairs, fit_lexical_resources(ctx.train_parses, ctx.corpus_stats)),
            extract_syntactic_features(pairs, ctx.corpus_stats["lemma"]),
            extract_semantic_features(pairs, fit_semantic_resources(ctx.train_parses, ctx.corpus_stats["lemma"])),
        ],
        axis=1,
    )
    # trial/00-readme.txt gives these pairs as the examples for scores 5..0; STS.gs.txt lists them reversed.
    example = feats[list(EXAMPLE_FEATURES)].assign(gold=[5.0, 4.0, 3.0, 2.0, 1.0, 0.0][: len(pairs)])
    example.index = pd.Index([f"{a} || {b}" for a, b in zip(trial.sentences1, trial.sentences2)], name="pair")
    show("trial pairs: surface overlap vs WordNet similarity", example.round(3))
    ctx.save_table("trial_example", example)


def run_ner(ctx: RunContext) -> None:
    """Test-set entity coverage and spaCy vs NLTK ne_chunk agreement."""
    show("named-entity coverage of the test sets (spaCy)", entity_coverage(ctx.meta, ctx.parses).round(3))
    test_meta = ctx.meta[ctx.meta.split == "test-gold"]
    ner_agree = ner_agreement(ctx.parses, pd.concat([test_meta.s1, test_meta.s2]).tolist(), nltk_entities)
    show("spaCy NER vs NLTK ne_chunk over unique test sentences", ner_agree.round(3))
    ctx.macros |= {
        "nerBoth": ner_agree["both find entities"],
        "nerOnlySpacy": ner_agree["only spaCy"],
        "nerOnlyNltk": ner_agree["only NLTK"],
        "nerAgree": ner_agree["entity-set Jaccard ≥ .5"],
        "nerAgreeCond": ner_agree["agree | both find"],
    }


def run_s1s2(ctx: RunContext) -> None:
    """S1 plain measures (incl. the WSD comparison) and S2 unweighted/NNLS averages."""
    train_df, test_df = ctx.train_df, ctx.test_df
    print("feature groups:", {g: len(feature_columns(ctx.table, [g])) for g in (*FULL_GROUPS, "lsa")})
    plain = plain_measures(train_df, test_df, feature_columns(ctx.table))
    best_per_group = plain.groupby("group", sort=False).head(1).set_index("group")
    show("S1 best measure per group", best_per_group[["feature", "train_within_r", "train_r", "ALL", "Mean", *TEST_DATASETS]])
    show("S1 top 10", plain.head(10)[["feature", "group", "train_within_r", "train_r", "ALL", "Mean"]])
    wsd = plain.set_index("feature").loc[
        ["sem_mihalcea_path", "sem_lesk_path", "sem_lesk_jac", "sem_synonym_overlap"],
        ["train_within_r", "ALL", "Mean", *TEST_DATASETS],
    ]
    show("WSD: matched Lesk single-sense vs max-over-synsets path similarity", wsd)

    avg_runs = [average_measures(train_df, test_df, ctx.cols, top_k=10, weighted=w) for w in (False, True)]
    show("S2 averages", runs_frame(avg_runs).set_index("system"))
    nnls_weights = avg_runs[1].models["weights"]
    print(f"NNLS keeps {len(nnls_weights)} of {len(ctx.cols)} measures; weight share per group:",
          nnls_weights.groupby(feature_group).sum().round(3).to_dict())
    ctx.save_figure(plot_nnls_weights(nnls_weights), "nnls_weights")

    ctx.save_table("plain_measures", plain)
    ctx.save_table("nnls_weights", nnls_weights.to_frame("weight"))
    ctx.state.update(plain=plain, avg_runs=avg_runs)
    ctx.macros |= {
        "plainBest": plain.iloc[0].ALL,
        "plainBestName": plain.iloc[0].feature.replace("_", "\\_"),
        "avgUnw": avg_runs[0].scores["ALL"],
        "avgW": avg_runs[1].scores["ALL"],
        "nnlsK": len(nnls_weights),
        "leskALL": wsd.loc["sem_lesk_path", "ALL"],
        "maxsynALL": wsd.loc["sem_mihalcea_path", "ALL"],
    }


def run_s3(ctx: RunContext) -> None:
    """S3: train-CV model selection, unified/specialized test runs, final system and its predictions."""
    train_df, test_df, cols = ctx.train_df, ctx.test_df, ctx.cols
    print(f"main feature set: {len(cols)} features")
    cv = model_selection_cv(train_df, cols)
    final_model, final_protocol = select_final_system(cv)
    show("train CV model selection", cv.set_index("model"))
    print(f"selected on train CV: model={final_model!r}, protocol={final_protocol!r}")

    test_runs: list[TestRun] = []
    domain_models = {}
    for name in S3_MODELS:
        domain_models[name] = fit_domain_models(train_df, cols, name)
        test_runs.append(run_unified(train_df, test_df, cols, name, est=domain_models[name][None]))
        test_runs.append(run_specialized(train_df, test_df, cols, name, models=domain_models[name]))
    results = runs_frame(test_runs).set_index("system")
    show("S3 test runs", results)

    final_run = next(r for r in test_runs if r.name == f"{final_protocol}/{final_model}")
    uni_final = next(r for r in test_runs if r.name == f"unified/{final_model}")
    spec_final = next(r for r in test_runs if r.name == f"specialized/{final_model}")
    print(f"FINAL: {final_run.name}  " + "  ".join(f"{k}={final_run.scores[k]:.4f}" for k in ("ALL", "ALLnorm", "Mean")))
    if final_model == "stack":
        print("stack blend weights per domain model:", {
            str(dom): {b: round(w, 3) for b, w in est.weights_.items()} for dom, est in domain_models["stack"].items()
        })

    spec_test = pd.DataFrame(
        [{"model": r.name.split("/")[1], "test_ALL": r.scores["ALL"]} for r in test_runs if r.name.startswith("specialized")]
    )
    ctx.save_figure(plot_cv_vs_test(cv, spec_test), "cv_vs_test")
    ctx.save_table("cv_model_selection", cv.set_index("model"))
    ctx.save_table("test_results", results)
    if ctx.write:
        pred_dir = RESULTS_DIR / "predictions" / final_run.name.replace("/", "_")
        pred_dir.mkdir(parents=True, exist_ok=True)
        for domain in TEST_DATASETS:
            np.savetxt(pred_dir / f"STS.output.{domain}.txt", final_run.predictions[domain], fmt="%.4f")

    cv_final = cv.set_index("model").loc[final_model]
    ctx.state.update(
        cv=cv, final_model=final_model, test_runs=test_runs, domain_models=domain_models,
        final_run=final_run, uni_final=uni_final, spec_final=spec_final,
    )
    ctx.macros |= {"finalName": final_run.name.replace("_", "-"), "nFeat": len(cols)}
    ctx.macros |= _metric_macros("final", final_run) | _metric_macros("uni", uni_final)
    ctx.macros |= {
        "cvSpec": cv_final["kfold_specialized_ALL"],
        "cvUni": cv_final["kfold_ALL"],
        "cvLodo": cv_final["lodo_ALL"],
    }


def run_router_stage(ctx: RunContext) -> None:
    """Automatic text-based domain router (hard and soft) for the final model."""
    train_df, test_df, model = ctx.train_df, ctx.test_df, ctx.state["final_model"]
    router_runs, proba = [], None
    for soft in (False, True):
        run, proba = run_router(train_df, test_df, ctx.cols, model, models=ctx.state["domain_models"][model], soft=soft)
        router_runs.append(run)
    same_model = [r for r in ctx.state["test_runs"] if r.name.endswith("/" + model)]
    show("router vs fixed protocols", runs_frame(router_runs + same_model).set_index("system"))
    routed = pd.crosstab(
        test_df.dataset.map(SHORT_NAMES),
        np.where(proba.max(axis=1) >= 0.8, proba.idxmax(axis=1), "-> unified"),
        normalize="index",
    )
    show("where test pairs are routed (rows: true test set)", routed.round(3))

    router_pipe = make_pipeline(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2, sublinear_tf=True),
        LogisticRegression(C=4.0, max_iter=2000),
    )
    acc = float(cross_val_score(router_pipe, train_df.s1 + " ||| " + train_df.s2, train_df.dataset, cv=5).mean())
    print(f"router 5-fold domain accuracy on train: {acc:.3f}")

    ctx.save_table("router_results", runs_frame(router_runs).set_index("system"))
    ctx.state["router_runs"] = router_runs
    ctx.macros |= {"routerAcc": acc} | _metric_macros("hard", router_runs[0])


def run_s4(ctx: RunContext) -> None:
    """S4: regressors directly on |v1-v2| and v1*v2 of train-fitted sparse views."""
    x_tr, x_te = representation_matrices(ctx.table, ctx.parses, FULL_GROUPS)
    print(f"S4 design matrix: {x_tr.shape} ({x_tr.nnz / x_tr.shape[0]:.0f} non-zeros per pair)")
    s4_runs = [
        run_matrix(ctx.train_df, ctx.test_df, x_tr, x_te, name, proto, f"S4 {proto}/{name}")
        for name in ("ridge", "svr")
        for proto in ("unified", "specialized")
    ]
    show("S4 runs", runs_frame(s4_runs).set_index("system"))
    best_s4 = max(s4_runs, key=lambda run: run.scores["ALL"])
    bs = paired_bootstrap_all(ctx.gold, ctx.state["final_run"].predictions, best_s4.predictions)
    print(f"final S3 vs best S4 ({best_s4.name}): ΔALL={bs['delta']:+.4f} "
          f"95% CI [{bs['ci_low']:+.4f}, {bs['ci_high']:+.4f}], p={bs['p_value']:.3g}")

    ctx.save_table("s4_results", runs_frame(s4_runs).set_index("system"))
    ctx.state["best_s4"] = best_s4
    ctx.macros |= {
        "sfourALL": best_s4.scores["ALL"],
        "sfourMean": best_s4.scores["Mean"],
        "sfourName": best_s4.name.replace("_", "-"),
        "sfourDims": x_tr.shape[1],
    }


def run_ablation(ctx: RunContext) -> None:
    """Feature-dimension × strategy ablation, constant baseline, and words/stems/lemmas view ablation."""
    dummy = constant_domain_mean_baseline(ctx.train_df, ctx.test_df)
    print("constant domain-mean baseline: " + "  ".join(f"{k}={dummy.scores[k]:.4f}" for k in ("ALL", "ALLnorm", "Mean")))

    ablation, ablation_preds = ablation_study(ctx.table, ctx.parses)
    pv_all, pv_mean, pv_p = (ablation_pivot(ablation, m) for m in ("ALL", "Mean", "p_vs_best"))
    show("ablation ALL", pv_all)
    show("ablation Mean", pv_mean)
    show("ablation train CV", ablation.dropna(subset=["cv10_ALL"])[["features", "cv10_ALL", "lodo_ALL", "ALL"]].set_index("features"))
    best_by_strategy = ablation.loc[
        ablation.groupby("strategy").ALL.idxmax(), ["strategy", "features", "column", "ALL", "Mean", "p_vs_best"]
    ]
    show("best per strategy", best_by_strategy.set_index("strategy"))
    ctx.save_figure(plot_ablation_heatmap(pv_all, pv_p), "ablation_all")

    increments = ablation_increments(ablation_preds, ctx.gold, INCREMENT_COLUMNS)
    show("does each dimension add to the previous set? (paired bootstrap on test ALL)", increments)

    views = view_ablation(ctx.table, ctx.parses)
    show("view ablation (words / stems / lemmas)", views)

    for name, obj in (("ablation_long", ablation), ("ablation_all", pv_all), ("ablation_mean", pv_mean),
                      ("ablation_pvalues", pv_p), ("ablation_increments", increments), ("view_ablation", views)):
        ctx.save_table(name, obj)
    ctx.macros["dummyALL"] = dummy.scores["ALL"]
    for row in increments.to_dict("records"):
        if row["from"] in ("Lexical", "Lex + Syn", "Lex + Syn + Sem/NER"):
            key = "inc" + "".join(ch for ch in f"{row['to']} {row['column'].split(' · ')[1]}" if ch.isalpha())
            ctx.macros[f"{key}D"] = row["delta"]
            ctx.macros[f"{key}P"] = row["p_value"]
    for feat_set in pv_all.index:
        key = "".join(ch for ch in feat_set if ch.isalpha())
        ctx.macros[f"abl{key}Uni"] = pv_all.loc[feat_set, "S3 SVR · unified"]
        ctx.macros[f"abl{key}Spec"] = pv_all.loc[feat_set, "S3 SVR · specialized"]
    for view in views.index:
        ctx.macros[f"view{view.capitalize()}Plain"] = views.loc[view, "S1 plain (best)"]
        ctx.macros[f"view{view.capitalize()}Spec"] = views.loc[view, "S3 SVR · specialized"]


def run_significance(ctx: RunContext) -> None:
    """Leaderboard rank, Steiger tests, Fisher CI and paired bootstrap against our and official runs."""
    scored, official, gold = ctx.state["scored"], ctx.state["official"], ctx.gold
    final_run, best_s4 = ctx.state["final_run"], ctx.state["best_s4"]
    test_runs = ctx.state["test_runs"]

    ours = {f"OURS {final_run.name} ({final_run.scores['ALL']:.4f})": final_run.scores["ALL"]}
    best_unified = max((r for r in test_runs if r.name.startswith("unified")), key=lambda r: r.scores["ALL"])
    ours[f"OURS {best_unified.name} ({best_unified.scores['ALL']:.4f})"] = best_unified.scores["ALL"]
    ctx.save_figure(plot_leaderboard(scored, ours), "leaderboard")

    rank = int((scored.ALL > final_run.scores["ALL"]).sum()) + 1
    print(f"final system would rank {rank} / {len(scored) + 1} on ALL")
    comparison = official_comparison(
        scored, {"final": final_run.scores, "unified": ctx.state["uni_final"].scores}
    )
    show("our rank among the official runs per metric and dataset", comparison)

    g_all = np.concatenate([gold[d] for d in TEST_DATASETS])
    ours_all = np.concatenate([final_run.predictions[d] for d in TEST_DATASETS])
    for ref in (UKP_RUN, TAKELAB_RUN, TENTH_RUN):
        other = np.concatenate([official[ref][d] for d in TEST_DATASETS])
        r_ours, r_ref, r_corr = pearson_r(g_all, ours_all), pearson_r(g_all, other), pearson_r(ours_all, other)
        p_val = steiger_dependent_r_test(r_ours, r_ref, r_corr, len(g_all))
        print(f"vs {ref:52s} r_ours={r_ours:.4f} r_ref={r_ref:.4f} corr={r_corr:.3f}  Steiger p={p_val:.2g}")
    lo, hi = fisher_z_ci(final_run.scores["ALL"], len(g_all))
    print(f"95% Fisher CI of our ALL: [{lo:.4f}, {hi:.4f}]")

    targets = [
        ("unified stack (ours)", ctx.state["uni_final"].predictions),
        ("best S4 (ours)", best_s4.predictions),
        ("NNLS average (ours)", ctx.state["avg_runs"][1].predictions),
        ("UKP-run2", official[UKP_RUN]),
        ("TakeLab-syntax", official[TAKELAB_RUN]),
        ("SRIUBC-2 (10th)", official[TENTH_RUN]),
    ]
    boot = pd.DataFrame(
        [{"final vs": label, **paired_bootstrap_all(gold, final_run.predictions, preds)} for label, preds in targets]
    ).set_index("final vs")
    show("paired bootstrap on ALL", boot)

    ctx.save_table("bootstrap_final", boot)
    ctx.save_table("official_comparison", comparison)
    ctx.macros |= {f"finalRank{metric}": comparison.loc[metric, "final rank"] for metric in comparison.index if metric != "ALL"}
    ctx.macros |= {
        "finalRank": rank,
        "nRuns": len(scored) + 1,
        "finalCIlow": lo,
        "finalCIhigh": hi,
        "bootUniP": boot.loc["unified stack (ours)", "p_value"],
        "bootSfourP": boot.loc["best S4 (ours)", "p_value"],
        "bootUKPd": boot.loc["UKP-run2", "delta"],
        "bootUKPp": boot.loc["UKP-run2", "p_value"],
    }


def run_calibration(ctx: RunContext) -> None:
    """Per-domain mean calibration of unified vs specialized final models, plus protocol comparison."""
    uni, spec = ctx.state["uni_final"], ctx.state["spec_final"]
    ctx.save_figure(plot_calibration(ctx.test_df, [uni, spec]), "calibration")
    means = pd.DataFrame(
        {
            "gold mean": {SHORT_NAMES[d]: ctx.gold[d].mean() for d in TEST_DATASETS},
            "unified mean": {SHORT_NAMES[d]: uni.predictions[d].mean() for d in TEST_DATASETS},
            "specialized mean": {SHORT_NAMES[d]: spec.predictions[d].mean() for d in TEST_DATASETS},
        }
    )
    show("per-domain prediction means", means)
    ctx.save_figure(plot_protocol_comparison([uni, spec, ctx.state["router_runs"][0]]), "protocols")


def run_errors(ctx: RunContext) -> None:
    """Group permutation importance, worst errors, error causes and diagnostic slices."""
    test_df, final_run = ctx.test_df, ctx.state["final_run"]
    imp = group_permutation_importance(
        ctx.state["domain_models"][ctx.state["final_model"]], test_df, ctx.cols, DOMAIN_PROTOCOL, n_repeats=3
    )
    show("group permutation importance", imp)
    ctx.save_figure(plot_importance(imp), "importance")

    show("mean signed error (pred - gold) by gold bucket", error_by_bucket(test_df, final_run).round(2))
    errs = error_table(test_df, final_run, k=4)
    show("worst errors", errs)
    k_worst = 50
    tagged, cause_counts = error_causes(test_df, final_run, k=k_worst)
    show(f"causes among {k_worst} worst errors", cause_counts)
    ctx.save_figure(plot_error_causes(cause_counts, k_worst), "error_causes")

    diag = test_df.copy()
    diag["err"] = np.concatenate([final_run.predictions[d] for d in TEST_DATASETS]) - diag["score"]
    rows = []
    for label, mask in (
        ("All test pairs", np.ones(len(diag), dtype=bool)),
        ("Negation mismatch", diag["syn_dep_neg_mismatch"] > 0),
        ("Number mismatch", (diag["lex_num_log"] > 0) & (diag["lex_num_overlap"] < 1)),
    ):
        sub = diag[mask]
        rows.append({"slice": label, "pairs": len(sub), "MAE": sub["err"].abs().mean(), "mean_bias": sub["err"].mean()})
    show("diagnostic slices", pd.DataFrame(rows).set_index("slice").round(3))
    for cause in ("negation mismatch", "number mismatch", "antonym conflict"):
        for row in tagged[tagged.causes.str.contains(cause)].head(2).itertuples():
            print(f"[{cause}] {row.dataset} gold={row.gold:.2f} pred={row.pred:.2f}\n   {row.s1}\n   {row.s2}")

    ctx.save_table("importance", imp)
    ctx.save_table("errors", errs)
    ctx.save_table("error_causes", cause_counts)
    if ctx.write:
        write_error_slide(errs)


def run_slides(ctx: RunContext) -> None:
    """Write slides/results.tex from the macros collected by every other stage."""
    if ctx.write:
        print("wrote", write_slide_macros(ctx.macros))
    else:
        show("slide macros (not written)", pd.Series(ctx.macros, dtype=object))


@dataclass(frozen=True)
class Stage:
    func: Callable[[RunContext], None]
    deps: tuple[str, ...] = ()


STAGES: dict[str, Stage] = {
    "verify": Stage(run_verify),
    "eda": Stage(run_eda),
    "example": Stage(run_example),
    "ner": Stage(run_ner),
    "s1s2": Stage(run_s1s2),
    "s3": Stage(run_s3),
    "router": Stage(run_router_stage, ("s3",)),
    "s4": Stage(run_s4, ("s3",)),
    "ablation": Stage(run_ablation),
    "significance": Stage(run_significance, ("verify", "s1s2", "s3", "s4")),
    "calibration": Stage(run_calibration, ("s3", "router")),
    "errors": Stage(run_errors, ("s3",)),
}
STAGES["slides"] = Stage(run_slides, tuple(STAGES))


def resolve(names: list[str]) -> list[str]:
    """Expand requested stages with their dependencies, in dependency order."""
    order: list[str] = []

    def visit(name: str) -> None:
        if name in order:
            return
        for dep in STAGES[name].deps:
            visit(dep)
        order.append(name)

    for name in names:
        visit(name)
    return order


def run_stages(names: list[str], ctx: RunContext | None = None) -> RunContext:
    """Run the requested stages (plus dependencies) and return the populated context."""
    ctx = ctx or RunContext()
    t_start = time.time()
    for name in resolve(names):
        print(f"\n######## {name}")
        t0 = time.time()
        STAGES[name].func(ctx)
        print(f"-- {name} finished in {time.time() - t0:.0f}s")
    print(f"\nall stages finished in {(time.time() - t_start) / 60:.1f} min")
    return ctx
