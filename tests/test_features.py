import ast

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")

from threadpoolctl import threadpool_info

from src import features_semantic
from src.analysis import group_permutation_importance, ner_agreement, plot_error_causes
from src.build_notebook import MODULE_ORDER, module_source
from src.features_lexical import (
    LEXICAL_TRAIN_FITTED_COLS,
    chrf,
    extract_lexical_features,
    extract_lexical_train_fitted,
    fit_lexical_resources,
    greedy_string_tiling,
    longest_common_substring,
    merge_compounds,
    set_sims,
    soft_cardinality,
)
from src.features_semantic import (
    LSA_TRAIN_FITTED_COLS,
    SEMANTIC_TRAIN_FITTED_COLS,
    extract_semantic_features,
    extract_semantic_train_fitted,
    fit_semantic_resources,
)
from src.features_syntactic import (
    SYNTACTIC_TRAIN_FITTED_COLS,
    extract_syntactic_features,
    extract_syntactic_train_fitted,
)
from src.models import (
    StackedEnsemble,
    _exact_mask,
    _within_domain_train_r,
    build_cv_fold_overrides,
    cross_validate,
    plain_measures,
    postprocess,
)
from src.preprocessing import ParsedSentence, corpus_stats_from_parses, fit_train_idf, normalize_text


def _dummy_parse(word: str = "dog", pos: str = "NOUN") -> ParsedSentence:
    return ParsedSentence(
        raw=word,
        normalized=word,
        tokens=[word],
        lower=[word],
        lemmas=[word],
        pos=[pos],
        tags=["NN"],
        deps=["ROOT"],
        heads=[0],
        is_stop=[False],
        is_punct=[False],
        like_num=[False],
    )


def test_normalize_text():
    assert normalize_text("He didn't pay US$1,000") == "He did not pay $1000"
    assert normalize_text("It cost $US1234.") == "It cost $1234."
    assert normalize_text("anti-war t-shirts/hats") == "anti war t shirts hats"
    assert normalize_text("  a   b ") == "a b"


def test_set_sims():
    assert set_sims({1, 2}, {1, 2}) == (1.0, 1.0, 1.0, 1.0)
    jac, dice, ovl, cmin = set_sims({1, 2, 3, 4}, {1, 2})
    assert (jac, dice, ovl, cmin) == pytest.approx((0.5, 2 / 3, 1.0, 0.5))
    assert set_sims(set(), {1}) == (0.0,) * 4


def test_string_measures():
    assert longest_common_substring("abcdef", "zcdez") == 3
    assert greedy_string_tiling("a b c d".split(), "a b c d".split()) == 1.0
    assert greedy_string_tiling("a b c d".split(), "x y".split()) == 0.0
    assert chrf("the cat sat", "the cat sat") == pytest.approx(1.0)
    assert merge_compounds(["every", "one", "came"], ["everyone", "came"])[0] == ["everyone", "came"]


def test_soft_cardinality_identity():
    stats = fit_train_idf([["a", "man", "plays"], ["a", "dog", "runs"]])
    jac, dice, _ = soft_cardinality(["a", "man", "plays"], ["a", "man", "plays"], stats)[:3]
    assert jac == pytest.approx(1.0) and dice == pytest.approx(1.0)


def test_idf_is_train_only():
    stats = fit_train_idf([["a", "b"], ["a", "c"]])
    assert stats.n_docs == 2
    assert stats.idf("a") < stats.idf("b") < stats.idf("never-seen")


def test_empty_parsed_sentence_syntactic():
    empty = ParsedSentence("", "", [], [], [], [], [], [], [], [], [], [])
    stats = fit_train_idf([["dog"], ["cat"]])
    df = extract_syntactic_features([(empty, empty), (empty, _dummy_parse())], stats)
    assert df.shape[0] == 2
    assert df.isna().sum().sum() == 0


def test_semantic_resources_preserves_ic():
    parses = [_dummy_parse("dog"), _dummy_parse("cat")]
    stats = fit_train_idf([["dog"], ["cat"]])
    res = fit_semantic_resources(parses, stats, n_components=2)
    assert res.wordnet_ic is not None
    features_semantic._IC = None
    df = extract_semantic_features([(parses[0], parses[1])], res)
    assert df["sem_mihalcea_lin"].iloc[0] > 0.0


def test_antonym_conflicts_symmetry():
    s1 = ParsedSentence(
        "good good man",
        "good good man",
        ["good", "good", "man"],
        ["good", "good", "man"],
        ["good", "good", "man"],
        ["ADJ", "ADJ", "NOUN"],
        ["JJ", "JJ", "NN"],
        ["amod", "amod", "ROOT"],
        [2, 2, 2],
        [False, False, False],
        [False, False, False],
        [False, False, False],
    )
    s2 = ParsedSentence(
        "bad man",
        "bad man",
        ["bad", "man"],
        ["bad", "man"],
        ["bad", "man"],
        ["ADJ", "NOUN"],
        ["JJ", "NN"],
        ["amod", "ROOT"],
        [1, 1],
        [False, False],
        [False, False],
        [False, False],
    )
    stats = fit_train_idf([["good", "man"], ["bad", "man"]])
    res = fit_semantic_resources([s1, s2], stats, n_components=2)
    df_ab = extract_semantic_features([(s1, s2)], res)
    df_ba = extract_semantic_features([(s2, s1)], res)
    assert df_ab["sem_antonym_conflicts"].iloc[0] == df_ba["sem_antonym_conflicts"].iloc[0] == 1.0


def test_no_cmax_duplicate_columns():
    p1 = _dummy_parse("dog")
    p2 = _dummy_parse("cat")
    stats = corpus_stats_from_parses([p1, p2])
    lex_df = extract_lexical_features([(p1, p2)], fit_lexical_resources([p1, p2], stats))
    syn_df = extract_syntactic_features([(p1, p2)], stats["lemma"])
    all_cols = list(lex_df.columns) + list(syn_df.columns)
    assert not any(col.endswith("_cmax") for col in all_cols)
    assert len(all_cols) == len(set(all_cols))


def test_within_domain_train_r_avoids_simpson_paradox():
    # Positive within every domain, yet negative when pooled across domains.
    df = pd.DataFrame(
        {
            "dataset": ["MSRpar"] * 3 + ["MSRvid"] * 3 + ["SMTeuroparl"] * 3,
            "feat": [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.1, 0.2, 0.3],
            "score": [2.8, 3.0, 3.2, 1.0, 1.5, 2.0, 4.2, 4.4, 4.6],
        }
    )
    assert np.corrcoef(df["feat"], df["score"])[0, 1] < 0.0
    assert _within_domain_train_r(df, "feat") > 0.99


def test_analysis_edge_cases_and_exact_mask():
    empty_df = pd.DataFrame(columns=["dataset", "score", "lex_exact_match"])
    assert group_permutation_importance({}, empty_df, [], {}).empty
    empty_ner = ner_agreement({}, [], lambda _: frozenset())
    assert empty_ner["sentences"] == 0 and empty_ner["agree | both find"] == 0.0

    counts = pd.DataFrame({"OnWN": [3, 1], "MSRpar": [2, 0]}, index=["cause_a", "cause_b"])
    fig = plot_error_causes(counts, 10)
    assert fig is not None

    df_mask = pd.DataFrame({"lex_exact_match": [1.0, 0.0]})
    assert _exact_mask(df_mask, False) is None
    assert np.array_equal(postprocess(np.array([2.0, 2.0]), _exact_mask(df_mask, False)), np.array([2.0, 2.0]))
    assert np.array_equal(postprocess(np.array([2.0, 2.0]), _exact_mask(df_mask, True)), np.array([5.0, 2.0]))


@pytest.mark.parametrize("name", MODULE_ORDER)
def test_notebook_module_sources_are_standalone(name):
    tree = ast.parse(module_source(name))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert not (node.module or "").startswith("src")
            assert node.module != "__future__"


def test_cross_validate_restores_threadpool_limits():
    rng = np.random.default_rng(0)
    n = 30
    df = pd.DataFrame(
        {
            "dataset": ["MSRpar"] * 10 + ["MSRvid"] * 10 + ["SMTeuroparl"] * 10,
            "s1": [f"a{i}" for i in range(n)],
            "s2": [f"b{i}" for i in range(n)],
            "score": rng.uniform(0.0, 5.0, size=n),
            "lex_a": rng.normal(size=n),
            "lex_b": rng.normal(size=n),
        }
    )
    before = [entry["num_threads"] for entry in threadpool_info()]
    metrics = cross_validate(df, ["lex_a", "lex_b"], "ridge", scheme="kfold", n_splits=5, n_jobs=2)
    after = [entry["num_threads"] for entry in threadpool_info()]
    assert "kfold_ALL" in metrics
    assert after == before


def test_stacked_ensemble_consistent_tune_splits(monkeypatch):
    import src.models as models_mod

    seen_splits: list[int] = []
    real_tune = models_mod.tune_svr

    def _spy_tune(x, y, n_splits=5, n_jobs=-1):
        seen_splits.append(n_splits)
        return models_mod.make_regressor("ridge").fit(x, y)

    monkeypatch.setattr(models_mod, "tune_svr", _spy_tune)
    rng = np.random.default_rng(1)
    x = rng.normal(size=(30, 3))
    y = x[:, 0] + rng.normal(scale=0.1, size=30)
    est = StackedEnsemble(base=("ridge", "svr"), n_splits=3, tune=True, tune_splits=3).fit(x, y)
    assert len(seen_splits) == 4  # 3 OOF folds + 1 final fit
    assert set(seen_splits) == {3}
    assert est.predict(x[:2]).shape == (2,)
    assert real_tune is not None


def test_plain_measures_orients_within_domain_ranks_by_oriented_pooled():
    train_df = pd.DataFrame(
        {
            "dataset": ["MSRpar"] * 3 + ["MSRvid"] * 3 + ["SMTeuroparl"] * 3,
            "score": [2.8, 3.0, 3.2, 1.0, 1.5, 2.0, 4.2, 4.4, 4.6],
            # Positive within domains, negative pooled (Simpson's paradox).
            "lex_simpson": [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.1, 0.2, 0.3],
            # Higher within-domain r, lower pooled r.
            "lex_within_top": [0.50, 0.60, 0.70, 0.40, 0.55, 0.70, 0.65, 0.75, 0.85],
            # Slightly lower within-domain r, highest pooled r.
            "lex_pooled_top": [0.55, 0.54, 0.65, 0.10, 0.20, 0.30, 0.85, 0.86, 0.95],
        }
    )
    extra = pd.DataFrame(
        {
            "dataset": ["surprise.OnWN"] * 2 + ["surprise.SMTnews"] * 2,
            "score": [1.0, 4.0, 2.0, 4.5],
            "lex_simpson": [0.2, 0.8, 0.3, 0.7],
            "lex_within_top": [0.2, 0.8, 0.3, 0.7],
            "lex_pooled_top": [0.2, 0.8, 0.3, 0.7],
        }
    )
    test_df = pd.concat([train_df, extra], ignore_index=True)
    res = plain_measures(train_df, test_df, ["lex_simpson", "lex_within_top", "lex_pooled_top"])
    by_feat = res.set_index("feature")
    assert by_feat.loc["lex_simpson", "sign"] == 1.0
    assert by_feat.loc["lex_simpson", "oriented_train_r"] < 0.0
    assert res.iloc[0]["feature"] == "lex_pooled_top"
    assert res.iloc[-1]["feature"] == "lex_simpson"


def test_train_fitted_extractors_match_full_extractors():
    s1 = ParsedSentence(
        "good dog runs",
        "good dog runs",
        ["good", "dog", "runs"],
        ["good", "dog", "runs"],
        ["good", "dog", "run"],
        ["ADJ", "NOUN", "VERB"],
        ["JJ", "NN", "VBZ"],
        ["amod", "nsubj", "ROOT"],
        [1, 2, 2],
        [False, False, False],
        [False, False, False],
        [False, False, False],
    )
    s2 = ParsedSentence(
        "nice cat walks",
        "nice cat walks",
        ["nice", "cat", "walks"],
        ["nice", "cat", "walks"],
        ["nice", "cat", "walk"],
        ["ADJ", "NOUN", "VERB"],
        ["JJ", "NN", "VBZ"],
        ["amod", "nsubj", "ROOT"],
        [1, 2, 2],
        [False, False, False],
        [False, False, False],
        [False, False, False],
    )
    s3 = ParsedSentence(
        "good cat runs",
        "good cat runs",
        ["good", "cat", "runs"],
        ["good", "cat", "runs"],
        ["good", "cat", "run"],
        ["ADJ", "NOUN", "VERB"],
        ["JJ", "NN", "VBZ"],
        ["amod", "nsubj", "ROOT"],
        [1, 2, 2],
        [False, False, False],
        [False, False, False],
        [False, False, False],
    )
    train_parses = [s1, s2, s3]
    pairs = [(s1, s2), (s1, s3), (s2, s3)]
    stats = corpus_stats_from_parses(train_parses)

    lex_res = fit_lexical_resources(train_parses, stats)
    lex_full = extract_lexical_features(pairs, lex_res)
    lex_fit = extract_lexical_train_fitted(pairs, lex_res)
    for col in LEXICAL_TRAIN_FITTED_COLS:
        assert lex_fit[col].to_numpy() == pytest.approx(lex_full[col].to_numpy())

    syn_full = extract_syntactic_features(pairs, stats["lemma"])
    syn_fit = extract_syntactic_train_fitted(pairs, stats["lemma"])
    for col in SYNTACTIC_TRAIN_FITTED_COLS:
        assert syn_fit[col].to_numpy() == pytest.approx(syn_full[col].to_numpy())

    sem_res = fit_semantic_resources(train_parses, stats["lemma"], n_components=2)
    sem_full = extract_semantic_features(pairs, sem_res)
    sem_fit = extract_semantic_train_fitted(pairs, sem_res, include_semantic=True, include_lsa=True)
    for col in SEMANTIC_TRAIN_FITTED_COLS + LSA_TRAIN_FITTED_COLS:
        assert sem_fit[col].to_numpy() == pytest.approx(sem_full[col].to_numpy())

    parses_map = {s.raw: s for s in train_parses}
    train_df = pd.DataFrame(
        {
            "dataset": ["MSRpar", "MSRvid", "SMTeuroparl"],
            "s1": [s1.raw, s1.raw, s2.raw],
            "s2": [s2.raw, s3.raw, s3.raw],
            "score": [2.0, 4.0, 3.0],
        }
    )
    splits = [(np.array([0, 1]), np.array([2]))]
    overrides = build_cv_fold_overrides(train_df, splits, parses_map)
    tr_ov, va_ov = overrides[0]
    expected_cols = set(
        LEXICAL_TRAIN_FITTED_COLS + SYNTACTIC_TRAIN_FITTED_COLS + SEMANTIC_TRAIN_FITTED_COLS + LSA_TRAIN_FITTED_COLS
    )
    assert set(tr_ov.columns) == expected_cols
    assert set(va_ov.columns) == expected_cols
    assert len(tr_ov) == 2 and len(va_ov) == 1


def test_fast_wordnet_ic_matches_nltk():
    parses = [_dummy_parse("dog"), _dummy_parse("cat"), _dummy_parse("vehicle")]
    ic_table = features_semantic.fit_wordnet_ic(parses)
    ic_max = features_semantic._compute_ic_max(ic_table)
    ic_cache: dict[tuple[str, str, str], tuple[float, float]] = {}

    for lem_a, lem_b, pos in [("dog", "cat", "n"), ("car", "vehicle", "n"), ("run", "walk", "v")]:
        lo, hi = (lem_a, lem_b) if lem_a <= lem_b else (lem_b, lem_a)
        got_lin, got_res = features_semantic._word_sims_ic_ordered(lo, hi, pos, ic_table, ic_max, ic_cache)
        syns_a = features_semantic._synsets(lo, pos)
        syns_b = features_semantic._synsets(hi, pos)
        exp_lin = max(min(1.0, sa.lin_similarity(sb, ic_table) or 0.0) for sa in syns_a for sb in syns_b)
        exp_res = max(
            min(1.0, (sa.res_similarity(sb, ic_table) or 0.0) / ic_max[pos]) for sa in syns_a for sb in syns_b
        )
        assert got_lin == pytest.approx(exp_lin, abs=1e-12)
        assert got_res == pytest.approx(exp_res, abs=1e-12)
