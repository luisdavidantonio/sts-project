import contextlib
import threading

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")

from src import features_semantic, models
from src.analysis import group_permutation_importance, ner_agreement, plot_error_causes
from src.features_lexical import (
    chrf,
    extract_lexical_features,
    fit_lexical_resources,
    greedy_string_tiling,
    longest_common_substring,
    merge_compounds,
    set_sims,
    soft_cardinality,
)
from src.features_semantic import extract_semantic_features, fit_semantic_resources
from src.features_syntactic import extract_syntactic_features
from src.models import _exact_mask, _oriented_pooled_r, _within_domain_train_r, postprocess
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



def test_oriented_pooled_r_ranks_simpson_inverted_measure_low():
    df = pd.DataFrame(
        {
            "dataset": ["MSRpar"] * 3 + ["MSRvid"] * 3 + ["SMTeuroparl"] * 3,
            "feat": [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.1, 0.2, 0.3],
            "score": [2.8, 3.0, 3.2, 1.0, 1.5, 2.0, 4.2, 4.4, 4.6],
        }
    )
    assert _oriented_pooled_r(df, "feat") < 0.0


def test_lesk_keeps_adjective_satellites():
    senses = features_semantic._cached_lesk_senses(("a", "red", "car"), (("red", "a"),))
    assert senses[0] is not None and senses[0].pos() == "s"


def test_cross_validate_sets_thread_limits_once_outside_workers(monkeypatch):
    # threadpool_limits is process-global; entering it from concurrent worker threads can restore stale limits.
    entered_from: list[int] = []

    @contextlib.contextmanager
    def fake_limits(*_args, **_kwargs):
        entered_from.append(threading.get_ident())
        yield

    monkeypatch.setattr(models, "threadpool_limits", fake_limits)
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "dataset": np.repeat(["MSRpar", "MSRvid", "SMTeuroparl"], 20),
            "feat": rng.random(60),
            "score": rng.random(60) * 5,
        }
    )
    models.cross_validate(df, ["feat"], "ridge", "kfold", n_splits=5, n_jobs=4)
    assert entered_from == [threading.get_ident()]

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

