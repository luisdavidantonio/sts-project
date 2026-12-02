import ast

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")

from src import features_semantic
from src.analysis import group_permutation_importance, ner_agreement, plot_error_causes
from src.build_notebook import MODULE_ORDER, module_source
from src.features_lexical import (
    chrf,
    greedy_string_tiling,
    longest_common_substring,
    merge_compounds,
    set_sims,
    soft_cardinality,
)
from src.features_semantic import extract_semantic_features, fit_semantic_resources
from src.features_syntactic import extract_syntactic_features
from src.models import _exact_mask, postprocess
from src.preprocessing import ParsedSentence, fit_train_idf, normalize_text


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
    assert set_sims({1, 2}, {1, 2}) == (1.0, 1.0, 1.0, 1.0, 1.0)
    jac, dice, ovl, cmin, cmax = set_sims({1, 2, 3, 4}, {1, 2})
    assert (jac, dice, ovl, cmin, cmax) == pytest.approx((0.5, 2 / 3, 1.0, 0.5, 1.0))
    assert set_sims(set(), {1}) == (0.0,) * 5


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


def test_analysis_edge_cases_and_exact_mask():
    empty_df = pd.DataFrame(columns=["dataset", "score", "lex_exact_match"])
    assert group_permutation_importance({}, empty_df, [], {}).empty
    assert ner_agreement({}, [], lambda _: frozenset())["sentences"] == 0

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
