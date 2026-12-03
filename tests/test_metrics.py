import numpy as np
import pandas as pd
import pytest
from scipy.stats import pearsonr

from src.analysis import official_comparison
from src.config import TEST_DATASETS
from src.evaluation import pearson_r
from src.models import ablation_increments


def test_pearson_r_matches_scipy_pearsonr():
    # Statement slide 4 names scipy.stats.pearsonr as the evaluation measure.
    rng = np.random.default_rng(1)
    for _ in range(5):
        gold = rng.uniform(0, 5, size=300)
        pred = gold + rng.normal(scale=rng.uniform(0.1, 3.0), size=300)
        assert pearson_r(gold, pred) == pytest.approx(pearsonr(gold, pred)[0], abs=1e-12)


def _scores(value: float) -> dict[str, float]:
    return {metric: value for metric in ("ALL", "ALLnorm", "Mean", *TEST_DATASETS)}


def test_official_comparison_ranks_per_metric():
    scored = pd.DataFrame([{"run": "a", **_scores(0.9)}, {"run": "b", **_scores(0.5)}])
    scored.loc[0, "surprise.OnWN"] = 0.1
    table = official_comparison(scored, {"ours": _scores(0.7)})
    assert table.loc["ALL", "ours rank"] == 2
    assert table.loc["OnWN", "ours rank"] == 1
    assert table.loc["OnWN", "best run"] == "b"


def test_ablation_increments_signs_and_skips_missing_cells():
    rng = np.random.default_rng(0)
    gold = {"d1": rng.uniform(0, 5, 200), "d2": rng.uniform(0, 5, 200)}
    good = {d: g + rng.normal(scale=0.3, size=200) for d, g in gold.items()}
    poor = {d: g + rng.normal(scale=3.0, size=200) for d, g in gold.items()}
    preds = {("Lexical", "col"): poor, ("Lex + Syn", "col"): good}
    table = ablation_increments(preds, gold, ["col"], n_boot=500)
    assert list(zip(table["from"], table["to"])) == [("Lexical", "Lex + Syn")]
    assert table.loc[0, "delta"] > 0 and table.loc[0, "p_value"] < 0.01
