import numpy as np
import pytest

from src import config
from src.data import (
    load_all_datasets,
    load_official_submissions,
    load_official_table,
    official_run_key,
)
from src.evaluation import (
    detailed_report,
    evaluate_predictions,
    fisher_z_ci,
    paired_bootstrap_all,
    pearson_r,
    score_official_runs,
    spearman_r,
    steiger_dependent_r_test,
)

pytestmark = pytest.mark.skipif(
    not (config.DATA_DIR / "train").exists(), reason="SemEval-2012 data not available"
)


@pytest.fixture(scope="module")
def gold():
    _, test = load_all_datasets()
    return {d: test[d].scores for d in test}


@pytest.fixture(scope="module")
def scored(gold):
    return score_official_runs(gold, load_official_submissions())


def test_config_paths():
    assert config.PROJECT_ROOT.exists()
    assert config.SUBMISSION_BASENAME.startswith("sts-")


def test_dataset_sizes():
    train, test = load_all_datasets()
    assert sum(len(d) for d in train.values()) == 2234
    assert sum(len(d) for d in test.values()) == 3108
    for d in list(train.values()) + list(test.values()):
        assert d.scores.min() >= 0 and d.scores.max() <= 5


def test_pearson_and_ci():
    rng = np.random.default_rng(0)
    x = rng.normal(size=500)
    y = x + rng.normal(size=500)
    assert pearson_r(x, y) == pytest.approx(np.corrcoef(x, y)[0, 1])
    assert pearson_r(x, np.ones_like(x)) == 0.0
    lo, hi = fisher_z_ci(0.8, 3108)
    assert lo < 0.8 < hi and hi - lo < 0.03


def test_evaluation_edge_cases():
    const = [1.0, 1.0, 1.0, 1.0]
    vals = [1.0, 2.0, 3.0, 4.0]
    assert spearman_r(const, vals) == 0.0
    assert spearman_r(vals, const) == 0.0
    assert fisher_z_ci(0.5, 3) == (-1.0, 1.0)
    assert steiger_dependent_r_test(0.8, 0.8, 1.0, 100) == 1.0
    assert steiger_dependent_r_test(0.8, 0.7, 0.9, 3) == 1.0

    toy_gold = {"MSRpar": [1.0, 2.0, 3.0, 4.0], "MSRvid": [0.0, 2.5, 4.0, 5.0]}
    bs = paired_bootstrap_all(toy_gold, toy_gold, toy_gold, n_boot=100)
    assert bs["delta"] == 0.0
    assert bs["p_value"] == 1.0

    with_nan = {"MSRpar": [1.0, np.nan, 3.0, 4.0], "MSRvid": [0.0, 2.5, 4.0, 5.0]}
    rep = detailed_report(toy_gold, with_nan)
    assert rep.isna().sum().sum() == 0


def test_perfect_prediction(gold):
    res = evaluate_predictions(gold, gold)
    assert res["ALL"] == pytest.approx(1.0)
    assert res["Mean"] == pytest.approx(1.0)


@pytest.mark.parametrize(
    "run,expected",
    [
        ("00-baseline/task6-tokencos", 0.3110),
        ("yeh/task6-SRIUBC-SYSTEM2", 0.7562),
        ("jan_snajder/task6-takelab-syntax", 0.8138),
        ("baer/task6-UKP-run2_plus_postprocessing_smt_twsi", 0.8239),
    ],
)
def test_reference_runs(scored, run, expected):
    row = scored.set_index("run").loc[run]
    assert row["ALL"] == pytest.approx(expected, abs=6e-5)


def test_full_table1_reproduction(scored):
    paper = load_official_table()
    paper["key"] = paper["run"].map(official_run_key)
    ours = scored.assign(key=scored["run"].map(official_run_key))
    merged = paper.merge(ours, on="key", suffixes=("_paper", "_ours"))
    assert len(merged) == 89
    for col in ["ALL", "ALLnorm", "Mean", *config.TEST_DATASETS]:
        diff = (merged[f"{col}_paper"] - merged[f"{col}_ours"]).abs()
        assert diff.max() < 1e-4, (col, merged.loc[diff.idxmax(), "run_ours"])
