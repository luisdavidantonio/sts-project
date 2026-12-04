"""Feature table assembly, similarity aggregation, regressors, stacking, and domain calibration."""

from __future__ import annotations

import pickle
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd
import scipy.sparse as sp
from joblib import Parallel, delayed, parallel_backend
from threadpoolctl import threadpool_limits
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression, LogisticRegression, RidgeCV
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import FunctionTransformer, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from src.config import (
    CACHE_DIR,
    DOMAIN_PROTOCOL,
    GROUP_PREFIXES,
    N_FOLDS,
    RANDOM_SEED,
    TEST_DATASETS,
    TRAIN_DATASETS,
    feature_group,
)
from src.data import STSDataset
from src.evaluation import evaluate_predictions, paired_bootstrap_all, pearson_r
from src.features_lexical import (
    LEXICAL_TRAIN_FITTED_COLS,
    VIEWS,
    char_string,
    extract_lexical_features,
    extract_lexical_train_fitted,
    extract_view_features,
    fit_lexical_resources,
    lemmas,
)
from src.features_semantic import (
    LSA_TRAIN_FITTED_COLS,
    SEMANTIC_TRAIN_FITTED_COLS,
    extract_semantic_features,
    extract_semantic_train_fitted,
    fit_semantic_resources,
    synset_bag,
)
from src.features_syntactic import (
    SYNTACTIC_TRAIN_FITTED_COLS,
    chunk_sequence,
    dep_triples,
    extract_syntactic_features,
    extract_syntactic_train_fitted,
)
from src.preprocessing import ParsedSentence, build_or_load_parse_cache, corpus_stats_from_parses

META_COLS: list[str] = ["split", "dataset", "s1", "s2", "score"]
ABLATIONS: dict[str, list[str]] = {
    "Lexical": ["lexical"],
    "Pure syntax": ["syn_delex"],
    "Full syntax": ["syn_delex", "syn_dep"],
    "Lex + Syn": ["lexical", "syn_delex", "syn_dep"],
    "Lex + Syn + Sem/NER": ["lexical", "syn_delex", "syn_dep", "semantic", "ner"],
    "All (+ LSA)": ["lexical", "syn_delex", "syn_dep", "semantic", "ner", "lsa"],
}
FULL_GROUPS: list[str] = ABLATIONS["Lex + Syn + Sem/NER"]
STRATEGY_LABELS: dict[str, str] = {
    "plain": "S1 plain (best measure)",
    "avg": "S2 unweighted avg",
    "nnls": "S2 NNLS-weighted avg",
}
TRAIN_FITTED_COLS: frozenset[str] = frozenset(
    LEXICAL_TRAIN_FITTED_COLS
    + SYNTACTIC_TRAIN_FITTED_COLS
    + SEMANTIC_TRAIN_FITTED_COLS
    + LSA_TRAIN_FITTED_COLS
)


# --------------------------------------------------------------------------- features


def build_feature_table(
    train: Mapping[str, STSDataset],
    test: Mapping[str, STSDataset],
    cache_name: str | None = "features_v3.pkl",
    verbose: bool = True,
) -> pd.DataFrame:
    """Assemble metadata and train-only-fitted features for all train and test pairs."""
    cache_path = CACHE_DIR / cache_name if cache_name else None
    if cache_path is not None and cache_path.exists():
        return pd.read_pickle(cache_path)

    meta = pd.concat([ds.to_frame() for ds in list(train.values()) + list(test.values())], ignore_index=True)
    parses = build_or_load_parse_cache(pd.concat([meta.s1, meta.s2]).tolist())
    train_parses = [parses[sent] for ds in train.values() for sent in ds.sentences1 + ds.sentences2]
    stats = corpus_stats_from_parses(train_parses)
    pairs = [(parses[left], parses[right]) for left, right in zip(meta.s1, meta.s2)]

    t0 = time.time()
    lex_df = extract_lexical_features(pairs, fit_lexical_resources(train_parses, stats))
    if verbose:
        print(f"lexical: {lex_df.shape[1]} features in {time.time() - t0:.1f}s")

    t0 = time.time()
    syn_df = extract_syntactic_features(pairs, stats["lemma"])
    if verbose:
        print(f"syntactic: {syn_df.shape[1]} features in {time.time() - t0:.1f}s")

    t0 = time.time()
    sem_df = extract_semantic_features(pairs, fit_semantic_resources(train_parses, stats["lemma"]))
    if verbose:
        print(f"semantic/NER/LSA: {sem_df.shape[1]} features in {time.time() - t0:.1f}s")

    table = pd.concat([meta, lex_df, syn_df, sem_df], axis=1)
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        table.to_pickle(cache_path)
    return table


def feature_columns(table: pd.DataFrame, groups: list[str] | None = None) -> list[str]:
    """Return ordered feature column names belonging to the selected feature groups."""
    selected = groups or list(GROUP_PREFIXES)
    prefixes = tuple(GROUP_PREFIXES[group] for group in selected)
    return [col for col in table.columns if col not in META_COLS and col.startswith(prefixes)]


def split_tables(table: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split the unified feature table into reset-indexed train and test-gold DataFrames."""
    return (
        table[table.split == "train"].reset_index(drop=True),
        table[table.split == "test-gold"].reset_index(drop=True),
    )


# --------------------------------------------------------------------------- regressors


def _log_features(values: np.ndarray) -> np.ndarray:
    """Augment non-negative feature values with log(x + 0.01) transforms."""
    clipped = np.clip(values, 0.0, None)
    return np.hstack([clipped, np.log(clipped + 1e-2)])


def make_regressor(name: str) -> BaseEstimator:
    """Instantiate an unfitted regressor pipeline by model key."""
    if name == "ridge":
        return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 21)))
    if name == "loglin":
        return make_pipeline(
            FunctionTransformer(_log_features),
            StandardScaler(),
            RidgeCV(alphas=np.logspace(-2, 3, 21)),
        )
    if name == "svr":
        return make_pipeline(StandardScaler(), SVR(kernel="rbf", C=3.0, gamma="scale", epsilon=0.2))
    if name == "gbdt":
        return HistGradientBoostingRegressor(
            max_iter=600,
            learning_rate=0.03,
            max_leaf_nodes=15,
            min_samples_leaf=15,
            l2_regularization=1.0,
            max_features=0.5,
            random_state=RANDOM_SEED,
        )
    if name == "stack":
        return StackedEnsemble()
    raise ValueError(f"Unknown regressor: {name}")


def tune_svr(x: np.ndarray, y: np.ndarray, n_splits: int = 5, n_jobs: int = -1) -> BaseEstimator:
    """Grid-search SVR hyperparameters C, gamma, and epsilon using K-fold CV on train data."""
    grid = GridSearchCV(
        make_regressor("svr"),
        {
            "svr__C": [1.0, 3.0, 10.0],
            "svr__gamma": ["scale", 0.003, 0.01],
            "svr__epsilon": [0.1, 0.3],
        },
        cv=KFold(n_splits, shuffle=True, random_state=RANDOM_SEED),
        scoring="neg_mean_squared_error",
        n_jobs=n_jobs,
    )
    with parallel_backend("threading"):
        grid.fit(x, y)
    return grid.best_estimator_


class StackedEnsemble(BaseEstimator, RegressorMixin):
    """Out-of-fold stack of Ridge, RBF-SVR, and GBDT blended via non-negative least squares."""

    def __init__(
        self,
        base: tuple[str, ...] = ("ridge", "svr", "gbdt"),
        n_splits: int = 5,
        tune: bool = True,
        tune_splits: int = 3,
    ) -> None:
        """Store base regressor names, OOF split count, SVR tuning flag, and inner tuning splits."""
        self.base = base
        self.n_splits = n_splits
        self.tune = tune
        self.tune_splits = tune_splits

    def fit(self, x: np.ndarray, y: np.ndarray) -> "StackedEnsemble":
        """Fit leak-free out-of-fold base estimators, NNLS blender, and full-data base models."""
        x_arr, y_arr = np.asarray(x), np.asarray(y)
        oof = np.zeros((len(y_arr), len(self.base)), dtype=float)
        for tr_idx, va_idx in KFold(self.n_splits, shuffle=True, random_state=RANDOM_SEED).split(x_arr):
            for col_idx, name in enumerate(self.base):
                est = (
                    tune_svr(x_arr[tr_idx], y_arr[tr_idx], n_splits=self.tune_splits, n_jobs=1)
                    if (name == "svr" and self.tune)
                    else make_regressor(name).fit(x_arr[tr_idx], y_arr[tr_idx])
                )
                oof[va_idx, col_idx] = est.predict(x_arr[va_idx])
        self.blender_ = LinearRegression(positive=True).fit(oof, y_arr)
        self.models_ = [
            tune_svr(x_arr, y_arr, n_splits=self.tune_splits)
            if (name == "svr" and self.tune)
            else make_regressor(name).fit(x_arr, y_arr)
            for name in self.base
        ]
        self.weights_ = dict(zip(self.base, self.blender_.coef_))
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Predict blended similarity scores from base-model outputs."""
        x_arr = np.asarray(x)
        stacked = np.column_stack([model.predict(x_arr) for model in self.models_])
        return self.blender_.predict(stacked)


def postprocess(pred: np.ndarray, exact_match: np.ndarray | None = None) -> np.ndarray:
    """Clip predicted scores to [0, 5] and optionally force exact matches to 5.0."""
    clipped = np.clip(pred, 0.0, 5.0)
    if exact_match is not None:
        return np.where(exact_match > 0.5, 5.0, clipped)
    return clipped


# --------------------------------------------------------------------------- protocols


def _by_dataset(df: pd.DataFrame, values: np.ndarray) -> dict[str, np.ndarray]:
    """Slice a flat prediction array into a per-dataset mapping."""
    return {dataset: values[(df.dataset == dataset).to_numpy()] for dataset in df.dataset.unique()}


def _exact_mask(df: pd.DataFrame, use_exact_match: bool) -> np.ndarray | None:
    """Return the exact-match indicator column when lexical post-processing is enabled."""
    if use_exact_match and "lex_exact_match" in df.columns:
        return df.lex_exact_match.to_numpy()
    return None


def _cv_factory(model: str) -> Callable[[], BaseEstimator]:
    """Return a zero-argument estimator factory for CV workers."""
    if model == "stack":
        return lambda: StackedEnsemble(tune=False)
    return lambda: make_regressor(model)


def _fit_predict(
    factory: Callable[[], BaseEstimator], x_tr: np.ndarray, y_tr: np.ndarray, x_va: np.ndarray
) -> np.ndarray:
    """Fit a fresh estimator on a training fold and predict on its validation fold."""
    return factory().fit(x_tr, y_tr).predict(x_va)


def _cv_splits(train_df: pd.DataFrame, scheme: str, n_splits: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Build train/validation index tuples for kfold, kfold_specialized, or lodo CV."""
    if scheme == "kfold":
        return list(KFold(n_splits, shuffle=True, random_state=RANDOM_SEED).split(train_df))
    if scheme == "kfold_specialized":
        return [
            (idx[tr_idx], idx[va_idx])
            for dataset in TRAIN_DATASETS
            for idx in (np.where(train_df.dataset == dataset)[0],)
            for tr_idx, va_idx in KFold(n_splits, shuffle=True, random_state=RANDOM_SEED).split(idx)
        ]
    if scheme == "lodo":
        return [
            (np.where(train_df.dataset != dataset)[0], np.where(train_df.dataset == dataset)[0])
            for dataset in TRAIN_DATASETS
        ]
    raise ValueError(f"Unknown CV scheme: {scheme}")


def _fold_train_fitted_overrides(
    train_df: pd.DataFrame,
    tr: np.ndarray,
    va: np.ndarray,
    parses: Mapping[str, ParsedSentence],
    target_cols: frozenset[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Refit all requested train-fitted features (IDF, TF-IDF, WordNet IC, LSA) on fold train only."""
    tr_df, va_df = train_df.iloc[tr], train_df.iloc[va]
    tr_parses = [parses[s] for s in pd.concat([tr_df.s1, tr_df.s2])]
    tr_pairs = [(parses[a], parses[b]) for a, b in zip(tr_df.s1, tr_df.s2)]
    va_pairs = [(parses[a], parses[b]) for a, b in zip(va_df.s1, va_df.s2)]
    stats = corpus_stats_from_parses(tr_parses)

    tr_parts: list[pd.DataFrame] = []
    va_parts: list[pd.DataFrame] = []

    if target_cols & set(LEXICAL_TRAIN_FITTED_COLS):
        lex_res = fit_lexical_resources(tr_parses, stats)
        tr_parts.append(extract_lexical_train_fitted(tr_pairs, lex_res))
        va_parts.append(extract_lexical_train_fitted(va_pairs, lex_res))

    if target_cols & set(SYNTACTIC_TRAIN_FITTED_COLS):
        tr_parts.append(extract_syntactic_train_fitted(tr_pairs, stats["lemma"]))
        va_parts.append(extract_syntactic_train_fitted(va_pairs, stats["lemma"]))

    need_sem = bool(target_cols & set(SEMANTIC_TRAIN_FITTED_COLS))
    need_lsa = bool(target_cols & set(LSA_TRAIN_FITTED_COLS))
    if need_sem or need_lsa:
        sem_res = fit_semantic_resources(tr_parses, stats["lemma"], fit_ic=need_sem, fit_lsa=need_lsa)
        tr_parts.append(extract_semantic_train_fitted(tr_pairs, sem_res, include_semantic=need_sem, include_lsa=need_lsa))
        va_parts.append(extract_semantic_train_fitted(va_pairs, sem_res, include_semantic=need_sem, include_lsa=need_lsa))

    if not tr_parts:
        return pd.DataFrame(index=range(len(tr))), pd.DataFrame(index=range(len(va)))
    return pd.concat(tr_parts, axis=1), pd.concat(va_parts, axis=1)


def build_cv_fold_overrides(
    train_df: pd.DataFrame,
    splits: Sequence[tuple[np.ndarray, np.ndarray]],
    parses: Mapping[str, ParsedSentence],
    cols: Sequence[str] | None = None,
) -> list[tuple[pd.DataFrame, pd.DataFrame]]:
    """Precompute leak-free fold-fitted feature overrides once per CV split for reuse across runs."""
    target_cols = TRAIN_FITTED_COLS if cols is None else frozenset(col for col in cols if col in TRAIN_FITTED_COLS)
    return [_fold_train_fitted_overrides(train_df, tr, va, parses, target_cols) for tr, va in splits]


def cross_validate(
    train_df: pd.DataFrame,
    cols: list[str],
    model: str,
    scheme: str = "kfold",
    n_splits: int = N_FOLDS,
    n_jobs: int = -1,
    use_exact_match: bool = True,
    parses: Mapping[str, ParsedSentence] | None = None,
    fold_overrides: Sequence[tuple[pd.DataFrame, pd.DataFrame]] | None = None,
) -> dict[str, float]:
    """Run train-only CV (kfold, kfold_specialized, or lodo) and score pooled OOF predictions."""
    x = train_df[cols].to_numpy()
    y = train_df.score.to_numpy()
    factory = _cv_factory(model)
    splits = _cv_splits(train_df, scheme, n_splits)

    fitted_pairs = [(idx, col) for idx, col in enumerate(cols) if col in TRAIN_FITTED_COLS]
    overrides = fold_overrides
    if overrides is None and parses is not None and fitted_pairs:
        overrides = build_cv_fold_overrides(train_df, splits, parses, cols)

    fold_inputs: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for fold_idx, (tr, va) in enumerate(splits):
        x_tr, x_va = x[tr], x[va]
        if overrides is not None and fitted_pairs:
            tr_ov, va_ov = overrides[fold_idx]
            x_tr, x_va = x_tr.copy(), x_va.copy()
            for col_idx, col_name in fitted_pairs:
                if col_name in tr_ov.columns:
                    x_tr[:, col_idx] = tr_ov[col_name].to_numpy()
                    x_va[:, col_idx] = va_ov[col_name].to_numpy()
        fold_inputs.append((x_tr, y[tr], x_va))

    with threadpool_limits(limits=1):
        fold_preds = Parallel(n_jobs=n_jobs, prefer="threads")(
            delayed(_fit_predict)(factory, x_tr, y_tr, x_va) for x_tr, y_tr, x_va in fold_inputs
        )
    oof = np.zeros(len(y), dtype=float)
    for (_, va_idx), preds in zip(splits, fold_preds):
        oof[va_idx] = preds

    oof = postprocess(oof, _exact_mask(train_df, use_exact_match))
    gold = _by_dataset(train_df, y)
    metrics = evaluate_predictions(gold, _by_dataset(train_df, oof), domains=list(TRAIN_DATASETS))
    return {f"{scheme}_{key}": val for key, val in metrics.items()}


@dataclass
class TestRun:
    """Container holding predictions, evaluation metrics, and fitted estimators for a run."""

    name: str
    predictions: dict[str, np.ndarray]
    scores: dict[str, float]
    models: dict[str, Any] = field(default_factory=dict)


def _build_test_run(
    name: str,
    test_df: pd.DataFrame,
    pred: np.ndarray,
    models: dict[Any, Any] | None = None,
) -> TestRun:
    """Package flat test predictions and official evaluation metrics into a TestRun."""
    preds = _by_dataset(test_df, pred)
    gold = _by_dataset(test_df, test_df.score.to_numpy())
    return TestRun(name, preds, evaluate_predictions(gold, preds, TEST_DATASETS), models or {})


def _fit_model(model: str, x: np.ndarray, y: np.ndarray) -> BaseEstimator:
    """Fit a regressor on training features, tuning SVR hyperparameters when applicable."""
    if model == "svr":
        return tune_svr(x, y)
    return make_regressor(model).fit(x, y)


def run_unified(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    cols: list[str],
    model: str,
    name: str | None = None,
    est: BaseEstimator | None = None,
    use_exact_match: bool = True,
) -> TestRun:
    """Evaluate one global regressor trained on all three training domains combined."""
    fitted = _fit_model(model, train_df[cols].to_numpy(), train_df.score.to_numpy()) if est is None else est
    raw_pred = fitted.predict(test_df[cols].to_numpy())
    pred = postprocess(raw_pred, _exact_mask(test_df, use_exact_match))
    return _build_test_run(name or f"unified/{model}", test_df, pred, {"all": fitted})


def fit_domain_models(train_df: pd.DataFrame, cols: list[str], model: str) -> dict[str | None, BaseEstimator]:
    """Fit one unified model (None) plus one in-domain model per training dataset."""
    models: dict[str | None, BaseEstimator] = {
        None: _fit_model(model, train_df[cols].to_numpy(), train_df.score.to_numpy())
    }
    for dataset in TRAIN_DATASETS:
        sub = train_df[train_df.dataset == dataset]
        models[dataset] = _fit_model(model, sub[cols].to_numpy(), sub.score.to_numpy())
    return models


def run_specialized(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    cols: list[str],
    model: str,
    models: Mapping[str | None, BaseEstimator] | None = None,
    name: str | None = None,
    use_exact_match: bool = True,
) -> TestRun:
    """Evaluate the domain-specialized protocol (SMTnews <- SMTeuroparl, OnWN <- unified)."""
    domain_models = fit_domain_models(train_df, cols, model) if models is None else dict(models)
    preds: dict[str, np.ndarray] = {}
    for dataset in TEST_DATASETS:
        sub = test_df[test_df.dataset == dataset]
        raw_pred = domain_models[DOMAIN_PROTOCOL[dataset]].predict(sub[cols].to_numpy())
        preds[dataset] = postprocess(raw_pred, _exact_mask(sub, use_exact_match))
    gold = _by_dataset(test_df, test_df.score.to_numpy())
    return TestRun(name or f"specialized/{model}", preds, evaluate_predictions(gold, preds, TEST_DATASETS), domain_models)


def _pair_text(df: pd.DataFrame) -> pd.Series:
    """Concatenate sentence pairs with a separator token for domain routing."""
    return df.s1 + " ||| " + df.s2


class DomainRouter:
    """Predict training-domain probabilities for a sentence pair from character n-grams."""

    def fit(self, train_df: pd.DataFrame) -> "DomainRouter":
        """Fit character n-gram TF-IDF and multinomial logistic regression on training pairs."""
        self.vec_ = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2, sublinear_tf=True)
        features = self.vec_.fit_transform(_pair_text(train_df))
        self.clf_ = LogisticRegression(C=4.0, max_iter=2000).fit(features, train_df.dataset)
        return self

    def predict_proba(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return predicted class probabilities aligned to df.index."""
        probs = self.clf_.predict_proba(self.vec_.transform(_pair_text(df)))
        return pd.DataFrame(probs, columns=self.clf_.classes_, index=df.index)


def run_router(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    cols: list[str],
    model: str,
    models: Mapping[str | None, BaseEstimator] | None = None,
    threshold: float = 0.8,
    soft: bool = False,
) -> tuple[TestRun, pd.DataFrame]:
    """Route test pairs automatically to specialized or unified models via DomainRouter."""
    domain_models = fit_domain_models(train_df, cols, model) if models is None else dict(models)
    proba = DomainRouter().fit(train_df).predict_proba(test_df)
    x = test_df[cols].to_numpy()
    per_domain_preds = np.column_stack([domain_models[domain].predict(x) for domain in proba.columns])
    unified_preds = domain_models[None].predict(x)
    confidence = proba.max(axis=1).to_numpy()
    if soft:
        mixture = (per_domain_preds * proba.to_numpy()).sum(axis=1)
        pred = confidence * mixture + (1.0 - confidence) * unified_preds
    else:
        best_domain_preds = per_domain_preds[np.arange(len(x)), proba.to_numpy().argmax(axis=1)]
        pred = np.where(confidence >= threshold, best_domain_preds, unified_preds)
    pred = postprocess(pred, _exact_mask(test_df, True))
    run_name = f"router-{'soft' if soft else 'hard'}/{model}"
    return _build_test_run(run_name, test_df, pred, domain_models), proba


# --------------------------------------------------------------------------- unsupervised aggregation


def _within_domain_train_r(train_df: pd.DataFrame, col: str) -> float:
    """Compute size-weighted mean of per-domain train Pearson r to avoid Simpson's paradox.

    Domains where ``col`` is constant yield ``pearson_r == 0.0`` and still contribute their
    sample size to the denominator, pulling the weighted mean slightly toward zero.
    """
    total_n = 0
    weighted_r = 0.0
    for dataset in TRAIN_DATASETS:
        sub = train_df[train_df.dataset == dataset]
        if len(sub) > 1:
            weighted_r += len(sub) * pearson_r(sub.score, sub[col])
            total_n += len(sub)
    return weighted_r / total_n if total_n else pearson_r(train_df.score, train_df[col])


def constant_domain_mean_baseline(train_df: pd.DataFrame, test_df: pd.DataFrame) -> TestRun:
    """Zero-feature baseline predicting each training domain's mean score under DOMAIN_PROTOCOL."""
    domain_means: dict[str | None, float] = {
        None: float(train_df.score.mean()),
        **{d: float(train_df[train_df.dataset == d].score.mean()) for d in TRAIN_DATASETS},
    }
    pred = np.array([domain_means[DOMAIN_PROTOCOL[d]] for d in test_df.dataset], dtype=float)
    return _build_test_run("constant-domain-mean", test_df, pred)


def plain_measures(train_df: pd.DataFrame, test_df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Score every single feature directly: orient by within-domain train r, rank by oriented pooled train r."""
    gold = _by_dataset(test_df, test_df.score.to_numpy())
    rows: list[dict[str, Any]] = []
    for col in cols:
        r_train = pearson_r(train_df.score, train_df[col])
        r_within = _within_domain_train_r(train_df, col)
        sign = 1.0 if r_within >= 0.0 else -1.0
        metrics = evaluate_predictions(gold, _by_dataset(test_df, sign * test_df[col].to_numpy()), TEST_DATASETS)
        rows.append(
            {
                "feature": col,
                "group": feature_group(col),
                "train_r": r_train,
                "train_within_r": r_within,
                "oriented_train_r": sign * r_train,
                "sign": sign,
                **metrics,
            }
        )
    df = pd.DataFrame(rows)
    return df.sort_values(["oriented_train_r", "train_within_r"], ascending=[False, False]).reset_index(drop=True)


def _oriented_scaled(train_df: pd.DataFrame, test_df: pd.DataFrame, cols: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Orient features by within-domain train correlation sign and min-max scale to [0, 1] using train bounds."""
    sign = pd.Series({col: 1.0 if _within_domain_train_r(train_df, col) >= 0.0 else -1.0 for col in cols})
    tr_oriented, te_oriented = train_df[cols] * sign, test_df[cols] * sign
    low, high = tr_oriented.min(), tr_oriented.max()
    span = (high - low).replace(0.0, 1.0)
    return ((tr_oriented - low) / span).clip(0.0, 1.0), ((te_oriented - low) / span).clip(0.0, 1.0)


def average_measures(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    cols: list[str],
    top_k: int = 10,
    weighted: bool = False,
) -> TestRun:
    """Combine measures via unweighted top-k average or NNLS-weighted average."""
    if not weighted:
        ranked = pd.Series(
            {
                col: (1.0 if _within_domain_train_r(train_df, col) >= 0.0 else -1.0)
                * pearson_r(train_df.score, train_df[col])
                for col in cols
            }
        ).sort_values(ascending=False)
        chosen = list(ranked.index[:top_k])
        _, scaled_test = _oriented_scaled(train_df, test_df, chosen)
        pred = 5.0 * scaled_test.mean(axis=1).to_numpy()
        return _build_test_run(f"unweighted-avg-top{top_k}", test_df, pred, {"features": chosen})

    scaled_train, scaled_test = _oriented_scaled(train_df, test_df, cols)
    reg = LinearRegression(positive=True).fit(scaled_train.to_numpy(), train_df.score.to_numpy())
    coef_series = pd.Series(reg.coef_, index=cols)
    positive = coef_series[coef_series > 0.0]
    total = float(positive.sum())
    weights = (positive / total if total > 0.0 else positive).sort_values(ascending=False)
    pred = postprocess(reg.predict(scaled_test.to_numpy()))
    return _build_test_run("nnls-weighted-avg", test_df, pred, {"weights": weights})


# --------------------------------------------------------------------------- strategy 4: representations


def _pos_doc(sent: ParsedSentence) -> str:
    """Serialize POS n-grams, dependency labels, delexicalized triples, and regexp chunks."""
    pos_tags = [sent.pos[i] for i in sent.word_idx()]
    tokens = list(pos_tags)
    tokens += ["_".join(pos_tags[i : i + 2]) for i in range(len(pos_tags) - 1)]
    tokens += ["_".join(pos_tags[i : i + 3]) for i in range(len(pos_tags) - 2)]
    tokens += [f"dep={sent.deps[i]}" for i in sent.word_idx()]
    tokens += ["tri=" + "|".join(triple) for triple in dep_triples(sent, "delex")]
    chunks = chunk_sequence(tuple(sent.tags[i] for i in sent.word_idx()))
    tokens += [f"ch={label}" for label in chunks] + [f"ch2={a}_{b}" for a, b in zip(chunks, chunks[1:])]
    return " ".join(tokens)


def _ner_doc(sent: ParsedSentence) -> str:
    """Serialize named-entity types and surface forms for TF-IDF representation views."""
    items = [label for _, label in sent.ents] + [f"{label}={text.replace(' ', '_')}" for text, label in sent.ents]
    return " ".join(items) or "none"


REPRESENTATION_DOCS: dict[str, list[tuple[str, Callable[[ParsedSentence], str], dict[str, Any]]]] = {
    "lexical": [
        ("word", lambda sent: " ".join(lemmas(sent)), {"ngram_range": (1, 2)}),
        ("char", char_string, {"analyzer": "char_wb", "ngram_range": (2, 5)}),
    ],
    "syn_delex": [("pos", _pos_doc, {})],
    "syn_dep": [("deptriple", lambda sent: " ".join("|".join(t) for t in dep_triples(sent, "labeled")), {})],
    "semantic": [("synset", lambda sent: " ".join(synset_bag(sent)), {})],
    "ner": [("ner", _ner_doc, {})],
}


def _l2_rows(matrix: np.ndarray) -> np.ndarray:
    """Row-normalize a dense 2D array to unit L2 norm."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return np.divide(matrix, norms, out=np.zeros_like(matrix), where=norms > 0)


class PairRepresentation:
    """Strategy-4 representation builder forming |v1 - v2| and v1 * v2 across train-fitted views."""

    def __init__(self, groups: list[str]) -> None:
        """Store feature group keys selecting which sentence views to encode."""
        self.groups = groups

    def fit(self, train_parses: Sequence[ParsedSentence]) -> "PairRepresentation":
        """Fit per-view TF-IDF (or train-only LSA) encoders on training sentences."""
        self.vecs_: list[tuple[str, Callable[[Sequence[ParsedSentence]], sp.csr_matrix]]] = []
        for group in self.groups:
            if group == "lsa":
                vec = TfidfVectorizer(token_pattern=r"\S+", sublinear_tf=True, stop_words="english")
                tfidf_mat = vec.fit_transform([" ".join(lemmas(sent)) for sent in train_parses])
                svd = TruncatedSVD(100, random_state=RANDOM_SEED).fit(tfidf_mat)
                self.vecs_.append(
                    (
                        "lsa",
                        lambda parses, v=vec, s=svd: sp.csr_matrix(
                            _l2_rows(s.transform(v.transform([" ".join(lemmas(p)) for p in parses])))
                        ),
                    )
                )
                continue
            for view_name, doc_fn, kwargs in REPRESENTATION_DOCS[group]:
                vec_kwargs = {"token_pattern": r"\S+", **kwargs} if kwargs.get("analyzer") is None else kwargs
                vec = TfidfVectorizer(sublinear_tf=True, min_df=1, **vec_kwargs).fit([doc_fn(sent) for sent in train_parses])
                self.vecs_.append((view_name, lambda parses, v=vec, fn=doc_fn: v.transform([fn(p) for p in parses])))
        return self

    def transform(self, parses1: Sequence[ParsedSentence], parses2: Sequence[ParsedSentence]) -> sp.csr_matrix:
        """Encode sentence pairs as concatenated |v1 - v2| and v1 * v2 sparse blocks."""
        blocks: list[sp.spmatrix] = []
        for _, encoder in self.vecs_:
            vec1, vec2 = encoder(parses1), encoder(parses2)
            blocks.extend([abs(vec1 - vec2), vec1.multiply(vec2)])
        return sp.hstack(blocks).tocsr()


def representation_matrices(
    table: pd.DataFrame, parses: Mapping[str, ParsedSentence], groups: list[str]
) -> tuple[sp.csr_matrix, sp.csr_matrix]:
    """Build train and test sparse pair matrices for strategy 4 using train-fitted encoders."""
    train_df, test_df = split_tables(table)
    train_parses = [parses[sent] for sent in pd.concat([train_df.s1, train_df.s2])]
    rep = PairRepresentation(list(groups)).fit(train_parses)
    x_train = rep.transform([parses[s] for s in train_df.s1], [parses[s] for s in train_df.s2])
    x_test = rep.transform([parses[s] for s in test_df.s1], [parses[s] for s in test_df.s2])
    return x_train, x_test


def make_representation_regressor(name: str) -> BaseEstimator:
    """Instantiate a sparse-compatible regressor for strategy-4 pair matrices."""
    if name == "ridge":
        return RidgeCV(alphas=np.logspace(-2, 3, 21))
    if name == "svr":
        return SVR(kernel="rbf", C=3.0, gamma="scale", epsilon=0.2)
    raise ValueError(f"Unknown representation regressor: {name}")


def run_matrix(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    xtr: sp.csr_matrix | np.ndarray,
    xte: sp.csr_matrix | np.ndarray,
    model: str,
    protocol: str,
    name: str,
    use_exact_match: bool = True,
) -> TestRun:
    """Evaluate a unified or domain-specialized regressor on precomputed design matrices."""
    y_train = train_df.score.to_numpy()
    if protocol == "unified":
        pred = make_representation_regressor(model).fit(xtr, y_train).predict(xte)
    else:
        fitted: dict[str | None, BaseEstimator] = {
            None: make_representation_regressor(model).fit(xtr, y_train)
        }
        for dataset in TRAIN_DATASETS:
            mask = (train_df.dataset == dataset).to_numpy()
            fitted[dataset] = make_representation_regressor(model).fit(xtr[mask], y_train[mask])
        pred = np.zeros(len(test_df), dtype=float)
        for dataset in TEST_DATASETS:
            mask = (test_df.dataset == dataset).to_numpy()
            pred[mask] = fitted[DOMAIN_PROTOCOL[dataset]].predict(xte[mask])

    pred = postprocess(pred, _exact_mask(test_df, use_exact_match))
    return _build_test_run(name, test_df, pred)


# --------------------------------------------------------------------------- studies


def model_selection_cv(
    train_df: pd.DataFrame,
    cols: list[str],
    models: Sequence[str] = ("ridge", "loglin", "svr", "gbdt", "stack"),
    parses: Mapping[str, ParsedSentence] | None = None,
) -> pd.DataFrame:
    """Run train-only kfold, kfold_specialized, and lodo CV across candidate regressors."""
    schemes = ("kfold", "kfold_specialized", "lodo")
    scheme_overrides: dict[str, list[tuple[pd.DataFrame, pd.DataFrame]] | None] = {
        scheme: build_cv_fold_overrides(train_df, _cv_splits(train_df, scheme, N_FOLDS), parses, cols)
        if parses is not None
        else None
        for scheme in schemes
    }
    rows: list[dict[str, Any]] = []
    for model_name in models:
        row: dict[str, Any] = {"model": model_name}
        for scheme in schemes:
            metrics = cross_validate(
                train_df, cols, model_name, scheme, fold_overrides=scheme_overrides[scheme]
            )
            row[f"{scheme}_ALL"] = metrics[f"{scheme}_ALL"]
            row[f"{scheme}_Mean"] = metrics[f"{scheme}_Mean"]
        rows.append(row)
    return pd.DataFrame(rows)


def select_final_system(cv: pd.DataFrame) -> tuple[str, str]:
    """Select the (model, protocol) pair maximizing 10-fold training ALL correlation."""
    candidates = pd.concat(
        [
            cv.assign(protocol="unified", score=cv.kfold_ALL),
            cv.assign(protocol="specialized", score=cv.kfold_specialized_ALL),
        ]
    )
    best = candidates.sort_values("score", ascending=False).iloc[0]
    return str(best.model), str(best.protocol)


def _record_ablation_cell(
    rows: list[dict[str, Any]],
    preds: dict[tuple[str, str], dict[str, np.ndarray]],
    set_name: str,
    strategy: int,
    method: str,
    protocol: str,
    run: TestRun,
    **extra: Any,
) -> None:
    """Append one ablation result row and store its per-domain predictions."""
    col_key = f"{method} · {protocol}" if protocol != "none" else method
    rows.append(
        {
            "features": set_name,
            "strategy": strategy,
            "column": col_key,
            "method": method,
            "protocol": protocol,
            **{metric: run.scores[metric] for metric in ("ALL", "Mean", "ALLnorm")},
            **extra,
        }
    )
    preds[(set_name, col_key)] = run.predictions


def ablation_study(
    table: pd.DataFrame,
    parses: Mapping[str, ParsedSentence],
    models: Sequence[str] = ("ridge", "svr", "gbdt"),
    rep_models: Sequence[str] = ("ridge", "svr"),
    ablations: dict[str, list[str]] | None = None,
) -> tuple[pd.DataFrame, dict[tuple[str, str], dict[str, np.ndarray]]]:
    """Run the feature-group x strategy (S1-S4) x protocol ablation matrix with bootstrap p-values."""
    train_df, test_df = split_tables(table)
    gold = _by_dataset(test_df, test_df.score.to_numpy())
    kfold_overrides = build_cv_fold_overrides(train_df, _cv_splits(train_df, "kfold", N_FOLDS), parses)
    lodo_overrides = build_cv_fold_overrides(train_df, _cv_splits(train_df, "lodo", N_FOLDS), parses)
    rows: list[dict[str, Any]] = []
    preds: dict[tuple[str, str], dict[str, np.ndarray]] = {}

    for set_name, groups in (ablations or ABLATIONS).items():
        cols = feature_columns(table, groups)
        use_exact = "lexical" in groups

        best_plain = plain_measures(train_df, test_df, cols).iloc[0]
        plain_run = _build_test_run("plain", test_df, best_plain.sign * test_df[best_plain.feature].to_numpy())
        _record_ablation_cell(
            rows, preds, set_name, 1, STRATEGY_LABELS["plain"], "none",
            plain_run, detail=best_plain.feature,
        )
        _record_ablation_cell(
            rows, preds, set_name, 2, STRATEGY_LABELS["avg"], "none",
            average_measures(train_df, test_df, cols, 10, False),
        )
        _record_ablation_cell(
            rows, preds, set_name, 2, STRATEGY_LABELS["nnls"], "none",
            average_measures(train_df, test_df, cols, weighted=True),
        )

        cv_svr = cross_validate(train_df, cols, "svr", "kfold", use_exact_match=use_exact, fold_overrides=kfold_overrides)
        lodo_svr = cross_validate(train_df, cols, "svr", "lodo", use_exact_match=use_exact, fold_overrides=lodo_overrides)
        for model_name in models:
            domain_models = fit_domain_models(train_df, cols, model_name)
            for proto, run in (
                ("unified", run_unified(train_df, test_df, cols, model_name, est=domain_models[None], use_exact_match=use_exact)),
                ("specialized", run_specialized(train_df, test_df, cols, model_name, models=domain_models, use_exact_match=use_exact)),
            ):
                extra = {"cv10_ALL": cv_svr["kfold_ALL"], "lodo_ALL": lodo_svr["lodo_ALL"]} if (model_name, proto) == ("svr", "unified") else {}
                _record_ablation_cell(rows, preds, set_name, 3, f"S3 {model_name.upper()}", proto, run, **extra)

        xtr, xte = representation_matrices(table, parses, groups)
        for model_name in rep_models:
            for proto in ("unified", "specialized"):
                run = run_matrix(train_df, test_df, xtr, xte, model_name, proto, "s4", use_exact_match=use_exact)
                _record_ablation_cell(rows, preds, set_name, 4, f"S4 {model_name.upper()}", proto, run, n_dims=xtr.shape[1])

    df = pd.DataFrame(rows)
    best_row = df.loc[df.ALL.idxmax()]
    best_preds = preds[(best_row.features, best_row.column)]
    df["p_vs_best"] = [
        1.0
        if (row.features, row.column) == (best_row.features, best_row.column)
        else paired_bootstrap_all(gold, preds[(row.features, row.column)], best_preds, n_boot=1000)["p_value"]
        for row in df.itertuples()
    ]
    return df, preds


def view_ablation(table: pd.DataFrame, parses: Mapping[str, ParsedSentence]) -> pd.DataFrame:
    """Compare raw words, Porter stems, and spaCy lemmas across strategies 1-3."""
    train_df, test_df = split_tables(table)
    train_parses = [parses[sent] for sent in pd.concat([train_df.s1, train_df.s2])]
    rows: list[dict[str, Any]] = []
    for view in VIEWS:
        parts: list[pd.DataFrame] = []
        for split_df in (train_df, test_df):
            view_feats = extract_view_features(
                [(parses[a], parses[b]) for a, b in zip(split_df.s1, split_df.s2)], view, train_parses
            )
            base = split_df[META_COLS + ["lex_exact_match"]].reset_index(drop=True)
            parts.append(pd.concat([base, view_feats.add_prefix("lex_")], axis=1))
        tr_view, te_view = parts
        cols = [col for col in tr_view.columns if col.startswith(f"lex_{view}")]
        best_plain = plain_measures(tr_view, te_view, cols).iloc[0]
        row: dict[str, Any] = {
            "view": view,
            "n_features": len(cols),
            "S1 plain (best)": best_plain.ALL,
            "best measure": best_plain.feature,
            "S2 NNLS avg": average_measures(tr_view, te_view, cols, weighted=True).scores["ALL"],
        }
        for proto, runner in (("unified", run_unified), ("specialized", run_specialized)):
            row[f"S3 SVR · {proto}"] = runner(tr_view, te_view, cols, "svr").scores["ALL"]
        row["CV10 SVR"] = cross_validate(tr_view, cols, "svr", "kfold")["kfold_ALL"]
        rows.append(row)
    return pd.DataFrame(rows).set_index("view")


# --------------------------------------------------------------------------- persistence


def save_runs(runs: list[TestRun], path: Path | str) -> None:
    """Serialize run names, predictions, and metric dictionaries to a pickle file."""
    with open(path, "wb") as handle:
        pickle.dump([(run.name, run.predictions, run.scores) for run in runs], handle)


def runs_frame(runs: Sequence[TestRun]) -> pd.DataFrame:
    """Summarize a sequence of TestRun objects as a DataFrame indexed by system."""
    return pd.DataFrame([{"system": run.name, **run.scores} for run in runs])


def train_and_evaluate_models(
    table: pd.DataFrame, models: Sequence[str] = ("ridge", "svr", "gbdt", "stack")
) -> pd.DataFrame:
    """Evaluate unified and specialized test scores for each regressor on FULL_GROUPS."""
    train_df, test_df = split_tables(table)
    cols = feature_columns(table, FULL_GROUPS)
    runs: list[TestRun] = []
    for model_name in models:
        runs.append(run_unified(train_df, test_df, cols, model_name))
        runs.append(run_specialized(train_df, test_df, cols, model_name))
    return runs_frame(runs)
