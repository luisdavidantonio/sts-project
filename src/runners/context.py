"""Shared, lazily built inputs and cross-stage state for the experiment runners."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from typing import Any

import matplotlib.pyplot as plt
import nltk
import numpy as np
import pandas as pd

from src.analysis import save_fig, save_results
from src.data import STSDataset, load_all_datasets, to_frame
from src.models import FULL_GROUPS, build_feature_table, feature_columns, split_tables
from src.preprocessing import CorpusStats, ParsedSentence, build_or_load_parse_cache, corpus_stats_from_parses

REQUIRED_NLTK: tuple[tuple[str, str], ...] = (
    ("wordnet", "corpora/wordnet"),
    ("omw-1.4", "corpora/omw-1.4"),
    ("stopwords", "corpora/stopwords"),
    ("punkt_tab", "tokenizers/punkt_tab"),
    ("averaged_perceptron_tagger_eng", "taggers/averaged_perceptron_tagger_eng"),
    ("maxent_ne_chunker_tab", "chunkers/maxent_ne_chunker_tab"),
    ("words", "corpora/words"),
)


def ensure_resources() -> None:
    """Download missing NLTK data and the spaCy model used by preprocessing."""
    for name, path in REQUIRED_NLTK:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(name, quiet=True)

    import spacy

    if not spacy.util.is_package("en_core_web_sm"):
        spacy.cli.download("en_core_web_sm")


def show(title: str, obj: Any) -> None:
    """Print a titled DataFrame/Series/value to stdout."""
    print(f"\n== {title}")
    if isinstance(obj, (pd.DataFrame, pd.Series)):
        with pd.option_context("display.precision", 4, "display.width", 200, "display.max_colwidth", 110):
            print(obj.to_string())
    else:
        print(obj)


@dataclass
class RunContext:
    """Lazily loaded data, parses and features plus results passed between stages."""

    write: bool = True
    state: dict[str, Any] = field(default_factory=dict)
    macros: dict[str, Any] = field(default_factory=dict)

    @cached_property
    def _datasets(self) -> tuple[dict[str, STSDataset], dict[str, STSDataset]]:
        return load_all_datasets()

    @property
    def train(self) -> dict[str, STSDataset]:
        return self._datasets[0]

    @property
    def test(self) -> dict[str, STSDataset]:
        return self._datasets[1]

    @cached_property
    def gold(self) -> dict[str, np.ndarray]:
        return {domain: dataset.scores for domain, dataset in self.test.items()}

    @cached_property
    def meta(self) -> pd.DataFrame:
        return pd.concat([to_frame(self.train), to_frame(self.test)], ignore_index=True)

    @cached_property
    def parses(self) -> dict[str, ParsedSentence]:
        return build_or_load_parse_cache(pd.concat([self.meta.s1, self.meta.s2]).tolist())

    @cached_property
    def train_parses(self) -> list[ParsedSentence]:
        return [self.parses[s] for ds in self.train.values() for s in ds.sentences1 + ds.sentences2]

    @cached_property
    def corpus_stats(self) -> dict[str, CorpusStats]:
        return corpus_stats_from_parses(self.train_parses)

    @cached_property
    def table(self) -> pd.DataFrame:
        return build_feature_table(self.train, self.test)

    @cached_property
    def _split(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        return split_tables(self.table)

    @property
    def train_df(self) -> pd.DataFrame:
        return self._split[0]

    @property
    def test_df(self) -> pd.DataFrame:
        return self._split[1]

    @cached_property
    def cols(self) -> list[str]:
        """Main-system feature columns (excludes the train-only LSA ablation group)."""
        return feature_columns(self.table, FULL_GROUPS)

    def save_table(self, name: str, obj: Any) -> None:
        if self.write:
            save_results(name, obj)

    def save_figure(self, fig: plt.Figure, name: str) -> None:
        if self.write:
            save_fig(fig, name)
        plt.close(fig)
