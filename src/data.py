"""Dataset and official SemEval-2012 Task 6 submissions loader."""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from src.config import DATA_DIR, TEST_DATASETS, TRAIN_DATASETS
from src.official_table import TABLE1_CSV

BASELINE_DUMMY_RUNS: set[str] = {"task6-constant0", "task6-constant3", "task6-constant5"} | {
    f"task6-random{index}" for index in range(10)
}

# Organizers scored NaN outputs as 0, except yrkakde whose Table 1 scores require NaN -> 5.0.
NAN_FILL_OVERRIDES: dict[str, float] = {"yrkakde": 5.0}


@dataclass(frozen=True)
class STSDataset:
    """Container for one STS split/domain sentence-pair dataset."""

    name: str
    split: str
    sentences1: list[str]
    sentences2: list[str]
    scores: np.ndarray

    def __len__(self) -> int:
        """Return the number of sentence pairs in the dataset."""
        return len(self.sentences1)

    def to_frame(self) -> pd.DataFrame:
        """Convert the dataset into a tabular DataFrame."""
        return pd.DataFrame(
            {
                "split": self.split,
                "dataset": self.name,
                "s1": self.sentences1,
                "s2": self.sentences2,
                "score": self.scores,
            }
        )


def _read_lines(path: Path) -> list[str]:
    """Read stripped-newline text lines from a UTF-8 file."""
    with open(path, encoding="utf-8", errors="replace") as handle:
        return [line.rstrip("\r\n") for line in handle]


def load_split_dataset(split: str, domain: str, data_dir: Path | None = None) -> STSDataset:
    """Load one train or test-gold domain with sentence pairs and gold scores."""
    root = Path(data_dir or DATA_DIR) / split
    raw_pairs = [line for line in _read_lines(root / f"STS.input.{domain}.txt") if line.strip()]
    gold_scores = [float(val) for val in _read_lines(root / f"STS.gs.{domain}.txt") if val.strip()]
    if not raw_pairs and not gold_scores:
        return STSDataset(domain, split, [], [], np.asarray([], dtype=float))
    if not raw_pairs:
        raise ValueError(f"{split}/{domain}: 0 pairs but {len(gold_scores)} gold scores")
    sentences1, sentences2 = zip(*(line.split("\t", 1) for line in raw_pairs))
    if len(sentences1) != len(gold_scores):
        raise ValueError(f"{split}/{domain}: {len(sentences1)} pairs but {len(gold_scores)} gold scores")
    return STSDataset(
        name=domain,
        split=split,
        sentences1=list(sentences1),
        sentences2=list(sentences2),
        scores=np.asarray(gold_scores, dtype=float),
    )


def load_all_datasets(
    data_dir: Path | None = None,
) -> tuple[dict[str, STSDataset], dict[str, STSDataset]]:
    """Return all official training and test-gold datasets keyed by domain."""
    train = {domain: load_split_dataset("train", domain, data_dir) for domain in TRAIN_DATASETS}
    test = {domain: load_split_dataset("test-gold", domain, data_dir) for domain in TEST_DATASETS}
    return train, test


def load_trial(data_dir: Path | None = None) -> STSDataset:
    """Load the 5-pair SemEval-2012 trial dataset."""
    root = Path(data_dir or DATA_DIR) / "trial"
    inputs = [line.split("\t") for line in _read_lines(root / "STS.input.txt") if line.strip()]
    gold = [line.split("\t") for line in _read_lines(root / "STS.gs.txt") if line.strip()]
    return STSDataset(
        name="trial",
        split="trial",
        sentences1=[row[1] for row in inputs],
        sentences2=[row[2] for row in inputs],
        scores=np.asarray([float(row[1]) for row in gold], dtype=float),
    )


def to_frame(datasets: Mapping[str, STSDataset]) -> pd.DataFrame:
    """Concatenate a mapping of STSDataset objects into a single DataFrame."""
    return pd.concat([dataset.to_frame() for dataset in datasets.values()], ignore_index=True)


def _parse_prediction_file(path: Path, expected: int, nan_fill: float = 0.0) -> np.ndarray | None:
    """Parse one submission prediction file or return None when missing or malformed."""
    if not path.exists():
        return None
    values: list[float] = []
    for line in _read_lines(path):
        tokens = line.strip().split()
        if not tokens:
            continue
        try:
            values.append(float(tokens[0].replace(",", ".")))
        except ValueError:
            values.append(np.nan)
    if len(values) != expected:
        return None
    predictions = np.asarray(values, dtype=float)
    predictions[np.isnan(predictions)] = nan_fill
    return predictions


def _load_run_predictions(
    run_dir: Path,
    domains: Sequence[str],
    sizes: Mapping[str, int],
    nan_fill: float,
) -> dict[str, np.ndarray] | None:
    """Load all domain prediction arrays for a single submission directory."""
    predictions: dict[str, np.ndarray] = {}
    for domain in domains:
        arr = _parse_prediction_file(run_dir / f"STS.output.{domain}.txt", sizes[domain], nan_fill)
        if arr is None:
            return None
        predictions[domain] = arr
    return predictions


def load_official_submissions(
    data_dir: Path | None = None,
    domains: Sequence[str] | None = None,
    include_dummy: bool = False,
) -> dict[str, dict[str, np.ndarray]]:
    """Load every complete official run under task6-submissions."""
    root = Path(data_dir or DATA_DIR)
    target_domains = tuple(domains or TEST_DATASETS)
    sizes = {domain: len(load_split_dataset("test-gold", domain, root)) for domain in target_domains}
    submissions_root = root / "task6-submissions"
    runs: dict[str, dict[str, np.ndarray]] = {}
    for first_file in sorted(submissions_root.glob(f"**/STS.output.{target_domains[0]}.txt")):
        run_dir = first_file.parent
        if "__MACOSX" in run_dir.parts:
            continue
        relative = run_dir.relative_to(submissions_root)
        if len(relative.parts) != 2:  # Ignore stray top-level copies (e.g., demetrios_glinos/).
            continue
        team, run_name = relative.parts
        if not include_dummy and run_name in BASELINE_DUMMY_RUNS:
            continue
        nan_fill = NAN_FILL_OVERRIDES.get(team, 0.0)
        predictions = _load_run_predictions(run_dir, target_domains, sizes, nan_fill)
        if predictions is not None:
            runs[f"{team}/{run_name}"] = predictions
    return runs


def load_official_table() -> pd.DataFrame:
    """Return official Table 1 of Agirre et al. (2012) as a DataFrame."""
    return pd.read_csv(io.StringIO(TABLE1_CSV))


def official_run_key(name: str) -> str:
    """Normalize run names so Table 1 spellings match submission directory names."""
    normalized = name.replace("task6-baseline", "task6-tokencos")
    return "".join(ch for ch in normalized.lower() if ch.isalnum())
