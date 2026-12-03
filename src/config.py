"""Project paths, dataset constants, and reproducibility settings."""

from __future__ import annotations

import os
from pathlib import Path

def _resolve_project_root() -> Path:
    """Resolve the repository root from this file, or from STS_PROJECT_ROOT / the working directory."""
    if "__file__" in globals():
        return Path(__file__).resolve().parent.parent
    cwd = Path.cwd().resolve()
    default_root = cwd.parent if (cwd.parent / "src").exists() else cwd
    return Path(os.environ.get("STS_PROJECT_ROOT", default_root)).resolve()


PROJECT_ROOT: Path = _resolve_project_root()


def _default_data_dir() -> Path:
    """Resolve the SemEval-2012 resources directory from environment or local candidates."""
    if "STS_DATA_DIR" in os.environ:
        return Path(os.environ["STS_DATA_DIR"]).expanduser()
    candidates = (
        PROJECT_ROOT / "data" / "resources",
        PROJECT_ROOT.parent / "data" / "resources",
        PROJECT_ROOT.parent.parent / "HLT Project Resources",
        Path.cwd() / "HLT Project Resources",
    )
    for candidate in candidates:
        if (candidate / "train").exists():
            return candidate
    return PROJECT_ROOT / "data" / "resources"


DATA_DIR: Path = _default_data_dir()

CACHE_DIR: Path = Path(os.environ.get("STS_CACHE_DIR", PROJECT_ROOT / "cache"))
RESULTS_DIR: Path = PROJECT_ROOT / "results"
FIGURES_DIR: Path = PROJECT_ROOT / "slides" / "figures"
SUBMISSIONS_DIR: Path = PROJECT_ROOT / "submissions"

TRAIN_DATASETS: tuple[str, ...] = ("MSRpar", "MSRvid", "SMTeuroparl")
TEST_DATASETS: tuple[str, ...] = (
    "MSRpar",
    "MSRvid",
    "SMTeuroparl",
    "surprise.OnWN",
    "surprise.SMTnews",
)
SHORT_NAMES: dict[str, str] = {
    "MSRpar": "MSRpar",
    "MSRvid": "MSRvid",
    "SMTeuroparl": "SMTeuroparl",
    "surprise.OnWN": "OnWN",
    "surprise.SMTnews": "SMTnews",
}

# Domain-specialized protocol (TakeLab / UKP / UNT): None selects the unified all-train model.
DOMAIN_PROTOCOL: dict[str, str | None] = {
    "MSRpar": "MSRpar",
    "MSRvid": "MSRvid",
    "SMTeuroparl": "SMTeuroparl",
    "surprise.OnWN": None,
    "surprise.SMTnews": "SMTeuroparl",
}

GROUP_PREFIXES: dict[str, str] = {
    "lexical": "lex_",
    "syn_delex": "syn_delex_",
    "syn_dep": "syn_dep_",
    "semantic": "sem_",
    "ner": "ner_",
    "lsa": "lsa_",
}


def feature_group(column: str) -> str:
    """Map a feature column name to its group key via GROUP_PREFIXES."""
    for group, prefix in GROUP_PREFIXES.items():
        if column.startswith(prefix):
            return group
    raise KeyError(f"Unknown feature prefix for column: {column}")

RANDOM_SEED: int = 42
N_FOLDS: int = 10

BASELINE_ALL_PEARSON: float = 0.3110
TENTH_PARTICIPANT_ALL_PEARSON: float = 0.7562

SUBMISSION_BASENAME: str = "sts-SohamChakraborty-LuisDavidLandichoAntonio"
