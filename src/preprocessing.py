"""Text normalization, non-vector spaCy/NLTK parsing, train-only corpus statistics, and disk cache."""

from __future__ import annotations

import hashlib
import math
import pickle
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

from src.config import CACHE_DIR

SPACY_MODEL: str = "en_core_web_sm"  # Ships without static word vectors; .vector is never used.

_QUOTE_TRANS: dict[int, str] = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"'})
_CONTRACTIONS: list[tuple[re.Pattern[str], Any]] = [
    (
        re.compile(r"\b(ca|wo|sha)n't\b", re.I),
        lambda m: {"ca": "can", "wo": "will", "sha": "shall"}[m.group(1).lower()] + " not",
    ),
    (re.compile(r"n't\b", re.I), lambda _: " not"),
    (re.compile(r"'re\b", re.I), lambda _: " are"),
    (re.compile(r"'m\b", re.I), lambda _: " am"),
    (re.compile(r"'ve\b", re.I), lambda _: " have"),
    (re.compile(r"'ll\b", re.I), lambda _: " will"),
    (re.compile(r"'d\b", re.I), lambda _: " would"),
]
_CURRENCY_RE = re.compile(r"(?<!\w)US\$|\$US(?![A-Za-z])")
_HYPHEN_SLASH_RE = re.compile(r"(?<=[A-Za-z])[-/](?=[A-Za-z])")
_THOUSANDS_RE = re.compile(r"(?<=\d),(?=\d{3}\b)")
_WHITESPACE_RE = re.compile(r"\s+")


@dataclass
class ParsedSentence:
    """Linguistic annotation of one sentence without pretrained embeddings."""

    raw: str
    normalized: str
    tokens: list[str]
    lower: list[str]
    lemmas: list[str]
    pos: list[str]
    tags: list[str]
    deps: list[str]
    heads: list[int]
    is_stop: list[bool]
    is_punct: list[bool]
    like_num: list[bool]
    ents: list[tuple[str, str]] = field(default_factory=list)
    chunks: list[tuple[str, str]] = field(default_factory=list)

    def __len__(self) -> int:
        """Return the number of tokens in the parsed sentence."""
        return len(self.tokens)

    def content_idx(self) -> list[int]:
        """Return token indices excluding stopwords and punctuation."""
        cached = self.__dict__.get("_cached_content_idx")
        if cached is None:
            cached = [i for i in range(len(self)) if not (self.is_stop[i] or self.is_punct[i])]
            self.__dict__["_cached_content_idx"] = cached
        return cached

    def word_idx(self) -> list[int]:
        """Return token indices excluding punctuation and whitespace."""
        cached = self.__dict__.get("_cached_word_idx")
        if cached is None:
            cached = [i for i in range(len(self)) if not self.is_punct[i]]
            self.__dict__["_cached_word_idx"] = cached
        return cached


def normalize_text(text: str) -> str:
    """Apply TakeLab-style surface normalization to quotes, currency, contractions, and separators."""
    cleaned = text.strip().translate(_QUOTE_TRANS).replace("``", '"').replace("''", '"')
    cleaned = _CURRENCY_RE.sub("$", cleaned)
    for pattern, replacement in _CONTRACTIONS:
        cleaned = pattern.sub(replacement, cleaned)
    cleaned = _HYPHEN_SLASH_RE.sub(" ", cleaned)
    cleaned = _THOUSANDS_RE.sub("", cleaned)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def _sentence_hash(text: str) -> str:
    """Return a stable SHA-1 digest used as the disk-cache key for a raw sentence."""
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def load_spacy() -> Any:
    """Load the configured non-vector spaCy English pipeline."""
    import spacy

    return spacy.load(SPACY_MODEL)


def _doc_to_parsed(raw: str, normalized: str, doc: Any) -> ParsedSentence:
    """Convert a spaCy Doc into a pickleable ParsedSentence."""
    return ParsedSentence(
        raw=raw,
        normalized=normalized,
        tokens=[token.text for token in doc],
        lower=[token.lower_ for token in doc],
        lemmas=[token.lemma_.lower() for token in doc],
        pos=[token.pos_ for token in doc],
        tags=[token.tag_ for token in doc],
        deps=[token.dep_ for token in doc],
        heads=[token.head.i for token in doc],
        is_stop=[token.is_stop for token in doc],
        is_punct=[token.is_punct or token.is_space for token in doc],
        like_num=[token.like_num for token in doc],
        ents=[(ent.text.lower(), ent.label_) for ent in doc.ents],
        chunks=[(chunk.root.lemma_.lower(), chunk.text.lower()) for chunk in doc.noun_chunks],
    )


def build_or_load_parse_cache(
    texts: Iterable[str],
    cache_path: Path | None = None,
    batch_size: int = 256,
) -> dict[str, ParsedSentence]:
    """Annotate each unique sentence once with spaCy and persist the cache to disk."""
    resolved_path = Path(cache_path or CACHE_DIR / f"parses_{SPACY_MODEL}.pkl")
    cache: dict[str, ParsedSentence] = {}
    if resolved_path.exists():
        with open(resolved_path, "rb") as handle:
            cache = pickle.load(handle)

    unique_raws = list(dict.fromkeys(texts))
    missing = [raw for raw in unique_raws if _sentence_hash(raw) not in cache]
    if missing:
        nlp = load_spacy()
        normalized_texts = [normalize_text(raw) for raw in missing]
        for raw, normalized, doc in zip(missing, normalized_texts, nlp.pipe(normalized_texts, batch_size=batch_size)):
            cache[_sentence_hash(raw)] = _doc_to_parsed(raw, normalized, doc)
        resolved_path.parent.mkdir(parents=True, exist_ok=True)
        with open(resolved_path, "wb") as handle:
            pickle.dump(cache, handle)
    return {raw: cache[_sentence_hash(raw)] for raw in unique_raws}


@dataclass
class CorpusStats:
    """IDF and information-content tables estimated on training sentences only."""

    n_docs: int
    df: Counter[str]
    tf: Counter[str]
    total_tokens: int

    def idf(self, word: str) -> float:
        """Return smoothed inverse document frequency for a token."""
        return math.log((self.n_docs + 1) / (self.df.get(word, 0) + 1)) + 1.0

    def ic(self, word: str) -> float:
        """Return Laplace-smoothed corpus information content for a token."""
        return math.log((self.total_tokens + len(self.tf)) / (self.tf.get(word, 0) + 1))


def fit_train_idf(corpus_tokens: Iterable[Sequence[str]]) -> CorpusStats:
    """Fit document and token frequencies from training sentences."""
    doc_freq: Counter[str] = Counter()
    term_freq: Counter[str] = Counter()
    n_docs = 0
    for tokens in corpus_tokens:
        n_docs += 1
        term_freq.update(tokens)
        doc_freq.update(set(tokens))
    return CorpusStats(n_docs=n_docs, df=doc_freq, tf=term_freq, total_tokens=sum(term_freq.values()))


def corpus_stats_from_parses(train_parses: Iterable[ParsedSentence]) -> dict[str, CorpusStats]:
    """Build separate training CorpusStats tables for surface tokens and lemmas."""
    parses = list(train_parses)
    return {
        "lower": fit_train_idf([[sent.lower[i] for i in sent.word_idx()] for sent in parses]),
        "lemma": fit_train_idf([[sent.lemmas[i] for i in sent.word_idx()] for sent in parses]),
    }
