"""WordNet, WSD, NER, and train-only LSA semantic feature extractors."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd
from nltk.chunk import ne_chunker
from nltk.corpus import wordnet as wn
from nltk.corpus.reader.wordnet import WordNetError
from nltk.wsd import lesk
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from src.config import RANDOM_SEED
from src.features_lexical import Pair, lemmas, set_sims
from src.preprocessing import CorpusStats, ParsedSentence

WN_POS: dict[str, str] = {"NOUN": "n", "PROPN": "n", "VERB": "v", "ADJ": "a", "ADV": "r"}
MAX_SENSES: int = 3
MEASURES: tuple[str, ...] = ("path", "wup", "lch", "lin", "res")
NER_GROUPS: dict[str, set[str]] = {
    "person": {"PERSON"},
    "org": {"ORG"},
    "loc": {"GPE", "LOC", "FAC", "NORP"},
    "time": {"DATE", "TIME"},
    "num": {"CARDINAL", "MONEY", "QUANTITY", "PERCENT", "ORDINAL"},
}
_LCH_MAX: dict[str, float] = {"n": -math.log(1.0 / (2.0 * 20.0)), "v": -math.log(1.0 / (2.0 * 14.0))}

_IC: dict[str, Any] | None = None
_IC_MAX: dict[str, float] = {"n": 15.0, "v": 15.0}
_NE_CHUNKER: Any = None


def _compute_ic_max(ic_table: dict[str, Any]) -> dict[str, float]:
    """Compute per-POS maximum corpus information content for Resnik [0, 1] scaling."""
    maxima: dict[str, float] = {}
    for pos in ("n", "v"):
        pos_counts = ic_table.get(pos, {})
        root = float(pos_counts.get(0, 0.0))
        if root > 0.0:
            ic_vals = [-math.log(float(cnt) / root) for key, cnt in pos_counts.items() if key != 0 and cnt > 0.0]
            maxima[pos] = max(ic_vals) if ic_vals else 15.0
        else:
            maxima[pos] = 15.0
    return maxima


class _TrainCorpus:
    """Minimal corpus reader allowing NLTK to estimate WordNet IC from training lemmas only."""

    def __init__(self, tokens: list[str]) -> None:
        """Store training lemma tokens exposed via words()."""
        self._tokens = tokens

    def words(self) -> list[str]:
        """Return the training-corpus lemma token stream."""
        return self._tokens


def fit_wordnet_ic(train_parses: Sequence[ParsedSentence]) -> dict[str, Any]:
    """Estimate Resnik/Lin WordNet information content strictly on training pairs."""
    global _IC, _IC_MAX
    tokens = [sent.lemmas[i] for sent in train_parses for i in sent.content_idx() if sent.pos[i] in WN_POS]
    _IC = wn.ic(_TrainCorpus(tokens), weight_senses_equally=False, smoothing=1.0)
    _IC_MAX = _compute_ic_max(_IC)
    _word_sims_ordered.cache_clear()
    return _IC


@lru_cache(maxsize=None)
def _synsets(lemma: str, pos: str) -> tuple[Any, ...]:
    """Return up to MAX_SENSES WordNet synsets for a lemma and POS."""
    return tuple(wn.synsets(lemma, pos=pos)[:MAX_SENSES])


@lru_cache(maxsize=None)
def _synonyms(lemma: str, pos: str) -> frozenset[str]:
    """Return all WordNet lemma names sharing any synset with (lemma, pos)."""
    return frozenset(lem.name().lower() for syn in wn.synsets(lemma, pos=pos) for lem in syn.lemmas())


@lru_cache(maxsize=None)
def _antonyms(lemma: str, pos: str) -> frozenset[str]:
    """Return all WordNet antonym lemma names for (lemma, pos)."""
    return frozenset(
        ant.name().lower() for syn in wn.synsets(lemma, pos=pos) for lem in syn.lemmas() for ant in lem.antonyms()
    )


@lru_cache(maxsize=None)
def _hyper_closure(lemma: str, pos: str) -> frozenset[str]:
    """Return hypernym lemma names up to depth 2 across the top synsets of (lemma, pos)."""
    names: set[str] = set()
    for syn in _synsets(lemma, pos):
        for hyper in syn.closure(lambda node: node.hypernyms() + node.instance_hypernyms(), depth=2):
            names.update(lem.name().lower() for lem in hyper.lemmas())
    return frozenset(names)


@lru_cache(maxsize=None)
def _word_sims_ordered(lemma_a: str, lemma_b: str, pos: str) -> tuple[float, ...]:
    """Compute max-over-synsets (path, wup, lch, lin, res) scaled to [0, 1] for ordered lemmas."""
    synsets_a, synsets_b = _synsets(lemma_a, pos), _synsets(lemma_b, pos)
    if not synsets_a or not synsets_b:
        return (0.0,) * len(MEASURES)
    if set(synsets_a) & set(synsets_b):
        return (1.0,) * len(MEASURES)

    best = [0.0] * len(MEASURES)
    is_hier = pos in ("n", "v")
    for syn_a in synsets_a:
        for syn_b in synsets_b:
            path_val = syn_a.path_similarity(syn_b) or 0.0
            if not is_hier:
                vals = [path_val] * len(MEASURES)
            else:
                wup_val = syn_a.wup_similarity(syn_b) or 0.0
                lch_val = (syn_a.lch_similarity(syn_b) or 0.0) / _LCH_MAX[pos]
                lin_val = 0.0
                res_val = 0.0
                if _IC is not None:
                    try:
                        lin_val = min(1.0, syn_a.lin_similarity(syn_b, _IC) or 0.0)
                        res_val = min(1.0, (syn_a.res_similarity(syn_b, _IC) or 0.0) / _IC_MAX[pos])
                    except (ZeroDivisionError, ValueError, KeyError, WordNetError):
                        lin_val = res_val = 0.0
                vals = [path_val, wup_val, lch_val, lin_val, res_val]
            best = [max(prev, cur) for prev, cur in zip(best, vals)]
    return tuple(best)


def _word_sims(lemma_a: str, lemma_b: str, pos: str) -> tuple[float, ...]:
    """Compute symmetric WordNet similarity tuple between two lemmas of the same POS."""
    if lemma_a == lemma_b:
        return (1.0,) * len(MEASURES)
    lo, hi = (lemma_a, lemma_b) if lemma_a <= lemma_b else (lemma_b, lemma_a)
    return _word_sims_ordered(lo, hi, pos)


def _content_words(sent: ParsedSentence) -> list[tuple[str, str]]:
    """Extract (lemma, WordNet POS) pairs for non-stopword content tokens."""
    return [(sent.lemmas[i], WN_POS[sent.pos[i]]) for i in sent.content_idx() if sent.pos[i] in WN_POS]


def _sim_matrix(words_left: list[tuple[str, str]], words_right: list[tuple[str, str]]) -> np.ndarray:
    """Build a (len_left, len_right, n_measures) WordNet similarity tensor."""
    matrix = np.zeros((len(words_left), len(words_right), len(MEASURES)), dtype=float)
    for i, (lem_a, pos_a) in enumerate(words_left):
        for j, (lem_b, pos_b) in enumerate(words_right):
            if pos_a == pos_b:
                matrix[i, j] = _word_sims(lem_a, lem_b, pos_a)
            elif lem_a == lem_b:
                matrix[i, j] = 1.0
    return matrix


def mihalcea(matrix: np.ndarray, idf_left: np.ndarray, idf_right: np.ndarray) -> np.ndarray:
    """Compute Mihalcea et al. (2006) bidirectional IDF-weighted max-similarity per measure."""
    if matrix.shape[0] == 0 or matrix.shape[1] == 0:
        return np.zeros(matrix.shape[-1], dtype=float)
    dir_left = (matrix.max(axis=1) * idf_left[:, None]).sum(axis=0) / idf_left.sum()
    dir_right = (matrix.max(axis=0) * idf_right[:, None]).sum(axis=0) / idf_right.sum()
    return 0.5 * (dir_left + dir_right)


def greedy_align(sim: np.ndarray, idf_left: np.ndarray, idf_right: np.ndarray, threshold: float = 0.25) -> float:
    """Compute greedy one-to-one lemma alignment (glao) weighted by max pair IDF."""
    if sim.size == 0:
        return 0.0
    order = np.dstack(np.unravel_index(np.argsort(-sim, axis=None), sim.shape))[0]
    used_left: set[int] = set()
    used_right: set[int] = set()
    score = 0.0
    for i, j in order:
        if sim[i, j] < threshold:
            break
        if i in used_left or j in used_right:
            continue
        used_left.add(i)
        used_right.add(j)
        score += float(sim[i, j]) * float(max(idf_left[i], idf_right[j]))
    denom = float(max(idf_left.sum(), idf_right.sum()))
    return score / denom if denom > 0.0 else 0.0


def _relation_overlap(
    words_left: list[tuple[str, str]],
    words_right: list[tuple[str, str]],
    rel: Callable[[str, str], frozenset[str]],
) -> float:
    """Compute harmonic-mean coverage between two content-word lists under a WordNet relation."""
    if not words_left or not words_right:
        return 0.0
    lemmas_left = {lem for lem, _ in words_left}
    lemmas_right = {lem for lem, _ in words_right}
    hits_left = sum(1 for lem, pos in words_left if lem in lemmas_right or bool(lemmas_right & rel(lem, pos)))
    hits_right = sum(1 for lem, pos in words_right if lem in lemmas_left or bool(lemmas_left & rel(lem, pos)))
    cov_left, cov_right = hits_left / len(words_left), hits_right / len(words_right)
    return 2.0 * cov_left * cov_right / (cov_left + cov_right) if (cov_left + cov_right) else 0.0


@lru_cache(maxsize=None)
def _cached_lesk_senses(context: tuple[str, ...], content: tuple[tuple[str, str], ...]) -> tuple[Any, ...]:
    """Disambiguate each content word with simplified Lesk, aligned 1-to-1 with content (None if unresolved).

    Candidates are the same top-MAX_SENSES synsets the max-synset measures use; passing them instead of `pos`
    keeps adjective satellites ('s'), which `lesk(..., pos='a')` would drop.
    """
    return tuple(
        lesk(context, lemma, synsets=list(cands)) if (cands := _synsets(lemma, pos)) else None for lemma, pos in content
    )


def _lesk_senses(sent: ParsedSentence, content: list[tuple[str, str]]) -> list[Any]:
    """Return position-aligned Lesk-disambiguated synsets (or None) for content words."""
    context = tuple(sent.lower[i] for i in sent.word_idx())
    return list(_cached_lesk_senses(context, tuple(content)))


@lru_cache(maxsize=None)
def _nltk_entities(tokens: tuple[str, ...], tags: tuple[str, ...]) -> frozenset[tuple[str, str]]:
    """Run NLTK's cached MaxEnt chunker once per unique (tokens, tags) sequence."""
    global _NE_CHUNKER
    if not tokens:
        return frozenset()
    if _NE_CHUNKER is None:  # Load chunker once because nltk.ne_chunk reloads on every call.
        _NE_CHUNKER = ne_chunker()
    tree = _NE_CHUNKER.parse(list(zip(tokens, tags)))
    return frozenset(
        (" ".join(word for word, _ in child.leaves()).lower(), child.label())
        for child in tree
        if hasattr(child, "label")
    )


def nltk_entities(sent: ParsedSentence) -> frozenset[tuple[str, str]]:
    """Extract NLTK ne_chunk entities over spaCy PTB tags as a cross-check of spaCy NER."""
    return _nltk_entities(tuple(sent.tokens), tuple(sent.tags))


def synset_bag(sent: ParsedSentence) -> list[str]:
    """Return first-sense synsets plus direct hypernyms for strategy-4 sentence representations."""
    bag: list[str] = []
    for lemma, pos in _content_words(sent):
        synsets = _synsets(lemma, pos)
        if synsets:
            bag.append(synsets[0].name())
            bag.extend(hyper.name() for hyper in synsets[0].hypernyms())
        else:
            bag.append(f"lemma:{lemma}")
    return bag


def _entity_dice(left: set[str], right: set[str]) -> float:
    """Compute Dice overlap for entity sets, returning 1.0 when both are empty."""
    return 1.0 if not left and not right else set_sims(left, right)[1]


def _ner_features(sent_left: ParsedSentence, sent_right: ParsedSentence) -> dict[str, float]:
    """Compute typed spaCy NER overlaps/mismatches plus NLTK ne_chunk cross-check features."""
    feats: dict[str, float] = {}
    for group, labels in NER_GROUPS.items():
        ents_left = {text for text, label in sent_left.ents if label in labels}
        ents_right = {text for text, label in sent_right.ents if label in labels}
        feats[f"ner_{group}_overlap"] = _entity_dice(ents_left, ents_right)
        feats[f"ner_{group}_mismatch"] = float(bool(ents_left) != bool(ents_right))

    all_left = {text for text, _ in sent_left.ents}
    all_right = {text for text, _ in sent_right.ents}
    feats["ner_all_overlap"] = _entity_dice(all_left, all_right)
    feats["ner_count_diff"] = abs(len(sent_left.ents) - len(sent_right.ents)) / (
        len(sent_left.ents) + len(sent_right.ents) + 1
    )

    nltk_left = {text for text, _ in nltk_entities(sent_left)}
    nltk_right = {text for text, _ in nltk_entities(sent_right)}
    feats["ner_nltk_overlap"] = _entity_dice(nltk_left, nltk_right)
    feats["ner_nltk_mismatch"] = float(bool(nltk_left) != bool(nltk_right))
    return feats


def _wordnet_features(sent_left: ParsedSentence, sent_right: ParsedSentence, stats: CorpusStats) -> dict[str, float]:
    """Compute WordNet similarity, PWN, greedy alignment, relation, and Lesk WSD features."""
    feats: dict[str, float] = {}
    words_left, words_right = _content_words(sent_left), _content_words(sent_right)
    idf_left = np.array([stats.idf(lem) for lem, _ in words_left], dtype=float)
    idf_right = np.array([stats.idf(lem) for lem, _ in words_right], dtype=float)
    matrix = _sim_matrix(words_left, words_right)
    for name, val in zip(MEASURES, mihalcea(matrix, idf_left, idf_right)):
        feats[f"sem_mihalcea_{name}"] = float(val)

    if matrix.size:
        cov_left = float(matrix[..., 0].max(axis=1).mean())
        cov_right = float(matrix[..., 0].max(axis=0).mean())
        feats["sem_pwn"] = 2.0 * cov_left * cov_right / (cov_left + cov_right) if (cov_left + cov_right) else 0.0
        feats["sem_glao"] = greedy_align(matrix[..., 1], idf_left, idf_right)
    else:
        feats["sem_pwn"] = 0.0
        feats["sem_glao"] = 0.0

    feats["sem_synonym_overlap"] = _relation_overlap(words_left, words_right, _synonyms)
    feats["sem_hypernym_overlap"] = _relation_overlap(
        words_left, words_right, lambda lem, pos: _synonyms(lem, pos) | _hyper_closure(lem, pos)
    )
    unique_left, unique_right = set(words_left), set(words_right)
    lemmas_left = {lem for lem, _ in unique_left}
    lemmas_right = {lem for lem, _ in unique_right}
    left_conflicts = {(lem, ant) for lem, pos in unique_left for ant in (lemmas_right & _antonyms(lem, pos))}
    right_conflicts = {(ant, lem) for lem, pos in unique_right for ant in (lemmas_left & _antonyms(lem, pos))}
    feats["sem_antonym_conflicts"] = float(len(left_conflicts | right_conflicts))

    lesk_left, lesk_right = _lesk_senses(sent_left, words_left), _lesk_senses(sent_right, words_right)
    feats["sem_lesk_jac"] = set_sims(
        {s for s in lesk_left if s is not None}, {s for s in lesk_right if s is not None}
    )[0]
    if words_left and words_right:
        lesk_mat = np.zeros((len(words_left), len(words_right), 1), dtype=float)
        for i, ((lem_a, pos_a), syn_a) in enumerate(zip(words_left, lesk_left)):
            for j, ((lem_b, pos_b), syn_b) in enumerate(zip(words_right, lesk_right)):
                if lem_a == lem_b:
                    lesk_mat[i, j, 0] = 1.0
                elif pos_a == pos_b and syn_a is not None and syn_b is not None:
                    lesk_mat[i, j, 0] = syn_a.path_similarity(syn_b) or 0.0
        feats["sem_lesk_path"] = float(mihalcea(lesk_mat, idf_left, idf_right)[0])
    else:
        feats["sem_lesk_path"] = 0.0
    return feats


@dataclass
class SemanticResources:
    """Train-only corpus stats, LSA space, and WordNet IC needed for semantic extraction."""

    stats: CorpusStats
    lsa_vectorizer: TfidfVectorizer
    lsa: TruncatedSVD
    wordnet_ic: dict[str, Any] | None = None


def fit_semantic_resources(
    train_parses: Sequence[ParsedSentence], stats: CorpusStats, n_components: int = 100
) -> SemanticResources:
    """Fit WordNet IC and a train-only TF-IDF TruncatedSVD space."""
    ic_table = fit_wordnet_ic(train_parses)
    vectorizer = TfidfVectorizer(token_pattern=r"\S+", sublinear_tf=True, stop_words="english")
    matrix = vectorizer.fit_transform([" ".join(lemmas(sent)) for sent in train_parses])
    svd = TruncatedSVD(n_components=n_components, random_state=RANDOM_SEED).fit(matrix)
    return SemanticResources(stats=stats, lsa_vectorizer=vectorizer, lsa=svd, wordnet_ic=ic_table)


def lsa_cosine(pairs: Sequence[Pair], res: SemanticResources) -> np.ndarray:
    """Compute cosine similarity in the train-only TruncatedSVD LSA space."""
    vec_left = res.lsa.transform(res.lsa_vectorizer.transform([" ".join(lemmas(left)) for left, _ in pairs]))
    vec_right = res.lsa.transform(res.lsa_vectorizer.transform([" ".join(lemmas(right)) for _, right in pairs]))
    num = (vec_left * vec_right).sum(axis=1)
    den = np.linalg.norm(vec_left, axis=1) * np.linalg.norm(vec_right, axis=1)
    return np.divide(num, den, out=np.zeros_like(num), where=den > 0)


def extract_semantic_features(pairs: Sequence[Pair], res: SemanticResources) -> pd.DataFrame:
    """Extract WordNet similarities, greedy alignment, antonyms, Lesk WSD, NER, and LSA cosine."""
    global _IC, _IC_MAX
    if res.wordnet_ic is not None and _IC is not res.wordnet_ic:
        _IC = res.wordnet_ic
        _IC_MAX = _compute_ic_max(_IC)
        _word_sims_ordered.cache_clear()

    rows: list[dict[str, float]] = []
    for sent_left, sent_right in pairs:
        feats = _wordnet_features(sent_left, sent_right, res.stats)
        feats.update(_ner_features(sent_left, sent_right))
        rows.append(feats)
    df = pd.DataFrame(rows)
    df["lsa_cosine"] = lsa_cosine(pairs, res)
    return df
