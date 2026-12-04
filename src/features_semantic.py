"""WordNet, WSD, NER, and train-only LSA semantic feature extractors."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Callable, Mapping, Sequence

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
def _word_sims_static_ordered(lemma_a: str, lemma_b: str, pos: str) -> tuple[float, float, float]:
    """Compute IC-independent max-over-synsets (path, wup, lch) scaled to [0, 1] for ordered lemmas."""
    synsets_a, synsets_b = _synsets(lemma_a, pos), _synsets(lemma_b, pos)
    if not synsets_a or not synsets_b:
        return (0.0, 0.0, 0.0)
    if set(synsets_a) & set(synsets_b):
        return (1.0, 1.0, 1.0)

    best_path = best_wup = best_lch = 0.0
    is_hier = pos in ("n", "v")
    for syn_a in synsets_a:
        for syn_b in synsets_b:
            path_val = syn_a.path_similarity(syn_b) or 0.0
            if not is_hier:
                wup_val = lch_val = path_val
            else:
                wup_val = syn_a.wup_similarity(syn_b) or 0.0
                lch_val = (syn_a.lch_similarity(syn_b) or 0.0) / _LCH_MAX[pos]
            if path_val > best_path:
                best_path = path_val
            if wup_val > best_wup:
                best_wup = wup_val
            if lch_val > best_lch:
                best_lch = lch_val
    return (best_path, best_wup, best_lch)


@lru_cache(maxsize=None)
def _common_hypernym_offsets(syn_a: Any, syn_b: Any) -> tuple[int, ...]:
    """Cache WordNet common-hypernym offsets for a synset pair (taxonomy is static)."""
    return tuple(sub.offset() for sub in syn_a.common_hypernyms(syn_b))


def _ic_value(icpos: Mapping[int, float], offset: int, root: float) -> float:
    """Compute NLTK-identical information content -log(count / root) for one synset offset."""
    count = icpos.get(offset, 0.0)
    return 1e300 if count == 0.0 else -math.log(count / root)


def _word_sims_ic_ordered(
    lemma_a: str,
    lemma_b: str,
    pos: str,
    ic_table: dict[str, Any] | None,
    ic_max: dict[str, float],
    ic_cache: dict[tuple[str, str, str], tuple[float, float]],
) -> tuple[float, float]:
    """Compute IC-dependent max-over-synsets (lin, res) scaled to [0, 1] with a per-IC cache."""
    key = (lemma_a, lemma_b, pos)
    cached = ic_cache.get(key)
    if cached is not None:
        return cached

    synsets_a, synsets_b = _synsets(lemma_a, pos), _synsets(lemma_b, pos)
    if not synsets_a or not synsets_b:
        val = (0.0, 0.0)
    elif set(synsets_a) & set(synsets_b):
        val = (1.0, 1.0)
    elif pos not in ("n", "v"):
        path_val = _word_sims_static_ordered(lemma_a, lemma_b, pos)[0]
        val = (path_val, path_val)
    elif ic_table is None:
        val = (0.0, 0.0)
    else:
        icpos = ic_table.get(pos)
        root = float(icpos.get(0, 0.0)) if icpos else 0.0
        if not icpos or root <= 0.0:
            val = (0.0, 0.0)
        else:
            best_lin = best_res = 0.0
            denom = ic_max[pos]
            for syn_a in synsets_a:
                ic1 = _ic_value(icpos, syn_a.offset(), root)
                for syn_b in synsets_b:
                    ic2 = _ic_value(icpos, syn_b.offset(), root)
                    sub_offsets = _common_hypernym_offsets(syn_a, syn_b)
                    if not sub_offsets:
                        lcs_ic = 0.0
                    else:
                        min_cnt = min(icpos.get(off, 0.0) for off in sub_offsets)
                        lcs_ic = 1e300 if min_cnt == 0.0 else -math.log(min_cnt / root)
                    ic_sum = ic1 + ic2
                    lin_val = min(1.0, (2.0 * lcs_ic) / ic_sum) if ic_sum > 0.0 else 0.0
                    res_val = min(1.0, lcs_ic / denom) if denom > 0.0 else 0.0
                    if lin_val > best_lin:
                        best_lin = lin_val
                    if res_val > best_res:
                        best_res = res_val
            val = (best_lin, best_res)
    ic_cache[key] = val
    return val


def _word_sims(
    lemma_a: str,
    lemma_b: str,
    pos: str,
    ic_table: dict[str, Any] | None,
    ic_max: dict[str, float],
    ic_cache: dict[tuple[str, str, str], tuple[float, float]],
) -> tuple[float, ...]:
    """Compute symmetric WordNet similarity tuple between two lemmas of the same POS."""
    if lemma_a == lemma_b:
        return (1.0,) * len(MEASURES)
    lo, hi = (lemma_a, lemma_b) if lemma_a <= lemma_b else (lemma_b, lemma_a)
    path_val, wup_val, lch_val = _word_sims_static_ordered(lo, hi, pos)
    lin_val, res_val = _word_sims_ic_ordered(lo, hi, pos, ic_table, ic_max, ic_cache)
    return (path_val, wup_val, lch_val, lin_val, res_val)


def _content_words(sent: ParsedSentence) -> list[tuple[str, str]]:
    """Extract (lemma, WordNet POS) pairs for non-stopword content tokens."""
    return [(sent.lemmas[i], WN_POS[sent.pos[i]]) for i in sent.content_idx() if sent.pos[i] in WN_POS]


def _sim_matrix(
    words_left: list[tuple[str, str]],
    words_right: list[tuple[str, str]],
    ic_table: dict[str, Any] | None,
    ic_max: dict[str, float],
    ic_cache: dict[tuple[str, str, str], tuple[float, float]],
) -> np.ndarray:
    """Build a (len_left, len_right, n_measures) WordNet similarity tensor."""
    matrix = np.zeros((len(words_left), len(words_right), len(MEASURES)), dtype=float)
    for i, (lem_a, pos_a) in enumerate(words_left):
        for j, (lem_b, pos_b) in enumerate(words_right):
            if pos_a == pos_b:
                matrix[i, j] = _word_sims(lem_a, lem_b, pos_a, ic_table, ic_max, ic_cache)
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
    """Disambiguate each content word with simplified Lesk, aligned 1-to-1 with content (None if unresolved)."""
    return tuple(lesk(context, lemma, pos) if _synsets(lemma, pos) else None for lemma, pos in content)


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


@lru_cache(maxsize=None)
def _synset_path_sim(syn_a: Any, syn_b: Any) -> float:
    """Cache symmetric WordNet path_similarity between two synsets."""
    return float(syn_a.path_similarity(syn_b) or 0.0)


def _lesk_path_sim(
    words_left: list[tuple[str, str]],
    words_right: list[tuple[str, str]],
    lesk_left: list[Any],
    lesk_right: list[Any],
    idf_left: np.ndarray,
    idf_right: np.ndarray,
) -> float:
    """Compute IDF-weighted bidirectional Lesk path similarity with exact-lemma fallback."""
    if not words_left or not words_right:
        return 0.0
    lesk_mat = np.zeros((len(words_left), len(words_right), 1), dtype=float)
    for i, ((lem_a, pos_a), syn_a) in enumerate(zip(words_left, lesk_left)):
        for j, ((lem_b, pos_b), syn_b) in enumerate(zip(words_right, lesk_right)):
            if lem_a == lem_b:
                lesk_mat[i, j, 0] = 1.0
            elif pos_a == pos_b and syn_a is not None and syn_b is not None:
                lo, hi = (syn_a, syn_b) if syn_a.name() <= syn_b.name() else (syn_b, syn_a)
                lesk_mat[i, j, 0] = _synset_path_sim(lo, hi)
    return float(mihalcea(lesk_mat, idf_left, idf_right)[0])


def _wordnet_features(
    sent_left: ParsedSentence,
    sent_right: ParsedSentence,
    stats: CorpusStats,
    ic_table: dict[str, Any] | None,
    ic_max: dict[str, float],
    ic_cache: dict[tuple[str, str, str], tuple[float, float]],
) -> dict[str, float]:
    """Compute WordNet similarity, PWN, greedy alignment, relation, and Lesk WSD features."""
    feats: dict[str, float] = {}
    words_left, words_right = _content_words(sent_left), _content_words(sent_right)
    idf_left = np.array([stats.idf(lem) for lem, _ in words_left], dtype=float)
    idf_right = np.array([stats.idf(lem) for lem, _ in words_right], dtype=float)
    matrix = _sim_matrix(words_left, words_right, ic_table, ic_max, ic_cache)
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
    feats["sem_lesk_path"] = _lesk_path_sim(words_left, words_right, lesk_left, lesk_right, idf_left, idf_right)
    return feats


SEMANTIC_TRAIN_FITTED_COLS: tuple[str, ...] = (
    "sem_mihalcea_path",
    "sem_mihalcea_wup",
    "sem_mihalcea_lch",
    "sem_mihalcea_lin",
    "sem_mihalcea_res",
    "sem_glao",
    "sem_lesk_path",
)
LSA_TRAIN_FITTED_COLS: tuple[str, ...] = ("lsa_cosine",)


@dataclass
class SemanticResources:
    """Train-only corpus stats, LSA space, and WordNet IC needed for semantic extraction."""

    stats: CorpusStats
    lsa_vectorizer: TfidfVectorizer | None = None
    lsa: TruncatedSVD | None = None
    wordnet_ic: dict[str, Any] | None = None


def fit_semantic_resources(
    train_parses: Sequence[ParsedSentence],
    stats: CorpusStats,
    n_components: int = 100,
    fit_ic: bool = True,
    fit_lsa: bool = True,
) -> SemanticResources:
    """Fit WordNet IC and/or a train-only TF-IDF TruncatedSVD space."""
    ic_table = fit_wordnet_ic(train_parses) if fit_ic else None
    vectorizer: TfidfVectorizer | None = None
    svd: TruncatedSVD | None = None
    if fit_lsa:
        vectorizer = TfidfVectorizer(token_pattern=r"\S+", sublinear_tf=True, stop_words="english")
        matrix = vectorizer.fit_transform([" ".join(lemmas(sent)) for sent in train_parses])
        n_comp = min(n_components, max(1, min(matrix.shape) - 1))
        svd = TruncatedSVD(n_components=n_comp, random_state=RANDOM_SEED).fit(matrix)
    return SemanticResources(stats=stats, lsa_vectorizer=vectorizer, lsa=svd, wordnet_ic=ic_table)


def lsa_cosine(pairs: Sequence[Pair], res: SemanticResources) -> np.ndarray:
    """Compute cosine similarity in the train-only TruncatedSVD LSA space."""
    if res.lsa_vectorizer is None or res.lsa is None:
        return np.zeros(len(pairs), dtype=float)
    vec_left = res.lsa.transform(res.lsa_vectorizer.transform([" ".join(lemmas(left)) for left, _ in pairs]))
    vec_right = res.lsa.transform(res.lsa_vectorizer.transform([" ".join(lemmas(right)) for _, right in pairs]))
    num = (vec_left * vec_right).sum(axis=1)
    den = np.linalg.norm(vec_left, axis=1) * np.linalg.norm(vec_right, axis=1)
    return np.divide(num, den, out=np.zeros_like(num), where=den > 0)


def extract_semantic_train_fitted(
    pairs: Sequence[Pair],
    res: SemanticResources,
    include_semantic: bool = True,
    include_lsa: bool = True,
) -> pd.DataFrame:
    """Recompute only train-fitted semantic/LSA features (IDF, WordNet IC, LSA) for leak-free CV folds."""
    cols_data: dict[str, Any] = {}
    if include_semantic:
        ic_table = res.wordnet_ic
        ic_max = _compute_ic_max(ic_table) if ic_table is not None else {"n": 15.0, "v": 15.0}
        ic_cache: dict[tuple[str, str, str], tuple[float, float]] = {}
        rows: list[dict[str, float]] = []
        for sent_left, sent_right in pairs:
            words_left, words_right = _content_words(sent_left), _content_words(sent_right)
            idf_left = np.array([res.stats.idf(lem) for lem, _ in words_left], dtype=float)
            idf_right = np.array([res.stats.idf(lem) for lem, _ in words_right], dtype=float)
            matrix = _sim_matrix(words_left, words_right, ic_table, ic_max, ic_cache)
            feats = {f"sem_mihalcea_{name}": float(val) for name, val in zip(MEASURES, mihalcea(matrix, idf_left, idf_right))}
            feats["sem_glao"] = greedy_align(matrix[..., 1], idf_left, idf_right) if matrix.size else 0.0
            lesk_left, lesk_right = _lesk_senses(sent_left, words_left), _lesk_senses(sent_right, words_right)
            feats["sem_lesk_path"] = _lesk_path_sim(words_left, words_right, lesk_left, lesk_right, idf_left, idf_right)
            rows.append(feats)
        df = pd.DataFrame(rows)
    else:
        df = pd.DataFrame(index=range(len(pairs)))

    if include_lsa:
        cols_data["lsa_cosine"] = lsa_cosine(pairs, res)
        for key, val in cols_data.items():
            df[key] = val
    return df


def extract_semantic_features(pairs: Sequence[Pair], res: SemanticResources) -> pd.DataFrame:
    """Extract WordNet similarities, greedy alignment, antonyms, Lesk WSD, NER, and LSA cosine."""
    ic_table = res.wordnet_ic if res.wordnet_ic is not None else _IC
    ic_max = _compute_ic_max(ic_table) if ic_table is not None else _IC_MAX
    ic_cache: dict[tuple[str, str, str], tuple[float, float]] = {}

    rows: list[dict[str, float]] = []
    for sent_left, sent_right in pairs:
        feats = _wordnet_features(sent_left, sent_right, res.stats, ic_table, ic_max, ic_cache)
        feats.update(_ner_features(sent_left, sent_right))
        rows.append(feats)
    df = pd.DataFrame(rows)
    df["lsa_cosine"] = lsa_cosine(pairs, res)
    return df
