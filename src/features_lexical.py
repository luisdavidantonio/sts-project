"""Lexical, string-similarity, MT-metric, and soft-cardinality feature extractors."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from difflib import SequenceMatcher
from functools import lru_cache
from typing import Callable, Hashable, Sequence

import numpy as np
import pandas as pd
from nltk.stem import PorterStemmer
from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
from rapidfuzz.distance import JaroWinkler, LCSseq, Levenshtein
from sklearn.feature_extraction.text import TfidfVectorizer

from src.preprocessing import CorpusStats, ParsedSentence, fit_train_idf

Pair = tuple[ParsedSentence, ParsedSentence]

_PORTER = PorterStemmer()
_SMOOTH = SmoothingFunction().method1
_NUM_RE = re.compile(r"[\d.,$%]+")
_TICKER_RE = re.compile(r"[A-Z]{2,5}")
_SET_SIM_NAMES: tuple[str, ...] = ("jac", "dice", "ovl", "cmin")


def set_sims(left: set[Hashable], right: set[Hashable]) -> tuple[float, float, float, float]:
    """Return Jaccard, Dice, overlap coefficient (= max containment), and min containment."""
    if not left or not right:
        return (0.0, 0.0, 0.0, 0.0)
    inter = len(left & right)
    cov_left, cov_right = inter / len(left), inter / len(right)
    return (
        inter / len(left | right),
        2.0 * inter / (len(left) + len(right)),
        inter / min(len(left), len(right)),
        min(cov_left, cov_right),
    )


def add_set_sims(
    feats: dict[str, float],
    prefix: str,
    left: set[Hashable],
    right: set[Hashable],
) -> None:
    """Populate feats with all four set-similarity scores under prefix."""
    for name, val in zip(_SET_SIM_NAMES, set_sims(left, right)):
        feats[f"{prefix}_{name}"] = val


def multiset_jaccard(left: Counter[Hashable], right: Counter[Hashable]) -> float:
    """Compute weighted multiset Jaccard similarity between two Counters."""
    den = (left | right).total()
    return (left & right).total() / den if den else 0.0


def counter_cosine(left: Counter[Hashable], right: Counter[Hashable]) -> float:
    """Compute cosine similarity between two frequency Counters."""
    shared = left.keys() & right.keys()
    if not shared:
        return 0.0
    num = sum(left[k] * right[k] for k in shared)
    den = math.sqrt(sum(v * v for v in left.values()) * sum(v * v for v in right.values()))
    return num / den if den else 0.0


def ngrams(seq: Sequence[str], n: int) -> list[tuple[str, ...]]:
    """Generate contiguous n-gram tuples from a token sequence."""
    return [tuple(seq[i : i + n]) for i in range(len(seq) - n + 1)]


def skip_bigrams(seq: Sequence[str], window: int = 3) -> set[tuple[str, str]]:
    """Extract ordered skip-bigrams separated by 1 to (window - 1) tokens."""
    return {(seq[i], seq[j]) for i in range(len(seq)) for j in range(i + 2, min(len(seq), i + window + 1))}


def _merge_with_vocab(tokens: list[str], other_vocab: set[str]) -> list[str]:
    """Merge adjacent token pairs when their concatenation exists in the partner vocabulary."""
    merged: list[str] = []
    idx = 0
    while idx < len(tokens):
        if idx + 1 < len(tokens) and (compound := tokens[idx] + tokens[idx + 1]) in other_vocab:
            merged.append(compound)
            idx += 2
        else:
            merged.append(tokens[idx])
            idx += 1
    return merged


def merge_compounds(left: list[str], right: list[str]) -> tuple[list[str], list[str]]:
    """Join adjacent tokens in either sentence when concatenated as one token in the other."""
    return _merge_with_vocab(left, set(right)), _merge_with_vocab(right, set(left))


def words(sent: ParsedSentence) -> list[str]:
    """Return lowercased non-punctuation tokens."""
    return [sent.lower[i] for i in sent.word_idx()]


def lemmas(sent: ParsedSentence) -> list[str]:
    """Return lowercased non-punctuation lemmas."""
    return [sent.lemmas[i] for i in sent.word_idx()]


@lru_cache(maxsize=None)
def porter_stem(word: str) -> str:
    """Return the cached Porter stem of a word."""
    return _PORTER.stem(word)


def stems(sent: ParsedSentence) -> list[str]:
    """Return Porter stems for all non-punctuation tokens."""
    return [porter_stem(tok) for tok in words(sent)]


VIEWS: dict[str, Callable[[ParsedSentence], list[str]]] = {"word": words, "stem": stems, "lemma": lemmas}


def content_lemmas(sent: ParsedSentence) -> list[str]:
    """Return lemmas of non-stopword, non-punctuation tokens."""
    return [sent.lemmas[i] for i in sent.content_idx()]


def char_string(sent: ParsedSentence) -> str:
    """Join lowercased non-punctuation tokens with single spaces."""
    return " ".join(words(sent))


def weighted_word_coverage(left: list[str], right: list[str], stats: CorpusStats) -> float:
    """Compute TakeLab IC-weighted word coverage symmetrized via harmonic mean."""
    set_left, set_right = set(left), set(right)
    if not set_left or not set_right:
        return 0.0
    shared_ic = sum(stats.ic(tok) for tok in set_left & set_right)
    if shared_ic == 0.0:
        return 0.0
    den_left = sum(stats.ic(tok) for tok in set_left)
    den_right = sum(stats.ic(tok) for tok in set_right)
    cov_left = shared_ic / den_right if den_right else 0.0
    cov_right = shared_ic / den_left if den_left else 0.0
    return 2.0 * cov_left * cov_right / (cov_left + cov_right) if (cov_left + cov_right) else 0.0


def longest_common_substring(left: str, right: str) -> int:
    """Return the length of the longest contiguous shared character substring."""
    if not left or not right:
        return 0
    return SequenceMatcher(None, left, right, autojunk=False).find_longest_match(0, len(left), 0, len(right)).size


def greedy_string_tiling(left: list[str], right: list[str], min_match: int = 2) -> float:
    """Compute Wise (1996) greedy string tiling token coverage normalized by mean length."""
    if not left or not right:
        return 0.0
    positions_right: dict[str, list[int]] = defaultdict(list)
    for j, tok in enumerate(right):
        positions_right[tok].append(j)

    marked_left, marked_right = [False] * len(left), [False] * len(right)
    tiled = 0
    while True:
        max_len = min_match - 1
        matches: list[tuple[int, int]] = []
        for i, tok in enumerate(left):
            if marked_left[i]:
                continue
            for j in positions_right.get(tok, ()):
                if marked_right[j]:
                    continue
                k = 1
                while (
                    i + k < len(left)
                    and j + k < len(right)
                    and left[i + k] == right[j + k]
                    and not marked_left[i + k]
                    and not marked_right[j + k]
                ):
                    k += 1
                if k > max_len:
                    max_len, matches = k, [(i, j)]
                elif k == max_len and k >= min_match:
                    matches.append((i, j))
        if max_len < min_match:
            break
        for i, j in matches:
            if any(marked_left[i : i + max_len]) or any(marked_right[j : j + max_len]):
                continue
            marked_left[i : i + max_len] = [True] * max_len
            marked_right[j : j + max_len] = [True] * max_len
            tiled += max_len
    return 2.0 * tiled / (len(left) + len(right))


@lru_cache(maxsize=None)
def _char_qgrams(word: str, q: int = 3) -> frozenset[str]:
    """Return boundary-padded character q-grams for a single token."""
    padded = f"#{word}#"
    return frozenset(padded[i : i + q] for i in range(max(1, len(padded) - q + 1)))


def soft_cardinality(
    left: list[str], right: list[str], stats: CorpusStats, p: float = 2.0
) -> tuple[float, float, float, float]:
    """Compute Jimenez et al. (2012) soft cardinality Jaccard, Dice, and directional containment."""
    if not left or not right:
        return (0.0, 0.0, 0.0, 0.0)
    vocab = list(dict.fromkeys(left + right))
    grams = [_char_qgrams(word) for word in vocab]
    n_vocab = len(vocab)
    sim = np.eye(n_vocab, dtype=float)
    for i in range(n_vocab):
        gi = grams[i]
        for j in range(i + 1, n_vocab):
            inter = len(gi & grams[j])
            if inter:
                sim[i, j] = sim[j, i] = 2.0 * inter / (len(gi) + len(grams[j]))
    sim **= p
    index = {word: i for i, word in enumerate(vocab)}
    weights = np.array([stats.idf(word) for word in vocab], dtype=float)

    def _soft_card(tokens: list[str]) -> float:
        """Compute soft cardinality for one token list over the shared similarity matrix."""
        ids = [index[tok] for tok in set(tokens)]
        return float((weights[ids] / sim[np.ix_(ids, ids)].sum(axis=1)).sum())

    card_left = _soft_card(left)
    card_right = _soft_card(right)
    card_union = float((weights / sim.sum(axis=1)).sum())
    inter = max(card_left + card_right - card_union, 0.0)
    return (
        inter / card_union if card_union else 0.0,
        2.0 * inter / (card_left + card_right) if (card_left + card_right) else 0.0,
        inter / card_left if card_left else 0.0,
        inter / card_right if card_right else 0.0,
    )


def chrf(hyp: str, ref: str, max_n: int = 6, beta: float = 2.0) -> float:
    """Compute directional character n-gram F-score between hypothesis and reference strings."""
    hyp_chars, ref_chars = hyp.replace(" ", ""), ref.replace(" ", "")
    precs: list[float] = []
    recs: list[float] = []
    for n in range(1, max_n + 1):
        hyp_ng = Counter(hyp_chars[i : i + n] for i in range(len(hyp_chars) - n + 1))
        ref_ng = Counter(ref_chars[i : i + n] for i in range(len(ref_chars) - n + 1))
        if not hyp_ng or not ref_ng:
            continue
        matched = (hyp_ng & ref_ng).total()
        precs.append(matched / hyp_ng.total())
        recs.append(matched / ref_ng.total())
    if not precs:
        return 0.0
    mean_p, mean_r = float(np.mean(precs)), float(np.mean(recs))
    beta2 = beta**2
    return (1.0 + beta2) * mean_p * mean_r / (beta2 * mean_p + mean_r) if (mean_p + mean_r) else 0.0


def bleu(left: list[str], right: list[str]) -> float:
    """Compute symmetric smoothed sentence-level BLEU score."""
    if not left or not right:
        return 0.0
    return 0.5 * (
        sentence_bleu([right], left, smoothing_function=_SMOOTH)
        + sentence_bleu([left], right, smoothing_function=_SMOOTH)
    )


def _to_number(token: str) -> float | None:
    """Parse a numeric token into a 2-decimal rounded float, or None."""
    cleaned = token.replace(",", "").replace("$", "").replace("%", "")
    try:
        return round(float(cleaned), 2)
    except ValueError:
        return None


def numbers(sent: ParsedSentence) -> set[float]:
    """Extract numeric literals found in a parsed sentence."""
    found: set[float] = set()
    for idx, token in enumerate(sent.tokens):
        if sent.like_num[idx] or _NUM_RE.fullmatch(token):
            val = _to_number(token)
            if val is not None:
                found.add(val)
    return found


def capitalized(sent: ParsedSentence) -> set[str]:
    """Extract non-sentence-initial capitalized word tokens."""
    return {sent.tokens[i].lower() for i in range(1, len(sent)) if sent.tokens[i][:1].isupper() and not sent.is_punct[i]}


def tickers(sent: ParsedSentence) -> set[str]:
    """Extract uppercase 2-5 letter acronyms or stock-ticker symbols."""
    return {tok for tok in sent.tokens if _TICKER_RE.fullmatch(tok)}


def _flag_overlap(left: set[Hashable], right: set[Hashable]) -> float:
    """Return Dice overlap for non-empty sets and 1.0 when both sets are empty."""
    if not left and not right:
        return 1.0
    return 2.0 * len(left & right) / (len(left) + len(right))


@dataclass
class LexicalResources:
    """Train-only statistics and TF-IDF vectorizers used by lexical features."""

    stats: dict[str, CorpusStats]
    tfidf_lemma: TfidfVectorizer
    tfidf_char: TfidfVectorizer


def fit_lexical_resources(train_parses: Sequence[ParsedSentence], stats: dict[str, CorpusStats]) -> LexicalResources:
    """Fit lemma and character-ngram TF-IDF vectorizers strictly on training parses."""
    docs_lemma = [" ".join(lemmas(sent)) for sent in train_parses]
    docs_char = [char_string(sent) for sent in train_parses]
    tfidf_lemma = TfidfVectorizer(token_pattern=r"\S+", sublinear_tf=True).fit(docs_lemma)
    tfidf_char = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True).fit(docs_char)
    return LexicalResources(stats=stats, tfidf_lemma=tfidf_lemma, tfidf_char=tfidf_char)


def _rowwise_cosine(vectorizer: TfidfVectorizer, left_docs: list[str], right_docs: list[str]) -> np.ndarray:
    """Compute pairwise cosine similarity between L2-normalized TF-IDF matrices."""
    mat_left = vectorizer.transform(left_docs)
    mat_right = vectorizer.transform(right_docs)
    return np.asarray(mat_left.multiply(mat_right).sum(axis=1)).ravel()


@dataclass(frozen=True)
class _PairViews:
    """Precomputed token, stem, lemma, content, and surface views for a sentence pair."""

    words_left: list[str]
    words_right: list[str]
    stems_left: list[str]
    stems_right: list[str]
    lemmas_left: list[str]
    lemmas_right: list[str]
    content_left: list[str]
    content_right: list[str]
    str_left: str
    str_right: str


def _build_pair_views(
    sent_left: ParsedSentence,
    sent_right: ParsedSentence,
    raw_words_left: list[str],
    raw_words_right: list[str],
    raw_lemmas_left: list[str],
    raw_lemmas_right: list[str],
    str_left: str,
    str_right: str,
) -> _PairViews:
    """Build compound-merged word, stem, lemma, content, and string views for one pair."""
    words_left, words_right = merge_compounds(raw_words_left, raw_words_right)
    merged_lemmas_left, merged_lemmas_right = merge_compounds(raw_lemmas_left, raw_lemmas_right)
    stems_left, stems_right = merge_compounds(
        [porter_stem(tok) for tok in raw_words_left],
        [porter_stem(tok) for tok in raw_words_right],
    )
    return _PairViews(
        words_left=words_left,
        words_right=words_right,
        stems_left=stems_left,
        stems_right=stems_right,
        lemmas_left=merged_lemmas_left,
        lemmas_right=merged_lemmas_right,
        content_left=content_lemmas(sent_left),
        content_right=content_lemmas(sent_right),
        str_left=str_left,
        str_right=str_right,
    )


def _ngram_features(views: _PairViews) -> dict[str, float]:
    """Compute word, stem, lemma, content, skip-bigram, and character n-gram features."""
    feats: dict[str, float] = {}
    configs = (
        ("word", views.words_left, views.words_right, (1, 2, 3, 4)),
        ("stem", views.stems_left, views.stems_right, (1, 2)),
        ("lemma", views.lemmas_left, views.lemmas_right, (1, 2, 3, 4)),
        ("content", views.content_left, views.content_right, (1, 2)),
    )
    for rep, seq_a, seq_b, sizes in configs:
        for n in sizes:
            add_set_sims(feats, f"lex_{rep}{n}", set(ngrams(seq_a, n)), set(ngrams(seq_b, n)))
    add_set_sims(feats, "lex_skip2", skip_bigrams(views.lemmas_left), skip_bigrams(views.lemmas_right))
    for n in (2, 3, 4, 5):
        grams_a = Counter(views.str_left[i : i + n] for i in range(len(views.str_left) - n + 1))
        grams_b = Counter(views.str_right[i : i + n] for i in range(len(views.str_right) - n + 1))
        feats[f"lex_char{n}_jac"] = set_sims(set(grams_a), set(grams_b))[0]
        feats[f"lex_char{n}_cos"] = counter_cosine(grams_a, grams_b)
    return feats


def _string_features(views: _PairViews, stats: dict[str, CorpusStats]) -> dict[str, float]:
    """Compute weighted coverage, string/edit distances, soft cardinality, chrF, and BLEU."""
    feats: dict[str, float] = {
        "lex_wwc_word": weighted_word_coverage(views.words_left, views.words_right, stats["lower"]),
        "lex_wwc_lemma": weighted_word_coverage(views.lemmas_left, views.lemmas_right, stats["lemma"]),
    }
    lcs_sub = longest_common_substring(views.str_left, views.str_right)
    feats["lex_lcstr_min"] = lcs_sub / max(1, min(len(views.str_left), len(views.str_right)))
    feats["lex_lcstr_max"] = lcs_sub / max(1, max(len(views.str_left), len(views.str_right)))
    feats["lex_lcs_tok"] = LCSseq.normalized_similarity(views.words_left, views.words_right)
    feats["lex_lcs_char"] = LCSseq.normalized_similarity(views.str_left, views.str_right)
    feats["lex_lev_char"] = Levenshtein.normalized_similarity(views.str_left, views.str_right)
    feats["lex_lev_tok"] = Levenshtein.normalized_similarity(views.words_left, views.words_right)
    feats["lex_jaro_winkler"] = JaroWinkler.similarity(views.str_left, views.str_right)
    feats["lex_gst"] = greedy_string_tiling(views.words_left, views.words_right)

    sc_jac, sc_dice, sc_c1, sc_c2 = soft_cardinality(views.words_left, views.words_right, stats["lower"])
    feats["lex_softcard_jac"] = sc_jac
    feats["lex_softcard_dice"] = sc_dice
    feats["lex_softcard_cmin"] = min(sc_c1, sc_c2)
    feats["lex_chrf"] = 0.5 * (chrf(views.str_left, views.str_right) + chrf(views.str_right, views.str_left))
    feats["lex_bleu"] = bleu(views.words_left, views.words_right)
    return feats


def _surface_features(
    sent_left: ParsedSentence,
    sent_right: ParsedSentence,
    views: _PairViews,
    lemma_stats: CorpusStats,
) -> dict[str, float]:
    """Compute length/IC differences, number overlap, capitalized/ticker overlap, and exact match."""
    n_left, n_right = len(views.words_left), len(views.words_right)
    ic_left = sum(lemma_stats.ic(tok) for tok in views.lemmas_left)
    ic_right = sum(lemma_stats.ic(tok) for tok in views.lemmas_right)
    nums_left, nums_right = numbers(sent_left), numbers(sent_right)
    return {
        "lex_len_log_sum": math.log1p(n_left + n_right),
        "lex_len_absdiff": abs(n_left - n_right) / max(1, n_left + n_right),
        "lex_len_ratio": min(n_left, n_right) / max(1, n_left, n_right),
        "lex_content_diff": abs(len(views.content_left) - len(views.content_right))
        / max(1, len(views.content_left) + len(views.content_right)),
        "lex_ic_diff": abs(ic_left - ic_right) / max(1e-9, ic_left + ic_right),
        "lex_num_log": math.log1p(len(nums_left) + len(nums_right)),
        "lex_num_overlap": _flag_overlap(nums_left, nums_right),
        "lex_num_subset": float(nums_left <= nums_right or nums_right <= nums_left),
        "lex_caps_overlap": _flag_overlap(capitalized(sent_left), capitalized(sent_right)),
        "lex_ticker_overlap": _flag_overlap(tickers(sent_left), tickers(sent_right)),
        "lex_exact_match": float(views.str_left == views.str_right),
    }


def extract_lexical_features(pairs: Sequence[Pair], res: LexicalResources) -> pd.DataFrame:
    """Compute all lexical features for a sequence of parsed sentence pairs."""
    words_left_list = [words(left) for left, _ in pairs]
    words_right_list = [words(right) for _, right in pairs]
    str_left_list = [" ".join(toks) for toks in words_left_list]
    str_right_list = [" ".join(toks) for toks in words_right_list]
    lem_left_list = [lemmas(left) for left, _ in pairs]
    lem_right_list = [lemmas(right) for _, right in pairs]

    rows: list[dict[str, float]] = []
    for (left, right), wl, wr, ll, lr, sl, sr in zip(
        pairs, words_left_list, words_right_list, lem_left_list, lem_right_list, str_left_list, str_right_list
    ):
        views = _build_pair_views(left, right, wl, wr, ll, lr, sl, sr)
        feats = _ngram_features(views)
        feats.update(_string_features(views, res.stats))
        feats.update(_surface_features(left, right, views, res.stats["lemma"]))
        rows.append(feats)

    df = pd.DataFrame(rows)
    df["lex_tfidf_lemma_cos"] = _rowwise_cosine(
        res.tfidf_lemma, [" ".join(toks) for toks in lem_left_list], [" ".join(toks) for toks in lem_right_list]
    )
    df["lex_tfidf_char_cos"] = _rowwise_cosine(res.tfidf_char, str_left_list, str_right_list)
    return df


LEXICAL_TRAIN_FITTED_COLS: tuple[str, ...] = (
    "lex_wwc_word",
    "lex_wwc_lemma",
    "lex_softcard_jac",
    "lex_softcard_dice",
    "lex_softcard_cmin",
    "lex_ic_diff",
    "lex_tfidf_lemma_cos",
    "lex_tfidf_char_cos",
)


def extract_lexical_train_fitted(pairs: Sequence[Pair], res: LexicalResources) -> pd.DataFrame:
    """Recompute only the train-fitted lexical features (IDF/IC/TF-IDF) for leak-free CV folds."""
    words_left_list = [words(left) for left, _ in pairs]
    words_right_list = [words(right) for _, right in pairs]
    str_left_list = [" ".join(toks) for toks in words_left_list]
    str_right_list = [" ".join(toks) for toks in words_right_list]
    lem_left_list = [lemmas(left) for left, _ in pairs]
    lem_right_list = [lemmas(right) for _, right in pairs]

    lower_stats, lemma_stats = res.stats["lower"], res.stats["lemma"]
    rows: list[dict[str, float]] = []
    for wl, wr, ll, lr in zip(words_left_list, words_right_list, lem_left_list, lem_right_list):
        m_wl, m_wr = merge_compounds(wl, wr)
        m_ll, m_lr = merge_compounds(ll, lr)
        sc_jac, sc_dice, sc_c1, sc_c2 = soft_cardinality(m_wl, m_wr, lower_stats)
        ic_left = sum(lemma_stats.ic(tok) for tok in m_ll)
        ic_right = sum(lemma_stats.ic(tok) for tok in m_lr)
        rows.append(
            {
                "lex_wwc_word": weighted_word_coverage(m_wl, m_wr, lower_stats),
                "lex_wwc_lemma": weighted_word_coverage(m_ll, m_lr, lemma_stats),
                "lex_softcard_jac": sc_jac,
                "lex_softcard_dice": sc_dice,
                "lex_softcard_cmin": min(sc_c1, sc_c2),
                "lex_ic_diff": abs(ic_left - ic_right) / max(1e-9, ic_left + ic_right),
            }
        )

    df = pd.DataFrame(rows)
    df["lex_tfidf_lemma_cos"] = _rowwise_cosine(
        res.tfidf_lemma, [" ".join(toks) for toks in lem_left_list], [" ".join(toks) for toks in lem_right_list]
    )
    df["lex_tfidf_char_cos"] = _rowwise_cosine(res.tfidf_char, str_left_list, str_right_list)
    return df


def extract_view_features(
    pairs: Sequence[Pair], view: str, train_parses: Sequence[ParsedSentence]
) -> pd.DataFrame:
    """Compute the same lexical overlap recipe on one text view for the T03 ablation."""
    view_fn = VIEWS[view]
    stats = fit_train_idf([view_fn(sent) for sent in train_parses])
    vectorizer = TfidfVectorizer(token_pattern=r"\S+", sublinear_tf=True).fit(
        [" ".join(view_fn(sent)) for sent in train_parses]
    )

    docs_left: list[str] = []
    docs_right: list[str] = []
    rows: list[dict[str, float]] = []
    for sent_left, sent_right in pairs:
        raw_left, raw_right = view_fn(sent_left), view_fn(sent_right)
        docs_left.append(" ".join(raw_left))
        docs_right.append(" ".join(raw_right))
        seq_left, seq_right = merge_compounds(raw_left, raw_right)
        feats: dict[str, float] = {}
        for n in (1, 2, 3, 4):
            add_set_sims(feats, f"{view}{n}", set(ngrams(seq_left, n)), set(ngrams(seq_right, n)))
        add_set_sims(feats, f"{view}_skip2", skip_bigrams(seq_left), skip_bigrams(seq_right))
        feats[f"{view}_wwc"] = weighted_word_coverage(seq_left, seq_right, stats)
        feats[f"{view}_lcs"] = LCSseq.normalized_similarity(seq_left, seq_right)
        rows.append(feats)

    df = pd.DataFrame(rows)
    df[f"{view}_tfidf_cos"] = _rowwise_cosine(vectorizer, docs_left, docs_right)
    return df
