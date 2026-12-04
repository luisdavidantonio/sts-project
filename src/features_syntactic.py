"""Delexicalized syntactic and lexicalized dependency-role feature extractors."""

from __future__ import annotations

from collections import Counter
from functools import lru_cache
from typing import Sequence

import pandas as pd
from nltk import RegexpParser
from rapidfuzz.distance import LCSseq

from src.features_lexical import Pair, add_set_sims, counter_cosine, multiset_jaccard, ngrams, set_sims
from src.preprocessing import CorpusStats, ParsedSentence

COARSE_TAGS: tuple[str, ...] = ("NOUN", "VERB", "ADJ", "ADV", "PROPN", "NUM", "PRON", "ADP", "DET", "AUX")
SUBJ: set[str] = {"nsubj", "nsubjpass", "csubj", "expl"}
OBJ: set[str] = {"dobj", "obj", "pobj", "attr", "iobj", "dative", "oprd"}
CLAUSAL: set[str] = {"ccomp", "xcomp", "advcl", "relcl", "acl", "conj", "parataxis"}

# Lecture T07-style regular-expression chunker over Penn Treebank tags (no word identities).
CHUNK_GRAMMAR: str = r"""
NP: {<DT|PDT|PRP\$|CD>*<JJ.*|VBN|VBG>*<NN.*>+}
    {<PRP>}
PP: {<IN|TO><NP>}
VP: {<MD>?<RB.*>?<VB.*>+<RP>?}
"""
_CHUNKER = RegexpParser(CHUNK_GRAMMAR)


@lru_cache(maxsize=None)
def chunk_sequence(tags: tuple[str, ...]) -> tuple[str, ...]:
    """Return top-level NP/PP/VP chunk labels in sequence order from PTB POS tags."""
    if not tags:
        return ()
    tree = _CHUNKER.parse([(str(idx), tag) for idx, tag in enumerate(tags)])
    return tuple(child.label() for child in tree if hasattr(child, "label"))


def _syn_harmonic(cov_a: float, cov_b: float) -> float:
    """Return the harmonic mean of two coverage ratios."""
    return 2.0 * cov_a * cov_b / (cov_a + cov_b) if (cov_a + cov_b) else 0.0


def _norm_diff(left: float, right: float) -> float:
    """Compute smoothed normalized absolute difference |left - right| / (left + right + 1)."""
    return abs(left - right) / (left + right + 1)


def depth(sent: ParsedSentence) -> int:
    """Return the maximum dependency-tree depth of a parsed sentence."""
    memo: dict[int, int] = {}
    best = 0
    for idx in range(len(sent)):
        chain: list[int] = []
        curr = idx
        seen: set[int] = set()
        while curr not in memo and sent.heads[curr] != curr and curr not in seen:
            seen.add(curr)
            chain.append(curr)
            curr = sent.heads[curr]
        if curr not in memo and sent.heads[curr] == curr:
            memo[curr] = 0
        base = memo.get(curr, 0)
        for offset, node in enumerate(reversed(chain), start=1):
            memo[node] = base + offset
        best = max(best, memo.get(idx, 0))
    return best


def root_index(sent: ParsedSentence) -> int:
    """Return the token index of the ROOT dependency node, or 0 if absent."""
    if len(sent) == 0:
        return 0
    for idx, dep in enumerate(sent.deps):
        if dep == "ROOT":
            return idx
    return 0


def dep_triples(sent: ParsedSentence, kind: str) -> list[tuple[str, ...]]:
    """Extract syntactic dependency triples of kind 'delex', 'labeled', 'unlabeled', or 'content'."""
    triples: list[tuple[str, ...]] = []
    for idx in range(len(sent)):
        head = sent.heads[idx]
        if sent.is_punct[idx] or head == idx:
            continue
        if kind == "delex":
            triples.append((sent.deps[idx], sent.pos[head], sent.pos[idx]))
        elif kind == "labeled":
            triples.append((sent.deps[idx], sent.lemmas[head], sent.lemmas[idx]))
        elif kind == "unlabeled":
            triples.append((sent.lemmas[head], sent.lemmas[idx]))
        elif kind == "content" and not (sent.is_stop[idx] or sent.is_stop[head]):
            triples.append((sent.deps[idx], sent.lemmas[head], sent.lemmas[idx]))
    return triples


def weighted_relation_coverage(
    rels_left: list[tuple[str, ...]], rels_right: list[tuple[str, ...]], stats: CorpusStats
) -> float:
    """Compute TakeLab-style IDF-weighted dependency relation coverage (wdrc)."""
    set_left, set_right = set(rels_left), set(rels_right)
    if not set_left or not set_right:
        return 0.0
    inter = set_left & set_right
    if not inter:
        return 0.0

    def _rel_weight(rel: tuple[str, ...]) -> float:
        """Compute IDF weight of a dependency relation from its two lemmas."""
        return stats.idf(rel[-2]) + stats.idf(rel[-1])

    shared_weight = sum(_rel_weight(rel) for rel in inter)
    den_left = sum(_rel_weight(rel) for rel in set_left)
    den_right = sum(_rel_weight(rel) for rel in set_right)
    cov_left = shared_weight / den_right if den_right else 0.0
    cov_right = shared_weight / den_left if den_left else 0.0
    return _syn_harmonic(cov_left, cov_right)


def role_lemmas(sent: ParsedSentence, roles: set[str]) -> set[str]:
    """Return lemmas whose dependency relation belongs to the given syntactic role set."""
    return {sent.lemmas[i] for i in range(len(sent)) if sent.deps[i] in roles}


def _delex_features(sent_left: ParsedSentence, sent_right: ParsedSentence) -> dict[str, float]:
    """Compute purely delexicalized POS, chunk, dependency-label, and tree-shape features."""
    feats: dict[str, float] = {}
    widx_left, widx_right = sent_left.word_idx(), sent_right.word_idx()
    pos_left = [sent_left.pos[i] for i in widx_left]
    pos_right = [sent_right.pos[i] for i in widx_right]
    tag_left = [sent_left.tags[i] for i in widx_left]
    tag_right = [sent_right.tags[i] for i in widx_right]

    for n in (1, 2, 3):
        feats[f"syn_delex_pos{n}_mjac"] = multiset_jaccard(Counter(ngrams(pos_left, n)), Counter(ngrams(pos_right, n)))
    for n in (1, 2):
        feats[f"syn_delex_tag{n}_mjac"] = multiset_jaccard(Counter(ngrams(tag_left, n)), Counter(ngrams(tag_right, n)))

    cnt_left, cnt_right = Counter(pos_left), Counter(pos_right)
    feats["syn_delex_pos_cos"] = counter_cosine(cnt_left, cnt_right)
    for tag in COARSE_TAGS:
        feats[f"syn_delex_cnt_{tag.lower()}"] = _norm_diff(cnt_left[tag], cnt_right[tag])

    feats["syn_delex_chunks_diff"] = _norm_diff(len(sent_left.chunks), len(sent_right.chunks))
    dep_cnt_left = Counter(sent_left.deps[i] for i in widx_left)
    dep_cnt_right = Counter(sent_right.deps[i] for i in widx_right)
    feats["syn_delex_deplabel_cos"] = counter_cosine(dep_cnt_left, dep_cnt_right)
    feats["syn_delex_deptriple_mjac"] = multiset_jaccard(
        Counter(dep_triples(sent_left, "delex")), Counter(dep_triples(sent_right, "delex"))
    )

    feats["syn_delex_depth_diff"] = _norm_diff(depth(sent_left), depth(sent_right))
    if len(sent_left) and len(sent_right):
        root_l, root_r = root_index(sent_left), root_index(sent_right)
        feats["syn_delex_root_pos_match"] = float(sent_left.pos[root_l] == sent_right.pos[root_r])
        feats["syn_delex_root_tag_match"] = float(sent_left.tags[root_l] == sent_right.tags[root_r])
    else:
        feats["syn_delex_root_pos_match"] = 0.0
        feats["syn_delex_root_tag_match"] = 0.0

    chunks_left = chunk_sequence(tuple(tag_left))
    chunks_right = chunk_sequence(tuple(tag_right))
    chunk_cnt_left, chunk_cnt_right = Counter(chunks_left), Counter(chunks_right)
    for label in ("NP", "VP", "PP"):
        feats[f"syn_delex_rx_{label.lower()}_diff"] = _norm_diff(chunk_cnt_left[label], chunk_cnt_right[label])
    for n in (1, 2, 3):
        feats[f"syn_delex_rx_seq{n}_mjac"] = multiset_jaccard(
            Counter(ngrams(chunks_left, n)), Counter(ngrams(chunks_right, n))
        )
    feats["syn_delex_rx_seq_lcs"] = LCSseq.normalized_similarity(chunks_left, chunks_right)

    clauses_left = sum(1 for dep in sent_left.deps if dep in CLAUSAL)
    clauses_right = sum(1 for dep in sent_right.deps if dep in CLAUSAL)
    feats["syn_delex_clause_diff"] = _norm_diff(clauses_left, clauses_right)
    return feats


def _dep_features(sent_left: ParsedSentence, sent_right: ParsedSentence, stats: CorpusStats) -> dict[str, float]:
    """Compute lexicalized dependency triple, role-alignment, and negation-mismatch features."""
    feats: dict[str, float] = {}
    triples_left = {kind: dep_triples(sent_left, kind) for kind in ("labeled", "unlabeled", "content")}
    triples_right = {kind: dep_triples(sent_right, kind) for kind in ("labeled", "unlabeled", "content")}
    for kind in ("labeled", "unlabeled", "content"):
        add_set_sims(feats, f"syn_dep_{kind}", set(triples_left[kind]), set(triples_right[kind]))

    feats["syn_dep_wdrc"] = weighted_relation_coverage(triples_left["labeled"], triples_right["labeled"], stats)
    feats["syn_dep_wdrc_unlabeled"] = weighted_relation_coverage(
        triples_left["unlabeled"], triples_right["unlabeled"], stats
    )

    if len(sent_left) and len(sent_right):
        root_lemma_left = sent_left.lemmas[root_index(sent_left)]
        root_lemma_right = sent_right.lemmas[root_index(sent_right)]
        feats["syn_dep_root_lemma_match"] = float(root_lemma_left == root_lemma_right)
    else:
        root_lemma_left = root_lemma_right = ""
        feats["syn_dep_root_lemma_match"] = 0.0

    subj_left, subj_right = role_lemmas(sent_left, SUBJ), role_lemmas(sent_right, SUBJ)
    obj_left, obj_right = role_lemmas(sent_left, OBJ), role_lemmas(sent_right, OBJ)
    feats["syn_dep_subj_dice"] = set_sims(subj_left, subj_right)[1]
    feats["syn_dep_obj_dice"] = set_sims(obj_left, obj_right)[1]
    if len(sent_left) and len(sent_right):
        pso_left = {(root_lemma_left, s, o) for s in subj_left or {""} for o in obj_left or {""}}
        pso_right = {(root_lemma_right, s, o) for s in subj_right or {""} for o in obj_right or {""}}
        feats["syn_dep_pso_match"] = float(bool(pso_left & pso_right))
    else:
        feats["syn_dep_pso_match"] = 0.0

    feats["syn_dep_chunk_root_dice"] = set_sims(
        {c[0] for c in sent_left.chunks}, {c[0] for c in sent_right.chunks}
    )[1]
    feats["syn_dep_chunk_text_dice"] = set_sims(
        {c[1] for c in sent_left.chunks}, {c[1] for c in sent_right.chunks}
    )[1]
    neg_left = sum(1 for dep in sent_left.deps if dep == "neg")
    neg_right = sum(1 for dep in sent_right.deps if dep == "neg")
    feats["syn_dep_neg_mismatch"] = float((neg_left % 2) != (neg_right % 2))
    return feats


SYNTACTIC_TRAIN_FITTED_COLS: tuple[str, ...] = (
    "syn_dep_wdrc",
    "syn_dep_wdrc_unlabeled",
)


def extract_syntactic_train_fitted(pairs: Sequence[Pair], stats: CorpusStats) -> pd.DataFrame:
    """Recompute only the train-fitted syntactic features (IDF-weighted wdrc) for leak-free CV folds."""
    rows: list[dict[str, float]] = []
    for sent_left, sent_right in pairs:
        rows.append(
            {
                "syn_dep_wdrc": weighted_relation_coverage(
                    dep_triples(sent_left, "labeled"), dep_triples(sent_right, "labeled"), stats
                ),
                "syn_dep_wdrc_unlabeled": weighted_relation_coverage(
                    dep_triples(sent_left, "unlabeled"), dep_triples(sent_right, "unlabeled"), stats
                ),
            }
        )
    return pd.DataFrame(rows)


def extract_syntactic_features(
    pairs: Sequence[Pair],
    stats: CorpusStats,
    include_lexicalized_deps: bool = True,
) -> pd.DataFrame:
    """Compute delexicalized syntax and optional lexicalized dependency-role features."""
    rows: list[dict[str, float]] = []
    for sent_left, sent_right in pairs:
        feats = _delex_features(sent_left, sent_right)
        if include_lexicalized_deps:
            feats.update(_dep_features(sent_left, sent_right, stats))
        rows.append(feats)
    return pd.DataFrame(rows)
