"""Evidence selection from separable signals: BM25, sentence embeddings, the graph.

Built so each signal can be switched off and the difference measured. Every
configuration shares the same candidate, verification, answer and token rules;
only the signals that feed the score differ:

1. **Candidates.** The best ``pool`` live claims by BM25, by embedding
   similarity, or the union of both.
2. **Score.** Lexical and semantic scores are blended. The graph then adds
   three signals of its own, each read from live edges:

   * ``entity``: how many of the entities the question names the claim mentions,
     rarer entities counting for more;
   * ``neighbour``: whether another strong candidate mentions the same entity,
     again discounted for entities everything mentions;
   * ``source``: how much of the candidates' total score comes from other
     claims in the same file.

3. **Verification.** A claim may be answered only if the claim itself is
   evidence: it covers enough of the question's words, or is close enough to it
   in meaning. The graph has no say here, because being connected to a question
   is not the same as answering it.
4. **Answer or refusal.** As the hybrid does: the best verified claim, close
   runners-up, and the evidence path. No verified claim, no answer.

**Modes.** ``semantic`` and ``combined`` need the model, and raise
``SemanticUnavailable`` without it. They never fall back quietly to word
matching. ``auto`` is the one mode that permits that, and its answer says so.

Experimental: only ``ask --checked`` uses this. Plain ``ask`` and the server do not.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .graph import ContextGraph
from .hybrid import HybridAnswer, HybridRetriever
from .model import EdgeType
from .resolve import Resolver
from .semantic import Embedder, MiniLMEmbedder, SemanticUnavailable, Vector

LEXICAL, SEMANTIC, COMBINED, AUTO = "lexical", "semantic", "combined", "auto"
MODES = (LEXICAL, SEMANTIC, COMBINED, AUTO)

REFUSED_NO_CANDIDATE = "no_candidate"
REFUSED_UNVERIFIED = "insufficient_evidence"


@dataclass(frozen=True)
class Params:
    pool: int = 10
    #: Share of the lexical score that is question coverage rather than BM25 rank.
    coverage: float = 0.33
    #: Share of the blended score that is semantic; only ``combined`` uses it.
    semantic: float = 0.5
    entity: float = 0.0
    neighbour: float = 0.0
    source: float = 0.0
    #: A claim is evidence at this coverage, or at this similarity.
    min_coverage: float = 0.3
    min_similarity: float = 0.5
    max_answers: int = 2
    margin: float = 0.1

    @property
    def uses_graph(self) -> bool:
        return bool(self.entity or self.neighbour or self.source)


#: The ablation's five configurations: mode, and parameters chosen for each by
#: ops/semantic-ablation.py on the development suites only. Calibration gave the
#: graph signals no weight in either graph configuration, which would make each
#: a copy of its baseline and the comparison empty. So those two hold the best
#: setting found *with* graph weight; they exist to be measured, not used.
PRESETS: Dict[str, Tuple[str, Params]] = {
    "bm25": (LEXICAL, Params(
        coverage=0.0, min_coverage=0.5, max_answers=2, margin=0.5)),
    "semantic": (SEMANTIC, Params(
        min_similarity=0.6, max_answers=3, margin=0.5)),
    "bm25+semantic": (COMBINED, Params(
        coverage=0.0, semantic=0.25, min_coverage=0.6, min_similarity=0.65,
        max_answers=2, margin=0.5)),
    "bm25+graph": (LEXICAL, Params(
        coverage=0.0, source=0.1, min_coverage=0.5, max_answers=2, margin=0.5)),
    "bm25+semantic+graph": (COMBINED, Params(
        coverage=0.0, semantic=0.25, source=0.1, min_coverage=0.6, min_similarity=0.65,
        max_answers=2, margin=0.5)),
}


#: For filling a shortlist that something else will judge, rather than for
#: answering directly. It trusts meaning more than words and looks further down,
#: which finds more right claims and more wrong ones. Chosen on suites already
#: inspected; docs/BENCHMARKS.md has the measurements.
SHORTLIST = Params(
    pool=40, coverage=0.0, semantic=0.75, min_coverage=0.6, min_similarity=0.65,
    max_answers=2, margin=0.5)


def default_params(mode: str) -> Params:
    """The calibrated parameters of ``mode`` without graph signals."""
    name = {LEXICAL: "bm25", SEMANTIC: "semantic"}.get(mode, "bm25+semantic")
    return PRESETS[name][1]


@dataclass
class Scored:
    """One candidate with every signal that was measured for it."""

    claim_id: str
    index: int
    bm25: float = 0.0  # relative to the best candidate
    coverage: float = 0.0
    similarity: float = 0.0
    entity: float = 0.0
    neighbour: float = 0.0
    source: float = 0.0
    score: float = 0.0


@dataclass
class FusionAnswer(HybridAnswer):
    #: The mode that produced this answer; differs from the one asked for only under ``auto``.
    mode: str = LEXICAL
    #: Why ``auto`` used word matching instead, or None.
    fallback: Optional[str] = None
    scored: List[Scored] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {**super().to_dict(), "mode": self.mode, "fallback": self.fallback,
                "candidates": [c.__dict__ for c in self.scored]}


def blend(c: Scored, mode: str, p: Params) -> float:
    """The score before the graph: lexical, semantic, or a mix of the two."""
    lexical = (1 - p.coverage) * c.bm25 + p.coverage * c.coverage
    if mode == LEXICAL:
        return lexical
    if mode == SEMANTIC:
        return c.similarity
    return (1 - p.semantic) * lexical + p.semantic * c.similarity


def verified(c: Scored, mode: str, p: Params) -> bool:
    by_words = mode != SEMANTIC and c.coverage >= p.min_coverage and c.coverage > 0
    by_meaning = mode != LEXICAL and c.similarity >= p.min_similarity
    return by_words or by_meaning


def rank(candidates: Sequence[Scored], p: Params) -> List[Scored]:
    """Best first; equal scores keep the order the claims entered the graph."""
    return sorted(candidates, key=lambda c: (-c.score, c.index))


def pick(ranked: Sequence[Scored], mode: str, p: Params) -> List[Scored]:
    """The claims to return: verified ones, within ``margin`` of the best."""
    evidence = [c for c in ranked if verified(c, mode, p)]
    return [c for c in evidence[: p.max_answers] if c.score >= evidence[0].score - p.margin]


class FusionRetriever(HybridRetriever):
    """Ask questions of a graph with a chosen set of signals; see the module docstring."""

    def __init__(
        self,
        graph: ContextGraph,
        resolver: Resolver,
        *,
        mode: str = LEXICAL,
        params: Optional[Params] = None,
        embedder: Optional[Embedder] = None,
    ) -> None:
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}; one of {', '.join(MODES)}")
        super().__init__(graph, resolver)
        self.mode = mode
        #: None means the calibrated parameters of whichever mode answers.
        self.params = params
        self.embedder = embedder or MiniLMEmbedder()
        #: Claim text -> vector, for live claims only.
        self._vectors: Dict[str, Vector] = {}
        self._vector_key: Optional[Tuple[Tuple[str, str], ...]] = None

    # ── indexes ──────────────────────────────────────────────────────────
    def _semantic_index(self) -> List[Vector]:
        """Vectors for the live claims, encoding only text not seen before.

        Follows the same key as the word index, so a claim retired since the
        last question is gone from both, and its vector is dropped.
        """
        claims, _ = self._index()
        if self._vector_key != self._index_key:
            self._vectors = {
                n.label: self._vectors[n.label] if n.label in self._vectors
                else self.embedder.encode(n.label)
                for n in claims
            }
            self._vector_key = self._index_key
        return [self._vectors[n.label] for n in claims]

    # ── signals ──────────────────────────────────────────────────────────
    def candidates(
        self, question: str, mode: str, pool: int, include: Iterable[int] = ()
    ) -> List[Scored]:
        """The pool, with every signal the mode allows measured on each claim.

        ``include`` adds claims by index, measured the same way.
        """
        claims, bm25 = self._index()
        found: Dict[int, Scored] = {i: Scored(claims[i].id, i) for i in include}
        if mode != SEMANTIC:
            hits = bm25.scored(question, pool)
            for i, _ in hits:
                found.setdefault(i, Scored(claims[i].id, i))
        if mode != LEXICAL:
            vectors = self._semantic_index()
            similarities = [
                round(s, 6) for s in
                self.embedder.similarities(self.embedder.encode(question), vectors)
            ]
            nearest = sorted(range(len(claims)), key=lambda i: (-similarities[i], i))[:pool]
            for i in nearest:
                found.setdefault(i, Scored(claims[i].id, i))
            for i, c in found.items():
                c.similarity = max(0.0, similarities[i])
        if mode != SEMANTIC and hits:
            # A claim found by meaning still gets its real word score.
            top = hits[0][1]
            everything = dict(bm25.scored(question, len(claims)))
            for i, c in found.items():
                c.bm25 = round(everything.get(i, 0.0) / top, 6)
                c.coverage = round(bm25.coverage(question, i), 6)
        return [found[i] for i in sorted(found)]

    def mentions(self, claim_id: str) -> Dict[str, float]:
        """The entities a claim mentions, each weighted by how few claims do."""
        out: Dict[str, float] = {}
        for edge in self.graph.out_edges(claim_id, [EdgeType.MENTIONS]):
            degree = len(self.graph.in_edges(edge.dst, [EdgeType.MENTIONS]))
            out[edge.dst] = 1.0 / (1.0 + math.log(max(1, degree)))
        return out

    def _source_of(self, claim_id: str) -> Optional[str]:
        provenance = self.graph.node(claim_id).provenance
        return provenance.source_id if provenance else None

    def reworded(
        self, question: str, phrasings: Sequence[str], mode: str, p: Params
    ) -> Tuple[List[Scored], List[float]]:
        """Candidates found by the question or any rewording, and their scores.

        Half of a score is how well the claim matches the question itself, half
        its mean match with the rewordings. The signals on each candidate are
        the question's own, so ``verify`` never accepts a claim for resembling
        a rewording.
        """
        texts = [question, *phrasings]
        indices = sorted({c.index for t in texts for c in self.candidates(t, mode, p.pool)})
        measured = [self.candidates(t, mode, 1, indices) for t in texts]
        scores = []
        for own, *others in zip(*measured):
            guessed = sum(blend(c, mode, p) for c in others) / len(others)
            scores.append((blend(own, mode, p) + guessed) / 2)
        return measured[0], scores

    def score(
        self, candidates: Sequence[Scored], q_entities: Sequence[str], mode: str, p: Params,
        base: Optional[Sequence[float]] = None,
    ) -> List[Scored]:
        """Score and rank in place. Graph signals are read only if they carry weight."""
        if base is None:
            base = [blend(c, mode, p) for c in candidates]
        if p.uses_graph:
            self.graph_signals(candidates, base, q_entities)
        for c, b in zip(candidates, base):
            c.score = round(
                b + p.entity * c.entity + p.neighbour * c.neighbour + p.source * c.source, 6
            )
        return rank(candidates, p)

    def graph_signals(
        self, candidates: Sequence[Scored], base: Sequence[float], q_entities: Sequence[str]
    ) -> None:
        mentioned = [self.mentions(c.claim_id) for c in candidates]
        sources = [self._source_of(c.claim_id) for c in candidates]
        weight = {
            e: 1.0 / (1.0 + math.log(max(1, len(self.graph.in_edges(e, [EdgeType.MENTIONS])))))
            for e in q_entities
        }
        named = sum(weight.values())
        total = sum(base)
        for i, c in enumerate(candidates):
            c.entity = sum(w for e, w in weight.items() if e in mentioned[i]) / named \
                if named else 0.0
            c.neighbour = max(
                (base[j] * mentioned[i][e]
                 for j in range(len(candidates)) if j != i
                 for e in mentioned[i] if e in mentioned[j]),
                default=0.0,
            )
            c.source = sum(
                base[j] for j in range(len(candidates))
                if j != i and sources[j] is not None and sources[j] == sources[i]
            ) / total if total else 0.0

    # ── asking ───────────────────────────────────────────────────────────
    def ranked(self, question: str, phrasings: Sequence[str] = ()) -> FusionAnswer:
        """The candidates in order, before any is accepted: ``scored`` is filled and
        nothing is answered. Refused only when there is no candidate at all.

        ``phrasings`` are other texts to search with as well; see ``reworded``."""
        mode, fallback = self.mode, None
        if mode == AUTO:
            mode = COMBINED
            try:
                self._semantic_index()
            except SemanticUnavailable as exc:
                mode, fallback = LEXICAL, str(exc)
        params = self.params or default_params(mode)
        base = None
        if phrasings:
            candidates, base = self.reworded(question, phrasings, mode, params)
        else:
            candidates = self.candidates(question, mode, params.pool)
        answer = FusionAnswer(question, mode=mode, fallback=fallback)
        if not candidates:
            answer.refused = REFUSED_NO_CANDIDATE
            answer.detail = "no live claim shares a content word with the question"
            return answer
        entities = self._question_entities(question)
        answer.scored = self.score(candidates, entities, mode, params, base)
        return answer

    def accept(self, answer: FusionAnswer, claim_ids: Sequence[str]) -> FusionAnswer:
        """Fill in an answer: the claims, the first one's evidence path, and the cost."""
        answer.refused, answer.detail = None, ""
        answer.answer_ids = list(claim_ids)
        answer.answer_id = answer.answer_ids[0]
        answer.path = self._path(answer.answer_id, self._question_entities(answer.question))
        answer.tokens = sum(self.claim_cost(c) for c in answer.answer_ids)
        return answer

    def ask(self, question: str) -> FusionAnswer:
        answer = self.ranked(question)
        if answer.refused:
            return answer
        return self.verify(answer)

    def verify(self, answer: FusionAnswer) -> FusionAnswer:
        """Answer from ranked candidates by their own words and meaning, or refuse."""
        mode = answer.mode
        params = self.params or default_params(mode)
        chosen = pick(answer.scored, mode, params)
        if not chosen:
            best = answer.scored[0]
            measured = []
            if mode != SEMANTIC:
                measured.append(f"covers {best.coverage:.0%} of the question's terms "
                                f"(needs {params.min_coverage:.0%})")
            if mode != LEXICAL:
                measured.append(f"has similarity {best.similarity:.2f} "
                                f"(needs {params.min_similarity:.2f})")
            answer.refused = REFUSED_UNVERIFIED
            answer.detail = "the best candidate " + " and ".join(measured)
            return answer
        return self.accept(answer, [c.claim_id for c in chosen])

    def claim_cost(self, claim_id: str) -> int:
        """A returned claim and the source it cites, in the walker's token accounting."""
        source = self._source_of(claim_id)
        cost = self._text_tokens(self.graph.node(claim_id).label)
        if source in self.graph.nodes:
            cost += self._text_tokens(self.graph.node(source).label)
        return cost
