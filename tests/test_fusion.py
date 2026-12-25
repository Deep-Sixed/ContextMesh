"""Separable signals: what each may do, and what happens without the model."""

import os
import re
import tempfile
import unittest
from pathlib import Path

from contextmesh.bench import Item, ablate, compare, matched_sources, render_ablation
from contextmesh.fusion import (
    PRESETS,
    REFUSED_NO_CANDIDATE,
    REFUSED_UNVERIFIED,
    FusionRetriever,
    Params,
    default_params,
)
from contextmesh.ingest import build_folder
from contextmesh.model import EdgeType, NodeType, Provenance
from contextmesh.refresh import refresh_folder
from contextmesh.semantic import Embedder, SemanticUnavailable

FILES = {
    "cache.md": "# Cache\n\nThe Cache Layer holds entries for an hour.\n"
                "The Cache Layer is keyed per tenant.\n",
    "index.md": "# Index\n\nThe Index Builder writes shards every night.\n"
                "The Index Builder retries a failed shard three times.\n",
    "ops.md": "# Ops\n\nThe Index Builder pages the operator after a failure.\n"
              "The Cache Layer reports its size every minute.\n",
}
PARAPHRASE = "How long do lookups stay remembered?"  # shares no content word


class Concepts(Embedder):
    """A stand-in model: one axis per concept, so synonyms share a vector."""

    name = "concepts"
    AXES = (("cache", "entries", "lookups", "remembered"), ("hour", "long", "stay", "holds"),
            ("index", "builder", "shard", "shards"), ("night", "writes", "often"),
            ("retries", "failed", "failure"), ("tenant", "keyed"), ("size", "minute"))

    def __init__(self):
        self.encoded = []

    def encode(self, text):
        self.encoded.append(text)
        words = re.findall(r"[a-z]+", text.lower())
        v = [float(sum(w in axis for w in words)) for axis in self.AXES]
        norm = sum(x * x for x in v) ** 0.5
        return [x / norm for x in v] if norm else v


class Absent(Embedder):
    def encode(self, text):
        raise SemanticUnavailable(SemanticUnavailable.NOT_INSTALLED, "no model here")


class FusionFixture(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for name, text in FILES.items():
            self.write(name, text)
        self.built = build_folder(self.root)
        self.embedder = Concepts()

    def write(self, name, text):
        (self.root / name).write_bytes(text.encode("utf-8"))
        os.utime(self.root / name, (1767225600, 1767225600))

    def retriever(self, mode, params=None, embedder=None):
        return FusionRetriever(self.built.graph, self.built.resolver, mode=mode, params=params,
                               embedder=embedder or self.embedder)

    def label(self, node_id):
        return self.built.graph.node(node_id).label


class ModeTest(FusionFixture):
    def test_lexical_never_touches_the_model(self):
        answer = self.retriever("lexical", embedder=Absent()).ask(
            "How many times does the Index Builder retry a failed shard?")
        self.assertEqual(self.label(answer.answer_id),
                         "The Index Builder retries a failed shard three times.")

    def test_meaning_finds_what_words_cannot(self):
        lexical = self.retriever("lexical").ask(PARAPHRASE)
        self.assertEqual(lexical.refused, REFUSED_NO_CANDIDATE)
        for mode in ("semantic", "combined"):
            answer = self.retriever(mode).ask(PARAPHRASE)
            self.assertEqual(self.label(answer.answer_id),
                             "The Cache Layer holds entries for an hour.")
            self.assertEqual(answer.path[-1][0], "derived_from")

    def test_an_explicit_semantic_request_is_never_answered_lexically(self):
        for mode in ("semantic", "combined"):
            with self.assertRaises(SemanticUnavailable):
                self.retriever(mode, embedder=Absent()).ask("How is the Cache Layer keyed?")

    def test_only_auto_falls_back_and_it_says_so(self):
        question = "Is the Cache Layer keyed per tenant?"
        answer = self.retriever("auto", embedder=Absent()).ask(question)
        self.assertEqual(answer.mode, "lexical")
        self.assertIn("no model here", answer.fallback)
        plain = self.retriever("lexical").ask(question)
        self.assertEqual(answer.answer_ids, plain.answer_ids)
        with_model = self.retriever("auto").ask(question)
        self.assertEqual((with_model.mode, with_model.fallback), ("combined", None))

    def test_an_unknown_mode_is_refused(self):
        with self.assertRaises(ValueError):
            self.retriever("vibes")

    def test_defaults_carry_no_graph_weight(self):
        for mode in ("lexical", "semantic", "combined"):
            self.assertFalse(default_params(mode).uses_graph)


class VerificationTest(FusionFixture):
    def test_unverified_candidates_are_refused_with_the_measurement(self):
        strict = Params(min_coverage=1.01, min_similarity=1.01)
        answer = self.retriever("combined", strict).ask("How is the Cache Layer keyed?")
        self.assertEqual(answer.refused, REFUSED_UNVERIFIED)
        self.assertIn("similarity", answer.detail)
        self.assertIn("covers", answer.detail)

    def test_the_graph_cannot_verify_a_claim(self):
        # However strongly connected, a claim that is not evidence is no answer.
        strict = Params(min_coverage=1.01, min_similarity=1.01, entity=9, neighbour=9, source=9)
        self.assertFalse(self.retriever("combined", strict).ask("The Cache Layer?").resolved)


class GraphSignalTest(FusionFixture):
    def signals(self, question):
        retriever = self.retriever("lexical", Params(entity=1, neighbour=1, source=1))
        return {self.label(c.claim_id): c for c in retriever.ask(question).scored}

    def test_each_signal_reads_its_own_relationship(self):
        scored = self.signals("Does the Index Builder retry the size of a failed shard?")
        retries = scored["The Index Builder retries a failed shard three times."]
        size = scored["The Cache Layer reports its size every minute."]
        self.assertEqual(retries.entity, 1.0)
        self.assertEqual(size.entity, 0.0)
        self.assertGreater(retries.neighbour, 0)  # other candidates mention the builder
        self.assertGreater(size.source, 0)  # ops.md has another candidate

    def test_weights_change_the_order_and_zero_changes_nothing(self):
        question = "Does the Index Builder report its size every minute?"
        plain = self.retriever("lexical", Params(min_coverage=0.0)).ask(question)
        self.assertEqual({c.entity for c in plain.scored}, {0.0})
        self.assertIn("Cache Layer", self.label(plain.answer_id))
        weighted = self.retriever("lexical", Params(min_coverage=0.0, entity=5)).ask(question)
        self.assertIn("Index Builder", self.label(weighted.answer_id))


class LiveEvidenceTest(FusionFixture):
    def test_a_rejected_claim_leaves_the_semantic_index(self):
        graph = self.built.graph
        retriever = self.retriever("combined")
        gone = retriever.ask(PARAPHRASE).answer_id
        assumption = graph.out_edges(gone, [EdgeType.DEPENDS_ON])[0].dst
        evidence = graph.add_node(
            NodeType.EVIDENCE, "cache.md no longer says it", attrs={"kind": "file-reread"},
            provenance=Provenance(source_id=graph.node(gone).provenance.source_id,
                                  extractor="test"))
        self.built.ledger.reject(assumption, evidence_id=evidence.id)
        again = retriever.ask(PARAPHRASE)
        self.assertNotIn(gone, [c.claim_id for c in again.scored])
        self.assertNotIn(self.label(gone), retriever._vectors)

    def test_a_refresh_encodes_only_the_text_that_changed(self):
        retriever = self.retriever("semantic")
        retriever.ask(PARAPHRASE)
        self.embedder.encoded.clear()
        self.write("cache.md", FILES["cache.md"].replace("an hour", "one hour exactly"))
        refresh_folder(self.built.graph, self.built.resolver, self.built.ledger, self.root)
        answer = retriever.ask(PARAPHRASE)
        self.assertIn("one hour exactly", self.label(answer.answer_id))
        self.assertEqual(sorted(self.embedder.encoded), sorted(
            [PARAPHRASE, "The Cache Layer holds entries for one hour exactly."]))

    def test_asking_changes_nothing(self):
        before = self.built.graph.to_json(), self.built.resolver.to_json()
        asked = [PARAPHRASE, "How is the Cache Layer keyed?", "Who won the World Cup?"]
        params = Params(entity=0.2, neighbour=0.2, source=0.2)
        one, two = self.retriever("combined", params), self.retriever("combined", params)
        forward = [one.ask(q).to_dict() for q in asked]
        backward = [two.ask(q).to_dict() for q in reversed(asked)]
        self.assertEqual(forward, backward[::-1])
        self.assertEqual(before, (self.built.graph.to_json(), self.built.resolver.to_json()))


class AblationTest(FusionFixture):
    SUITE = {
        "name": "toy", "corpus": {},
        "answerable": [
            {"q": PARAPHRASE, "category": "paraphrase", "paths": ["cache.md"], "any": ["an hour"]},
            {"q": "How is the Cache Layer keyed?", "category": "straightforward",
             "paths": ["cache.md"], "any": ["per tenant"]},
        ],
        "out_of_scope": ["Who won the World Cup?"],
    }

    def test_every_configuration_is_scored_on_the_same_questions(self):
        result = ablate(self.SUITE, {"built": self.built, "fingerprint": "x"}, self.embedder)
        self.assertEqual(set(result["configs"]), set(PRESETS))
        for c in result["configs"].values():
            self.assertEqual(c["correct"] + c["wrong"] + c["refused_answerable"], 2)
            self.assertEqual(c["refused_out_of_scope"], 1)
        diff = compare(result, "bm25", "semantic")
        self.assertEqual(diff["gained"], [PARAPHRASE])
        self.assertIn("bm25+semantic+graph", render_ablation(result))

    def test_a_phrase_counts_only_in_its_own_source(self):
        expected = {"sources": [
            {"path": "a.md", "key_phrases": ["`three`  times"]},
            {"path": "b.md", "key_phrases": ["per tenant"]},
        ]}
        self.assertEqual(matched_sources(Item("Retries three times.", "a.md"), expected), [0])
        self.assertEqual(matched_sources(Item("Retries three times.", "b.md"), expected), [])
        self.assertEqual(matched_sources(Item("Keyed **per** tenant.", "b.md"), expected), [1])


if __name__ == "__main__":
    unittest.main()
