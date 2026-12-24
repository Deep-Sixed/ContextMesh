"""A model may judge retrieved claims. It may not invent one, or change the graph."""

import json
import os
import tempfile
import unittest
from pathlib import Path

from contextmesh.answercheck import (
    REFUSED_NOT_ANSWERED,
    CheckedRetriever,
    judge,
    reword,
)
from contextmesh.bench import Item, matched_sources, score_retrievers
from contextmesh.fusion import FusionRetriever, Params
from contextmesh.ingest import build_folder
from contextmesh.llm import (
    HTTPResponse,
    LLMClient,
    LLMConfig,
    LLMProviderError,
    LLMSchemaError,
)

TEXT = """# Retries

The adapter retries a failed request three times.
The adapter never falls back to another provider.
The adapter logs every failed request it sends.
"""
RETRIES = "The adapter retries a failed request three times."
NEVER = "The adapter never falls back to another provider."
LOGS = "The adapter logs every failed request it sends."


class Fixture(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        (root / "adapter.md").write_bytes(TEXT.encode("utf-8"))
        os.utime(root / "adapter.md", (1767225600, 1767225600))
        self.built = build_folder(root)
        self.prompts = []

    def client(self, verdicts):
        """A model that gives each passage the (verdict, quote) named for its text."""
        def simulate(prompt, schema, system):
            self.prompts.append(json.loads(prompt))
            return {"judgements": [
                {"id": p["id"], "verdict": v, "quote": q}
                for p in self.prompts[-1]["passages"]
                for v, q in [verdicts.get(p["text"], ("insufficient", ""))]
            ]}
        return LLMClient(LLMConfig.simulation(), simulator=simulate)

    def failing(self):
        return LLMClient(
            LLMConfig(provider="gemini", model="m", api_key="k", max_attempts=1),
            transport=lambda request: HTTPResponse(500, {}, b"{}"),
        )

    def checked(self, client, **kwargs):
        retriever = FusionRetriever(self.built.graph, self.built.resolver, mode="lexical",
                                    params=kwargs.pop("params", None))
        return CheckedRetriever(retriever, client, **kwargs)

    def labels(self, answer):
        return [self.built.graph.node(i).label for i in answer.answer_ids]


class CheckTest(Fixture):
    QUESTION = "How many times does the adapter retry a failed request?"

    def test_only_a_claim_that_answers_is_returned_with_its_path(self):
        answer = self.checked(self.client({RETRIES: ("supported", "three times")})).ask(
            self.QUESTION)
        self.assertEqual(self.labels(answer), [RETRIES])
        self.assertEqual(answer.verdict, "supported")
        self.assertEqual(answer.path[-1][0], "derived_from")
        self.assertGreater(answer.tokens, 0)
        self.assertEqual(answer.checker.provider, "simulation")
        json.dumps(answer.to_dict())

    def test_related_claims_that_do_not_answer_are_refused(self):
        answer = self.checked(self.client({})).ask(self.QUESTION)
        self.assertEqual(answer.refused, REFUSED_NOT_ANSWERED)
        self.assertEqual(answer.answer_ids, [])

    def test_a_false_premise_is_answered_by_the_claim_that_denies_it(self):
        answer = self.checked(self.client({NEVER: ("contradicted", "never falls back")})).ask(
            "Which provider does the adapter fall back to?")
        self.assertEqual(self.labels(answer), [NEVER])
        self.assertEqual(answer.verdict, "contradicted")

    def test_a_quote_that_is_not_in_the_claim_does_not_count(self):
        for quote in ("five times", ""):
            answer = self.checked(self.client({RETRIES: ("supported", quote)})).ask(self.QUESTION)
            self.assertFalse(answer.resolved)
            self.assertIn("quote is not in the claim",
                          " ".join(j.overruled or "" for j in answer.judgements))

    def test_answers_keep_retrieval_order_and_the_limits(self):
        yes = {t: ("supported", "The adapter") for t in (RETRIES, NEVER, LOGS)}
        ranked = self.checked(self.client(yes)).retriever.ranked(self.QUESTION)
        answer = self.checked(self.client(yes), shortlist=2).ask(self.QUESTION)
        self.assertEqual(answer.answer_ids, [c.claim_id for c in ranked.scored[:2]])
        self.assertEqual(len(self.prompts[-1]["passages"]), 2)
        one = self.checked(self.client(yes), max_answers=1).ask(self.QUESTION)
        self.assertEqual(one.answer_ids, answer.answer_ids[:1])

    def test_nothing_is_sent_when_nothing_was_retrieved(self):
        answer = self.checked(self.client({})).ask("Who won?")
        self.assertFalse(answer.resolved)
        self.assertEqual(self.prompts, [])


class FailureTest(Fixture):
    QUESTION = CheckTest.QUESTION

    def test_a_provider_failure_raises_by_default(self):
        with self.assertRaises(LLMProviderError):
            self.checked(self.failing()).ask(self.QUESTION)

    def test_a_permitted_fallback_uses_the_local_check_and_says_so(self):
        params = Params(min_coverage=0.3, max_answers=1)
        answer = self.checked(self.failing(), allow_fallback=True, params=params).ask(
            self.QUESTION)
        local = FusionRetriever(self.built.graph, self.built.resolver, mode="lexical",
                                params=params).ask(self.QUESTION)
        self.assertEqual(answer.answer_ids, local.answer_ids)
        self.assertTrue(answer.resolved)
        self.assertIn("LLMProviderError", answer.check_fallback)
        self.assertIsNone(answer.checker)

    def test_a_reply_must_judge_each_claim_exactly_once(self):
        row = {"id": "p1", "verdict": "insufficient", "quote": ""}
        claims = [("a", RETRIES, "x.md"), ("b", NEVER, "x.md")]
        for rows in ([], [row], [row, row], [row, {**row, "id": "p9"}],
                     [row, {**row, "id": "p2"}, {**row, "id": "p3"}]):
            client = LLMClient(LLMConfig.simulation(),
                               simulator=lambda *a, rows=rows: {"judgements": rows})
            with self.assertRaises(LLMSchemaError):
                judge(client, "q", claims)


class RewordTest(Fixture):
    #: Shares no content word with any claim, so word search alone finds nothing.
    QUESTION = "Is a different vendor contacted?"
    GUESS = "The adapter never falls back to another provider when one fails."

    def model(self, sentences, verdicts):
        """Guesses for the first request, then verdicts, keeping what each was sent."""
        self.sent = []

        def simulate(prompt, schema, system):
            self.sent.append(json.loads(prompt))
            if "sentences" in schema["properties"]:
                return {"sentences": sentences}
            return {"judgements": [
                {"id": p["id"], "verdict": v, "quote": q} for p in self.sent[-1]["passages"]
                for v, q in [verdicts.get(p["text"], ("insufficient", ""))]
            ]}
        return LLMClient(LLMConfig.simulation(), simulator=simulate)

    def test_a_rewording_finds_a_claim_the_question_shares_no_words_with(self):
        client = self.model([self.GUESS], {NEVER: ("supported", "never falls back")})
        self.assertTrue(self.checked(client).ask(self.QUESTION).refused)
        answer = self.checked(client, reword=True).ask(self.QUESTION)
        self.assertEqual(self.labels(answer), [NEVER])
        self.assertEqual(answer.phrasings, [self.GUESS])
        self.assertEqual(answer.to_dict()["reword_version"], 1)

    def test_a_guess_is_neither_shown_to_the_judge_nor_returned(self):
        client = self.model([self.GUESS], {})
        answer = self.checked(client, reword=True).ask(self.QUESTION)
        self.assertEqual(answer.refused, REFUSED_NOT_ANSWERED)
        self.assertEqual(self.sent[0], {"question": self.QUESTION})
        self.assertNotIn(self.GUESS, json.dumps(self.sent[1]))

    def test_blank_and_surplus_sentences_are_dropped(self):
        client = self.model([" ", "one", "two\n words", "three", "four"], {})
        self.assertEqual(reword(client, "q")[0], ["one", "two words", "three"])

    def test_without_rewordings_the_ranking_is_the_plain_one(self):
        client = self.model([], {NEVER: ("supported", "never falls back")})
        question = "Does the adapter use another provider?"
        plain = self.checked(client).ask(question)
        answer = self.checked(client, reword=True).ask(question)
        self.assertEqual(answer.scored, plain.scored)

    def test_a_failure_to_reword_raises_unless_fallback_is_permitted(self):
        question = "How many times does the adapter retry a failed request?"
        with self.assertRaises(LLMProviderError):
            self.checked(self.failing(), reword=True).ask(question)
        answer = self.checked(self.failing(), reword=True, allow_fallback=True,
                              params=Params(min_coverage=0.3)).ask(question)
        self.assertEqual(self.labels(answer)[0], RETRIES)
        self.assertIn("LLMProviderError", answer.check_fallback)


class AuthorityTest(Fixture):
    def test_no_verdict_changes_the_graph(self):
        before = self.built.graph.to_json(), self.built.resolver.to_json()
        self.checked(self.client({NEVER: ("contradicted", "never falls back"),
                                  RETRIES: ("supported", "three times")})).ask(
            "Which provider does the adapter fall back to after a failed request?")
        self.assertEqual(before, (self.built.graph.to_json(), self.built.resolver.to_json()))

    def test_claims_travel_as_data_under_neutral_ids(self):
        self.checked(self.client({})).ask(CheckTest.QUESTION)
        sent = self.prompts[-1]
        self.assertEqual(set(sent), {"question", "passages"})
        self.assertEqual([p["id"] for p in sent["passages"]],
                         [f"p{i}" for i in range(1, len(sent["passages"]) + 1)])
        self.assertEqual({p["file"] for p in sent["passages"]}, {"adapter.md"})


class ScoringTest(Fixture):
    def test_a_restatement_elsewhere_counts_for_the_same_fact(self):
        expected = {"sources": [{"alternatives": [
            {"path": "a.md", "key_phrases": ["three times"]},
            {"path": "b.py", "key_phrases": ["max of 3"]},
        ]}]}
        self.assertEqual(matched_sources(Item("At a max of 3.", "b.py"), expected), [0])
        self.assertEqual(matched_sources(Item("At a max of 3.", "a.md"), expected), [])

    def test_a_checked_retriever_is_scored_like_any_other(self):
        suite = {"name": "toy", "out_of_scope": ["Does the adapter compress a request?"],
                 "answerable": [{"q": CheckTest.QUESTION, "paths": ["adapter.md"],
                                 "any": ["three times"]}]}
        result = score_retrievers(
            suite, {"built": self.built, "fingerprint": "x"},
            {"checked": self.checked(self.client({RETRIES: ("supported", "three times")})),
             "yes to all": self.checked(self.client(
                 {t: ("supported", "adapter") for t in (RETRIES, NEVER, LOGS)}))})
        self.assertEqual(result["configs"]["checked"]["confident_errors"], 1)
        self.assertEqual(result["configs"]["checked"]["correct"], 1)


if __name__ == "__main__":
    unittest.main()
