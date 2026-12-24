import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import ExitStack, contextmanager, redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from contextmesh import cli
from contextmesh.llm import HTTPResponse, LLMClient, LLMConfig
from contextmesh.semantic import Embedder, SemanticUnavailable


class CliEncodingTest(unittest.TestCase):
    def test_demo_has_ascii_fallback_on_cp1252_stdout(self):
        raw = io.BytesIO()
        stream = io.TextIOWrapper(raw, encoding="cp1252")
        original = sys.stdout
        try:
            sys.stdout = stream
            with redirect_stdout(stream):
                self.assertEqual(cli.main(["--rounds", "1", "demo"]), 0)
            stream.flush()
        finally:
            sys.stdout = original

        output = raw.getvalue().decode("cp1252")
        self.assertIn("BUILD PATH * what earns a node in the graph", output)
        self.assertIn("committed -> walkable", output)
        self.assertIn("#", output)
        self.assertNotIn("─", output)


NEVER = "The adapter never falls back to another provider."
RETRIES = "The adapter retries a failed request three times."


@contextmanager
def entered(*managers):
    with ExitStack() as stack:
        for manager in managers:
            stack.enter_context(manager)
        yield


class Letters(Embedder):
    """A stand-in model: how often each letter occurs."""

    def load(self):
        pass

    def encode(self, text):
        v = [float(text.lower().count(c)) for c in "abcdefghijklmnopqrstuvwxyz"]
        size = sum(x * x for x in v) ** 0.5 or 1.0
        return [x / size for x in v]


class NotInstalled(Embedder):
    def load(self):
        raise SemanticUnavailable(SemanticUnavailable.NOT_INSTALLED, "no model here")


class CheckedAskTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        (self.folder / "adapter.md").write_text(
            f"# Retries\n\n{RETRIES}\n{NEVER}\n", encoding="utf-8")
        self.sent = []

    def model(self, verdicts):
        def simulate(prompt, schema, system):
            self.sent.append(json.loads(prompt))
            if "sentences" in schema["properties"]:
                return {"sentences": ["No other vendor is tried."]}
            return {"judgements": [
                {"id": p["id"], "verdict": v, "quote": p["text"] if v != "insufficient" else ""}
                for p in self.sent[-1]["passages"]
                for v in [verdicts.get(p["text"], "insufficient")]
            ]}
        return LLMClient(LLMConfig.simulation(), simulator=simulate)

    def ask(self, *argv, client=None, embedder=Letters):
        out, err = io.StringIO(), io.StringIO()
        with entered(
            mock.patch("contextmesh.semantic.MiniLMEmbedder", embedder),
            mock.patch.object(cli, "_checked_client", return_value=client)
            if client else mock.patch.dict(os.environ, {"GEMINI_API_KEY": ""}),
            redirect_stdout(out), redirect_stderr(err),
        ):
            code = cli.main(["ask", "--folder", str(self.folder), *argv])
        return code, out.getvalue(), err.getvalue()

    def test_an_accepted_claim_is_printed_with_where_it_came_from(self):
        code, out, err = self.ask("--checked", "gemini:m", "Which provider is tried next?",
                                  client=self.model({NEVER: "contradicted"}))
        self.assertEqual(code, 0)
        self.assertIn(f"A: {NEVER}", out)
        self.assertNotIn(RETRIES, out)
        self.assertIn("adapter.md:", out)
        self.assertIn("the question assumes is not so", out)
        self.assertIn("sending to gemini (m)", err)
        self.assertEqual(self.sent[0], {"question": "Which provider is tried next?"})

    def test_no_accepted_claim_is_a_refusal_not_a_walk(self):
        code, out, _ = self.ask("--checked", "gemini:m", "How many retries?",
                                client=self.model({}))
        self.assertEqual(code, 0)
        self.assertIn("A: no answer found", out)
        self.assertNotIn("hops", out)

    def test_a_missing_key_or_model_stops_before_anything_is_sent(self):
        code, out, err = self.ask("--checked", "gemini:m", "How many retries?")
        self.assertEqual((code, out), (2, ""))
        self.assertIn("GEMINI_API_KEY", err)
        code, out, err = self.ask("--checked", "gemini:m", "How many retries?",
                                  client=self.model({}), embedder=NotInstalled)
        self.assertEqual((code, out, self.sent), (2, "", []))
        self.assertIn("model_not_installed", err)

    def test_a_provider_failure_is_reported_and_nothing_is_answered(self):
        failing = LLMClient(
            LLMConfig(provider="gemini", model="m", api_key="secret-key", max_attempts=1),
            transport=lambda request: HTTPResponse(500, {}, b"{}"))
        code, out, err = self.ask("--checked", "gemini:m", "How many retries?", client=failing)
        self.assertEqual(code, 1)
        self.assertNotIn("A:", out)
        self.assertIn("HTTP 500", err)
        self.assertNotIn("secret-key", out + err)

    def test_the_provider_and_model_must_both_be_named(self):
        self.assertEqual(cli._provider_model("openrouter:a/b:free"), ("openrouter", "a/b:free"))
        for value in ("gemini", "gemini:", "other:m"):
            with self.subTest(value=value), self.assertRaises(SystemExit):
                self.ask("--checked", value, "q")

    def test_plain_ask_neither_loads_the_model_nor_builds_a_client(self):
        with mock.patch.object(cli, "_checked_client", side_effect=AssertionError):
            code, out, err = self.ask("How many times is a failed request retried?",
                                      embedder=mock.Mock(side_effect=AssertionError))
        self.assertEqual((code, err), (0, ""))
        self.assertIn("Q: ", out)


class ExportPathTest(unittest.TestCase):
    """The default output belongs to the checkout or the user, never the install."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.install = self.root / "site-packages"
        self.work = self.root / "work"
        self.install.mkdir()
        self.work.mkdir()
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.work)
        self.html = self.install / "dashboard" / "index.html"
        patcher = mock.patch.object(cli, "DASHBOARD_HTML", self.html)
        patcher.start()
        self.addCleanup(patcher.stop)

    def export(self, *extra):
        err = io.StringIO()
        with redirect_stdout(io.StringIO()), redirect_stderr(err):
            code = cli.main(["export", "--rounds", "1", *extra])
        return code, err.getvalue()

    def test_an_installed_copy_writes_to_the_current_directory(self):
        self.assertEqual(self.export()[0], 0)
        self.assertIn("header", json.loads((self.work / "mesh.json").read_text("utf-8")))
        self.assertEqual(list(self.install.iterdir()), [])

    def test_a_checkout_still_writes_the_dashboards_data(self):
        self.html.parent.mkdir()
        self.html.write_text("<html></html>", encoding="utf-8")
        self.assertEqual(self.export()[0], 0)
        self.assertTrue((self.html.parent / "data" / "mesh.json").is_file())
        self.assertEqual(list(self.work.iterdir()), [])

    def test_inline_without_a_dashboard_is_refused_before_writing(self):
        code, err = self.export("--inline")
        self.assertEqual(code, 2)
        self.assertIn("--inline", err)
        self.assertEqual(list(self.work.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
