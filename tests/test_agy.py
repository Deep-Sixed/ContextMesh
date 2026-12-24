"""agy is an agent. As a judge of document text it must hold no tools."""

import json
import subprocess
import unittest
from pathlib import Path
from unittest import mock

from contextmesh import cli
from contextmesh.agy import AgyClient
from contextmesh.llm import LLMConfigurationError, LLMProviderError, LLMSchemaError

SCHEMA = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"],
          "additionalProperties": False}
GOOD = {"status": "SUCCESS", "structured_output": {"ok": True}, "conversation_id": "c1",
        "usage": {"input_tokens": 5, "output_tokens": 2, "total_tokens": 7}}


class AgyTest(unittest.TestCase):
    def setUp(self):
        found = mock.patch("contextmesh.agy.shutil.which", return_value="/bin/agy")
        found.start()
        self.addCleanup(found.stop)
        self.calls = []

    def client(self, *replies, **kwargs):
        """Each reply is a dict for stdout, or (exit code, stdout, stderr), or an exception."""
        queue = list(replies)

        def runner(command, **options):
            self.calls.append((command, options, sorted(Path(options["cwd"]).iterdir())))
            reply = queue.pop(0)
            if isinstance(reply, Exception):
                raise reply
            code, out, err = (0, json.dumps(reply), "") if isinstance(reply, dict) else reply
            return subprocess.CompletedProcess(command, code, out, err)
        return AgyClient("m", runner=runner, **kwargs)

    def test_every_request_denies_every_tool_in_an_empty_directory(self):
        self.client(GOOD).complete("{}", SCHEMA, system="Judge.")
        command, options, contents = self.calls[0]
        denied = json.loads(command[command.index("--settings") + 1])["permissions"]["deny"]
        for action in ("command", "mcp", "read_file", "write_file", "read_url", "unsandboxed"):
            self.assertIn(f"{action}(*)", denied)
        self.assertIn("--sandbox", command)
        self.assertNotIn("--dangerously-skip-permissions", command)
        self.assertEqual(contents, [])
        self.assertFalse(Path(options["cwd"]).exists())
        self.assertNotIn("shell", options)

    def test_the_reply_and_its_provenance_are_returned(self):
        result = self.client(GOOD).complete("{}", SCHEMA)
        self.assertEqual(result.data, {"ok": True})
        p = result.provenance
        self.assertEqual((p.provider, p.model, p.attempts, p.usage.total_tokens),
                         ("agy", "m", 1, 7))

    def test_a_bad_reply_is_tried_once_more_and_then_raises(self):
        bad = {**GOOD, "structured_output": {"ok": "yes"}}
        result = self.client(bad, GOOD).complete("{}", SCHEMA)
        self.assertEqual(result.provenance.attempts, 2)
        with self.assertRaises(LLMSchemaError):
            self.client(bad, bad).complete("{}", SCHEMA)
        with self.assertRaises(LLMSchemaError):
            self.client({"status": "SUCCESS"}, max_attempts=1).complete("{}", SCHEMA)

    def test_failures_raise_with_what_agy_said(self):
        for reply, said in (
            ((1, "", "authentication required"), "authentication required"),
            ((0, "", ""), "nothing on stderr"),
            (subprocess.TimeoutExpired("agy", 1), "did not finish"),
        ):
            with self.subTest(said=said), self.assertRaisesRegex(LLMProviderError, said):
                self.client(reply, max_attempts=1).complete("{}", SCHEMA)

    def test_it_must_be_installed(self):
        with mock.patch("contextmesh.agy.shutil.which", return_value=None):
            with self.assertRaisesRegex(LLMConfigurationError, "agy login"):
                AgyClient("m")

    def test_the_command_line_can_name_it(self):
        self.assertEqual(cli._provider_model("agy:gemini-x"), ("agy", "gemini-x"))
        self.assertIsInstance(cli._checked_client("agy", "gemini-x"), AgyClient)


if __name__ == "__main__":
    unittest.main()
