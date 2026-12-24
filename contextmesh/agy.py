"""The Antigravity CLI (``agy``) as a model, for a machine signed in to it and no API key.

``AgyClient`` offers the one method of ``LLMClient`` the answer check uses. It
is not one of the providers in ``llm.py``: there is no key and no HTTP request
here, only a local program with its own sign-in.

**agy is an agent, not a bare model.** It has file, shell and web tools and
whatever MCP servers its user attached, some perhaps always allowed. The text it
is handed comes from documents, and a document can contain instructions. So each
request runs in a new empty directory with its tools denied for that session.
In agy a deny rule beats an allow rule. A version of agy that does not know
``--settings`` fails instead of running without the rules.

agy adds its own instructions to each request, about 20,000 tokens, and takes
around 40 seconds. It keeps each request in its own local history.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from typing import Any, Callable, Dict, Mapping, Optional

from .llm import (
    LLMConfigurationError,
    LLMProvenance,
    LLMProviderError,
    LLMResult,
    LLMSchemaError,
    TokenUsage,
    validate_instance,
)

PROVIDER = "agy"
#: The tool actions denied. Asked outright to use MCP, a shell, file reads, file writes
#: and web access, agy 1.5.30 refused each one with these. An action agy adds later
#: would not be covered until it is listed here.
DENIED = ("command", "execute_url", "mcp", "read_file", "read_url", "unsandboxed", "write_file")
SETTINGS = {"permissions": {"deny": [f"{action}(*)" for action in DENIED]}}

Runner = Callable[..., "subprocess.CompletedProcess[str]"]


class AgyClient:
    """Structured replies from ``agy --print``, with its tools denied."""

    def __init__(
        self, model: str, *, timeout: int = 180, max_attempts: int = 2,
        runner: Runner = subprocess.run,
    ) -> None:
        if not model.strip():
            raise LLMConfigurationError("model must be a non-empty string")
        found = shutil.which("agy")
        if found is None:
            raise LLMConfigurationError(
                "the Antigravity CLI (agy) is not on PATH; install it, then run: agy login"
            )
        self.program = found
        self.model = model
        self.timeout = timeout
        self.max_attempts = max_attempts
        self.runner = runner

    def run(self, prompt: str, schema: Mapping[str, Any], system: Optional[str]) -> Dict[str, Any]:
        """One request; agy's whole JSON reply, with ``structured_output`` validated."""
        text = (f"{system}\n\n" if system else "") + (
            "Answer from this input alone. Use no tools and read no files.\n\nInput:\n" + prompt)
        with tempfile.TemporaryDirectory(prefix="contextmesh-agy-") as empty:
            try:
                done = self.runner(
                    [self.program, "-p", text, "--model", self.model, "--output-format", "json",
                     "--json-schema", json.dumps(schema), "--settings", json.dumps(SETTINGS),
                     "--sandbox", "--disable-slash-commands",
                     "--print-timeout", f"{self.timeout}s"],
                    cwd=empty, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                    encoding="utf-8", timeout=self.timeout + 30,
                )
            except subprocess.TimeoutExpired:
                raise LLMProviderError(f"agy did not finish in {self.timeout} seconds") from None
            except OSError as exc:
                raise LLMProviderError(f"agy could not be run: {exc.strerror}") from None
        try:
            reply = json.loads(done.stdout)
        except ValueError:
            reply = None
        if done.returncode or not isinstance(reply, dict):
            said = " ".join((done.stderr or "").split())[:300] or "nothing on stderr"
            raise LLMProviderError(f"agy exited {done.returncode} without a usable reply: {said}")
        data = reply.get("structured_output")
        if not isinstance(data, dict):
            raise LLMSchemaError(f"agy gave no structured output (status {reply.get('status')!r})")
        validate_instance(data, schema)
        return reply

    def complete(
        self, prompt: str, schema: Mapping[str, Any], *,
        schema_name: str = "contextmesh_output", system: Optional[str] = None,
    ) -> LLMResult:
        for attempt in range(1, self.max_attempts + 1):
            try:
                reply = self.run(prompt, schema, system)
                break
            except (LLMProviderError, LLMSchemaError):
                if attempt == self.max_attempts:
                    raise
        usage = reply.get("usage") or {}
        return LLMResult(reply["structured_output"], LLMProvenance(
            PROVIDER, self.model, "live", attempt,
            TokenUsage(*(usage.get(k) for k in ("input_tokens", "output_tokens", "total_tokens"))),
            reply.get("conversation_id"),
        ))
