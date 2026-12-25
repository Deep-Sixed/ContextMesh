#!/usr/bin/env python3
"""Measure the model answer check (contextmesh/answercheck.py) against the local one.

    CONTEXTMESH_LLM_PROVIDER=gemini CONTEXTMESH_LLM_MODEL=... GEMINI_API_KEY=... \\
        python ops/answer-check.py --replies FILE [--setup top5,reworded] SUITE...
    python ops/answer-check.py --replies FILE --replay SUITE...   # no key, no network

Without a key but with the Antigravity CLI signed in somewhere, export the
requests and answer them there; see ops/agy-replies.py.

Needs the local embedding model: ``contextmesh semantic install``.

``top5`` retrieves and ranks exactly as the local check does (``bm25+semantic``),
so a difference between those two is the check's. ``wide`` sends 20 claims ranked
mostly by meaning, and ``reworded`` also searches with the model's rewordings of
the question. Every reply is saved to ``--replies``
under a hash of the exact request, model included. A second run, or anyone
without a key, replays the same replies and gets the same table.

Sends each question and its shortlisted claims to the provider. Choose a setup
on inspected suites, then run an unseen suite once.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from contextmesh import fusion  # noqa: E402
from contextmesh.answercheck import PROMPT_VERSION, CheckedRetriever  # noqa: E402
from contextmesh.bench import (  # noqa: E402
    build_corpus,
    compare,
    load_suite,
    render_ablation,
    score_retrievers,
)
from contextmesh.llm import (  # noqa: E402
    LLMClient,
    LLMConfig,
    LLMConfigurationError,
    LLMError,
    LLMProvenance,
    LLMResult,
    TokenUsage,
    validate_instance,
)
from contextmesh.semantic import MiniLMEmbedder  # noqa: E402

LOCAL = "local check"
#: name: (label, retrieval parameters, claims sent, whether to reword first)
SETUPS = {
    "top5": ("model check, top 5", fusion.PRESETS["bm25+semantic"][1], 5, False),
    "wide": ("model check, wide 20", fusion.SHORTLIST, 20, False),
    "reworded": ("model check, reworded 20", fusion.SHORTLIST, 20, True),
}


class RecordingClient:
    """An ``LLMClient`` that remembers each reply; in replay it has only those."""

    def __init__(self, provider, model, path, client=None):
        self.provider, self.model, self.path, self.client = provider, model, Path(path), client
        self.lock = threading.Lock()
        self.replies = {}
        if self.path.exists():
            self.replies = json.loads(self.path.read_text(encoding="utf-8"))["replies"]
        self.used = set()
        self.missing = {}

    def key(self, *request):
        text = json.dumps([self.provider, self.model, *request], sort_keys=True)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:24]

    def complete(self, prompt, schema, *, schema_name, system):
        key = self.key(prompt, schema, system)
        with self.lock:
            reply = self.replies.get(key)
        if reply is None:
            if self.client is None:
                with self.lock:
                    self.missing[key] = {"system": system, "prompt": prompt, "schema": schema}
                raise LLMError("no recorded reply for this request; run it live first")
            started = time.perf_counter()
            result = self.client.complete(prompt, schema, schema_name=schema_name, system=system)
            reply = {"data": result.data, "usage": result.provenance.usage.to_dict(),
                     "attempts": result.provenance.attempts,
                     "seconds": round(time.perf_counter() - started, 3)}
            with self.lock:
                self.replies[key] = reply
        validate_instance(reply["data"], schema)
        with self.lock:
            self.used.add(key)
        return LLMResult(reply["data"], LLMProvenance(
            self.provider, self.model, "live", reply["attempts"], TokenUsage(**reply["usage"])))

    def save(self):
        self.path.write_text(json.dumps({
            "provider": self.provider, "model": self.model, "prompt_version": PROMPT_VERSION,
            "replies": dict(sorted(self.replies.items())),
        }, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("suites", nargs="+")
    parser.add_argument("--replies", required=True, metavar="FILE")
    parser.add_argument("--replay", action="store_true", help="recorded replies only")
    parser.add_argument("--export", metavar="FILE",
                        help="write the requests not yet answered, for ops/agy-replies.py")
    parser.add_argument("--model", help="with --export: the agy model that will answer")
    parser.add_argument("--setup", default=["top5"], metavar="NAME[,NAME...]",
                        type=lambda text: [SETUPS[n] and n for n in text.split(",")],
                        help=f"what to measure: {', '.join(SETUPS)} (default top5)")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--json", metavar="FILE")
    args = parser.parse_args()

    if args.export:
        if not args.model:
            parser.error("--export needs --model")
        client = RecordingClient("agy-cli", args.model, args.replies)
    elif args.replay:
        recorded = json.loads(Path(args.replies).read_text(encoding="utf-8"))
        client = RecordingClient(recorded["provider"], recorded["model"], args.replies)
    else:
        provider = os.environ.get("CONTEXTMESH_LLM_PROVIDER", "")
        model = os.environ.get("CONTEXTMESH_LLM_MODEL", "")
        try:
            config = LLMConfig.live_from_env(
                provider, model, timeout=60, max_attempts=6, base_delay=2.0, max_tokens=4096)
        except LLMConfigurationError as exc:
            parser.error(f"{exc} (set CONTEXTMESH_LLM_PROVIDER and CONTEXTMESH_LLM_MODEL)")
        client = RecordingClient(provider, model, args.replies, LLMClient(config))

    embedder = MiniLMEmbedder()
    results = []
    for name in args.suites:
        path = Path(name)
        suite = load_suite(path)
        corpus = build_corpus(suite, base=path.parent)
        built = corpus["built"]
        mode, params = fusion.PRESETS["bm25+semantic"]

        def retriever(params=params, built=built, mode=mode):
            r = fusion.FusionRetriever(built.graph, built.resolver, mode=mode, params=params,
                                       embedder=embedder)
            r.ranked("warm the index")
            return r

        retrievers = {LOCAL: retriever()}
        spent = {}
        questions = [q["q"] for q in suite["answerable"]] + suite["out_of_scope"]
        for setup in args.setup:
            label, wanted, n, rewording = SETUPS[setup]
            checked = CheckedRetriever(retriever(wanted), client, shortlist=n, reword=rewording)
            client.used = set()
            if args.export:
                for question in questions:
                    try:
                        checked.ask(question)
                    except LLMError:
                        pass
                continue
            try:  # ask everything once, several at a time; scoring then reads the replies
                with ThreadPoolExecutor(args.workers) as pool:
                    list(pool.map(checked.ask, questions))
            finally:
                if not args.replay:
                    client.save()
            retrievers[label] = checked
            used = [client.replies[k] for k in client.used]
            spent[label] = {
                "calls": len(used), "shortlist": n,
                "input_tokens": sum(r["usage"]["input_tokens"] or 0 for r in used),
                "output_tokens": sum(r["usage"]["output_tokens"] or 0 for r in used),
                "median_seconds": round(statistics.median(r["seconds"] for r in used), 2),
            }
        if args.export:
            continue
        result = score_retrievers(suite, corpus, retrievers)
        result["checker"] = {"provider": client.provider, "model": client.model,
                             "prompt_version": PROMPT_VERSION, "spent": spent}
        labels = [LOCAL, *spent]
        result["comparisons"] = [
            compare(result, a, b, "correct") for a, b in combinations(labels, 2)]
        for label, s in spent.items():
            s["reached"] = sum(
                1 for r in result["configs"][label]["rows"]
                if r["first_correct_rank"] and r["first_correct_rank"] <= s["shortlist"])
        results.append(result)
        print(f"Checker: {client.provider} / {client.model}, prompt {PROMPT_VERSION}. "
              "Latency below excludes the model call.\n")
        print(render_ablation(result), "\n")
        for label, s in spent.items():
            print(f"{label}: right claim sent for {s['reached']}; {s['calls']} calls, "
                  f"{s['input_tokens']:,} tokens in, {s['output_tokens']:,} out, "
                  f"median {s['median_seconds']} s a call")
        for c in result["comparisons"]:
            print(f"{c['from']} -> {c['to']}: +{len(c['gained'])} -{len(c['lost'])}, p={c['p']}")
        print()
    if args.export:
        Path(args.export).write_text(json.dumps({
            "provider": client.provider, "model": client.model, "prompt_version": PROMPT_VERSION,
            "requests": dict(sorted(client.missing.items())),
        }, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"{len(client.missing)} requests to answer")
    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=1, ensure_ascii=False) + "\n",
                                   encoding="utf-8")


if __name__ == "__main__":
    main()
