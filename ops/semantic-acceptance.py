#!/usr/bin/env python3
"""The real embedding model, end to end, with the network cut off.

The unit suite injects a small stand-in model so it needs no download. This
checks what a stand-in cannot: that the pinned files load, encode the same text
to the same vector, find a paraphrase, and need no connection once installed.

    contextmesh semantic install && python ops/semantic-acceptance.py
"""

from __future__ import annotations

import socket
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from contextmesh.fusion import FusionRetriever  # noqa: E402
from contextmesh.ingest import build_folder  # noqa: E402
from contextmesh.semantic import MiniLMEmbedder, SemanticUnavailable  # noqa: E402

TEXT = """# Cache

The Cache Layer holds entries for one hour.
The Index Builder writes shards every night.
The Billing Service sends invoices by post.
"""


def refuse(*args, **kwargs):
    raise AssertionError("a connection was attempted after install")


def main() -> int:
    socket.socket.connect = refuse  # type: ignore[method-assign]
    socket.create_connection = refuse  # type: ignore[assignment]

    embedder = MiniLMEmbedder()
    assert not embedder.loaded, "constructing the embedder loaded the model"
    first = list(embedder.encode("The Cache Layer holds entries for one hour."))
    embedder.encode("something else entirely")
    assert first == list(embedder.encode("The Cache Layer holds entries for one hour."))
    assert len(first) == 384 and abs(sum(x * x for x in first) - 1) < 1e-4

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "docs"
        root.mkdir()
        (root / "cache.md").write_bytes(TEXT.encode("utf-8"))
        built = build_folder(root)
        question = "How often are search partitions generated?"  # no word in common
        retriever = FusionRetriever(built.graph, built.resolver, mode="semantic",
                                    embedder=embedder)
        nearest = retriever.candidates(question, "semantic", 3)
        best = max(nearest, key=lambda c: c.similarity)
        assert "Index Builder" in built.graph.node(best.claim_id).label, nearest

        absent = MiniLMEmbedder(Path(tmp) / "nowhere")
        try:
            FusionRetriever(built.graph, built.resolver, mode="semantic",
                            embedder=absent).ask(question)
        except SemanticUnavailable as exc:
            assert exc.reason == SemanticUnavailable.NOT_INSTALLED
        else:
            raise AssertionError("semantic mode answered without a model")
        fallback = FusionRetriever(built.graph, built.resolver, mode="auto",
                                   embedder=absent).ask("When does the Cache Layer hold entries?")
        assert fallback.mode == "lexical" and fallback.fallback
    print("SEMANTIC MODEL OK: offline, repeatable, finds a paraphrase, reports its absence")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
