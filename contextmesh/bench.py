"""Benchmark question answering over a folder: correctness and token cost.

The figures this project has quoted ("60 tokens against 7,300") compare a walk's
path with a fixed budget: ``Walker.tokens_flat`` is 40 claims sampled by a hash
of the question, plus a 160-token window each, whatever the question asks. It
never checks whether that sample holds the answer, and nothing checked whether
the walk's answer was right. This module measures both, on labelled questions:

* **graph walk** — ``Walker.ask``; correct when the answer claim comes from an
  accepted file and contains an expected phrase; on an out-of-scope question,
  correct when it refuses (a dead end) instead of answering.
* **BM25 top-k** — a plain lexical baseline over the *same* claim sentences,
  for k in 1, 3, 5; correct when any of the k contains the answer. It never
  refuses, so it is wrong on every out-of-scope question by construction.
* **read everything** — every claim in the corpus, at the full token cost.
  Correct exactly when *some* extracted claim answers the question, which is
  also the ceiling for every method here: a sentence the extractor dropped (no
  verb, under four words, inside a table) cannot be returned by any of them.
  That ceiling is reported as ``covered``, and each method's accuracy is also
  given against it, so extraction gaps and retrieval misses stay separate.

Every method is costed with the same counter, the walker's own
(``words × 1.3 + 8`` per text). The walk is charged for every node on its
path, as the walker charges itself. The README's "flat" figure is reported
too, labelled for what it is.

Stdlib only, deterministic: the same corpus and questions give the same
result. The corpus is fingerprinted so a result can be tied to what it ran on.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import statistics
import tarfile
import tempfile
import time
import tracemalloc
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .fusion import PRESETS, FusionRetriever, Params
from .hybrid import HybridRetriever
from .ingest import PROSE_SUFFIXES, build_folder, iter_files
from .lexical import BM25 as _BM25
from .model import NodeType
from .semantic import Embedder

K_VALUES = (1, 3, 5)


@dataclass
class Item:
    """A claim the methods can return: its text and the file it came from."""

    label: str
    path: str


def load_suite(path: Any) -> Dict[str, Any]:
    suite = json.loads(Path(path).read_text(encoding="utf-8"))
    for key in ("name", "corpus", "answerable", "out_of_scope"):
        if key not in suite:
            raise ValueError(f"benchmark suite {path} has no {key!r}")
    return suite


def is_correct(item: Optional[Item], expected: Dict[str, Any]) -> bool:
    """An answer is right if it comes from an accepted file and says the thing."""
    if item is None or item.path not in expected["paths"]:
        return False
    text = item.label.lower()
    return any(phrase.lower() in text for phrase in expected["any"])


def _plain(text: str) -> str:
    """Case, whitespace runs and Markdown emphasis do not decide correctness.

    A claim's text has its markup blanked, a quote copied from the file does
    not, so both sides are compared without it.
    """
    return " ".join(re.sub(r"[`*_]", "", text).lower().split())


def matched_sources(item: Item, expected: Dict[str, Any]) -> List[int]:
    """Which of a question's sources this claim states: same file, and a key phrase of
    *that* source. Suites without per-source phrases have one combined source; a
    source may list ``alternatives``, the other sentences that state the same fact."""
    if "sources" not in expected:
        return [0] if is_correct(item, expected) else []
    text = _plain(item.label)
    return [
        i for i, source in enumerate(expected["sources"])
        if any(
            item.path == stated["path"]
            and any(_plain(phrase) in text for phrase in stated["key_phrases"])
            for stated in source.get("alternatives", [source])
        )
    ]


# BM25 lives in ``lexical`` so the baseline and the hybrid share one
# implementation; re-exported here for callers of the benchmark.
BM25 = _BM25


def _copy_corpus(
    root: Path, exclude: Sequence[str], dest: Path, suffixes: Sequence[str]
) -> List[str]:
    """Copy the corpus's readable files into ``dest``, minus ``exclude``."""
    paths, _ = iter_files(root, suffixes=suffixes)
    kept = []
    for path in paths:
        rel = path.relative_to(root).as_posix()
        if rel in exclude:
            continue
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        kept.append(rel)
    return kept


def _fingerprint(root: Path, rels: Sequence[str]) -> str:
    digest = hashlib.sha256()
    for rel in sorted(rels):
        digest.update(rel.encode())
        digest.update(hashlib.sha256((root / rel).read_bytes()).digest())
    return digest.hexdigest()[:16]


def extract_archive(archive: Path, dest: Path, sha256: Optional[str] = None) -> Path:
    """Unpack a frozen corpus archive into ``dest``; regular files only.

    A suite whose questions were frozen against a snapshot names that snapshot
    rather than the live repository, so editing the docs cannot move the
    corpus under its answers. The archive's hash is checked when the suite
    gives one, and members that are not plain relative files are refused.
    """
    data = archive.read_bytes()
    if sha256 is not None and hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError(f"corpus archive {archive} does not match its recorded sha256")
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar.getmembers():
            name = member.name
            parts = Path(name).parts
            if not member.isfile() or name.startswith("/") or ".." in parts or "\\" in name:
                raise ValueError(f"corpus archive {archive} has an unsafe member {name!r}")
            target = dest.joinpath(*parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            source = tar.extractfile(member)
            assert source is not None
            target.write_bytes(source.read())
    return dest


def build_corpus(suite: Dict[str, Any], base: Any = ".") -> Dict[str, Any]:
    """Copy and build a suite's corpus once; ``evaluate`` can then run on it many times.

    The corpus is a folder (``root``, relative to ``base``) or a frozen archive
    (``archive``). When the suite records a ``fingerprint``, a corpus that does
    not match it is refused: its answers were written against that text.
    """
    spec = suite["corpus"]
    exclude = list(spec.get("exclude", []))
    # A suite names the file types it covers, so a new default (code files)
    # cannot quietly change what an existing suite measures. Prose only when
    # unsaid, which is what suites meant before code was read.
    suffixes = list(spec.get("suffixes", sorted(PROSE_SUFFIXES)))
    with tempfile.TemporaryDirectory() as tmp:
        if "archive" in spec:
            root = extract_archive(
                Path(base) / spec["archive"], Path(tmp) / "archive", spec.get("archive_sha256")
            )
        else:
            root = (Path(base) / spec.get("root", ".")).resolve()
        corpus = Path(tmp) / "corpus"
        rels = _copy_corpus(root, exclude, corpus, suffixes)
        fingerprint = _fingerprint(corpus, rels)
        if spec.get("fingerprint") and spec["fingerprint"] != fingerprint:
            raise ValueError(
                f"suite {suite['name']!r} was frozen against corpus {spec['fingerprint']}, "
                f"this corpus is {fingerprint}"
            )
        started = time.perf_counter()
        built = build_folder(corpus)
        build_seconds = time.perf_counter() - started
    return {
        "built": built,
        "files": len(rels),
        "fingerprint": fingerprint,
        "build_seconds": build_seconds,
    }


def run(
    suite: Dict[str, Any], base: Any = ".", hybrid: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """Run ``suite`` with its corpus root resolved against ``base``.

    ``python -m contextmesh bench`` passes the suite file's own directory, so a
    suite names its corpus relative to itself and runs the same from anywhere.
    ``hybrid`` overrides the hybrid retriever's parameters (k, weights,
    min_coverage); calibration uses it, nothing else should.
    """
    return evaluate(suite, build_corpus(suite, base), hybrid=hybrid)


def evaluate(
    suite: Dict[str, Any], corpus: Dict[str, Any], hybrid: Optional[Dict[str, Any]] = None,
    methods_wanted: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    built = corpus["built"]
    graph, walker = built.graph, built.walker
    cost = walker._text_tokens
    claims = [n for n in graph.nodes.values() if n.type is NodeType.CLAIM and n.live]
    items = [Item(n.label, n.attrs["path"]) for n in claims]
    by_id = {n.id: it for n, it in zip(claims, items)}
    index = BM25([it.label for it in items])

    tracemalloc.start()
    retriever = HybridRetriever(graph, built.resolver, **(hybrid or {}))
    retriever._index()
    hybrid_index_bytes = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()

    # Each method answers with the items it hands over, whether it answered at
    # all, what it cost, and anything worth keeping about how.
    def walk(question: str) -> Dict[str, Any]:
        w = walker.ask(question)
        node = graph.node(w.answer_id) if w.resolved else None
        item = Item(node.label, node.attrs.get("path", "")) if node else None
        return {
            "items": [item] if item else [], "answered": w.resolved, "tokens": w.tokens_walked,
            "answer": item.label if item else None, "answer_path": item.path if item else None,
            "dead_end": w.dead_end.value if w.dead_end else None, "hops": w.hops,
            "readme_flat_tokens": w.tokens_flat,
        }

    def bm25_at(k: int):
        def answer(question: str) -> Dict[str, Any]:
            hits = [items[i] for i in index.top(question, k)]
            return {"items": hits, "answered": bool(hits),
                    "tokens": sum(cost(h.label) for h in hits)}
        return answer

    def hybrid_answer(question: str) -> Dict[str, Any]:
        a = retriever.ask(question)
        item = by_id.get(a.answer_id) if a.resolved else None
        given = [by_id[i] for i in a.answer_ids if i in by_id]
        return {
            "items": given, "answered": a.resolved, "tokens": a.tokens,
            "claims_returned": len(given),
            "answer": item.label if item else None, "answer_path": item.path if item else None,
            "refused": a.refused, "path_nodes": [n for _, n in a.path],
        }

    answerers = {"walk": walk, **{f"bm25@{k}": bm25_at(k) for k in K_VALUES},
                 "hybrid": hybrid_answer}
    if methods_wanted is not None:
        answerers = {m: f for m, f in answerers.items() if m in methods_wanted}
    latency: Dict[str, List[float]] = {m: [] for m in answerers}

    def ask(method: str, question: str) -> Dict[str, Any]:
        started = time.perf_counter()
        out = answerers[method](question)
        latency[method].append(time.perf_counter() - started)
        return out

    rows: List[Dict[str, Any]] = []
    for expected in suite["answerable"]:
        row: Dict[str, Any] = {
            "q": expected["q"],
            "covered": any(matched_sources(it, expected) for it in items),
        }
        for method in answerers:
            out = ask(method, expected["q"])
            got = out.pop("items")
            out["correct"] = any(matched_sources(it, expected) for it in got)
            row[method] = out
        rows.append(row)

    refusals = []
    for question in suite["out_of_scope"]:
        row = {"q": question}
        for method in answerers:
            out = ask(method, question)
            row[f"{method}_refused"] = not out["answered"]
            if method == "walk":
                row["dead_end"] = out["dead_end"]
        # Kept under the names earlier results used.
        if "bm25@1" in answerers:
            row["bm25_returned"] = not row["bm25@1_refused"]
        refusals.append(row)

    everything = sum(cost(it.label) for it in items)
    n = len(rows)
    covered = sum(r["covered"] for r in rows)

    methods: Dict[str, Any] = {}
    for method in answerers:
        correct = sum(r[method]["correct"] for r in rows)
        toks = [r[method]["tokens"] for r in rows]
        methods[method] = {
            "correct": correct,
            "accuracy": round(correct / n, 3) if n else 0.0,
            "accuracy_of_covered": round(correct / covered, 3) if covered else 0.0,
            "answered": sum(r[method]["answered"] for r in rows),
            # Answered, and wrong: the failure an answer path makes look right.
            "wrong": sum(r[method]["answered"] and not r[method]["correct"] for r in rows),
            "mean_tokens": round(statistics.mean(toks), 1) if toks else 0.0,
            "median_tokens": statistics.median(toks) if toks else 0,
            "refused_out_of_scope": sum(r[f"{method}_refused"] for r in refusals),
            "mean_latency_ms": round(1000 * statistics.mean(latency[method]), 2)
            if latency[method] else 0.0,
        }
    if "walk" in methods:
        walked = [r for r in rows if r["walk"]["answered"]]
        methods["walk"]["median_hops"] = (
            statistics.median([r["walk"]["hops"] for r in walked]) if walked else 0
        )
    if "hybrid" in methods:
        methods["hybrid"]["index_peak_bytes"] = hybrid_index_bytes
        methods["hybrid"]["params"] = {
            "k": retriever.k, "weights": retriever.weights,
            "min_coverage": retriever.min_coverage,
            "max_answers": retriever.max_answers, "margin": retriever.margin,
        }
    methods["read_everything"] = {
        "correct": covered,
        "accuracy": round(covered / n, 3) if n else 0.0,
        "accuracy_of_covered": 1.0 if covered else 0.0,
        "answered": n,
        "wrong": n - covered,
        "mean_tokens": everything,
        "median_tokens": everything,
        "refused_out_of_scope": 0,
        "mean_latency_ms": 0.0,
    }
    flat = [r["walk"]["readme_flat_tokens"] for r in rows if "walk" in r]

    return {
        "suite": suite["name"],
        "corpus": {
            "files": corpus["files"],
            "fingerprint": corpus["fingerprint"],
            "claims": len(items),
            "tokens": everything,
            "build_seconds": round(corpus["build_seconds"], 2),
        },
        "questions": {
            "answerable": n,
            "covered": covered,
            "out_of_scope": len(refusals),
            "not_covered": [r["q"] for r in rows if not r["covered"]],
        },
        "methods": methods,
        "readme_flat_metric": {
            "about": "Walker.tokens_flat: 40 claims sampled by question hash + 160 tokens "
                     "of window each; not a retriever, never checked for the answer",
            "mean_tokens": round(statistics.mean(flat), 1) if flat else 0.0,
        },
        "rows": rows,
        "refusals": refusals,
    }


def render(result: Dict[str, Any]) -> str:
    """A Markdown summary of a result."""
    c, q = result["corpus"], result["questions"]
    lines = [
        f"Suite `{result['suite']}`: {c['files']} files, {c['claims']} claims, "
        f"{c['tokens']:,} tokens (corpus `{c['fingerprint']}`, built in {c['build_seconds']} s). "
        f"{q['answerable']} answerable questions, of which {q['covered']} have an answer "
        f"in the extracted claims (the ceiling for every method); "
        f"{q['out_of_scope']} out of scope.",
        "",
        "| Method | Correct | Of covered | Wrong answers | Mean tokens / question "
        "| Out-of-scope refused | Mean latency |",
        "|---|---|---|---|---|---|---|",
    ]
    names = {
        "hybrid": "Hybrid (BM25 + graph)",
        "walk": "Graph walk",
        "bm25@1": "BM25 top-1",
        "bm25@3": "BM25 top-3",
        "bm25@5": "BM25 top-5",
        "read_everything": "Read everything",
    }
    for key, label in names.items():
        m = result["methods"].get(key)
        if m is None:
            continue
        lines.append(
            f"| {label} | {m['correct']}/{q['answerable']} ({m['accuracy']:.0%}) | "
            f"{m['correct']}/{q['covered']} ({m['accuracy_of_covered']:.0%}) | "
            f"{m['wrong']} | {m['mean_tokens']:,} | "
            f"{m['refused_out_of_scope']}/{q['out_of_scope']} | "
            f"{m['mean_latency_ms']:.1f} ms |"
        )
    w = result["methods"].get("walk", {"answered": 0, "median_hops": 0})
    if q["not_covered"]:
        lines += ["", "Not answerable from the extracted claims: "
                  + "; ".join(f"\"{x}\"" for x in q["not_covered"]) + "."]
    lines += [
        "",
        f"The walk answered {w['answered']}/{q['answerable']} answerable questions "
        f"(median {w['median_hops']} hops). The README's \"flat\" figure averaged "
        f"{result['readme_flat_metric']['mean_tokens']:,} tokens: "
        f"{result['readme_flat_metric']['about']}.",
    ]
    return "\n".join(lines)


# ── ablation: the same retriever with signals switched on and off ─────────


def ablate(
    suite: Dict[str, Any],
    corpus: Dict[str, Any],
    embedder: Embedder,
    configs: Optional[Dict[str, Tuple[str, Params]]] = None,
) -> Dict[str, Any]:
    """Score each configuration of ``FusionRetriever`` on one corpus and question set.

    Everything but the signals is shared: claims, vectors, the token count (each
    returned claim plus the source it cites) and the scoring rule. Two views:

    * **answers**, after verification, runners-up and refusal, and
    * **ranking**, before any of them: where the first correct claim sits. A
      signal that improves selection shows up here whatever the thresholds do.

    A *confident error* is any answer that is wrong: no returned claim is
    correct, or the question had no answer in the corpus.
    """
    built = corpus["built"]
    retrievers = {}
    for name, (mode, params) in (configs or PRESETS).items():
        retriever = FusionRetriever(
            built.graph, built.resolver, mode=mode, params=params, embedder=embedder
        )
        retriever.ask("warm the index")  # so latency is per question, not per build
        retrievers[name] = retriever
    out = score_retrievers(suite, corpus, retrievers)
    out["embedder"] = embedder.name
    for name, (mode, params) in (configs or PRESETS).items():
        out["configs"][name].update(mode=mode, params=dict(params.__dict__))
    return out


def score_retrievers(
    suite: Dict[str, Any], corpus: Dict[str, Any], retrievers: Dict[str, Any]
) -> Dict[str, Any]:
    """Score anything whose ``ask`` returns a ``FusionAnswer``; the rules ``ablate`` describes."""
    graph = corpus["built"].graph
    items = {
        n.id: Item(n.label, n.attrs["path"])
        for n in graph.nodes.values() if n.type is NodeType.CLAIM and n.live
    }
    answerable = suite["answerable"]
    covered = [any(matched_sources(it, q) for it in items.values()) for q in answerable]
    out: Dict[str, Any] = {
        "suite": suite["name"], "fingerprint": corpus["fingerprint"], "claims": len(items),
        "answerable": len(answerable), "covered": sum(covered),
        "out_of_scope": len(suite["out_of_scope"]), "configs": {},
    }
    for name, retriever in retrievers.items():
        rows, seconds = [], []
        for expected, is_covered in zip(answerable, covered):
            started = time.perf_counter()
            answer = retriever.ask(expected["q"])
            seconds.append(time.perf_counter() - started)
            hit = set()
            for claim_id in answer.answer_ids:
                hit.update(matched_sources(items[claim_id], expected))
            position = next(
                (i for i, c in enumerate(answer.scored, 1)
                 if matched_sources(items[c.claim_id], expected)), None,
            )
            rows.append({
                "q": expected["q"], "category": expected.get("category"), "covered": is_covered,
                "answered": answer.resolved, "correct": bool(hit),
                "complete": len(hit) == len(expected.get("sources", [0])),
                "first_correct_rank": position, "tokens": answer.tokens,
                "answers": [items[i].label for i in answer.answer_ids],
            })
        refusals = []
        for question in suite["out_of_scope"]:
            answer = retriever.ask(question)
            refusals.append({"q": question, "refused": not answer.resolved,
                             "answers": [items[i].label for i in answer.answer_ids]})
        wrong = sum(r["answered"] and not r["correct"] for r in rows)
        answered_oos = sum(not r["refused"] for r in refusals)
        ranks = [r["first_correct_rank"] for r in rows]
        categories = sorted({r["category"] for r in rows if r["category"]})
        multi = [r for r in rows if r["category"] == "multi_document"]
        out["configs"][name] = {
            "correct": sum(r["correct"] for r in rows),
            "wrong": wrong,
            "refused_answerable": sum(not r["answered"] for r in rows),
            "refused_out_of_scope": len(refusals) - answered_oos,
            "confident_errors": wrong + answered_oos,
            "complete_multi_document": [sum(r["complete"] for r in multi), len(multi)],
            "by_category": {
                c: [sum(r["correct"] for r in rows if r["category"] == c),
                    sum(r["category"] == c for r in rows)] for c in categories
            },
            "hit_at_1": sum(r == 1 for r in ranks),
            "hit_at_3": sum(r is not None and r <= 3 for r in ranks),
            "mrr": round(statistics.mean(1 / r if r else 0.0 for r in ranks), 3),
            "mean_tokens": round(statistics.mean(r["tokens"] for r in rows), 1),
            "mean_latency_ms": round(1000 * statistics.mean(seconds), 2),
            "rows": rows, "refusals": refusals,
        }
    return out


def compare(result: Dict[str, Any], a: str, b: str, key: str = "correct") -> Dict[str, Any]:
    """Question by question, what ``b`` gained and lost against ``a``.

    ``p`` is the exact two-sided sign test on the questions where they differ
    (McNemar's test): how often a split this uneven happens by chance.
    """
    def value(row: Dict[str, Any]) -> bool:
        return row["first_correct_rank"] == 1 if key == "hit_at_1" else bool(row[key])

    rows_a, rows_b = result["configs"][a]["rows"], result["configs"][b]["rows"]
    gained = [y["q"] for x, y in zip(rows_a, rows_b) if value(y) and not value(x)]
    lost = [y["q"] for x, y in zip(rows_a, rows_b) if value(x) and not value(y)]
    n, low = len(gained) + len(lost), min(len(gained), len(lost))
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(low + 1)) / 2 ** n) if n else 1.0
    return {"from": a, "to": b, "key": key, "gained": gained, "lost": lost, "p": round(p, 3)}


def render_ablation(result: Dict[str, Any]) -> str:
    n, oos = result["answerable"], result["out_of_scope"]
    lines = [
        f"Suite `{result['suite']}`: corpus `{result['fingerprint']}`, {result['claims']} claims, "
        f"{n} answerable questions ({result['covered']} covered), {oos} out of scope.",
        "",
        "| Configuration | Correct | Wrong | Refused, answerable | Out-of-scope refused "
        "| Confident errors | Hit@1 | Hit@3 | MRR | Tokens | Latency |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, c in result["configs"].items():
        lines.append(
            f"| {name} | {c['correct']}/{n} | {c['wrong']} | {c['refused_answerable']} | "
            f"{c['refused_out_of_scope']}/{oos} | {c['confident_errors']} | {c['hit_at_1']} | "
            f"{c['hit_at_3']} | {c['mrr']:.3f} | {c['mean_tokens']:.0f} | "
            f"{c['mean_latency_ms']:.1f} ms |"
        )
    return "\n".join(lines)
