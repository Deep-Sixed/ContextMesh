#!/usr/bin/env python3
"""Calibrate and compare the five signal configurations of ``contextmesh/fusion.py``.

    python ops/semantic-ablation.py calibrate          # development suites only
    python ops/semantic-ablation.py evaluate SUITE...  # score PRESETS as committed

Needs the local model: ``contextmesh semantic install``.

``calibrate`` reads bench/contextmesh-docs.json and bench/contextmesh-code.json
and nothing else. Every configuration gets the same grid, minus the signals it
does not have; those with the graph also get three graph weights, each allowed
to be 0.

Objective: correct answers + correct refusals - confident errors (a wrong
answer, or any answer to an out-of-scope question). A refusal of an answerable
question scores 0: worse than answering it, better than getting it wrong.
Constraint: mean tokens per answerable question below BM25 top-3's, per suite.
Ties go to the least total graph weight, then fewest tokens, then grid order.
So the graph gets weight only where it earns a better score.

When a graph configuration calibrates to zero graph weight it equals the one
without. ``calibrate`` also prints the best setting with weight, and PRESETS
holds that one, so there is something to compare. ``evaluate`` adds one probe
per graph signal: ``bm25+semantic`` with that signal alone at a weight of
PROBE_WEIGHT, everything else unchanged. The probes were fixed before the
independent suite was run and choose nothing.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from contextmesh import fusion  # noqa: E402
from contextmesh.bench import (  # noqa: E402
    BM25,
    Item,
    ablate,
    build_corpus,
    compare,
    load_suite,
    matched_sources,
    render_ablation,
)
from contextmesh.semantic import MiniLMEmbedder  # noqa: E402

DEV_SUITES = ("contextmesh-docs.json", "contextmesh-code.json")
POOL = 10
PROBE_WEIGHT = 0.25
OFF = 1.01  # a threshold nothing reaches
COVERAGE = (0.0, 0.33, 0.67)
SEMANTIC = (0.25, 0.5, 0.75)
GRAPH = (0.0, 0.1, 0.25, 0.5)
MIN_COVERAGE = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, OFF)
MIN_SIMILARITY = (0.0, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, OFF)
RETURNED = [(1, 0.0)] + [(n, m) for n in (2, 3) for m in (0.02, 0.05, 0.1, 0.2, 0.5)]
CONFIGS = {
    "bm25": (fusion.LEXICAL, False),
    "semantic": (fusion.SEMANTIC, False),
    "bm25+semantic": (fusion.COMBINED, False),
    "bm25+graph": (fusion.LEXICAL, True),
    "bm25+semantic+graph": (fusion.COMBINED, True),
}


def prepare(name, mode, embedder):
    """Each question's candidates with raw signals, correctness and cost."""
    path = REPO / "bench" / name
    suite = load_suite(path)
    corpus = build_corpus(suite, base=path.parent)
    built = corpus["built"]
    retriever = fusion.FusionRetriever(built.graph, built.resolver, mode=mode, embedder=embedder)
    claims, _ = retriever._index()
    items = [Item(n.label, n.attrs["path"]) for n in claims]
    index = BM25([it.label for it in items])
    top3 = [sum(retriever._text_tokens(items[i].label) for i in index.top(q["q"], 3))
            for q in suite["answerable"]]
    questions = []
    asked = [(q["q"], q) for q in suite["answerable"]] + [(q, None) for q in suite["out_of_scope"]]
    for text, expected in asked:
        found = retriever.candidates(text, mode, POOL)
        ids = retriever._question_entities(text)
        questions.append({
            "answerable": expected is not None, "scored": found, "entities": ids,
            "mentions": None,
            "correct": [bool(expected and matched_sources(items[c.index], expected))
                        for c in found],
            "cost": [retriever.claim_cost(c.claim_id) for c in found],
        })
    return {"name": name, "fingerprint": corpus["fingerprint"], "retriever": retriever,
            "questions": questions, "token_cap": sum(top3) / len(top3)}


def gates(mode):
    cov = MIN_COVERAGE if mode != fusion.SEMANTIC else (OFF,)
    sim = MIN_SIMILARITY if mode != fusion.LEXICAL else (OFF,)
    return list(itertools.product(cov, sim))


PREPARED = {}


def score_block(job):
    """All gates and return rules for one (coverage, semantic) blend, every graph weight."""
    import numpy as np

    config, coverage, semantic = job
    mode, graph = CONFIGS[config]
    suites = PREPARED[mode]
    gate = gates(mode)
    min_cov = np.array([g[0] for g in gate])[:, None]
    min_sim = np.array([g[1] for g in gate])[:, None]
    weights = list(itertools.product(GRAPH, repeat=3)) if graph else [(0.0, 0.0, 0.0)]
    base_params = fusion.Params(pool=POOL, coverage=coverage, semantic=semantic)
    tables = []
    for suite in suites:
        for q in suite["questions"]:
            found = q["scored"]
            base = [fusion.blend(c, mode, base_params) for c in found]
            if graph and found:
                suite["retriever"].graph_signals(found, base, q["entities"])
            tables.append((
                suite["name"], q["answerable"], np.array(base),
                np.array([[c.entity, c.neighbour, c.source] for c in found]).reshape(-1, 3),
                np.array([c.coverage for c in found]), np.array([c.similarity for c in found]),
                np.array([c.index for c in found]), np.array(q["correct"], dtype=bool),
                np.array(q["cost"]),
            ))
    best = {}
    for w in weights:
        shape = (len(RETURNED), len(gate))
        utility = np.zeros(shape)
        correct, refused, errors = np.zeros(shape), np.zeros(shape), np.zeros(shape)
        tokens = {s["name"]: np.zeros(shape) for s in suites}
        for name, answerable, base, signals, cov, sim, index, right, cost in tables:
            if not len(base):
                refused += not answerable
                continue
            score = np.round(base + signals @ np.array(w), 6)
            order = np.lexsort((index, -score))
            score, c, s = score[order], cov[order], sim[order]
            right_, cost_ = right[order], cost[order]
            ok = np.zeros((len(gate), len(order)), dtype=bool)
            if mode != fusion.SEMANTIC:
                ok |= (c >= min_cov) & (c > 0)
            if mode != fusion.LEXICAL:
                ok |= s >= min_sim
            nth = ok.cumsum(axis=1)
            any_ok = ok.any(axis=1)
            top = np.where(any_ok, score[ok.argmax(axis=1)], np.inf)[:, None]
            for r, (count, margin) in enumerate(RETURNED):
                chosen = ok & (nth <= count) & (score >= top - margin)
                if answerable:
                    good = (chosen & right_).any(axis=1)
                    correct[r] += good
                    errors[r] += any_ok & ~good
                    tokens[name][r] += chosen @ cost_
                else:
                    refused[r] += ~any_ok
                    errors[r] += any_ok
        utility = correct + refused - errors
        total = sum(tokens.values())
        allowed = np.ones(shape, dtype=bool)
        for suite in suites:
            n = sum(q["answerable"] for q in suite["questions"])
            allowed &= tokens[suite["name"]] / n < suite["token_cap"]
        utility = np.where(allowed, utility, -np.inf)
        peak = utility.max()
        tied = np.argwhere(utility == peak)
        r, g = min(tied, key=lambda rg: (total[tuple(rg)], tuple(rg)))
        params = fusion.Params(
            pool=POOL, coverage=coverage, semantic=semantic, entity=w[0], neighbour=w[1],
            source=w[2], min_coverage=gate[g][0], min_similarity=gate[g][1],
            max_answers=RETURNED[r][0], margin=RETURNED[r][1],
        )
        found = ((-peak, round(sum(w), 3), total[r, g], coverage, semantic, w), params, {
            "correct": int(correct[r, g]), "refused_out_of_scope": int(refused[r, g]),
            "confident_errors": int(errors[r, g]), "objective": int(peak),
            "tokens": int(total[r, g]),
        })
        kind = "weighted" if sum(w) else "zero"
        if kind not in best or found[0] < best[kind][0]:
            best[kind] = found
    return config, best


def calibrate():
    embedder = MiniLMEmbedder()
    for mode in (fusion.LEXICAL, fusion.SEMANTIC, fusion.COMBINED):
        PREPARED[mode] = [prepare(name, mode, embedder) for name in DEV_SUITES]
        for suite in PREPARED[mode]:
            suite["retriever"].embedder = None  # workers rank; they never encode
    for suite in PREPARED[fusion.LEXICAL]:
        print(f"{suite['name']}: corpus {suite['fingerprint']}, "
              f"token cap {suite['token_cap']:.1f} (BM25 top-3)")
    jobs = []
    for config, (mode, _) in CONFIGS.items():
        for coverage in COVERAGE if mode != fusion.SEMANTIC else (0.0,):
            for semantic in SEMANTIC if mode == fusion.COMBINED else (0.5,):
                jobs.append((config, coverage, semantic))
    chosen = {}
    with ProcessPoolExecutor() as pool:
        for config, best in pool.map(score_block, jobs):
            for kind, found in best.items():
                held = chosen.setdefault(config, {})
                if kind not in held or found[0] < held[kind][0]:
                    held[kind] = found
    for config, kinds in chosen.items():
        key, params, result = min(kinds.values(), key=lambda f: f[0])
        print(f"\n{config}\n  chosen: {json.dumps(params.__dict__)}\n"
              f"  on dev: {json.dumps(result)}")
        if CONFIGS[config][1]:
            _, params, result = kinds["weighted"]
            print(f"  best with graph weight: {json.dumps(params.__dict__)}\n"
                  f"  on dev: {json.dumps(result)}")


def evaluate(suites, out):
    embedder = MiniLMEmbedder()
    mode, params = fusion.PRESETS["bm25+semantic"]
    probes = {f"probe: {signal}": (mode, replace(params, **{signal: PROBE_WEIGHT}))
              for signal in ("entity", "neighbour", "source")}
    results = []
    for name in suites:
        path = Path(name)
        suite = load_suite(path)
        result = ablate(suite, build_corpus(suite, base=path.parent), embedder,
                        {**fusion.PRESETS, **probes})
        pairs = [("bm25", "bm25+graph"), ("bm25", "bm25+semantic"),
                 ("bm25+semantic", "bm25+semantic+graph")]
        pairs += [("bm25+semantic", probe) for probe in probes]
        result["comparisons"] = [
            compare(result, a, b, key) for a, b in pairs for key in ("correct", "hit_at_1")
        ]
        results.append(result)
        print(render_ablation(result), "\n")
        for c in result["comparisons"]:
            print(f"{c['from']} -> {c['to']} ({c['key']}): "
                  f"+{len(c['gained'])} -{len(c['lost'])}, p={c['p']}")
        print()
    if out:
        Path(out).write_text(json.dumps(results, indent=1, ensure_ascii=False) + "\n",
                             encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("calibrate")
    run = sub.add_parser("evaluate")
    run.add_argument("suites", nargs="+")
    run.add_argument("--json", metavar="FILE")
    args = parser.parse_args()
    if args.command == "calibrate":
        calibrate()
    else:
        evaluate(args.suites, args.json)


if __name__ == "__main__":
    main()
