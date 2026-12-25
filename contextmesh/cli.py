"""Command line: build the graph, ask it things, and see what it is hiding.

    python -m contextmesh demo          # the worked example, end to end
    python -m contextmesh ask "..."     # one question, one readable path
    python -m contextmesh health        # graph health signals
    python -m contextmesh export        # write the dashboard's data
    python -m contextmesh invalidate    # break an assumption, show the fallout
    python -m contextmesh execute       # break one, then re-run only what fell
    python -m contextmesh ingest DIR    # build from your own Markdown, text and Python files
    python -m contextmesh ask --folder DIR "..."   # ask your files, not the demo
    python -m contextmesh ask --checked PROVIDER:MODEL "..."   # a model accepts or refuses
"""

from __future__ import annotations

import argparse
import builtins
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

from .demo import run
from .execute import Event
from .execute import demo as execute_demo
from .health import check
from .model import AssumptionStatus, NodeType

DASHBOARD_HTML = Path(__file__).resolve().parent.parent / "dashboard" / "index.html"
DEFAULT_SUITE = Path(__file__).resolve().parent.parent / "bench" / "contextmesh-docs.json"

RULE = "─" * 78
#: Claims sent to the model by ``ask --checked``, as measured in docs/BENCHMARKS.md.
CHECKED_SHORTLIST = 20

ASCII_FALLBACKS = str.maketrans({
    "─": "-",
    "·": "*",
    "→": "->",
    "—": "-",
    "✓": "+",
    "✗": "x",
    "…": "...",
    "█": "#",
})


def _stream_supports_presentation(stream: Any) -> bool:
    encoding = getattr(stream, "encoding", None) or "utf-8"
    try:
        "─ · → — ✓ ✗ … █".encode(encoding)
    except (LookupError, UnicodeEncodeError):
        return False
    return True


def _safe_text(value: Any, stream: Any) -> str:
    text = str(value)
    if _stream_supports_presentation(stream):
        return text
    return text.translate(ASCII_FALLBACKS)


def print(
    *values: Any,
    sep: str = " ",
    end: str = "\n",
    file: Any = None,
    flush: bool = False,
) -> None:
    stream = sys.stdout if file is None else file
    safe_values = [_safe_text(value, stream) for value in values]
    builtins.print(*safe_values, sep=sep, end=end, file=stream, flush=flush)


def _h(title: str) -> None:
    print(f"\n{title}\n{RULE}")


def _fmt(n: float) -> str:
    return f"{n:,}"


# ── commands ─────────────────────────────────────────────────────────────
def cmd_demo(args: argparse.Namespace) -> int:
    result = run(rounds=args.rounds)
    graph, walker, build = result.graph, result.walker, result.build

    _h("BUILD PATH · what earns a node in the graph")
    for stage in build.stages:
        bar = "█" * min(40, stage.admitted // max(1, build.spans_in // 40 or 1))
        print(
            f"  {stage.name:<8} {stage.caption:<22} "
            f"admitted {stage.admitted:>5}  dropped {stage.dropped:>5}  {bar}"
        )
    print(
        f"\n  spans in {_fmt(build.spans_in)} · dropped at resolve "
        f"{_fmt(build.dropped_at_resolve)} · committed → walkable "
        f"{_fmt(build.committed_walkable)}"
    )

    _h("CONTEXT MESH · the live graph")
    for name, count in graph.type_counts().items():
        if count:
            print(f"  {name:<12} {count:>4}")
    print("\n  edges by type")
    for name, count in graph.edge_counts().items():
        if count:
            print(f"  {name:<14} {count:>4}")
    print(f"\n  untyped edges: {graph.untyped_edges}")

    _h("WALKING · every answer walks a path you can read")
    print(
        f"  {len(walker.walks)} walks · {walker.resolved_rate:.1%} resolved · "
        f"median {walker.median_hops()} hops · "
        f"{walker.token_saving():.1%} fewer tokens than flat top-k"
    )
    for walk in [w for w in walker.walks if w.resolved][:3]:
        print(f"\n  Q: {walk.question}")
        for line in walk.path().splitlines():
            print(f"    {line}")

    _h("DEAD ENDS · walks that ended nowhere")
    for reason, count in walker.dead_end_ledger().items():
        print(f"  {reason:<20} {count:>4}")
    for walk in [w for w in walker.walks if w.dead_end][:2]:
        print(f"\n  Q: {walk.question}\n    {walk.dead_end.value}: {walk.detail}")

    _h("DECISION HISTORY · append-only")
    for record in result.decisions.records:
        marker = "→ supersedes " + record.supersedes if record.supersedes else ""
        print(f"  [{record.at_build}] {record.title} {marker}")
        print(f"        {record.rationale}")

    _h("SELECTIVE INVALIDATION · what fell, and what did not")
    inv = result.invalidation
    if inv is None:
        print("  nothing was rejected in this run")
    else:
        print(f"  rejected: {inv.statement}")
        print(f"  blast radius: {inv.blast_radius} node(s); preserved: {len(inv.preserved)}")
        for node_id in inv.invalidated:
            print(f"    ✗ {inv.why(node_id)}")
        if inv.replacement_id:
            replacement = graph.assumptions[inv.replacement_id]
            print(f"  replacement: {replacement.statement}")

    _h("GRAPH HEALTH")
    for signal in check(graph, result.resolver, walker):
        mark = {"error": "!!", "warn": " !", "info": "  "}[signal.severity]
        print(f"  {mark} {signal.kind:<24} {signal.count:>4}  {signal.detail}")
    return 0


def _source_graph(args: argparse.Namespace) -> Any:
    """The demo, or a folder build when ``--folder`` names one.

    Returns something with ``graph``, ``resolver`` and ``walker``.
    """
    folder = getattr(args, "folder", None)
    if folder is None:
        return run(rounds=args.rounds)
    from .ingest import IngestError, build_folder

    try:
        return build_folder(folder, max_total_bytes=_total_bytes(args))
    except IngestError as exc:
        raise SystemExit(f"contextmesh: {exc}") from exc


def _total_bytes(args: argparse.Namespace) -> int:
    from .ingest import DEFAULT_MAX_TOTAL_BYTES

    mb = getattr(args, "max_total_mb", None)
    return DEFAULT_MAX_TOTAL_BYTES if mb is None else int(mb * 1_000_000)


def _megabytes(value: str) -> float:
    try:
        mb = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{value!r} is not a number of megabytes")
    if not mb > 0:
        raise argparse.ArgumentTypeError("the total size limit must be more than 0 MB")
    return mb


def _where(node: Any) -> str:
    """Where a claim sits in a real file, and how far to trust the lift."""
    location = node.attrs.get("location")
    if not location:
        return ""
    verified = "verified" if node.attrs.get("verified") else "unverified"
    return f"   [{location} · {node.attrs.get('confidence', '?')} confidence · {verified}]"


def cmd_ingest(args: argparse.Namespace) -> int:
    from .ingest import IngestError, build_folder

    try:
        built = build_folder(args.folder, max_total_bytes=_total_bytes(args))
    except IngestError as exc:
        print(f"contextmesh: {exc}", file=sys.stderr)
        return 2
    summary = built.summary()
    if args.json:
        summary["skipped"] = [{"path": s.path, "reason": s.reason} for s in built.skipped]
        builtins.print(json.dumps(summary, indent=2, sort_keys=True))
        return 0
    _h(f"INGEST {summary['root']}")
    print(f"  ingested at    {summary['ingested_at']}  (wall clock; not stored in the graph)")
    print(f"  files read     {summary['files_read']}")
    print(f"  files skipped  {summary['files_skipped']}")
    for item in built.skipped[:10]:
        print(f"                 · {item.path}: {item.reason}")
    if len(built.skipped) > 10:
        print(f"                 · … and {len(built.skipped) - 10} more (--json lists all)")
    print(f"  text read      {summary['bytes_read'] / 1e6:.1f} MB of a "
          f"{summary['max_total_bytes'] / 1e6:g} MB limit")
    from .ingest import total_limit_reason

    capped = sum(
        1 for s in built.skipped if s.reason == total_limit_reason(built.max_total_bytes)
    )
    if capped:
        print(f"  ! {capped} files were left out to stay under the total size limit."
              " Point it at a narrower folder, or raise the limit with --max-total-mb"
              " (each MB costs roughly 350 MB of memory and 15 seconds).")
    print(f"  nodes live     {_fmt(summary['nodes_live'])}  {summary['by_type']}")
    print(f"  edges live     {_fmt(summary['edges_live'])}")
    conf = summary["claim_confidence"]
    print(f"  claims         high {conf['high']} · medium {conf['medium']} · low {conf['low']}"
          "  (extraction confidence; none verified)")
    _h("BUILD PATH")
    for stage in built.report.stages:
        print(f"  {stage.name:<8} {stage.caption:<20} admitted {stage.admitted:>6}"
              f"  dropped {stage.dropped:>6}")
    print("\nAsk it something:  python -m contextmesh ask --folder "
          f"{args.folder} \"<question>\"")
    print("Keep it:           python -m contextmesh_mcp --folder "
          f"{args.folder} --save <dir>")
    return 0


def cmd_semantic(args: argparse.Namespace) -> int:
    """Report on, or download, the optional embedding model."""
    from .semantic import (
        EXTRA_HINT,
        INSTALL_HINT,
        MODEL_FILES,
        SemanticUnavailable,
        install_model,
        status,
    )

    if args.action == "install":
        size = sum(f.size for f in MODEL_FILES) / 1e6
        print(f"fetching the pinned model from huggingface.co (up to {size:.0f} MB)")
        try:
            report = install_model()
        except (SemanticUnavailable, OSError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        print("fetched: " + (", ".join(report["fetched"]) or "nothing, already installed"))
    else:
        report = status()
    print(f"model:     {report['model']} ({report['license']}, {report['revision'][:12]})")
    print(f"directory: {report['directory']}")
    print(f"available: {'yes' if report['available'] else 'no'}")
    if report["missing_packages"]:
        print(f"  missing packages: {', '.join(report['missing_packages'])}; {EXTRA_HINT}")
    if report["missing_files"] or report["corrupt_files"]:
        bad = report["missing_files"] + report["corrupt_files"]
        print(f"  missing or altered files: {', '.join(bad)}; {INSTALL_HINT}")
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    from .bench import load_suite, render
    from .bench import run as run_bench

    suite_path = Path(args.suite)
    if not suite_path.is_file():
        print(f"contextmesh: no benchmark suite at {suite_path}; pass --suite FILE",
              file=sys.stderr)
        return 2
    result = run_bench(load_suite(suite_path), base=suite_path.parent)
    if args.json:
        Path(args.json).write_text(json.dumps(result, indent=2, sort_keys=True) + "\n",
                                   encoding="utf-8")
    print(render(result))
    return 0


def _provider_model(value: str) -> Tuple[str, str]:
    from .llm import LIVE_PROVIDERS

    provider, _, model = value.partition(":")
    known = (*LIVE_PROVIDERS, "agy")
    if provider not in known or not model.strip():
        raise argparse.ArgumentTypeError(
            f"{value!r} is not PROVIDER:MODEL, with PROVIDER one of {', '.join(known)}"
        )
    return provider, model


def _checked_client(provider: str, model: str) -> Any:
    if provider == "agy":
        from .agy import AgyClient

        return AgyClient(model)
    from .llm import LLMClient, LLMConfig

    return LLMClient(LLMConfig.live_from_env(
        provider, model, timeout=60, max_attempts=4, base_delay=2.0, max_tokens=8192))


def _ask_checked(args: argparse.Namespace) -> int:
    """``ask --checked``: search by meaning and rewording; a model accepts or refuses.

    Everything that can be missing is checked before the graph is built or a
    word is sent. Nothing falls back to the walk: that answers differently, and
    the caller asked for this.
    """
    from . import fusion, semantic
    from .answercheck import CheckedRetriever
    from .llm import LLMError

    provider, model = args.checked
    embedder = semantic.MiniLMEmbedder()
    try:
        client = _checked_client(provider, model)
        embedder.load()
    except (LLMError, semantic.SemanticUnavailable) as exc:
        print(f"contextmesh: {exc}", file=sys.stderr)
        return 2
    result = _source_graph(args)
    checked = CheckedRetriever(
        fusion.FusionRetriever(result.graph, result.resolver, mode=fusion.COMBINED,
                               params=fusion.SHORTLIST, embedder=embedder),
        client, shortlist=CHECKED_SHORTLIST, reword=True,
    )
    print(f"sending to {provider} ({model}): each question, and up to {CHECKED_SHORTLIST} "
          "sentences with their file paths", file=sys.stderr)
    if provider == "agy":
        print("agy takes about 90 seconds a question", file=sys.stderr)
    for question in args.question:
        print(f"\nQ: {question}", flush=True)  # an answer can take a minute, even to a pipe
        try:
            answer = checked.ask(question)
        except LLMError as exc:
            print(f"contextmesh: {exc}", file=sys.stderr)
            return 1
        if not answer.resolved:
            print(f"A: no answer found — {answer.detail}")
            continue
        verdicts = {j.claim_id: j.verdict for j in answer.judgements}
        for claim_id in answer.answer_ids:
            node = result.graph.node(claim_id)
            print(f"A: {node.label}")
            if _where(node):
                print(_where(node))
            if verdicts[claim_id] == "contradicted":
                print("   (this says something the question assumes is not so)")
        print(f"   (accepted by {provider} {model}; {answer.tokens} tokens)", flush=True)
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    if args.checked:
        return _ask_checked(args)
    result = _source_graph(args)
    for question in args.question:
        walk = result.walker.ask(question)
        print(f"\nQ: {question}")
        if walk.resolved:
            answer = result.graph.node(walk.answer_id)
            print(f"A: {answer.label}")
            if _where(answer):
                print(_where(answer))
            print(f"   ({walk.hops} hops, score {walk.score:.2f}, "
                  f"{walk.tokens_walked} tokens against {walk.tokens_flat} flat)")
            print("\n" + walk.path())
            if walk.evidence:
                print("\n   evidence:")
                for eid in walk.evidence:
                    print(f"     · {result.graph.node(eid).label[:72]}")
        else:
            print(f"A: dead end — {walk.dead_end.value}")
            print(f"   {walk.detail}")
    return 0


def cmd_health(args: argparse.Namespace) -> int:
    result = _source_graph(args)
    signals = check(result.graph, result.resolver, result.walker)
    for signal in signals:
        mark = {"error": "!!", "warn": " !", "info": "  "}[signal.severity]
        print(f"{mark} {signal.kind} ({signal.count})")
        print(f"   {signal.detail}")
        print(f"   remedy: {signal.remedy}")
        for item in signal.items[:5]:
            print(f"     · {item[:80]}")
        print()
    return 0


def cmd_invalidate(args: argparse.Namespace) -> int:
    result = run(rounds=args.rounds)
    inv = result.invalidation
    if inv is None:
        print("nothing rejected")
        return 1
    print(f"rejected assumption: {inv.statement}\n")
    print(f"INVALIDATED ({inv.blast_radius})")
    for node_id in inv.invalidated:
        print(f"  ✗ {result.graph.node(node_id).label[:70]}")
        print(f"      because: {inv.why(node_id)}")
    print(f"\nPRESERVED ({len(inv.preserved)}) — untouched by the rejection")
    for node_id in inv.preserved[:8]:
        print(f"  ✓ {result.graph.node(node_id).label[:70]}")
    if len(inv.preserved) > 8:
        print(f"  … and {len(inv.preserved) - 8} more")

    print("\nASSUMPTION LINEAGE")
    for assumption in result.graph.assumptions.values():
        flag = {
            AssumptionStatus.ACTIVE: "active",
            AssumptionStatus.REJECTED: "REJECTED",
            AssumptionStatus.SUPERSEDED: "superseded",
        }[assumption.status]
        print(f"  v{assumption.version} [{flag}] {assumption.statement}")
    return 0


def cmd_execute(args: argparse.Namespace) -> int:
    """Selective invalidation is only half the claim; this is the other half."""
    result = execute_demo()
    runner = result.runner
    graph = runner.graph

    _h("PLAN · tasks, and the ground each one currently stands on")
    for task in runner.tasks:
        needs = f"  needs {', '.join(task.needs)}" if task.needs else ""
        print(f"  {task.name:<12} {task.title}{needs}")
        print(f"  {'':<12} assumes: {task.assumes}")
    if runner.unaudited:
        print(f"\n  unaudited: {', '.join(runner.unaudited)}")

    for report in runner.rounds:
        _h(f"ROUND {report.round} · {len(report.executed)} executed, "
           f"{len(report.cached)} cached")
        for index, layer in enumerate(report.layers, start=1):
            print(f"  layer {index}: {', '.join(layer)}")
        for name in report.cached:
            print(f"  cached  {name} — untouched, previous result stands")
        for name, reason in report.blocked.items():
            print(f"  blocked {name} — {reason}")
        for name, reason in report.failed.items():
            print(f"  FAILED  {name} — {reason}")

    _h("THE GROUND MOVED · discovered by an auditor, not announced")
    for entry in runner.ledger.entries:
        if entry.event is Event.DISPROVED:
            print(f"  {entry.task}: {entry.detail}")
    for inv in result.invalidations:
        print(f"\n  rejected: {inv.statement}")
        print(f"  blast radius {inv.blast_radius}, preserved {len(inv.preserved)}")
        for node_id in inv.invalidated:
            print(f"    ✗ {graph.node(node_id).label[:64]}")
            print(f"        {inv.why(node_id)}")

    _h("ARTEFACTS · rebuilt, abandoned, or never touched")
    for node in graph.nodes.values():
        if node.type is not NodeType.ENTITY:
            continue
        mark = "live" if node.live else "GONE"
        print(f"  [{mark}] {node.label}")

    _h("ASSUMPTION LINEAGE · a rejection is never edited away")
    for assumption in graph.assumptions.values():
        print(f"  v{assumption.version} [{assumption.status.value}] {assumption.statement}")

    _h("LEDGER · append-only, and checkably so")
    for entry in runner.ledger.entries:
        print(f"  {entry.seq:>3} r{entry.round} {entry.event.value:<12} "
              f"{entry.task:<12} {entry.detail[:60]}")
    print(f"\n  head {runner.ledger.short_head} · chain intact: {runner.ledger.verify()}")

    _h("RECEIPT · the whole event, read back off the ledger alone")
    for receipt in runner.ledger.receipts():
        print(f"  ground     {receipt['assumption']}")
        print(f"  disproved  by {receipt['disproved_by']}, evidence {receipt['evidence_id']}")
        print(f"  reason     {receipt['reason']}")
        print(f"  fell       {len(receipt['invalidated'])}")
        for node_id, chain in sorted(receipt["invalidated"].items()):
            print(f"    ✗ {graph.node(node_id).label[:52]}")
            print(f"        {' → '.join(chain)}")
        print(f"  stood      {len(receipt['preserved'])} node(s) untouched")
    return 0


def _default_export() -> Path:
    """Where ``export`` writes without ``--out``.

    The dashboard ships in the repository, not in the wheel. In a checkout its
    data file is the target; installed, the same relative path would be inside
    ``site-packages``, so the payload goes to the current directory instead.
    """
    if DASHBOARD_HTML.is_file():
        return DASHBOARD_HTML.parent / "data" / "mesh.json"
    return Path("mesh.json")


def cmd_export(args: argparse.Namespace) -> int:
    if args.inline and not DASHBOARD_HTML.is_file():
        print("contextmesh: --inline needs dashboard/index.html, which is only in a "
              "repository checkout; drop --inline to write the JSON alone",
              file=sys.stderr)
        return 2
    result = run(rounds=args.rounds)
    payload = result.payload()
    out = Path(args.out) if args.out else _default_export()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size:,} bytes)")

    if args.inline:
        _inline(DASHBOARD_HTML, payload)
        print(f"inlined into {DASHBOARD_HTML}")
    return 0


def _json_for_html(payload: Dict[str, Any]) -> str:
    """Serialize JSON so HTML parsing cannot terminate its script-data block.

    ``type=application/json`` changes how JavaScript treats the contents, not
    how the HTML parser finds ``</script>``. Any graph-derived string can
    therefore close the element if a raw ``<`` is emitted. Escaping the three
    HTML-significant ASCII characters as JSON unicode escapes preserves the
    value returned by ``JSON.parse`` while making a tag opener impossible.
    ``json.dumps`` keeps its default ``ensure_ascii=True``, so U+2028/U+2029
    and other non-ASCII characters stay escaped exactly as before.
    """
    blob = json.dumps(payload, separators=(",", ":"))
    return (
        blob.replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
    )


def _inline(html_path: Path, payload: Dict[str, Any]) -> None:
    """Replace the dashboard's embedded snapshot so it works from file://."""
    html = html_path.read_text(encoding="utf-8")
    blob = _json_for_html(payload)
    pattern = re.compile(
        r'(<script id="mesh-data" type="application/json">)(.*?)(</script>)',
        re.S,
    )
    if not pattern.search(html):
        raise SystemExit(f"{html_path} has no <script id='mesh-data'> block")
    rewritten = pattern.sub(lambda m: m.group(1) + blob + m.group(3), html)
    html_path.write_text(rewritten, encoding="utf-8")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="contextmesh",
        description="A graph that remembers why things are connected.",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=8,
        help="walk rounds to run before reporting (default: 8)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("demo", help="build, walk, break an assumption, report").set_defaults(
        func=cmd_demo
    )
    folder_help = "build from Markdown, text and Python files under DIR instead of the demo"
    cap_help = (
        "most text to read from --folder, in MB (default 4); each MB costs "
        "roughly 350 MB of memory and 15 seconds to build"
    )
    ask = sub.add_parser("ask", help="ask the graph a question")
    ask.add_argument("question", nargs="+")
    ask.add_argument("--folder", metavar="DIR", help=folder_help)
    ask.add_argument("--max-total-mb", type=_megabytes, metavar="MB", help=cap_help)
    ask.add_argument(
        "--checked", type=_provider_model, metavar="PROVIDER:MODEL",
        help="search by meaning and let a language model accept or refuse each answer; sends "
             "the question and up to 20 sentences to PROVIDER. Needs its API key in the "
             "environment, or PROVIDER agy for a signed-in Antigravity CLI, and "
             "'contextmesh semantic install'",
    )
    ask.set_defaults(func=cmd_ask)
    health = sub.add_parser("health", help="graph health signals")
    health.add_argument("--folder", metavar="DIR", help=folder_help)
    health.add_argument("--max-total-mb", type=_megabytes, metavar="MB", help=cap_help)
    health.set_defaults(func=cmd_health)
    bench = sub.add_parser(
        "bench", help="score answers on labelled questions: graph walk vs BM25 vs reading all"
    )
    bench.add_argument("--suite", default=str(DEFAULT_SUITE),
                       help="benchmark suite JSON (default: this repo's docs suite)")
    bench.add_argument("--json", metavar="FILE", help="also write the full result as JSON")
    bench.set_defaults(func=cmd_bench)
    semantic = sub.add_parser(
        "semantic", help="the optional local embedding model: check it, or download it"
    )
    semantic.add_argument("action", choices=("status", "install"))
    semantic.set_defaults(func=cmd_semantic)
    ingest = sub.add_parser("ingest", help="build a graph from your own files and report it")
    ingest.add_argument("folder", metavar="DIR")
    ingest.add_argument("--json", action="store_true", help="machine-readable summary")
    ingest.add_argument(
        "--max-total-mb", type=_megabytes, metavar="MB",
        help=cap_help.replace("from --folder", "from DIR"),
    )
    ingest.set_defaults(func=cmd_ingest)
    sub.add_parser(
        "invalidate", help="reject an assumption and show the blast radius"
    ).set_defaults(func=cmd_invalidate)
    sub.add_parser(
        "execute", help="break an assumption, then re-run only what fell over"
    ).set_defaults(func=cmd_execute)
    export = sub.add_parser("export", help="write the dashboard payload")
    export.add_argument(
        "--rounds",
        type=int,
        default=45,
        help="walk rounds; the default fills the dashboard's 1,008-cell grid",
    )
    export.add_argument("--out", help=(
        "output path (default: dashboard/data/mesh.json in a repository checkout, "
        "otherwise mesh.json in the current directory)"
    ))
    export.add_argument(
        "--inline",
        action="store_true",
        help="also embed the payload in dashboard/index.html",
    )
    export.set_defaults(func=cmd_export)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
