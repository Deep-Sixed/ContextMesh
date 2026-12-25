# Unreleased

## Fixed

- The MCP server reports its version when a client connects. `0.2.0` sends an empty one.

# ContextMesh v0.2.0

`v0.2.0` builds the graph from your own files, and fixes the packaging and correctness
bugs found in reviews of `v0.1.1`. A demo session saved by `v0.1.1` loads unchanged. Some
behavior has changed; see **Changed** before upgrading code that calls the library.

## Added

- Folder ingestion: `contextmesh ingest DIR`, `contextmesh ask --folder DIR "..."` and `contextmesh-mcp --folder DIR` build the graph from Markdown, text and Python files. Claims are verbatim, located by file and line, and marked unverified. From Python only docstrings and comments are read. A build reads at most 4 MB of text by default.
- Incremental refresh: `contextmesh-mcp --session DIR --refresh FOLDER` re-extracts only the files that changed and retires what a file no longer says. `--dry-run` reports without saving.
- `contextmesh bench` scores the graph walk against BM25 and against reading everything. The question suites are in the repository, not the wheel, so an installed copy needs `--suite FILE`. The results are in `docs/BENCHMARKS.md`: a single BM25 result is right about as often as the walk for fewer tokens, and the walk refuses more out-of-scope questions.

## Changed

- An auditor that raises during a recheck no longer fails the task. The task stays done, an `audit_error` ledger event is recorded, and `mesh_recheck` lists it under `audit_errors`. An auditor that breaks the evidence contract now stops the recheck.
- A decision recorded with an explicit id takes its edges through `DecisionLog.decide()`. Adding one that its digest covers afterwards is refused, because it made the saved graph unloadable.
- `reject(replacement=...)` refuses a statement that already names an assumption, and `assume()` refuses to drop evidence when the assumption already exists.
- `repair()` refuses to ground a task on a rejected or superseded assumption, and refuses before changing anything.
- A worker that returns something other than a mapping or `None` fails its task. A falsy value such as `[]` used to count as empty output.
- An oversized provider response raises `LLMResponseTooLargeError`, an `LLMProviderError` carrying the HTTP status, and is not retried. `UrllibTransport` used to raise `LLMTransportError`. An oversized error page keeps its status.
- `contextmesh export` in an installed copy writes `mesh.json` to the current directory instead of into site-packages. `--inline` is refused there, because the dashboard page is not in the wheel.

## Fixed

- Saving a session no longer deletes unrelated files, such as `session-notes.json`, whose names start like a session file's.
- `contextmesh.__version__` and `contextmesh_mcp.__version__` match the installed distribution. The `0.1.1` wheel reports `0.1.0` from both. The version is now written once, in `contextmesh/__init__.py`, and the package metadata is read from it.
- `GRAPH.md` installs inside the `contextmesh` package instead of loose at the top of site-packages, where another distribution's `GRAPH.md` could overwrite or remove it.
- A provider response cut off partway is an `LLMTransportError` instead of a raw `http.client` error.
- Time-travel projections no longer fail on an explicit-id decision whose supporting claim came later.
- Evidence text is checked against its size limit before it is processed.

## Release process

- The publish workflow uploads the same files it tested, on Linux and Windows, and only from a commit on `main`. Its actions are pinned to full commit SHAs.
- It checks the tag against the built wheel's normalized version, so a tag such as `v1.0.0-rc.1` publishes `1.0.0rc1`, and it refuses a GitHub pre-release that carries a final version, or the reverse.

## Install

```bash
pip install --upgrade contextmesh-graph
pip install --upgrade 'contextmesh-graph[mcp]'
```

The core distribution supports Python 3.9+ with no runtime dependencies. The optional MCP
extra requires Python 3.10+.

# ContextMesh v0.1.1

`v0.1.1` is a release-engineering patch for the first PyPI publication of ContextMesh.
Runtime graph, persistence, MCP authority, and LLM behavior are unchanged from `v0.1.0`.

## Changed

- The PyPI distribution is `contextmesh-graph` because the `contextmesh` distribution name is already owned by an unrelated project.
- The Python import namespace remains `contextmesh`.
- The console scripts remain `contextmesh` and `contextmesh-mcp`.
- PyPI publication uses GitHub Actions Trusted Publishing through OIDC; no long-lived PyPI API token is stored in the repository.
- Publication is triggered only by a published GitHub release whose tag exactly matches the package version.

## Install

```bash
pip install contextmesh-graph
pip install 'contextmesh-graph[mcp]'
```

The core distribution supports Python 3.9+ with no runtime dependencies. The optional MCP
extra requires Python 3.10+.

# ContextMesh v0.1.0

`v0.1.0` is the first public technical release of ContextMesh. It is intentionally not
a 1.0 stability claim.

## Included

- Typed graph/ontology enforcement for entities, claims, sources, decisions, assumptions, and evidence.
- Readable graph traversal with typed dead ends, provenance, health signals, and temporal reconstruction.
- Durable generation-based sessions with crash-safe publication, stale-writer protection, and restart recovery.
- Selective assumption invalidation, execution-plan persistence, repair/resume, and append-only run history.
- MCP read tools plus narrow controlled writes backed by deployment-owned registries.
- Native structured-output adapters with bounded request/response sizes and redirect refusal.
- Linux and Windows CI coverage, including cross-process persistence contracts.

## Release boundary

The core package supports Python 3.9+ with no runtime dependencies. The optional MCP
extra requires Python 3.10+ and is installed with `contextmesh-graph[mcp]`. The stdio MCP
server is a single-session-per-process deployment model, not a shared multi-tenant
service.

Package publication was a separate explicit gate and is opened by the `v0.1.1` release.
