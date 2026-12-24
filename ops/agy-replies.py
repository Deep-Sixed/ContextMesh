#!/usr/bin/env python3
"""Answer exported answer-check requests with the Antigravity CLI (``agy``).

For a machine where ``agy`` is signed in and no API key exists. Three steps:

    python ops/answer-check.py --replies R.json --export Q.json --model M SUITE   # anywhere
    python ops/agy-replies.py run Q.json R.txt [--limit N] [--workers N]          # with agy
    python ops/agy-replies.py import Q.json R.txt R.json                          # anywhere

``agy`` is an agent, not a bare model: it adds its own instructions (about
23,000 tokens) and holds tools. Each request runs in a new empty directory, in
its sandbox, with no permission granted. Results measure the model behind ``agy``,
not the provider adapters in ``contextmesh/llm.py``.

A setup that rewords questions needs the three steps twice: the first export has
the rewordings, and only once those are imported can the second have the verdicts.

``R.txt`` holds one short line per reply, quotes as offsets into the passage,
and a checksum, so it can be carried between machines by hand and still verified.
``run`` resumes: requests already in ``R.txt`` are not sent again.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

LETTER = {"supported": "S", "contradicted": "C", "insufficient": "I"}
VERDICT = {v: k for k, v in LETTER.items()}
NOT_FOUND = "[the model's quote was not in the passage]"


def spaced(text):
    return " ".join(text.split())


def encode(request, rows):
    """``I`` or ``S12+30`` per passage; ``S?`` for a quote that is not in it."""
    passages = json.loads(request["prompt"])["passages"]
    by_id = {r["id"]: r for r in rows}
    if len(rows) != len(passages) or set(by_id) != {p["id"] for p in passages}:
        raise ValueError("not one judgement per passage")
    out = []
    for p in passages:
        r, text = by_id[p["id"]], spaced(p["text"])
        code, quote = LETTER[r["verdict"]], spaced(r["quote"])
        if code != "I":
            code += f"{text.index(quote)}+{len(quote)}" if quote and quote in text else "?"
        out.append(code)
    return ",".join(out)


def decode(request, codes):
    rows = []
    for p, code in zip(json.loads(request["prompt"])["passages"], codes.split(",")):
        quote = ""
        if code[1:] == "?":
            quote = NOT_FOUND
        elif code != "I":
            start, length = map(int, code[1:].split("+"))
            quote = spaced(p["text"])[start:start + length]
        rows.append({"id": p["id"], "quote": quote, "verdict": VERDICT[code[0]]})
    return rows


def pack(request, data):
    """Verdicts in the short form; any other reply as JSON."""
    if "judgements" in request["schema"]["properties"]:
        return encode(request, data["judgements"])
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


def unpack(request, text):
    if "judgements" in request["schema"]["properties"]:
        return {"judgements": decode(request, text)}
    return json.loads(text)


def read_lines(path):
    path = Path(path)
    lines = path.read_text(encoding="utf-8").split("\n") if path.exists() else []
    return dict(line.split(" ", 1) for line in lines if line and not line.startswith("#"))


def checksum(lines):
    return hashlib.sha256("\n".join(f"{k} {v}" for k, v in sorted(lines.items()))
                          .encode("utf-8")).hexdigest()[:16]


def ask(request, model, timeout):
    schema = json.dumps(request["schema"])
    prompt = (request["system"] + "\n\nAnswer from this input alone. Use no tools and read no "
              "files.\n\nInput:\n" + request["prompt"])
    with tempfile.TemporaryDirectory(prefix="answer-check-") as empty:
        done = subprocess.run(
            ["agy", "-p", prompt, "--model", model, "--output-format", "json",
             "--json-schema", schema, "--sandbox", "--disable-slash-commands",
             "--print-timeout", f"{timeout}s"],
            cwd=empty, stdin=subprocess.DEVNULL, capture_output=True, text=True,
            timeout=timeout + 30, env=dict(os.environ),
        )
        reply = json.loads(done.stdout)
    usage = reply["usage"]
    return pack(request, reply["structured_output"]), [
        usage["input_tokens"], usage["output_tokens"], round(reply["duration_seconds"], 1),
        reply["num_turns"]]


def run(args):
    data = json.loads(Path(args.requests).read_text(encoding="utf-8"))
    done = read_lines(args.lines)
    todo = [k for k in sorted(data["requests"]) if k not in done][: args.limit]
    lock = threading.Lock()

    def one(key):
        for _ in range(3):
            try:
                codes, usage = ask(data["requests"][key], data["model"], args.timeout)
                break
            except (ValueError, KeyError, TypeError, subprocess.TimeoutExpired) as exc:
                failed = f"{type(exc).__name__}: {exc}"[:200]
        else:
            print(f"failed {key}: {failed}", flush=True)
            return
        with lock:
            done[key] = f"{codes} {' '.join(map(str, usage))}"
            body = "".join(f"{k} {v}\n" for k, v in sorted(done.items()))
            Path(args.lines).write_text(f"{body}# {len(done)} {checksum(done)}\n",
                                        encoding="utf-8")

    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(one, todo))
    print(f"finished: {len(done)}/{len(data['requests'])} answered, checksum {checksum(done)}")


def load(args):
    data = json.loads(Path(args.requests).read_text(encoding="utf-8"))
    lines = read_lines(args.lines)
    stated = Path(args.lines).read_text(encoding="utf-8").strip().split("\n")[-1]
    if stated != f"# {len(lines)} {checksum(lines)}":
        raise SystemExit("the replies do not match their checksum")
    out = Path(args.replies)
    held = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {
        "provider": data["provider"], "model": data["model"],
        "prompt_version": data["prompt_version"], "replies": {}}
    if (held["provider"], held["model"]) != (data["provider"], data["model"]):
        raise SystemExit("that replies file belongs to another model")
    for key, line in lines.items():
        codes, tokens_in, tokens_out, seconds, turns = line.rsplit(" ", 4)
        held["replies"][key] = {
            "data": unpack(data["requests"][key], codes),
            "usage": {"input_tokens": int(tokens_in), "output_tokens": int(tokens_out),
                      "total_tokens": int(tokens_in) + int(tokens_out)},
            "attempts": 1, "seconds": float(seconds), "turns": int(turns)}
    held["replies"] = dict(sorted(held["replies"].items()))
    out.write_text(json.dumps(held, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"imported {len(lines)} replies")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("requests")
    r.add_argument("lines")
    r.add_argument("--limit", type=int)
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--timeout", type=int, default=180)
    r.set_defaults(func=run)
    i = sub.add_parser("import")
    i.add_argument("requests")
    i.add_argument("lines")
    i.add_argument("replies")
    i.set_defaults(func=load)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
