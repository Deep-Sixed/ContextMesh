"""The compact reply format that carries answer-check verdicts between machines."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

_spec = importlib.util.spec_from_file_location(
    "agy_replies", Path(__file__).parent.parent / "ops" / "agy-replies.py")
agy = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(agy)

REQUEST = {"prompt": json.dumps({"question": "q", "passages": [
    {"id": "a", "text": "Entries are kept  for one hour."},
    {"id": "b", "text": "The cache is on disk."},
    {"id": "c", "text": "Nothing expires."}]})}


def row(id, verdict, quote=""):
    return {"id": id, "verdict": verdict, "quote": quote}


def test_verdicts_and_quotes_survive_the_round_trip():
    rows = [row("a", "supported", "kept for one hour"), row("b", "insufficient"),
            row("c", "contradicted", "Nothing expires.")]
    codes = agy.encode(REQUEST, list(reversed(rows)))
    assert codes == "S12+17,I,C0+16"
    assert agy.decode(REQUEST, codes) == rows


@pytest.mark.parametrize("quote", ["", "kept for a day"])
def test_a_quote_not_in_the_passage_stays_invalid(quote):
    codes = agy.encode(REQUEST, [row("a", "supported", quote), row("b", "insufficient"),
                                 row("c", "insufficient")])
    assert codes == "S?,I,I"
    assert agy.decode(REQUEST, codes)[0]["quote"] == agy.NOT_FOUND


def test_every_passage_must_be_judged_once():
    with pytest.raises(ValueError):
        agy.encode(REQUEST, [row("a", "insufficient")] * 3)


def test_altered_replies_are_not_imported(tmp_path):
    requests, lines, out = (tmp_path / n for n in ("q.json", "r.log", "r.json"))
    requests.write_text(json.dumps({"provider": "agy-cli", "model": "m", "prompt_version": 1,
                                    "requests": {"k": REQUEST}}), encoding="utf-8")
    good = {"k": "S12+17,I,I 10 2 1.5 1"}
    lines.write_text(f"k {good['k']}\n# 1 {agy.checksum(good)}\n", encoding="utf-8")
    args = SimpleNamespace(requests=requests, lines=lines, replies=out)
    agy.load(args)
    assert json.loads(out.read_text(encoding="utf-8"))["replies"]["k"]["usage"] == {
        "input_tokens": 10, "output_tokens": 2, "total_tokens": 12}
    lines.write_text(lines.read_text(encoding="utf-8").replace("S12", "S11"), encoding="utf-8")
    with pytest.raises(SystemExit):
        agy.load(args)


@pytest.mark.parametrize("name", ["dev", "v2"])
def test_the_recorded_replies_match_their_carried_form(name, tmp_path):
    base = Path(__file__).parent.parent / "ops" / "answer-check"
    out = tmp_path / "r.json"
    agy.load(SimpleNamespace(requests=base / f"{name}-requests.json",
                             lines=base / f"{name}-replies.log", replies=out))
    assert out.read_text(encoding="utf-8") == (base / f"{name}.json").read_text(encoding="utf-8")
