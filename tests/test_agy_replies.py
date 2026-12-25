"""The compact reply format that carries answer-check verdicts between machines."""

import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

OPS = Path(__file__).resolve().parent.parent / "ops"
_spec = importlib.util.spec_from_file_location("agy_replies", OPS / "agy-replies.py")
agy = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(agy)

REQUEST = {"schema": {"properties": {"judgements": {}}}, "prompt": json.dumps({
    "question": "q", "passages": [
    {"id": "a", "text": "Entries are kept  for one hour."},
    {"id": "b", "text": "The cache is on disk."},
    {"id": "c", "text": "Nothing expires."}]})}


def row(id, verdict, quote=""):
    return {"id": id, "verdict": verdict, "quote": quote}


def load(requests, lines, replies):
    with contextlib.redirect_stdout(io.StringIO()):
        agy.load(SimpleNamespace(requests=requests, lines=lines, replies=replies))


class AgyRepliesTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def test_verdicts_and_quotes_survive_the_round_trip(self):
        rows = [row("a", "supported", "kept for one hour"), row("b", "insufficient"),
                row("c", "contradicted", "Nothing expires.")]
        codes = agy.encode(REQUEST, list(reversed(rows)))
        self.assertEqual(codes, "S12+17,I,C0+16")
        self.assertEqual(agy.decode(REQUEST, codes), rows)

    def test_other_replies_are_carried_as_json(self):
        request = {"schema": {"properties": {"sentences": {}}}, "prompt": "{}"}
        data = {"sentences": ["One  é.", "Two."]}
        packed = agy.pack(request, data)
        self.assertNotIn("\n", packed)
        self.assertEqual(agy.unpack(request, packed), data)

    def test_a_quote_not_in_the_passage_stays_invalid(self):
        for quote in ("", "kept for a day"):
            with self.subTest(quote=quote):
                codes = agy.encode(REQUEST, [row("a", "supported", quote),
                                             row("b", "insufficient"), row("c", "insufficient")])
                self.assertEqual(codes, "S?,I,I")
                self.assertEqual(agy.decode(REQUEST, codes)[0]["quote"], agy.NOT_FOUND)

    def test_every_passage_must_be_judged_once(self):
        with self.assertRaises(ValueError):
            agy.encode(REQUEST, [row("a", "insufficient")] * 3)

    def test_altered_replies_are_not_imported(self):
        requests, lines, out = (self.folder / n for n in ("q.json", "r.log", "r.json"))
        requests.write_text(json.dumps({"provider": "agy-cli", "model": "m", "prompt_version": 1,
                                        "requests": {"k": REQUEST}}), encoding="utf-8")
        good = {"k": "S12+17,I,I 10 2 1.5 1"}
        body = f"k {good['k']}\n# 1 {agy.checksum(good)}\n"
        lines.write_text(body, encoding="utf-8")
        load(requests, lines, out)
        self.assertEqual(json.loads(out.read_text(encoding="utf-8"))["replies"]["k"]["usage"],
                         {"input_tokens": 10, "output_tokens": 2, "total_tokens": 12})
        lines.write_text(body.replace("S12", "S11"), encoding="utf-8")
        with self.assertRaises(SystemExit):
            load(requests, lines, out)

    def test_the_recorded_replies_match_their_carried_form(self):
        base = OPS / "answer-check"
        for name in ("dev", "v2"):
            with self.subTest(name=name):
                out = self.folder / f"{name}.json"
                load(base / f"{name}-requests.json", base / f"{name}-replies.log", out)
                self.assertEqual(out.read_text(encoding="utf-8"),
                                 (base / f"{name}.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
