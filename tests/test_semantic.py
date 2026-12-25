"""The optional model: explicit download, pinned files, and a clean absence."""

import hashlib
import io
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from contextmesh import cli, semantic
from contextmesh.semantic import MiniLMEmbedder, ModelFile, SemanticUnavailable

REPO = Path(__file__).resolve().parent.parent
MODEL = b"not a real model"
TOKENIZER = b"{}"


def spec(name, data):
    return ModelFile(name, f"onnx/{name}", len(data), hashlib.sha256(data).hexdigest())


FILES = (spec("model.onnx", MODEL), spec("tokenizer.json", TOKENIZER))


class SemanticFixture(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name) / "model"
        for patch in (mock.patch.object(semantic, "MODEL_FILES", FILES),
                      mock.patch.dict(os.environ, {semantic.MODEL_DIR_ENV: str(self.dir)})):
            patch.start()
            self.addCleanup(patch.stop)
        self.urls = []

    def opener(self, **contents):
        def open_(url):
            self.urls.append(url)
            return io.BytesIO(contents["model"] if url.endswith("model.onnx") else TOKENIZER)
        return open_


class InstallTest(SemanticFixture):
    def test_install_fetches_the_pinned_revision_once(self):
        report = semantic.install_model(opener=self.opener(model=MODEL))
        self.assertEqual(report["fetched"], ["model.onnx", "tokenizer.json"])
        for url in self.urls:
            self.assertTrue(url.startswith("https://huggingface.co/"), url)
            self.assertIn(semantic.MODEL_REVISION, url)
        again = semantic.install_model(opener=self.opener(model=MODEL))
        self.assertEqual(again["fetched"], [])
        self.assertEqual(len(self.urls), 2)

    def test_an_altered_download_is_discarded(self):
        with self.assertRaises(SemanticUnavailable) as caught:
            semantic.install_model(opener=self.opener(model=b"tampered model!!"))
        self.assertEqual(caught.exception.reason, SemanticUnavailable.CORRUPT)
        self.assertEqual(list(self.dir.iterdir()), [])

    def test_a_failed_download_leaves_nothing_behind(self):
        def fail(url):
            raise OSError("no route")
        with self.assertRaises(SemanticUnavailable) as caught:
            semantic.install_model(opener=fail)
        self.assertEqual(caught.exception.reason, SemanticUnavailable.DOWNLOAD_FAILED)
        self.assertEqual(list(self.dir.iterdir()), [])

    def test_a_damaged_file_is_replaced(self):
        semantic.install_model(opener=self.opener(model=MODEL))
        (self.dir / "model.onnx").write_bytes(b"x")
        self.assertEqual(semantic.status()["corrupt_files"], ["model.onnx"])
        report = semantic.install_model(opener=self.opener(model=MODEL))
        self.assertEqual(report["fetched"], ["model.onnx"])


class AbsenceTest(SemanticFixture):
    def test_encoding_never_downloads(self):
        with mock.patch("urllib.request.urlopen", side_effect=AssertionError("network used")):
            embedder = MiniLMEmbedder()
            self.assertFalse(embedder.loaded)
            with self.assertRaises(SemanticUnavailable) as caught:
                embedder.encode("anything")
        self.assertEqual(caught.exception.reason, SemanticUnavailable.NOT_INSTALLED)
        self.assertIn("semantic install", str(caught.exception))
        self.assertFalse(self.dir.exists())

    def test_an_altered_model_is_refused_at_load(self):
        semantic.install_model(opener=self.opener(model=MODEL))
        (self.dir / "model.onnx").write_bytes(MODEL[::-1])
        with self.assertRaises(SemanticUnavailable) as caught:
            MiniLMEmbedder().encode("anything")
        self.assertEqual(caught.exception.reason, SemanticUnavailable.CORRUPT)

    def test_a_missing_package_is_reported_with_the_extra_to_install(self):
        semantic.install_model(opener=self.opener(model=MODEL))
        with mock.patch.dict(sys.modules, {"onnxruntime": None, "numpy": None}):
            with self.assertRaises(SemanticUnavailable) as caught:
                MiniLMEmbedder().encode("anything")
        self.assertEqual(caught.exception.reason, SemanticUnavailable.MISSING_DEPENDENCY)
        self.assertIn("contextmesh-graph[semantic]", str(caught.exception))

    def test_ordinary_use_loads_none_of_it(self):
        code = (
            "import sys\n"
            "for name in ('numpy', 'onnxruntime', 'tokenizers'): sys.modules[name] = None\n"
            "from contextmesh import cli\n"
            "import contextmesh.bench, contextmesh.fusion, contextmesh.semantic\n"
            "sys.exit(cli.main(['ask', 'Why did the Index Builder run out of memory?']))\n"
        )
        done = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True)
        self.assertEqual(done.returncode, 0, done.stderr.decode())

    def test_status_reports_absence_without_failing(self):
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(cli.main(["semantic", "status"]), 0)
        self.assertIn("available: no", out.getvalue())
        self.assertFalse(self.dir.exists())


if __name__ == "__main__":
    unittest.main()
