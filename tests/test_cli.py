import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from contextmesh import cli


class CliEncodingTest(unittest.TestCase):
    def test_demo_has_ascii_fallback_on_cp1252_stdout(self):
        raw = io.BytesIO()
        stream = io.TextIOWrapper(raw, encoding="cp1252")
        original = sys.stdout
        try:
            sys.stdout = stream
            with redirect_stdout(stream):
                self.assertEqual(cli.main(["--rounds", "1", "demo"]), 0)
            stream.flush()
        finally:
            sys.stdout = original

        output = raw.getvalue().decode("cp1252")
        self.assertIn("BUILD PATH * what earns a node in the graph", output)
        self.assertIn("committed -> walkable", output)
        self.assertIn("#", output)
        self.assertNotIn("─", output)


class ExportPathTest(unittest.TestCase):
    """The default output belongs to the checkout or the user, never the install."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.install = self.root / "site-packages"
        self.work = self.root / "work"
        self.install.mkdir()
        self.work.mkdir()
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.work)
        self.html = self.install / "dashboard" / "index.html"
        patcher = mock.patch.object(cli, "DASHBOARD_HTML", self.html)
        patcher.start()
        self.addCleanup(patcher.stop)

    def export(self, *extra):
        err = io.StringIO()
        with redirect_stdout(io.StringIO()), redirect_stderr(err):
            code = cli.main(["export", "--rounds", "1", *extra])
        return code, err.getvalue()

    def test_an_installed_copy_writes_to_the_current_directory(self):
        self.assertEqual(self.export()[0], 0)
        self.assertIn("header", json.loads((self.work / "mesh.json").read_text("utf-8")))
        self.assertEqual(list(self.install.iterdir()), [])

    def test_a_checkout_still_writes_the_dashboards_data(self):
        self.html.parent.mkdir()
        self.html.write_text("<html></html>", encoding="utf-8")
        self.assertEqual(self.export()[0], 0)
        self.assertTrue((self.html.parent / "data" / "mesh.json").is_file())
        self.assertEqual(list(self.work.iterdir()), [])

    def test_inline_without_a_dashboard_is_refused_before_writing(self):
        code, err = self.export("--inline")
        self.assertEqual(code, 2)
        self.assertIn("--inline", err)
        self.assertEqual(list(self.work.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
