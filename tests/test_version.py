"""The version a user sees at import time is the version that was released.

0.1.1 shipped to PyPI while both packages still reported 0.1.0, because the
version was typed by hand in three places. It is written once now, so these
check that nobody reintroduces a second copy.
"""

import importlib.util
import json
import re
import subprocess
import sys
import unittest
from pathlib import Path

import contextmesh
import contextmesh_mcp

PYPROJECT = Path(__file__).resolve().parent.parent / "pyproject.toml"


def _table(name: str) -> str:
    # tomllib is 3.11+ and the suite runs on 3.9, so cut the one table out.
    text = PYPROJECT.read_text(encoding="utf-8")
    table = re.search(rf"^\[{re.escape(name)}\]\s*$(.*?)(?=^\[|\Z)", text, re.M | re.S)
    assert table is not None, f"pyproject.toml has no [{name}] table"
    return table.group(1)


class VersionAgreementTest(unittest.TestCase):
    def test_the_distribution_version_is_read_from_the_package(self):
        self.assertNotRegex(_table("project"), r"(?m)^version\s*=")
        self.assertRegex(_table("project"), r'(?m)^dynamic\s*=\s*\["version"\]')
        self.assertIn('version = {attr = "contextmesh.__version__"}',
                      _table("tool.setuptools.dynamic"))

    def test_both_packages_report_the_same_version(self):
        self.assertEqual(contextmesh_mcp.__version__, contextmesh.__version__)

    @unittest.skipUnless(importlib.util.find_spec("mcp"), "needs the optional MCP extra")
    def test_the_mcp_server_introduces_itself_with_it(self):
        # What a client is told, not what the constructor was passed.
        hello = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
            "protocolVersion": "2025-06-18", "capabilities": {},
            "clientInfo": {"name": "test", "version": "0"}}}
        with subprocess.Popen(
            [sys.executable, "-c", "from contextmesh_mcp.server import main; main()",
             "--demo", "--rounds", "1"], cwd=PYPROJECT.parent,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            encoding="utf-8",
        ) as server:
            try:
                server.stdin.write(json.dumps(hello) + "\n")
                server.stdin.flush()
                info = json.loads(server.stdout.readline())["result"]["serverInfo"]
            finally:
                server.kill()
        self.assertEqual(info["name"], "context-mesh")
        self.assertEqual(info["version"], contextmesh.__version__)


if __name__ == "__main__":
    unittest.main()
