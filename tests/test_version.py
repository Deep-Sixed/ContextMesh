"""The version a user sees at import time is the version that was released.

0.1.1 shipped to PyPI while both packages still reported 0.1.0, because the
version was typed by hand in three places. It is written once now, so these
check that nobody reintroduces a second copy.
"""

import re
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


if __name__ == "__main__":
    unittest.main()
