"""What the wheel puts on disk, checked by building and unpacking one.

A checkout cannot show these bugs: there, the parent of the package is the
repository. Installed, it is ``site-packages``.
"""

import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
REQUIRED = bool(os.environ.get("CONTEXTMESH_REQUIRE_PACKAGING_TESTS"))


def _can_build() -> bool:
    if any(importlib.util.find_spec(name) is None for name in ("setuptools", "wheel")):
        return False
    import setuptools

    return int(setuptools.__version__.split(".")[0]) >= 77


@unittest.skipUnless(REQUIRED or _can_build(), "needs setuptools>=77 and wheel")
class WheelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        root = Path(temp.name).resolve()
        # Build a copy: building in place leaves build/ and egg-info behind,
        # and a stale build/ would leak old files into the wheel under test.
        source = root / "source"
        source.mkdir()
        for name in ("pyproject.toml", "setup.py", "MANIFEST.in", "README.md",
                     "LICENSE", "GRAPH.md"):
            shutil.copy(REPO / name, source / name)
        for package in ("contextmesh", "contextmesh_mcp"):
            shutil.copytree(REPO / package, source / package,
                            ignore=shutil.ignore_patterns("__pycache__"))
        built = subprocess.run(
            [sys.executable, "-c",
             "import setuptools.build_meta as b; b.build_sdist('dist'); b.build_wheel('dist')"],
            cwd=source, capture_output=True, text=True,
        )
        if built.returncode:
            raise AssertionError(f"build failed:\n{built.stdout}\n{built.stderr}")
        cls.sdist = next((source / "dist").glob("*.tar.gz"))
        cls.site = root / "site-packages"
        cls.work = root / "work"
        cls.work.mkdir()
        with zipfile.ZipFile(next((source / "dist").glob("*.whl"))) as wheel:
            cls.names = wheel.namelist()
            wheel.extractall(cls.site)

    def installed(self, *argv):
        """Run Python against the unpacked wheel only, away from the checkout."""
        env = {**os.environ, "PYTHONPATH": str(self.site), "PYTHONIOENCODING": "utf-8",
               "PYTHONDONTWRITEBYTECODE": "1"}
        return subprocess.run([sys.executable, *argv], cwd=self.work, env=env,
                              capture_output=True, text=True, encoding="utf-8")

    def test_only_its_own_packages_reach_site_packages(self):
        top = {name.split("/")[0] for name in self.names}
        self.assertEqual({t for t in top if not t.endswith(".dist-info")},
                         {"contextmesh", "contextmesh_mcp"})

    def test_the_schema_ships_once_and_matches_the_repository(self):
        self.assertEqual([n for n in self.names if n.endswith("GRAPH.md")],
                         ["contextmesh/GRAPH.md"])
        self.assertEqual((self.site / "contextmesh" / "GRAPH.md").read_bytes(),
                         (REPO / "GRAPH.md").read_bytes())

    def test_the_sdist_carries_what_the_build_needs(self):
        import tarfile

        with tarfile.open(self.sdist) as archive:
            names = {name.split("/", 1)[-1] for name in archive.getnames()}
        self.assertLessEqual({"GRAPH.md", "setup.py"}, names)

    def test_a_strangers_graph_md_beside_the_package_is_ignored(self):
        stranger = self.site / "GRAPH.md"
        stranger.write_text("not a schema", encoding="utf-8")
        self.addCleanup(stranger.unlink)
        ran = self.installed("-c", "import contextmesh.ontology as o; print(o.ONTOLOGY_FILE)")
        self.assertEqual(ran.returncode, 0, ran.stderr)
        self.assertEqual(Path(ran.stdout.strip()), self.site / "contextmesh" / "GRAPH.md")

    def test_export_leaves_site_packages_alone(self):
        before = sorted(self.site.rglob("*"))
        ran = self.installed("-m", "contextmesh", "export", "--rounds", "1")
        self.assertEqual(ran.returncode, 0, ran.stderr)
        self.assertEqual(sorted(self.site.rglob("*")), before)
        self.assertTrue((self.work / "mesh.json").is_file())


class CheckoutTest(unittest.TestCase):
    def test_the_repository_holds_one_schema(self):
        self.assertFalse((REPO / "contextmesh" / "GRAPH.md").exists(),
                         "a second copy would shadow the one at the root")


if __name__ == "__main__":
    unittest.main()
