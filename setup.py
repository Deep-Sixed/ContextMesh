"""Put ``GRAPH.md`` inside the package when a wheel is built.

Everything else is declared in ``pyproject.toml``. The schema lives at the
repository root because it is the first thing a reader should find, and there
is one copy of it on purpose. A wheel has no repository root: listing it as
``../GRAPH.md`` package data installed it loose in ``site-packages``, where any
other distribution doing the same would overwrite the ontology this one reads
at import. So the build copies it to ``contextmesh/GRAPH.md`` in the wheel, and
the checkout is left alone.
"""

from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py

SCHEMA = "GRAPH.md"


class BuildWithSchema(build_py):
    def run(self):
        super().run()
        # An editable install runs from the checkout, which has the original.
        if not self.editable_mode:
            self.copy_file(SCHEMA, self._schema_target())

    def _schema_target(self):
        return str(Path(self.build_lib) / "contextmesh" / SCHEMA)

    def get_outputs(self, include_bytecode=True):
        outputs = super().get_outputs(include_bytecode)
        return outputs if self.editable_mode else [*outputs, self._schema_target()]


setup(cmdclass={"build_py": BuildWithSchema})
