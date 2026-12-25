"""An optional local sentence-embedding model, for semantic retrieval.

The core stays dependency-free. This module imports nothing beyond the
standard library until a text is actually encoded, so ``import contextmesh``
and every existing command behave the same whether or not the model exists.

Three rules it keeps:

* **Downloading is a command, never a side effect.** ``install_model`` (the
  ``contextmesh semantic install`` command) is the only code here that opens a
  connection. Encoding with no model installed raises ``SemanticUnavailable``.
* **The model is pinned.** One revision, with the size and SHA-256 of each file
  written below. A file that does not match is refused at install and at load.
* **Offline after install.** Encoding reads two local files and runs on the
  CPU. A GPU is used only when the caller names a provider for one.

Install with ``pip install 'contextmesh-graph[semantic]'`` and then
``contextmesh semantic install``.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

MODEL_NAME = "all-MiniLM-L6-v2"
MODEL_REPO = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MODEL_LICENSE = "Apache-2.0"
MODEL_HOST = "https://huggingface.co"
#: The model's own published sequence limit; longer texts are cut there.
MAX_TOKENS = 256
#: Overrides where the model is kept, e.g. a directory copied to an offline machine.
MODEL_DIR_ENV = "CONTEXTMESH_MODEL_DIR"
INSTALL_HINT = "run: contextmesh semantic install"
EXTRA_HINT = "run: pip install 'contextmesh-graph[semantic]'"


@dataclass(frozen=True)
class ModelFile:
    name: str  # the local file name
    remote: str  # its path in the model repository
    size: int
    sha256: str


MODEL_FILES: Tuple[ModelFile, ...] = (
    ModelFile("model.onnx", "onnx/model.onnx", 90405214,
              "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452"),
    ModelFile("tokenizer.json", "tokenizer.json", 466247,
              "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037"),
)


class SemanticUnavailable(RuntimeError):
    """Semantic retrieval was asked for and cannot run; ``reason`` says why."""

    MISSING_DEPENDENCY = "missing_dependency"
    NOT_INSTALLED = "model_not_installed"
    CORRUPT = "model_corrupt"
    DOWNLOAD_FAILED = "download_failed"

    def __init__(self, reason: str, detail: str) -> None:
        super().__init__(f"semantic retrieval is unavailable ({reason}): {detail}")
        self.reason = reason
        self.detail = detail


def model_dir() -> Path:
    """Where the pinned model lives. Nothing is created by asking."""
    override = os.environ.get(MODEL_DIR_ENV)
    if override:
        return Path(override)
    cache = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(cache) / "contextmesh" / "models" / f"{MODEL_NAME}-{MODEL_REVISION[:12]}"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _intact(path: Path, spec: ModelFile) -> bool:
    return path.is_file() and path.stat().st_size == spec.size and _sha256(path) == spec.sha256


def _open(url: str) -> Any:
    return urllib.request.urlopen(url, timeout=60)  # noqa: S310 - fixed https host


def install_model(
    directory: Optional[Path] = None, *, opener: Callable[[str], Any] = _open
) -> Dict[str, Any]:
    """Download the pinned model. The only function here that uses the network.

    Each file is written beside its destination, checked, and only then moved
    into place, so an interrupted or altered download never becomes the model.
    A file already present and intact is not fetched again.
    """
    target = directory or model_dir()
    target.mkdir(parents=True, exist_ok=True)
    fetched: List[str] = []
    for spec in MODEL_FILES:
        final = target / spec.name
        if _intact(final, spec):
            continue
        url = f"{MODEL_HOST}/{MODEL_REPO}/resolve/{MODEL_REVISION}/{spec.remote}"
        handle, name = tempfile.mkstemp(prefix=f".{spec.name}.", dir=str(target))
        partial = Path(name)
        try:
            with os.fdopen(handle, "wb") as out:
                try:
                    with opener(url) as response:
                        shutil.copyfileobj(response, out, 1 << 20)
                except OSError as exc:
                    raise SemanticUnavailable(
                        SemanticUnavailable.DOWNLOAD_FAILED, f"{spec.name}: {exc}"
                    ) from exc
            if not _intact(partial, spec):
                raise SemanticUnavailable(
                    SemanticUnavailable.CORRUPT,
                    f"the downloaded {spec.name} does not match its pinned SHA-256; discarded",
                )
            os.replace(partial, final)
            fetched.append(spec.name)
        finally:
            if partial.exists():
                partial.unlink()
    return {"directory": str(target), "fetched": fetched, **status(target)}


def status(directory: Optional[Path] = None) -> Dict[str, Any]:
    """Whether semantic retrieval could run here, without loading or fetching anything."""
    from importlib.util import find_spec

    target = directory or model_dir()
    missing_packages = []
    for package in ("numpy", "onnxruntime", "tokenizers"):
        try:
            found = find_spec(package) is not None
        except (ImportError, ValueError):
            found = False
        if not found:
            missing_packages.append(package)
    missing_files = [f.name for f in MODEL_FILES if not (target / f.name).is_file()]
    corrupt = [
        f.name for f in MODEL_FILES
        if f.name not in missing_files and not _intact(target / f.name, f)
    ]
    return {
        "model": MODEL_NAME,
        "revision": MODEL_REVISION,
        "license": MODEL_LICENSE,
        "directory": str(target),
        "available": not (missing_packages or missing_files or corrupt),
        "missing_packages": missing_packages,
        "missing_files": missing_files,
        "corrupt_files": corrupt,
    }


Vector = Sequence[float]


class Embedder:
    """What the retriever needs of a model: unit vectors, and their cosine.

    ``encode`` must depend on its text alone, so a claim's vector is the same
    whichever other claims were encoded with it.
    """

    name = "embedder"

    def encode(self, text: str) -> Vector:
        raise NotImplementedError

    def similarities(self, query: Vector, vectors: Sequence[Vector]) -> List[float]:
        return [sum(a * b for a, b in zip(query, v)) for v in vectors]


class MiniLMEmbedder(Embedder):
    """all-MiniLM-L6-v2 through ONNX Runtime; loaded on the first ``encode``."""

    name = MODEL_NAME

    def __init__(
        self,
        directory: Optional[Path] = None,
        *,
        providers: Sequence[str] = ("CPUExecutionProvider",),
        threads: int = 0,
    ) -> None:
        self.directory = directory or model_dir()
        self.providers = list(providers)
        self.threads = threads
        self._session: Any = None
        self._tokenizer: Any = None
        self._np: Any = None

    @property
    def loaded(self) -> bool:
        return self._session is not None

    def load(self) -> None:
        """Load now, or raise ``SemanticUnavailable`` saying what is missing."""
        if self.loaded:
            return
        for spec in MODEL_FILES:
            path = self.directory / spec.name
            if not path.is_file():
                raise SemanticUnavailable(
                    SemanticUnavailable.NOT_INSTALLED,
                    f"no {spec.name} in {self.directory}; {INSTALL_HINT}",
                )
            if not _intact(path, spec):
                raise SemanticUnavailable(
                    SemanticUnavailable.CORRUPT,
                    f"{path} does not match its pinned SHA-256; {INSTALL_HINT}",
                )
        try:
            import numpy
            import onnxruntime
            from tokenizers import Tokenizer
        except ImportError as exc:
            raise SemanticUnavailable(
                SemanticUnavailable.MISSING_DEPENDENCY, f"{exc}; {EXTRA_HINT}"
            ) from exc
        if not hasattr(Tokenizer, "encode"):  # the 1.x rewrite dropped it
            raise SemanticUnavailable(
                SemanticUnavailable.MISSING_DEPENDENCY,
                f"this tokenizers release is not supported (needs <1); {EXTRA_HINT}",
            )

        # The file ships with padding to 128 and truncation at 128. Set both in
        # the JSON rather than through methods, which differ between releases.
        settings = json.loads((self.directory / "tokenizer.json").read_text(encoding="utf-8"))
        settings["padding"] = None
        settings["truncation"] = {
            "direction": "Right", "max_length": MAX_TOKENS,
            "strategy": "LongestFirst", "stride": 0,
        }
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = self.threads
        self._tokenizer = Tokenizer.from_str(json.dumps(settings))
        self._np = numpy
        self._session = onnxruntime.InferenceSession(
            str(self.directory / "model.onnx"), sess_options=options, providers=self.providers
        )

    def encode(self, text: str) -> Vector:
        """The unit-length mean of the text's token vectors.

        One text per call to the model: batching pads, and padding moves the
        last digits of a vector depending on what else is in the batch.
        """
        self.load()
        np = self._np
        ids = np.array([self._tokenizer.encode(text).ids], dtype=np.int64)
        hidden = self._session.run(None, {
            "input_ids": ids,
            "attention_mask": np.ones_like(ids),
            "token_type_ids": np.zeros_like(ids),
        })[0][0]
        pooled = hidden.mean(axis=0)
        return pooled / max(float(np.linalg.norm(pooled)), 1e-12)

    def similarities(self, query: Vector, vectors: Sequence[Vector]) -> List[float]:
        if not vectors:
            return []
        return [float(x) for x in self._np.stack(vectors) @ query]
