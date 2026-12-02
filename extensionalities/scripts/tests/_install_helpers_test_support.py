"""Shared offline test loader and HTTP stubs for ``install-helpers.py`` test suites."""

from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import io
from pathlib import Path


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "install-helpers.py"


def load_install_helpers(module_name: str = "install_helpers_under_test"):
    """Load ``extensionalities/scripts/install-helpers.py`` as an isolated module."""
    spec = importlib.util.spec_from_file_location(module_name, SCRIPT_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"unable to load module spec from {SCRIPT_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@dataclass
class FakeResponse:
    """In-memory file-like HTTP response stub for offline download and API tests."""

    body: bytes = b""
    url: str = "https://example.com/asset.bin"
    headers: dict[str, str] | None = None
    raise_on_read: BaseException | None = None

    def __post_init__(self) -> None:
        self._stream = io.BytesIO(self.body)
        if self.headers is None:
            self.headers = {}

    def __enter__(self) -> FakeResponse:
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        return False

    def geturl(self) -> str:
        return self.url

    def read(self, size: int = -1) -> bytes:
        if self.raise_on_read is not None:
            raise self.raise_on_read
        return self._stream.read(size)


class FakeOpener:
    """URL opener returning single or URL-routed ``FakeResponse`` or raw ``bytes`` payloads."""

    def __init__(self, responses):
        self._responses = responses
        self.opened_urls: list[str] = []

    def open(self, url, timeout=30):
        self.opened_urls.append(url)
        target = self._responses[url] if isinstance(self._responses, dict) else self._responses
        if isinstance(target, BaseException):
            raise target
        if isinstance(target, bytes):
            return FakeResponse(target, url=url, headers={"Content-Length": str(len(target))})
        return target
