"""Content-addressed JSON disk cache used by the search and fetch tools.

One file per key. Caching every search and page makes reruns cheap, and lets
the providers replay a past run's evidence without network (``offline=True``).
"""

from __future__ import annotations

from pathlib import Path


class DiskCache:
    def __init__(self, root: Path) -> None:
        self.root = root

    def get(self, key: str) -> str | None:
        p = self.root / f"{key}.json"
        return p.read_text(encoding="utf-8") if p.exists() else None

    def put(self, key: str, content: str) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / f"{key}.json").write_text(content, encoding="utf-8")
