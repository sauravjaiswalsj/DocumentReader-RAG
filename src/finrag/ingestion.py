from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Iterable

from finrag.models import Document


SUPPORTED_EXTENSIONS = {".txt", ".md", ".csv", ".json"}


class DocumentLoader:
    """Loads local financial documents into normalized text documents."""

    def load_path(self, path: str | Path) -> list[Document]:
        root = Path(path)
        if not root.exists():
            raise FileNotFoundError(f"Document path does not exist: {root}")

        files = [root] if root.is_file() else sorted(
            p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        )
        return [self._load_file(file_path) for file_path in files]

    def _load_file(self, path: Path) -> Document:
        suffix = path.suffix.lower()
        if suffix in {".txt", ".md"}:
            text = path.read_text(encoding="utf-8")
        elif suffix == ".csv":
            text = self._load_csv(path)
        elif suffix == ".json":
            text = self._load_json(path)
        else:
            raise ValueError(f"Unsupported file type: {path.suffix}")

        doc_id = hashlib.sha1(str(path.resolve()).encode("utf-8")).hexdigest()[:12]
        return Document(
            id=doc_id,
            text=text.strip(),
            metadata={"source": str(path), "extension": suffix},
        )

    def _load_csv(self, path: Path) -> str:
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            rows = []
            for row in reader:
                rows.append("; ".join(f"{key}: {value}" for key, value in row.items()))
        return "\n".join(rows)

    def _load_json(self, path: Path) -> str:
        data = json.loads(path.read_text(encoding="utf-8"))
        return "\n".join(self._flatten_json(data))

    def _flatten_json(self, value: object, prefix: str = "") -> Iterable[str]:
        if isinstance(value, dict):
            for key, child in value.items():
                child_prefix = f"{prefix}.{key}" if prefix else str(key)
                yield from self._flatten_json(child, child_prefix)
        elif isinstance(value, list):
            for index, child in enumerate(value):
                yield from self._flatten_json(child, f"{prefix}[{index}]")
        else:
            yield f"{prefix}: {value}"
