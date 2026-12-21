"""The world's state: a Pydantic model loaded from JSON, with a stable hash and a flat view for diffing.

Every domain's database subclasses ``DB``. The engine only relies on ``load``, ``copy``, ``get_hash`` and ``flatten``.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound="DB")


class DB(BaseModel):
    @classmethod
    def load(cls: type[T], path: str | Path) -> T:
        return cls.model_validate(json.loads(Path(path).read_text()))

    def copy_db(self: T) -> T:
        return self.model_copy(deep=True)

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")

    def get_hash(self) -> str:
        blob = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode()).hexdigest()

    def flatten(self) -> dict[str, Any]:
        """Every leaf value keyed by its path, e.g. ``appointments/A002/start``.

        Lists stay one value, so a path names one field of one record. Order is part of that value.
        """
        out: dict[str, Any] = {}

        def walk(prefix: str, value: Any) -> None:
            if isinstance(value, dict):
                for k in sorted(value):
                    walk(f"{prefix}/{k}" if prefix else str(k), value[k])
            else:
                out[prefix] = value

        walk("", self.to_dict())
        return out


def diff(start: dict[str, Any], end: dict[str, Any]) -> dict[str, tuple[Any, Any]]:
    """Paths whose value differs between two flattened states: ``{path: (old, new)}``.

    A path missing on one side has ``None`` there (a record created or removed).
    """
    paths = sorted(set(start) | set(end))
    return {p: (start.get(p), end.get(p)) for p in paths if start.get(p) != end.get(p)}
