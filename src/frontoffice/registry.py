"""Domain registry"""

from __future__ import annotations

from types import ModuleType

from frontoffice.domains.mock import environment as mock

DOMAINS: dict[str, ModuleType] = {"mock": mock}


def get_domain(name: str) -> ModuleType:
    if name not in DOMAINS:
        raise KeyError(f"Unknown domain {name}. Known: {sorted(DOMAINS)}")
    return DOMAINS[name]
