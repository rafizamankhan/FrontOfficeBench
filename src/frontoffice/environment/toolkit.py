"""Tools: plain methods marked with ``@is_tool``. The docstring becomes the description the agent sees.

Methods named ``assert_*`` without the decorator are hidden from the agent and used only by the grader.
Tools refuse bad requests by raising ``ToolError`` with a typed code; a refusal changes nothing.
"""

from __future__ import annotations

import inspect
from enum import Enum
from typing import Any, Callable, get_type_hints


class ToolType(str, Enum):
    READ = "read"
    WRITE = "write"
    GENERIC = "generic"
    THINK = "think"


class ToolError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message

    def __str__(self) -> str:
        return f"Error [{self.code}]: {self.message}"


TOOL_ATTR = "__frontoffice_tool__"
_JSON_TYPES = {str: "string", int: "integer", float: "number", bool: "boolean", list: "array", dict: "object"}


def is_tool(tool_type: ToolType) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    def mark(fn: Callable[..., Any]) -> Callable[..., Any]:
        setattr(fn, TOOL_ATTR, tool_type)
        return fn

    return mark


class ToolKit:
    """Holds a database and exposes its decorated methods as tools."""

    def __init__(self, db: Any) -> None:
        self.db = db

    @classmethod
    def tool_names(cls) -> dict[str, ToolType]:
        out = {}
        for name, fn in inspect.getmembers(cls, predicate=inspect.isfunction):
            if hasattr(fn, TOOL_ATTR):
                out[name] = getattr(fn, TOOL_ATTR)
        return out

    def tool_type(self, name: str) -> ToolType | None:
        return self.tool_names().get(name)

    def schemas(self) -> list[dict[str, Any]]:
        """OpenAI-style function schemas built from signatures and docstrings."""
        out = []
        for name in sorted(self.tool_names()):
            fn = getattr(type(self), name)
            hints = get_type_hints(fn)
            props, required = {}, []
            for pname, param in inspect.signature(fn).parameters.items():
                if pname == "self":
                    continue
                props[pname] = {"type": _JSON_TYPES.get(hints.get(pname, str), "string")}
                if param.default is inspect.Parameter.empty:
                    required.append(pname)
            out.append({
                "type": "function",
                "function": {
                    "name": name,
                    "description": inspect.cleandoc(fn.__doc__ or ""),
                    "parameters": {"type": "object", "properties": props, "required": required},
                },
            })
        return out

    def call(self, name: str, arguments: dict[str, Any]) -> Any:
        if name not in self.tool_names():
            raise ToolError("UNKNOWN_TOOL", f"No tool named {name}.")
        fn = getattr(self, name)
        try:
            inspect.signature(fn).bind(**arguments)
        except TypeError as e:
            raise ToolError("INVALID_ARGUMENTS", str(e)) from None
        return fn(**arguments)

    def run_assertion(self, name: str, arguments: dict[str, Any]) -> bool:
        if not name.startswith("assert_") or not hasattr(self, name):
            raise ValueError(f"Unknown assertion {name}")
        return bool(getattr(self, name)(**arguments))
