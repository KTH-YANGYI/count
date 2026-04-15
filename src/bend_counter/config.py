from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

try:
    import yaml
except ImportError:  # pragma: no cover - optional dependency
    yaml = None


def _parse_scalar(token: str) -> Any:
    lowered = token.lower()
    if lowered in {"null", "none"}:
        return None
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    try:
        return ast.literal_eval(token)
    except (SyntaxError, ValueError):
        pass
    try:
        if "." in token or "e" in lowered:
            return float(token)
        return int(token)
    except ValueError:
        return token


def parse_simple_yaml(text: str) -> dict[str, Any]:
    root: dict[str, Any] = {}
    stack: list[tuple[int, dict[str, Any]]] = [(-1, root)]

    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        if "\t" in raw_line:
            raise ValueError(f"Tabs are not supported in config (line {line_no}).")
        content = line.lstrip(" ")
        key, sep, value = content.partition(":")
        if not sep:
            raise ValueError(f"Invalid mapping on line {line_no}: {raw_line!r}")
        key = key.strip()
        value = value.strip()

        while indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]

        if not value:
            child: dict[str, Any] = {}
            parent[key] = child
            stack.append((indent, child))
        else:
            parent[key] = _parse_scalar(value)

    return root


def dump_simple_yaml(data: dict[str, Any], indent: int = 0) -> str:
    lines: list[str] = []
    prefix = " " * indent
    for key, value in data.items():
        if isinstance(value, dict):
            lines.append(f"{prefix}{key}:")
            lines.append(dump_simple_yaml(value, indent + 2))
        else:
            if value is None:
                rendered = "null"
            elif isinstance(value, bool):
                rendered = "true" if value else "false"
            else:
                rendered = str(value)
            lines.append(f"{prefix}{key}: {rendered}")
    return "\n".join(lines)


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    text = config_path.read_text(encoding="utf-8")
    if yaml is not None:
        loaded = yaml.safe_load(text)
        if not isinstance(loaded, dict):
            raise ValueError("Config must be a mapping at the top level.")
        return loaded
    return parse_simple_yaml(text)


def resolve_config_path(base_path: str | Path, maybe_relative: str | Path | None) -> Path | None:
    if maybe_relative is None:
        return None
    path = Path(maybe_relative)
    if path.is_absolute():
        return path
    base = Path(base_path).resolve()
    if base.is_file() or base.suffix:
        base = base.parent
    return base / path
