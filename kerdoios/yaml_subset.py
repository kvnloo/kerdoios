"""Strict block-YAML subset loader for offer rows.

Kerdoios has no runtime dependencies, so offer rows use a subset that any
YAML tool also reads: block mappings, block lists, flow lists of scalars,
quoted or plain scalars, comments. Anything else (anchors, tags, flow
mappings, block scalars, tabs, duplicate keys) fails closed instead of being
half-parsed, because a mis-read limit is worse than a rejected file.
"""

from __future__ import annotations

import json
import re
from typing import Any

_INT = re.compile(r"^[-+]?\d+$")
_FLOAT = re.compile(r"^[-+]?(\d+\.\d*|\.\d+|\d+)([eE][-+]?\d+)?$")
_KEY = re.compile(r"^([A-Za-z0-9_][A-Za-z0-9_.-]*):(?:\s+(.*)|)$")


class YamlSubsetError(ValueError):
    pass


def _strip_comment(text: str) -> str:
    quote: str | None = None
    for i, ch in enumerate(text):
        if quote:
            if ch == quote:
                quote = None
        elif ch in "\"'":
            quote = ch
        elif ch == "#" and (i == 0 or text[i - 1] in " \t"):
            return text[:i].rstrip()
    return text.rstrip()


def _scalar(raw: str, lineno: int) -> Any:
    text = raw.strip()
    if text == "":
        return None
    if text[0] in "&*!|>{%@`":
        raise YamlSubsetError(f"line {lineno}: unsupported YAML {text[0]!r} (anchors, tags, block scalars, flow maps)")
    if text[0] == '"':
        try:
            value = json.loads(text)
        except ValueError as exc:
            raise YamlSubsetError(f"line {lineno}: bad double-quoted string") from exc
        if not isinstance(value, str):
            raise YamlSubsetError(f"line {lineno}: bad double-quoted string")
        return value
    if text[0] == "'":
        if len(text) < 2 or text[-1] != "'":
            raise YamlSubsetError(f"line {lineno}: unterminated single-quoted string")
        return text[1:-1].replace("''", "'")
    if text[0] == "[":
        if text[-1] != "]":
            raise YamlSubsetError(f"line {lineno}: flow list must close on the same line")
        inner = text[1:-1].strip()
        return [_scalar(part, lineno) for part in _split_flow(inner, lineno)] if inner else []
    if ": " in text or text.endswith(":"):
        raise YamlSubsetError(f"line {lineno}: plain scalar contains ': '; quote it")
    if text in ("null", "~"):
        return None
    if text == "true":
        return True
    if text == "false":
        return False
    if _INT.match(text):
        return int(text)
    if _FLOAT.match(text):
        return float(text)
    return text


def _split_flow(inner: str, lineno: int) -> list[str]:
    parts: list[str] = []
    quote: str | None = None
    start = 0
    for i, ch in enumerate(inner):
        if quote:
            if ch == quote:
                quote = None
        elif ch in "\"'":
            quote = ch
        elif ch in "[]{}":
            raise YamlSubsetError(f"line {lineno}: nested flow collections are not supported")
        elif ch == ",":
            parts.append(inner[start:i])
            start = i + 1
    parts.append(inner[start:])
    return parts


def _lines(text: str) -> list[tuple[int, int, str]]:
    out: list[tuple[int, int, str]] = []
    for lineno, raw in enumerate(text.splitlines(), 1):
        if "\t" in raw[: len(raw) - len(raw.lstrip())]:
            raise YamlSubsetError(f"line {lineno}: tab indentation")
        body = _strip_comment(raw)
        if not body.strip():
            continue
        if body.strip() == "---":
            if out:
                raise YamlSubsetError(f"line {lineno}: one document per file")
            continue
        indent = len(body) - len(body.lstrip(" "))
        out.append((lineno, indent, body.strip()))
    return out


class _Parser:
    def __init__(self, lines: list[tuple[int, int, str]]) -> None:
        self.lines = lines
        self.i = 0

    def peek(self) -> tuple[int, int, str] | None:
        return self.lines[self.i] if self.i < len(self.lines) else None

    def block(self, indent: int) -> Any:
        nxt = self.peek()
        if nxt is None or nxt[1] < indent:
            return None
        if nxt[2].startswith("- ") or nxt[2] == "-":
            return self.seq(nxt[1])
        return self.mapping(nxt[1])

    def mapping(self, indent: int, first: dict[str, Any] | None = None) -> dict[str, Any]:
        out: dict[str, Any] = first if first is not None else {}
        while (nxt := self.peek()) is not None and nxt[1] == indent:
            lineno, _, body = nxt
            if body.startswith("- "):
                break
            match = _KEY.match(body)
            if not match:
                raise YamlSubsetError(f"line {lineno}: expected 'key: value'")
            key, rest = match.group(1), match.group(2)
            if key in out:
                raise YamlSubsetError(f"line {lineno}: duplicate key {key!r}")
            self.i += 1
            if rest is None or rest == "":
                child = self.peek()
                if child is not None and (child[1] > indent or (child[1] == indent and child[2].startswith("- "))):
                    out[key] = self.block(child[1])
                else:
                    out[key] = None
            else:
                out[key] = _scalar(rest, lineno)
        nxt = self.peek()
        if nxt is not None and nxt[1] > indent:
            raise YamlSubsetError(f"line {nxt[0]}: unexpected indent")
        return out

    def seq(self, indent: int) -> list[Any]:
        out: list[Any] = []
        while (nxt := self.peek()) is not None and nxt[1] == indent and (nxt[2].startswith("- ") or nxt[2] == "-"):
            lineno, _, body = nxt
            rest = body[1:].strip()
            self.i += 1
            if rest == "":
                out.append(self.block(indent + 1))
                continue
            match = _KEY.match(rest)
            if match and not rest.startswith(("\"", "'", "[")):
                # "- key: value" opens a mapping whose further keys sit at dash + 2.
                item_indent = indent + 2
                key, val = match.group(1), match.group(2)
                first: dict[str, Any] = {}
                if val is None or val == "":
                    child = self.peek()
                    first[key] = self.block(child[1]) if child is not None and child[1] > item_indent else None
                else:
                    first[key] = _scalar(val, lineno)
                out.append(self.mapping(item_indent, first))
            else:
                out.append(_scalar(rest, lineno))
        return out


def loads(text: str) -> Any:
    lines = _lines(text)
    if not lines:
        return None
    parser = _Parser(lines)
    value = parser.block(lines[0][1])
    leftover = parser.peek()
    if leftover is not None:
        raise YamlSubsetError(f"line {leftover[0]}: unexpected content")
    return value
