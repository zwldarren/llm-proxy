"""Namespace mapping: flatten/restore MCP namespace-prefixed tool names through
flat tool name lists."""

import hashlib
from dataclasses import dataclass, field
from typing import Any

MAX_FN = 64


@dataclass
class NamespaceMapping:
    """Bidirectional mapping between (namespace, tool_name) pairs and flat names.

    Namespace-structured tool definitions (e.g. MCP ``mcp__github``) flatten for
    providers without hierarchical tool naming, and restore on the way back.
    """

    flat_to_original: dict[str, tuple[str, str]] = field(default_factory=dict)
    original_to_flat: dict[tuple[str, str], str] = field(default_factory=dict)

    @classmethod
    def build(cls, namespaces: list[dict[str, Any]]) -> NamespaceMapping:
        """Build from namespace dicts with ``name`` and a ``tools`` list of named children."""
        m = cls()
        for ns in namespaces:
            ns_name = ns.get("name", "")
            if not ns_name:
                continue
            for child in ns.get("tools") or []:
                cn = child.get("name", "")
                if cn:
                    m.flatten(ns_name, cn)
        return m

    def flatten(self, ns: str, name: str) -> str:
        """Flatten ``ns`` + ``name``; names over ``MAX_FN`` (64) are truncated
        with a short hash appended for uniqueness."""
        flat = f"{ns}__{name}"
        if len(flat) > MAX_FN:
            h = hashlib.sha256(flat.encode()).hexdigest()[:8]
            # Preserve fragments of both ns and name for readability and a lower
            # collision probability within the same namespace.
            name_budget = max(1, (MAX_FN - len(h) - 4) // 2)
            ns_budget = MAX_FN - len(h) - 4 - name_budget
            flat = f"{ns[:ns_budget]}__{name[:name_budget]}__{h}"
        # Name/hash collisions: append a disambiguating suffix when a different
        # (ns, name) pair maps to the same flat key.
        if flat in self.flat_to_original and self.flat_to_original[flat] != (ns, name):
            base = flat
            i = 1
            while flat in self.flat_to_original and self.flat_to_original[flat] != (ns, name):
                suffix = f"_{i}"
                flat = base[: MAX_FN - len(suffix)] + suffix
                i += 1
        self.flat_to_original[flat] = (ns, name)
        self.original_to_flat[(ns, name)] = flat
        return flat

    def to_dict(self) -> dict[str, list[str]]:
        return {k: list(v) for k, v in self.flat_to_original.items()}

    @classmethod
    def from_dict(cls, d: dict | None) -> NamespaceMapping:
        m = cls()
        if not d:
            return m
        for k, v in d.items():
            if isinstance(v, list) and len(v) == 2:
                key = (v[0], v[1])
                m.flat_to_original[k] = key
                m.original_to_flat[key] = k
        return m


def flatten_history_tool_name(
    namespace_map: dict[str, list[str]] | None, name: str, *, namespace: str | None = None
) -> str:
    """Map a history tool-call name to its flattened tool-definition name.

    When the block carries its namespace the exact (namespace, name) mapping wins,
    so same-named tools in different namespaces stay unambiguous.
    """
    if not namespace_map or not name:
        return name
    if namespace:
        for flat, parts in namespace_map.items():
            if len(parts) == 2 and parts[0] == namespace and parts[1] == name:
                return flat
    if name in namespace_map:
        return name
    matches = [
        flat for flat, parts in namespace_map.items() if len(parts) == 2 and parts[1] == name
    ]
    return matches[0] if len(matches) == 1 else name


def restore_tool_name(
    namespace_map: dict[str, list[str]] | None, name: str
) -> tuple[str, str | None]:
    """Restore a (possibly short) call name to its ``(name, namespace)`` pair.

    Response-side counterpart of ``flatten_history_tool_name``: providers may
    echo either the flattened definition name or the original short name. Exact
    flattened-key matches restore first; a short name restores only when exactly
    one mapping ends with it, else it returns unchanged with no namespace.
    """
    if not namespace_map or not name:
        return name, None
    if name in namespace_map:
        parts = namespace_map[name]
        if parts:
            return parts[-1], (parts[0] if len(parts) > 1 else None)
    else:
        matches = [
            parts for parts in namespace_map.values() if len(parts) == 2 and parts[1] == name
        ]
        if len(matches) == 1:
            return matches[0][1], matches[0][0]
    return name, None
