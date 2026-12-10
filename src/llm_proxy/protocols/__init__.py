"""Protocol layer: everything client-facing about one wire format.

Each protocol package (``openai/``, ``anthropic/``, ``openresponses/``) owns its
endpoint configuration (``handler.py``), wire ↔ Internal* conversion
(``serializer.py``) and protocol-side SSE transformers (``streaming.py``).
Registries live in ``registry.py``. Provider-dialect conversion is a separate
axis in ``llm_proxy.serialization``; adapters live in ``llm_proxy.providers``.
"""

__all__: list[str] = []
