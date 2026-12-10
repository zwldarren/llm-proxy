"""Provider adapters and their serializers.

Import order matters: serializers first, so their
``@register_provider_serializer`` decorators run before adapter modules that
call ``get_provider_serializer()`` at module level; adapters second. The
on-demand fallback in ``get_provider_serializer()`` covers adapters imported
directly, e.g. in tests.
"""

from llm_proxy.core.discovery import import_all_from_package
from llm_proxy.providers.base import BaseHttpProvider

# Serializers first: triggers @register_provider_serializer.
import_all_from_package("llm_proxy.providers", submodule="serializer")

# Shared chat completion serializer (used by openrouter, deepseek, etc.)
import llm_proxy.serialization.providers.chat_completions  # noqa: F401, E402

# Adapters second: triggers @register_adapter.
import_all_from_package(__name__, submodule="adapter")

__all__ = [
    "BaseHttpProvider",
]
