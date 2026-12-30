"""Ollama Cloud provider adapter (direct cloud API)."""

from llm_proxy.core.adapter import register_adapter
from llm_proxy.providers.ollama.adapter import OllamaAdapter
from llm_proxy.serialization.providers import get_provider_serializer


@register_adapter("ollama-cloud")
class OllamaCloudAdapter(OllamaAdapter):
    """Ollama Cloud at `https://ollama.com`, authenticated with an API key.

    The hosted API exposes the same native ``/api/*`` surface as a local Ollama
    server, so this adapter keeps the Ollama wire conversion and only moves the
    default host and catalog metadata. Quota reads use the separate
    ``/api/balance`` endpoint and are handled by the quota fetcher.
    """

    _DEFAULT_PROVIDER_NAME = "ollama-cloud"

    #: Branding for the admin provider catalog (GET /api/config/provider-types).
    DISPLAY_NAME_EN = "Ollama Cloud"
    DISPLAY_NAME_ZH = "Ollama Cloud"
    LOBE_ICON_ID = "ollama"
    LOBE_ICON_VARIANT = "mono"
    SUPPORTS_QUOTA = True

    DEFAULT_BASE_URL = "https://ollama.com"

    def _get_serializer(self):
        return get_provider_serializer("ollama")


__all__ = ["OllamaCloudAdapter"]
