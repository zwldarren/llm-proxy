"""Web search tool implementation for LLM proxy.

Intercepts ``web_search`` tool calls for providers that do not support
Anthropic's tool natively, executes the search through a configured provider
(SearXNG or Ollama), and returns Anthropic-compatible results.
"""

from typing import TYPE_CHECKING

from llm_proxy.core.exceptions import ConfigurationError, WebSearchError

from .interceptor import WebSearchInterceptor
from .ollama import OllamaProvider
from .provider import (
    SearchResult,
    WebSearchExecutionResult,
    WebSearchProvider,
    WebSearchResponse,
    WebSearchToolConfig,
)
from .searxng import SearXNGProvider

if TYPE_CHECKING:
    from llm_proxy.config.types.web_search import WebSearchConfig

__all__ = [
    "WebSearchProvider",
    "WebSearchResponse",
    "SearchResult",
    "WebSearchToolConfig",
    "WebSearchError",
    "WebSearchExecutionResult",
    "SearXNGProvider",
    "OllamaProvider",
    "WebSearchInterceptor",
]


def create_web_search_provider(
    config: WebSearchConfig,
) -> WebSearchProvider | None:
    """Create the configured provider; ``None`` when web search is not configured.

    Raises ``ConfigurationError`` for an unknown provider or an incomplete one.
    """
    if not config.is_configured:
        return None

    if config.provider == "searxng":
        if config.searxng is None:
            raise ConfigurationError("SearXNG configuration required when provider is 'searxng'")
        return SearXNGProvider(config.searxng)

    if config.provider == "ollama":
        if config.ollama is None:
            raise ConfigurationError("Ollama configuration required when provider is 'ollama'")
        return OllamaProvider(config.ollama)

    raise ConfigurationError(f"Unknown web search provider: {config.provider}")
