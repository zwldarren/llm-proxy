"""Web search tool implementation for LLM proxy.

Intercepts ``web_search`` tool calls for providers that do not support
Anthropic's tool natively, executes the search through a configured provider,
and returns Anthropic-compatible results.
"""

from typing import TYPE_CHECKING

from llm_proxy.config.types.web_search import get_web_search_provider_definition
from llm_proxy.core.exceptions import ConfigurationError, WebSearchError

from .brave import BraveSearchProvider
from .counter import SearchCounter
from .deepseek import DeepSeekSearchProvider
from .exa import ExaSearchProvider
from .firecrawl import FirecrawlSearchProvider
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
    "SearchCounter",
    "WebSearchToolConfig",
    "WebSearchError",
    "WebSearchExecutionResult",
    "SearXNGProvider",
    "OllamaProvider",
    "DeepSeekSearchProvider",
    "BraveSearchProvider",
    "ExaSearchProvider",
    "FirecrawlSearchProvider",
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

    provider_config = config.provider_config
    if provider_config is None:
        return None
    try:
        definition = get_web_search_provider_definition(config.provider)
    except ValueError as exc:
        raise ConfigurationError(str(exc)) from exc
    return definition.factory(provider_config)
