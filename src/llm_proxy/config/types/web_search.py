"""Web search provider configuration and registration.

One provider definition connects its validated configuration, runtime adapter,
and admin metadata. The stored wire shape keeps one top-level block per
provider for compatibility; ``WebSearchConfig`` resolves those blocks through
``WEB_SEARCH_PROVIDERS`` instead of repeating a branch per provider.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Literal, cast

from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from llm_proxy.web_search.provider import WebSearchProvider

DEFAULT_OLLAMA_BASE_URL = "https://ollama.com"
DEFAULT_DEEPSEEK_SEARCH_BASE_URL = "https://api.deepseek.com"
DEFAULT_BRAVE_SEARCH_BASE_URL = "https://api.search.brave.com/res/v1"
DEFAULT_EXA_SEARCH_BASE_URL = "https://api.exa.ai"
DEFAULT_FIRECRAWL_SEARCH_BASE_URL = "https://api.firecrawl.dev/v2"
DEFAULT_WEB_SEARCH_PROVIDER = "searxng"


class SearXNGConfig(BaseModel):
    url: str = Field(
        ...,
        title="Instance URL",
        description=(
            "SearXNG instance URL (e.g., http://localhost:8080 or https://search.example.com). "
            "localhost and private IP literals work out of the box; DNS hostnames resolving "
            "to private networks can be added to Security Policy -> Allowed Internal Hosts or "
            "HTTP_ALLOWED_HOSTS."
        ),
        json_schema_extra={"web_search": {"url": True, "placeholder": "http://localhost:8080"}},
    )
    api_key: str | None = Field(
        None,
        title="API Key",
        description="API key if required by the SearXNG instance",
        json_schema_extra={
            "web_search": {
                "secret": True,
                "validation_label": "API key",
                "placeholder": "Optional API key if required",
            }
        },
    )
    basic_auth_username: str | None = Field(
        None,
        title="Basic auth username",
        description="Basic auth username for SearXNG instance",
        json_schema_extra={"web_search": {"placeholder": "Optional username"}},
    )
    basic_auth_password: str | None = Field(
        None,
        title="Basic Auth Password",
        description="Basic auth password for SearXNG instance",
        json_schema_extra={
            "web_search": {
                "secret": True,
                "validation_label": "basic auth password",
                "placeholder": "Optional password",
            }
        },
    )
    engines: list[str] | None = Field(
        None,
        description="List of search engines to use (e.g., ['google', 'bing'])",
        json_schema_extra={"web_search": {"hidden": True}},
    )
    timeout: float = Field(
        30.0,
        title="Timeout (seconds)",
        ge=1.0,
        le=300.0,
        description="Request timeout in seconds",
    )
    max_results: int = Field(
        10,
        title="Max results",
        ge=1,
        le=10,
        description="Maximum number of results to return",
    )


class HostedSearchConfig(BaseModel):
    """Fields every hosted provider shares.

    ``api_key`` and ``base_url`` carry provider-specific titles, descriptions
    and defaults, so each subclass redeclares those two. ``timeout`` and
    ``max_results`` are overridden only where a provider is stricter than the
    ``le=100`` ceiling below.
    """

    api_key: str = Field(..., title="API Key")
    base_url: str = Field(
        ...,
        title="Base URL",
        json_schema_extra={"web_search": {"url": True}},
    )
    timeout: float = Field(
        30.0,
        title="Timeout (seconds)",
        ge=1.0,
        le=300.0,
        description="Request timeout in seconds",
    )
    max_results: int = Field(
        10,
        title="Max results",
        ge=1,
        le=100,
        description="Maximum number of results to return",
    )

    #: Fallback for a blank ``base_url``; every subclass sets its hosted default.
    default_base_url: ClassVar[str] = ""

    @field_validator("base_url")
    @classmethod
    def _default_blank_base_url(cls, value: str) -> str:
        """Use the hosted default when blank so the request URL cannot become relative."""
        return (value or "").strip() or cls.default_base_url


class OllamaConfig(HostedSearchConfig):
    api_key: str = Field(
        ...,
        title="API Key",
        description="Ollama API key for web search (from https://ollama.com/settings/keys)",
        json_schema_extra={
            "web_search": {
                "secret": True,
                "validation_label": "API key",
                "placeholder": "Your Ollama API key",
            }
        },
    )
    base_url: str = Field(
        DEFAULT_OLLAMA_BASE_URL,
        title="Base URL",
        description="Ollama API base URL",
        json_schema_extra={"web_search": {"url": True}},
    )
    max_results: int = Field(
        10,
        title="Max results",
        ge=1,
        le=10,
        description="Maximum number of results to return",
    )

    default_base_url: ClassVar[str] = DEFAULT_OLLAMA_BASE_URL


class DeepSeekConfig(HostedSearchConfig):
    api_key: str = Field(
        ...,
        title="API Key",
        description="DeepSeek API key for search (POST /v1/tools/search)",
        json_schema_extra={
            "web_search": {
                "secret": True,
                "validation_label": "API key",
                "placeholder": "Your DeepSeek API key",
            }
        },
    )
    base_url: str = Field(
        DEFAULT_DEEPSEEK_SEARCH_BASE_URL,
        title="Base URL",
        description="DeepSeek API base URL",
        json_schema_extra={"web_search": {"url": True}},
    )
    max_results: int = Field(
        10,
        title="Max results",
        ge=1,
        le=50,
        description="Maximum number of results to return",
    )
    include_content: bool = Field(
        False,
        title="Fetch full page content",
        description="Request full page content from DeepSeek instead of snippet/summary only",
        # Stored configs predate the rename from DeepSeek's own `need_content`
        # spelling, so both keys are accepted and only the new one is written.
        validation_alias=AliasChoices("include_content", "need_content"),
    )

    default_base_url: ClassVar[str] = DEFAULT_DEEPSEEK_SEARCH_BASE_URL


class BraveConfig(HostedSearchConfig):
    api_key: str = Field(
        ...,
        title="API Key",
        description="Brave Search API subscription token",
        json_schema_extra={
            "web_search": {
                "secret": True,
                "validation_label": "API key",
                "placeholder": "Your Brave Search API key",
            }
        },
    )
    base_url: str = Field(
        DEFAULT_BRAVE_SEARCH_BASE_URL,
        title="Base URL",
        description="Brave Search API base URL",
        json_schema_extra={"web_search": {"url": True}},
    )
    max_results: int = Field(
        10,
        title="Max results",
        ge=1,
        le=20,
        description="Maximum number of results to return",
    )

    default_base_url: ClassVar[str] = DEFAULT_BRAVE_SEARCH_BASE_URL


class ExaConfig(HostedSearchConfig):
    api_key: str = Field(
        ...,
        title="API Key",
        description="Exa API key",
        json_schema_extra={
            "web_search": {
                "secret": True,
                "validation_label": "API key",
                "placeholder": "Your Exa API key",
            }
        },
    )
    base_url: str = Field(
        DEFAULT_EXA_SEARCH_BASE_URL,
        title="Base URL",
        description="Exa API base URL",
        json_schema_extra={"web_search": {"url": True}},
    )
    include_content: bool = Field(
        False,
        title="Fetch full page content",
        description="Request full page text in addition to query-relevant highlights",
    )

    default_base_url: ClassVar[str] = DEFAULT_EXA_SEARCH_BASE_URL


class FirecrawlConfig(HostedSearchConfig):
    api_key: str = Field(
        ...,
        title="API Key",
        description="Firecrawl API key",
        json_schema_extra={
            "web_search": {
                "secret": True,
                "validation_label": "API key",
                "placeholder": "Your Firecrawl API key",
            }
        },
    )
    base_url: str = Field(
        DEFAULT_FIRECRAWL_SEARCH_BASE_URL,
        title="Base URL",
        description="Firecrawl API base URL, including the /v2 prefix",
        json_schema_extra={"web_search": {"url": True}},
    )
    include_content: bool = Field(
        False,
        title="Fetch full page content",
        description="Scrape each result as markdown in addition to its title and description",
    )

    default_base_url: ClassVar[str] = DEFAULT_FIRECRAWL_SEARCH_BASE_URL


def _create_searxng(config: BaseModel) -> WebSearchProvider:
    from llm_proxy.web_search.searxng import SearXNGProvider

    return SearXNGProvider(cast(SearXNGConfig, config))


def _create_ollama(config: BaseModel) -> WebSearchProvider:
    from llm_proxy.web_search.ollama import OllamaProvider

    return OllamaProvider(cast(OllamaConfig, config))


def _create_deepseek(config: BaseModel) -> WebSearchProvider:
    from llm_proxy.web_search.deepseek import DeepSeekSearchProvider

    return DeepSeekSearchProvider(cast(DeepSeekConfig, config))


def _create_brave(config: BaseModel) -> WebSearchProvider:
    from llm_proxy.web_search.brave import BraveSearchProvider

    return BraveSearchProvider(cast(BraveConfig, config))


def _create_exa(config: BaseModel) -> WebSearchProvider:
    from llm_proxy.web_search.exa import ExaSearchProvider

    return ExaSearchProvider(cast(ExaConfig, config))


def _create_firecrawl(config: BaseModel) -> WebSearchProvider:
    from llm_proxy.web_search.firecrawl import FirecrawlSearchProvider

    return FirecrawlSearchProvider(cast(FirecrawlConfig, config))


def _ui_metadata(field: Any) -> dict[str, Any]:
    extra = field.json_schema_extra
    if isinstance(extra, dict) and isinstance(extra.get("web_search"), dict):
        return extra["web_search"]
    return {}


@dataclass(frozen=True, slots=True)
class WebSearchProviderDefinition:
    """The complete seam between a provider's config and its runtime adapter."""

    name: str
    label: str
    config_model: type[BaseModel]
    factory: Callable[[BaseModel], WebSearchProvider]
    description: str | None = None

    @property
    def secret_fields(self) -> tuple[tuple[str, bool, str], ...]:
        """``(field, required, validation label)`` for every write-only secret."""
        fields = []
        for name, field in self.config_model.model_fields.items():
            metadata = _ui_metadata(field)
            if metadata.get("secret"):
                label = f"{self.label} {metadata.get('validation_label') or field.title or name}"
                fields.append((name, field.is_required(), label))
        return tuple(fields)

    @property
    def url_fields(self) -> tuple[tuple[str, str], ...]:
        """``(field, validation label)`` for endpoints the proxy calls directly."""
        return tuple(
            (name, f"{self.label} {field.title or name}")
            for name, field in self.config_model.model_fields.items()
            if _ui_metadata(field).get("url")
        )


WEB_SEARCH_PROVIDERS: frozendict[str, WebSearchProviderDefinition] = frozendict(
    {
        definition.name: definition
        for definition in (
            WebSearchProviderDefinition(
                name="searxng",
                label="SearXNG",
                config_model=SearXNGConfig,
                factory=_create_searxng,
            ),
            WebSearchProviderDefinition(
                name="ollama",
                label="Ollama",
                config_model=OllamaConfig,
                factory=_create_ollama,
            ),
            WebSearchProviderDefinition(
                name="deepseek",
                label="DeepSeek",
                config_model=DeepSeekConfig,
                factory=_create_deepseek,
            ),
            WebSearchProviderDefinition(
                name="brave",
                label="Brave",
                config_model=BraveConfig,
                factory=_create_brave,
            ),
            WebSearchProviderDefinition(
                name="exa",
                label="Exa",
                config_model=ExaConfig,
                factory=_create_exa,
            ),
            WebSearchProviderDefinition(
                name="firecrawl",
                label="Firecrawl",
                config_model=FirecrawlConfig,
                factory=_create_firecrawl,
            ),
        )
    }
)


def get_web_search_provider_definition(name: str) -> WebSearchProviderDefinition:
    try:
        return WEB_SEARCH_PROVIDERS[name]
    except KeyError:
        raise ValueError(f"Unknown web search provider: {name}") from None


class WebSearchConfig(BaseModel):
    """Web search interception with one compatible config block per provider."""

    model_config = ConfigDict(extra="allow")

    enabled: bool = Field(False, description="Enable web search tool interception")
    provider: str = Field(
        DEFAULT_WEB_SEARCH_PROVIDER,
        description="Search provider to use",
    )

    @model_validator(mode="before")
    @classmethod
    def _validate_provider_blocks(cls, value: Any) -> Any:
        if not isinstance(value, Mapping):
            return value
        provider = value.get("provider", DEFAULT_WEB_SEARCH_PROVIDER)
        if not isinstance(provider, str):
            return value
        get_web_search_provider_definition(provider)
        allowed = {"enabled", "provider", *WEB_SEARCH_PROVIDERS}
        validated = {key: item for key, item in value.items() if key in allowed}
        for name, definition in WEB_SEARCH_PROVIDERS.items():
            block = validated.get(name)
            if block is not None and not isinstance(block, definition.config_model):
                validated[name] = definition.config_model.model_validate(block)
        return validated

    @property
    def provider_config(self) -> BaseModel | None:
        value = getattr(self, self.provider, None)
        return value if isinstance(value, BaseModel) else None

    @property
    def is_configured(self) -> bool:
        config = self.provider_config
        if not self.enabled or config is None:
            return False
        for name, field in type(config).model_fields.items():
            if not field.is_required():
                continue
            value = getattr(config, name, None)
            if value is None or (isinstance(value, str) and not value.strip()):
                return False
        return True


WebSearchFieldType = Literal["text", "password", "select", "number", "boolean"]
