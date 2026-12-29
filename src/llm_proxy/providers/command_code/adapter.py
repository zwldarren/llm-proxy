"""Command Code Provider API adapter.

One root (``https://api.commandcode.ai/provider/v1``) serves Chat Completions,
Responses, Anthropic Messages, System One and a public ``/models`` list whose
``supported_endpoints`` is the per-model dialect authority, narrowed by the client
protocol (see :mod:`.catalog`). Every chat request carries a conversation-scoped
``CommandCode-Session-Id`` resolved like OpenCode's session affinity;
``custom_headers`` can pin it. System One models (``typesafe/jev``) reject chat.
"""

from typing import Any

from llm_proxy.core.adapter import register_adapter
from llm_proxy.models import InternalRequest
from llm_proxy.observability.logger import get_logger
from llm_proxy.providers.command_code import catalog
from llm_proxy.providers.openai_compatible._native import NativePassthroughChatBase
from llm_proxy.providers.opencode.adapter import OpenCodeGatewayAdapter
from llm_proxy.providers.opencode.dialect import DEFAULT_DIALECT, Dialect
from llm_proxy.providers.opencode.session import resolve_upstream_session_id

logger = get_logger(__name__)

_SESSION_SEED_PREFIX = "command-code-session:"


@register_adapter("command-code")
class CommandCodeAdapter(OpenCodeGatewayAdapter):
    _DEFAULT_PROVIDER_NAME = "command-code"

    #: Branding for the admin provider catalog (GET /api/config/provider-types).
    DISPLAY_NAME_EN = "Command Code"
    DISPLAY_NAME_ZH = "Command Code"
    LOBE_ICON_ID = "commandcode"
    LOBE_ICON_VARIANT = "mono"
    SUPPORTS_QUOTA = True

    DEFAULT_BASE_URL = "https://api.commandcode.ai/provider/v1"

    #: Unused by the overridden catalog methods; keeps the inherited attribute sane.
    CATALOG_ENTRY = "command-code"

    #: The upstream's canonical session header spelling.
    SESSION_HEADER = "CommandCode-Session-Id"

    #: Command Code documents the System One question/answer shapes but no image
    #: channel or image feature on that endpoint, so bridged images are dropped.
    SYSTEMONE_IMAGE_CHANNEL = None
    SYSTEMONE_QUESTION_IMAGES_SHARED = False

    # A multi-provider router: client fingerprint headers describe the client's
    # original target, not the routed upstream; the session header is rebuilt.
    FORWARD_CLIENT_HEADERS = False

    def __init__(self, config: Any = None, **kwargs: Any) -> None:
        super().__init__(config, **kwargs)
        self._model_table: dict[str, frozenset[Dialect]] = {}

    @property
    def _catalog_url(self) -> str:
        """Disabled: models.dev has no Command Code entry; /models is the source."""
        return ""

    def _cached_model_table(self) -> dict[str, frozenset[Dialect]]:
        return self._model_table or catalog.peek(self._models_url())

    async def _resolve_dialect(self, request: InternalRequest) -> Dialect | None:
        table = self._model_table
        if not table:
            client = await self._get_client()
            table = await catalog.load_catalog(client, url=self._models_url())
            self._model_table = table
        dialect = catalog.dialect_for_model(table, request.model, request.protocol_name)
        if dialect is None:
            logger.debug(
                f"{self.provider_name}: no /models entry for '{request.model}'; "
                "the wire is unresolved"
            )
        return dialect

    def _dialect_for_request(self, request: InternalRequest | None) -> Dialect | None:
        if request is None:
            return None
        if request.provider_dialect:
            try:
                return Dialect(request.provider_dialect)
            except ValueError:
                logger.warning(
                    f"{self.provider_name}: ignoring unknown provider dialect "
                    f"'{request.provider_dialect}' on model '{request.model}'"
                )
                return None
        return catalog.dialect_for_model(
            self._cached_model_table(), request.model, request.protocol_name
        )

    def _fallback_dialects(self, origin: Dialect) -> tuple[Dialect, ...]:
        """Chat, Messages and Responses are the only wires this upstream serves."""
        preferred = (Dialect.CHAT, Dialect.ANTHROPIC, Dialect.RESPONSES)
        if origin is Dialect.CHAT:
            return preferred[1:]
        return tuple(dialect for dialect in preferred if dialect is not origin)

    def _bind_upstream_session(self, request: InternalRequest) -> None:
        if self._upstream_session_id is None:
            self._upstream_session_id = resolve_upstream_session_id(
                request,
                seed_prefix=_SESSION_SEED_PREFIX,
                preferred_header=self.SESSION_HEADER,
            )

    def _build_headers(
        self,
        auth_header: str | None = None,
        auth_prefix: str | None = None,
    ) -> dict[str, str]:
        dialect = self._active_dialect or DEFAULT_DIALECT
        headers = NativePassthroughChatBase._build_headers(self, auth_header, auth_prefix)
        custom_keys = {key.lower() for key in (self._custom_headers or {})}
        if dialect is Dialect.ANTHROPIC and "anthropic-version" not in {
            key.lower() for key in headers
        }:
            headers["anthropic-version"] = "2023-06-01"
        if self._upstream_session_id and self.SESSION_HEADER.lower() not in custom_keys:
            headers[self.SESSION_HEADER] = self._upstream_session_id
        return headers


__all__ = ["CommandCodeAdapter"]
