"""Gemini provider implementation using native HTTP calls."""

import base64
import math
import time
from collections import OrderedDict
from collections.abc import AsyncIterator
from threading import Lock
from typing import TYPE_CHECKING, Any, cast

import orjson

from llm_proxy.core.adapter import AdapterConfig, register_adapter
from llm_proxy.core.errors import get_error_type_for_status
from llm_proxy.core.exceptions import ProviderError, ValidationError
from llm_proxy.core.reasoning_admission import WireDialect
from llm_proxy.core.reasoning_credentials import GEMINI_ISSUER
from llm_proxy.core.request_type import RequestType
from llm_proxy.core.utils import as_http_url, parse_data_uri
from llm_proxy.http.client import AsyncSession
from llm_proxy.http.media import RequestDownloads
from llm_proxy.models import (
    CustomToolUseBlock,
    InternalEmbeddingRequest,
    InternalEmbeddingResponse,
    InternalRequest,
    InternalResponse,
    InternalSpeechRequest,
    InternalSpeechResponse,
    TextBlock,
    ToolUseBlock,
)
from llm_proxy.models.embedding import is_token_id_input
from llm_proxy.models.image import (
    ImageData,
    ImageSize,
    InternalImageEditRequest,
    InternalImageRequest,
    InternalImageResponse,
)
from llm_proxy.observability.logger import get_logger
from llm_proxy.providers.base import BaseHttpProvider
from llm_proxy.providers.capabilities import (
    AudioCapabilityMixin,
    ChatCapabilityMixin,
    DecisionsOverSystemOneMixin,
    EmbeddingCapabilityMixin,
    SystemOneCapabilityMixin,
)
from llm_proxy.providers.capabilities.image import (
    ImageStreamEventNormalizer,
    _image_format_from_mime,
)
from llm_proxy.providers.gemini.batch import GeminiBatchMixin
from llm_proxy.providers.gemini.media import inline_gemini_contents_media
from llm_proxy.serialization.gemini.model_family import (
    normalize_family_overrides,
    uses_thinking_level,
)
from llm_proxy.serialization.gemini.speech import (
    build_speech_config,
    parse_audio_mime,
    pcm_to_wav,
    resolve_voice,
    wav_header,
)
from llm_proxy.serialization.gemini_interactions.finish_reason import (
    FAILED_STATUSES,
    interaction_error_message,
)
from llm_proxy.serialization.providers import get_provider_serializer
from llm_proxy.streaming.sse_parse import strip_sse_data_prefix

if TYPE_CHECKING:
    from llm_proxy.models.provider import ProviderModelInfo

logger = get_logger(__name__)

# Legacy generateContent serializer (embeddings, models list, and the default chat
# dialect). The Interactions dialect is selected per instance by ``api_variant``.
_serializer = get_provider_serializer("gemini")

#: Provider metadata key selecting the upstream API dialect.
#: "generate_content" (default) | "interactions"
_API_VARIANT_EXTRA_KEY = "api_variant"

#: Path suffix appended to the base URL for the Interactions dialect. The docs
#: migration guide shows v1beta2/interactions while the API reference serves the
#: beta under v1beta/interactions; the configured base URL carries the version
#: segment, so only the resource path is appended here.
_INTERACTIONS_PATH = "/interactions"

#: Step keys that carry a typed Content item array (user turns and tool output).
_INTERACTIONS_CONTENT_KEYS = ("content", "result")

#: ``type`` values of a flat Content item array (image generation/edit input).
_INTERACTIONS_CONTENT_ITEM_TYPES = frozenset({"text", "image", "audio", "video", "document"})

#: Statuses on which batchEmbedContents falls back to individual embedContent calls.
_EMBED_BATCH_FALLBACK_STATUSES = (400, 401, 403, 404, 405)


def _is_flat_content_items(input_items: list[dict[str, Any]]) -> bool:
    """Whether *input_items* is a flat Content item array rather than Steps."""
    if not input_items:
        return False
    return all(
        isinstance(item, dict)
        and item.get("type") in _INTERACTIONS_CONTENT_ITEM_TYPES
        and not any(isinstance(item.get(key), list) for key in _INTERACTIONS_CONTENT_KEYS)
        for item in input_items
    )


def _interactions_item_lists(step: dict[str, Any]) -> list[list[dict[str, Any]]]:
    """The Content item arrays of one Interactions step, present ones only."""
    lists: list[list[dict[str, Any]]] = []
    for key in _INTERACTIONS_CONTENT_KEYS:
        items = step.get(key)
        if isinstance(items, list):
            lists.append([item for item in items if isinstance(item, dict)])
    return lists


def _inline_interactions_items(
    items: list[Any], url_to_data: dict[str, str | None]
) -> tuple[list[Any], bool]:
    """Replace downloaded ``uri`` items with inline ``data``, dropping failures.

    Returns the rewritten list and whether anything changed. A failed download
    drops that one item and lets the request through (ADR-0046); the URL is never
    forwarded to an upstream that cannot fetch it.
    """
    rewritten: list[Any] = []
    changed = False
    for item in items:
        uri = item.get("uri") if isinstance(item, dict) else None
        if not isinstance(uri, str) or uri not in url_to_data:
            rewritten.append(item)
            continue
        changed = True
        data_url = url_to_data[uri]
        if data_url is None:
            continue
        parsed = parse_data_uri(data_url)
        mime_type, data = parsed if parsed else (None, data_url)
        # Keep item fields (annotations, …); only the URI is replaced.
        new_item = {**item, "data": data, "mime_type": item.get("mime_type") or mime_type}
        new_item.pop("uri", None)
        rewritten.append(new_item)
    return rewritten, changed


# Gemini ImageConfig.aspectRatio supports a fixed set of ratios. OpenAI sizes
# like 1792x1024 (7:4) are not in it, so we map to the nearest supported one.
_SUPPORTED_ASPECT_RATIOS: frozendict[str, float] = frozendict(
    {
        "1:1": 1.0,
        "1:4": 0.25,
        "4:1": 4.0,
        "1:8": 0.125,
        "8:1": 8.0,
        "2:3": 2 / 3,
        "3:2": 1.5,
        "3:4": 0.75,
        "4:3": 4 / 3,
        "4:5": 0.8,
        "5:4": 1.25,
        "9:16": 9 / 16,
        "16:9": 16 / 9,
        "21:9": 21 / 9,
    }
)

#: Response image MIME type → the OpenAI Images ``output_format`` values.
_IMAGE_MIME_TO_OUTPUT_FORMAT: frozendict[str, str] = frozendict(
    {
        "image/png": "png",
        "image/jpeg": "jpeg",
        "image/jpg": "jpeg",
        "image/webp": "webp",
        "image/gif": "gif",
        "image/svg+xml": "svg",
    }
)


#: Guidance appended to Gemini's "User location is not supported" error. Google
#: geolocates API requests by source IP and the API is not available in every
#: country, so this usually means the proxy's egress IP resolved to an unsupported
#: region (or Google misclassified a datacenter IP). Operators fix the egress path,
#: not the request.
_LOCATION_BLOCK_HINT = (
    "Google geolocates API requests by their source IP, and the Gemini API is "
    "not available in every country. This usually means the proxy's egress IP "
    "resolved to an unsupported region (or Google misclassified a datacenter "
    "IP). Route this provider's outbound traffic through a supported region "
    "(e.g. set HTTPS_PROXY for the process or run the proxy on a server in a "
    "supported country), or check that the API key was created in a supported "
    "region."
)


# OpenAI image parameters that Gemini's generateContent has no equivalent for.
# They are ignored by the adapter; a warning is logged when a client sets them.
_UNSUPPORTED_IMAGE_PARAMS = (
    "quality",
    "style",
    "moderation",
    "output_format",
    "output_compression",
    "partial_images",
    "input_fidelity",
)


def _nearest_supported_aspect_ratio(width: int, height: int) -> str:
    """Return the closest Gemini-supported aspect ratio for a pixel size."""
    target = width / height
    return min(
        _SUPPORTED_ASPECT_RATIOS,
        key=lambda ratio: abs(_SUPPORTED_ASPECT_RATIOS[ratio] - target),
    )


def _is_evaluation_request(request: Any) -> bool:
    """Whether this request is an evaluation call, outside the chat dialect switch."""
    return getattr(request, "request_type", None) in ("systemone", "decisions")


@register_adapter("gemini")
class GeminiAdapter(
    GeminiBatchMixin,
    ChatCapabilityMixin,
    EmbeddingCapabilityMixin,
    AudioCapabilityMixin,
    DecisionsOverSystemOneMixin,
    SystemOneCapabilityMixin,
    BaseHttpProvider,
):
    """Gemini provider using direct HTTP calls."""

    _DEFAULT_PROVIDER_NAME = "gemini"

    #: Branding for the admin provider catalog (GET /api/config/provider-types).
    DISPLAY_NAME_EN = "Gemini"
    DISPLAY_NAME_ZH = "Gemini"
    LOBE_ICON_ID = "gemini"
    LOBE_ICON_VARIANT = "color"

    DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"

    #: Gemini Decision 1 serves its evaluation models on ``POST /decisions``, so that
    #: is the route the System One capability posts to and the one the bridged
    #: ``/v1/decisions`` direction reaches too. Gemini publishes one evaluation
    #: surface under the Decisions name with the System One question vocabulary; see
    #: :mod:`llm_proxy.serialization.gemini.evaluation`.
    SYSTEMONE_ENDPOINT = "/decisions"

    #: Gemini takes media as typed content blocks in ``input``: inline base64 with
    #: a ``mime_type``, or a ``uri`` for a hosted one. Its question instructions are
    #: text only, so an image a bridged question carries joins the shared evidence.
    SYSTEMONE_IMAGE_CHANNEL = "content_parts"

    _MAX_THOUGHT_SIGNATURE_CACHE = 1000

    def resolve_reasoning_wire(self, request: Any):
        """The family variant decides the signature rules (ADR-0010)."""
        if self._is_interactions_variant():
            return WireDialect.GEMINI_INTERACTIONS
        return WireDialect.GEMINI_GENERATE_CONTENT

    # Class-level cache: thought_signatures from Gemini responses keyed by tool_call_id.
    # Shared across adapter instances because get_adapter() creates a new instance per
    # request. Gemini requires thoughtSignature in functionCall parts when continuing a
    # conversation with tool calls; since clients may drop this non-standard field, it is
    # cached here and re-attached when building subsequent requests. OrderedDict gives
    # LRU eviction: on overflow only the oldest entry is removed.
    _thought_signature_cache: OrderedDict[str, str] = OrderedDict()
    # Built-in tool context: the ``toolCall`` / ``toolResponse`` parts Gemini 3 returns
    # beside a function call, keyed by that call's id. The OpenAI and Anthropic wires
    # have no field for them, so without this cache the client's next turn could never
    # return them (losing the grounding context, and possibly failing signature checks).
    _tool_context_cache: OrderedDict[str, list[dict[str, Any]]] = OrderedDict()
    # Gemini thoughtSignature issued on a text part, keyed by that exact text: the text
    # is the only handle the client sends back on the next turn.
    _text_signature_cache: OrderedDict[str, str] = OrderedDict()
    #: Longest text allowed as a text-signature cache key. Very long replies are rare,
    #: and these signatures are a documented *recommendation* (only the functionCall ones
    #: are validated), so the cache stays bounded in bytes.
    _MAX_TEXT_SIGNATURE_KEY_CHARS = 4096
    _thought_signature_cache_lock: Lock = Lock()

    def __init__(
        self,
        *,
        config: AdapterConfig | None = None,
        **kwargs: Any,
    ):
        # provider_name / base_url defaults handled by BaseHttpProvider.
        super().__init__(config=config, **kwargs)

        # Upstream API dialect switch (metadata.api_variant). Defaults to the legacy
        # generateContent dialect; "interactions" selects Google's GA Interactions API
        # (see docs/adr/0010-gemini-interactions-variant.md). The choice is per provider
        # instance, so operators can grayscale per provider and roll back instantly.
        self._api_variant = str(self._extra_config.get(_API_VARIANT_EXTRA_KEY, "generate_content"))
        # Family-version pins (metadata.model_family_overrides): exact model id → family
        # version, for ids the proxy cannot parse (Google aliases like
        # "gemini-flash-latest", aggregator nicknames). Invalid entries are
        # warn-and-dropped once, here, where the operator's config is read.
        self._model_family_overrides = normalize_family_overrides(
            self._extra_config.get("model_family_overrides")
        )
        # Acquired through the registry, never by direct import (CONTEXT.md): the
        # registry applies its post-create hook (_registered_provider_name).
        self._serializer = (
            get_provider_serializer("gemini-interactions")
            if self._api_variant == "interactions"
            else _serializer
        )

    @property
    def api_variant(self) -> str:
        return self._api_variant

    def _build_chat_context(self, request: Any) -> Any:
        """Build the context, carrying this provider's family-version pins."""
        context = super()._build_chat_context(request)
        context.model_family_overrides = self._model_family_overrides
        return context

    def _is_interactions_variant(self) -> bool:
        return self._api_variant == "interactions"

    def _finalize_body(
        self,
        body: dict[str, Any],
        request: Any,
        *,
        exempt_keys: set[str] | None = None,
        merge_extra: bool = True,
        request_type: RequestType | None = None,
    ) -> dict[str, Any]:
        """Enforce the Interactions extra whitelist on every body path.

        The chat serializer filters ``request.extra`` itself, but speech and image
        bodies go through the generic merge, and the Interactions API rejects unknown
        top-level fields. The serializer owns the policy (``filter_extra_for_body``);
        whitelisted keys are exempt from the unknown-fields policy, so "ignore" cannot
        strip them and "error" cannot reject them.

        Evaluation requests are the exception: the ``/decisions`` route is one resource
        regardless of chat dialect and carries none of the chat extras.
        """
        if not self._is_interactions_variant() or _is_evaluation_request(request):
            return super()._finalize_body(
                body,
                request,
                exempt_keys=exempt_keys,
                merge_extra=merge_extra,
                request_type=request_type,
            )

        extra = getattr(request, "extra", None) or {}
        filtered = self._serializer.filter_extra_for_body(extra)
        if merge_extra and filtered:
            body = self._merge_extra(body, filtered)
        exempt = (exempt_keys or set()) | set(filtered)
        override_keys = getattr(request, "_override_injected_keys", None)
        if override_keys:
            exempt = exempt | override_keys
        return self._apply_field_policy(body, extra, exempt_keys=exempt, request_type=request_type)

    def _build_headers(
        self,
        auth_header: str | None = None,
        auth_prefix: str | None = None,
    ) -> dict[str, str]:
        # Gemini uses x-goog-api-key header (not URL query param)
        return super()._build_headers(auth_header="x-goog-api-key", auth_prefix="")

    def _build_url(self, model: str, stream: bool = False) -> str:
        if self._is_interactions_variant():
            # Single endpoint for both stream and non-stream; streaming is
            # selected via the body's "stream": true flag.
            return f"{self._base_url}{_INTERACTIONS_PATH}"
        method = "streamGenerateContent" if stream else "generateContent"
        model_name = model.removeprefix("models/")
        suffix = "?alt=sse" if stream else ""
        return f"{self._base_url}/models/{model_name}:{method}{suffix}"

    async def _download_images_in_gemini_contents(
        self, contents: list[dict[str, Any]], client: AsyncSession
    ) -> list[dict[str, Any]]:
        """Download HTTP(S) image/audio URLs in contents and replace with base64 inline_data.

        Video URLs pass through as-is: Gemini fetches them server-side.
        """
        return await inline_gemini_contents_media(contents, client)

    async def _download_images_in_interactions_input(
        self, input_items: list[dict[str, Any]], client: AsyncSession
    ) -> list[dict[str, Any]]:
        """Download HTTP(S) image/audio URLs in an Interactions input array.

        Chat steps carry typed Content item arrays in ``content`` (user turns) and
        ``result`` (tool output); image generation and editing send a flat Content
        item array instead. Both shapes place URL media in ``{"type": ..., "uri": ...}``
        items, replaced here with inline ``data``. Video and document URIs pass
        through (server-side fetch).
        """
        flat = _is_flat_content_items(input_items)
        download_tasks: list[str] = []

        if flat:
            for item in input_items:
                if item.get("type") not in ("image", "audio"):
                    continue
                uri = as_http_url(item.get("uri"))
                if uri is not None:
                    download_tasks.append(uri)
        else:
            for step in input_items:
                for items in _interactions_item_lists(step):
                    for item in items:
                        if item.get("type") not in ("image", "audio"):
                            continue
                        uri = as_http_url(item.get("uri"))
                        if uri is not None:
                            download_tasks.append(uri)

        if not download_tasks:
            return input_items

        outcomes = await RequestDownloads().gather(client, download_tasks)
        url_to_data: dict[str, str | None] = {
            url: (outcome[0] if isinstance(outcome, tuple) else None)
            for url, outcome in outcomes.items()
        }

        if flat:
            rewritten, changed = _inline_interactions_items(input_items, url_to_data)
            return rewritten if changed else input_items

        new_input = []
        for step in input_items:
            step_keys = [
                key for key in _INTERACTIONS_CONTENT_KEYS if isinstance(step.get(key), list)
            ]
            if not step_keys:
                new_input.append(step)
                continue
            updates: dict[str, Any] = {}
            for key in step_keys:
                items, changed = _inline_interactions_items(step[key], url_to_data)
                if changed:
                    updates[key] = items
            new_input.append({**step, **updates} if updates else step)

        return new_input

    async def _prepare_input_images(self, body: dict[str, Any], client: AsyncSession) -> None:
        """Pre-download HTTP(S) image/audio URLs in the request body, in place.

        Dispatches on the active dialect: legacy walks
        ``contents[].parts[].file_data``, Interactions walks the Step-array ``input``
        content and tool-result item arrays.
        """
        if self._is_interactions_variant():
            body["input"] = await self._download_images_in_interactions_input(
                body.get("input", []), client
            )
        else:
            body["contents"] = await self._download_images_in_gemini_contents(
                body.get("contents", []), client
            )

    @staticmethod
    def _parse_data_url(data_url: str) -> tuple[str, str]:
        if not data_url.startswith("data:"):
            return "image/png", data_url

        try:
            header, data = data_url.split(",", 1)
            mime_part = header.split(":")[1].split(";")[0]
            return mime_part, data
        except ValueError, IndexError:
            return "image/png", data_url.split(",", 1)[-1] if "," in data_url else ""

    def _enrich_conversation_with_thought_signatures(self, conversation) -> None:
        """Re-attach the caches' per-turn facts to the conversation blocks.

        Three facts the client cannot echo on a protocol with no field for them are
        cached server-side and restored before the request is built:
        ``thought_signature`` on every tool-use block (required on every
        function_call step for Interactions stateless replay), ``gemini_tool_parts``
        (the built-in tools' parts, Gemini 3 tool context circulation), and the
        signature issued on a text part, keyed by that text.
        """
        with self._thought_signature_cache_lock:
            signature_cache = self._thought_signature_cache
            tool_context = self._tool_context_cache
            text_signatures = self._text_signature_cache
            if not (signature_cache or tool_context or text_signatures):
                return
            for msg in conversation.messages:
                for block in msg.content:
                    if isinstance(block, (ToolUseBlock, CustomToolUseBlock)):
                        if not block.extra.get("thought_signature") and (
                            signature := signature_cache.get(block.id)
                        ):
                            block.extra["thought_signature"] = signature
                            block.thought_signature_origin = GEMINI_ISSUER
                        if not block.extra.get("gemini_tool_parts") and (
                            parts := tool_context.get(block.id)
                        ):
                            block.extra["gemini_tool_parts"] = parts
                    elif (
                        isinstance(block, TextBlock)
                        and not block.signature
                        and (text_signature := text_signatures.get(block.text))
                    ):
                        block.signature = text_signature
                        block.signature_origin = GEMINI_ISSUER

    def _cache_thought_signatures(self, blocks: list[ToolUseBlock | CustomToolUseBlock]) -> None:
        """Cache thought_signatures from tool use blocks for follow-up requests.

        LRU eviction via OrderedDict: on overflow only the oldest entry is removed.
        """
        with self._thought_signature_cache_lock:
            cache = self._thought_signature_cache
            max_cache = self._MAX_THOUGHT_SIGNATURE_CACHE
            for block in blocks:
                if isinstance(block, (ToolUseBlock, CustomToolUseBlock)) and (
                    ts := block.extra.get("thought_signature")
                ):
                    self._remember_thought_signature(cache, max_cache, block.id, ts)
                # The built-in tools' own invocation log rides the same blocks.
                if isinstance(block, (ToolUseBlock, CustomToolUseBlock)) and (
                    parts := block.extra.get("gemini_tool_parts")
                ):
                    self._remember_tool_context(block.id, parts)

    def _cache_text_signatures(self, blocks: list[Any]) -> None:
        """Cache text-part thoughtSignatures keyed by the text they signed.

        A text-part signature has no id to key it on and the client only ever sends the
        text back, so the exact text is the handle the next turn is matched against.
        """
        with self._thought_signature_cache_lock:
            for block in blocks:
                if (
                    isinstance(block, TextBlock)
                    and block.signature
                    and block.signature_origin == GEMINI_ISSUER
                    and block.text
                    and len(block.text) <= self._MAX_TEXT_SIGNATURE_KEY_CHARS
                ):
                    cache = self._text_signature_cache
                    if block.text in cache:
                        cache.move_to_end(block.text)
                    elif len(cache) >= self._MAX_THOUGHT_SIGNATURE_CACHE:
                        cache.popitem(last=False)
                    cache[block.text] = block.signature

    def _cache_tool_context(self, tool_context: dict[str, list[dict[str, Any]]]) -> None:
        """Cache built-in tool ``toolCall``/``toolResponse`` parts per call id.

        The streaming converter collects them while the stream runs (it owns the part
        order); they are stored under the id the client receives as ``tool_call_id``.
        """
        if not tool_context:
            return
        with self._thought_signature_cache_lock:
            for tool_id, parts in tool_context.items():
                if tool_id and parts:
                    self._remember_tool_context(tool_id, parts)

    def _remember_tool_context(self, tool_id: str, parts: list[dict[str, Any]]) -> None:
        """Insert one (tool_call_id → built-in tool parts) pair under the lock."""
        cache = self._tool_context_cache
        if tool_id in cache:
            cache.move_to_end(tool_id)
        elif len(cache) >= self._MAX_THOUGHT_SIGNATURE_CACHE:
            cache.popitem(last=False)
        cache[tool_id] = parts

    @staticmethod
    def _remember_thought_signature(
        cache: OrderedDict[str, str], max_cache: int, tool_id: str, signature: str
    ) -> None:
        """Insert one (tool_call_id → signature) pair under the caller's lock."""
        if tool_id in cache:
            cache.move_to_end(tool_id)
        else:
            if len(cache) >= max_cache:
                cache.popitem(last=False)
        cache[tool_id] = signature

    def _parse_error_response(self, status_code: int, error_body: dict[str, Any]):
        error_data = error_body.get("error", {})
        if isinstance(error_data, dict):
            message = error_data.get("message", str(error_body))
            status = error_data.get("status", "")
            error_type = _map_gemini_error_status(status, status_code)
        else:
            message = str(error_data) if error_data else str(error_body)
            error_type = get_error_type_for_status(status_code)

        # Invalid API keys surface as HTTP 400 + INVALID_ARGUMENT ("API key not
        # valid."), which would otherwise be classified as invalid_request_error; it
        # is an authentication failure, so key rotation/alerting can react.
        if "api key not valid" in message.lower():
            error_type = "authentication_error"

        if "user location is not supported" in message.lower():
            message = f"{message} {_LOCATION_BLOCK_HINT}"

        return ProviderError(
            message=message,
            error_type=error_type,
            status_code=status_code,
            provider_name=self.provider_name,
            original_error=error_body,
        )

    def _build_chat_raw(self, request, context):
        self._enrich_conversation_with_thought_signatures(request.conversation)
        return self._serializer.build_provider_request(request, context)

    async def chat_completion(self, request: InternalRequest, **_kwargs: Any) -> InternalResponse:
        client = await self._get_client()

        url = self._build_url(request.model, stream=False)
        headers = self._build_headers()
        outbound = self._build_outbound_body(request, request_type="chat")
        if outbound.json_body is None:
            raise ValueError("_build_outbound_body returned no json_body for chat")
        await self._prepare_input_images(outbound.json_body, client)
        body = outbound.json_body

        async def _make_request():
            new_client = await self._get_client()
            response = await new_client.post(url, headers=headers, json=body)
            await self._check_response_status(response)
            return response.json()

        response = await self._with_retry(_make_request)
        result = self._parse_response(
            self._serializer, response, model=request.model, request=request
        )
        self._cache_thought_signatures([b for b in result.output if isinstance(b, ToolUseBlock)])
        self._cache_text_signatures(result.output)
        return result

    async def stream_chat_completion(
        self,
        request: InternalRequest,
        cancel_token=None,
        context: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[str | dict[str, Any]]:
        client = await self._get_client()

        url = self._build_url(request.model, stream=True)
        headers = self._build_headers()
        outbound = self._build_outbound_body(request, request_type="chat")
        if outbound.json_body is None:
            raise ValueError("_build_outbound_body returned no json_body for chat")
        await self._prepare_input_images(outbound.json_body, client)
        body = outbound.json_body
        if self._is_interactions_variant():
            # Interactions selects streaming via a body flag, not a URL suffix.
            body["stream"] = True
            # Tool arguments only stream as ``arguments_delta`` fragments when
            # the request opts in, on Gemini 3+ and only when function tools are
            # actually declared.
            has_function_tool = any(
                isinstance(tool, dict) and tool.get("type") == "function"
                for tool in (body.get("tools") or [])
            )
            if has_function_tool and uses_thinking_level(
                request.model, self._model_family_overrides
            ):
                generation_config = body.setdefault("generation_config", {})
                generation_config.setdefault("stream_function_call_arguments", True)
        stream_timeout = self._get_stream_timeout()

        async def _stream_generator():
            new_client = await self._get_client()
            converter = self._serializer.get_chunk_converter(
                model=request.model,
                request_id=request.request_id or "",
                issuer=self.credential_issuer,
            )

            try:
                async with self._streaming_post(
                    new_client,
                    url,
                    headers=headers,
                    json=body,
                    timeout=stream_timeout,
                ) as response:
                    await self._raise_for_stream_status(response)

                    async for line in cast(
                        AsyncIterator[bytes],
                        response.iter_lines(),
                    ):
                        if cancel_token and cancel_token.is_set():
                            break

                        if not line:
                            continue

                        line_str = strip_sse_data_prefix(line.decode("utf-8"))
                        if not line_str or line_str == "[DONE]":
                            continue

                        try:
                            data = orjson.loads(line_str)
                            openai_chunk = converter.convert_chunk(data)
                            if openai_chunk:
                                yield openai_chunk
                        except orjson.JSONDecodeError:
                            continue

                # The converter's segment engine assembles the canonical blocks
                # (ADR-0031); tool-call thought signatures ride the blocks' ``extra``.
                blocks = converter.get_accumulated_output()
                self._cache_thought_signatures(
                    [b for b in blocks if isinstance(b, (ToolUseBlock, CustomToolUseBlock))]
                )
                # Built-in tool context and text-part signatures have no block
                # field to ride on the wire, so they come from the converter's
                # own accumulators.
                self._cache_tool_context(converter.get_tool_context())
                self._cache_text_signatures(blocks)

                yield "[DONE]"

            except ProviderError:
                raise
            except Exception as e:
                error = await self._handle_http_error(e)
                raise error from e

        return self._with_retry_generator(_stream_generator, cancel_token=cancel_token)

    # Gemini TTS returns WAV on unary Interactions calls and raw PCM on
    # generateContent/streaming; we serve raw PCM ("pcm") or wrap PCM in a WAV
    # container ("wav"). Other formats cannot be produced faithfully.
    _SPEECH_PCM_CONTENT_TYPE = "audio/L16"
    _SPEECH_WAV_CONTENT_TYPE = "audio/wav"
    _SPEECH_FORMATS: frozenset[str] = frozenset({"wav", "pcm"})

    @staticmethod
    def _wants_pcm(format_name: str | None) -> bool:
        return (format_name or "").lower() == "pcm"

    def _validate_speech_format(self, response_format: str | None) -> None:
        requested = (response_format or "wav").lower()
        if requested not in self._SPEECH_FORMATS:
            raise ValidationError(
                message=(
                    f"Gemini TTS supports response_format 'wav' or 'pcm'; got '{response_format}'."
                ),
                code="invalid_request_error",
                status_code=400,
            )

    def _speech_url(
        self, request: InternalSpeechRequest | None = None, *, stream: bool | None = None
    ) -> str:
        if request is None or not request.model:
            raise ValueError("Gemini speech requests require a model")
        if stream is None:
            stream = bool(request.stream) or request.stream_format == "sse"
        return self._build_url(request.model, stream=stream)

    #: Gemini serves speech synthesis through ``generateContent`` (``speech`` above)
    #: but exposes no transcription or translation route in the shape this proxy
    #: calls; the mixin's default URL builders turn the gap into the client's 400.
    AUDIO_ENDPOINT_HINTS: frozendict[str, str] = frozendict(
        {
            "transcription": "Send the audio as an 'input_audio' content part to "
            "/v1/chat/completions, or ask for a transcription in the prompt.",
            "translation": "Ask for a translation in the prompt instead.",
        }
    )

    def speech_stream_media_type(self, request: InternalSpeechRequest) -> str | None:
        self._validate_speech_format(request.response_format)
        if self._wants_pcm(request.response_format):
            return self._SPEECH_PCM_CONTENT_TYPE
        return self._SPEECH_WAV_CONTENT_TYPE

    def _build_speech_raw(self, request: InternalSpeechRequest) -> dict[str, Any]:
        """Build a Gemini body for TTS, per the active API variant.

        Provider-consumed extension keys (``speech_config``, ``language_code``) are
        popped from ``request.extra`` so the dispatch's extra merge cannot leak them as
        invalid top-level Gemini fields.
        """
        self._validate_speech_format(request.response_format)
        extra_speech_config = request.extra.pop("speech_config", None)
        language_code = request.extra.pop("language_code", None)

        if self._is_interactions_variant():
            return self._build_interactions_speech_raw(
                request,
                extra_speech_config=extra_speech_config,
                language_code=language_code if isinstance(language_code, str) else None,
            )

        # Explicit SpeechConfig wins: params.gemini.speech_config first, then the
        # extra escape hatch; otherwise derive one from the requested voice.
        if request.params.gemini and request.params.gemini.speech_config:
            speech_config = request.params.gemini.speech_config
        elif isinstance(extra_speech_config, dict):
            speech_config = extra_speech_config
        else:
            speech_config = build_speech_config(
                request.voice,
                language_code=language_code if isinstance(language_code, str) else None,
            )

        # Gemini TTS is prompt-steerable: OpenAI's ``instructions`` map onto a
        # directorial prefix.
        text = request.input
        if request.instructions:
            text = f"{request.instructions}\n\n{text}"

        return {
            "contents": [{"parts": [{"text": text}]}],
            "generationConfig": {
                "responseModalities": ["AUDIO"],
                "speechConfig": speech_config,
            },
        }

    def _build_interactions_speech_raw(
        self,
        request: InternalSpeechRequest,
        *,
        extra_speech_config: Any,
        language_code: str | None,
    ) -> dict[str, Any]:
        """Build an Interactions body for TTS.

        The dialect takes ``response_format`` (audio) plus
        ``generation_config.speech_config`` as an ARRAY of ``{language, speaker,
        voice}`` objects. OpenAI's ``instructions`` ride the text as a
        ``speech_metadata`` annotation (the documented mechanism) instead of being
        prepended to the transcript, where the model would read them aloud.
        """
        text_item: dict[str, Any] = {"type": "text", "text": request.input}
        input_payload: list[dict[str, Any]]
        if request.instructions:
            text_item["annotations"] = [{"type": "speech_metadata", "style": request.instructions}]
            input_payload = [{"type": "user_input", "content": [text_item]}]
        else:
            input_payload = [text_item]

        speech_config: list[dict[str, Any]]
        if isinstance(extra_speech_config, list):
            # The escape hatch is already in the Interactions array shape.
            speech_config = [s for s in extra_speech_config if isinstance(s, dict)]
        else:
            voice = None
            if request.params.gemini and request.params.gemini.speech_config:
                # Legacy nested voiceConfig form -> Interactions array form.
                legacy = request.params.gemini.speech_config
                vc = legacy.get("voiceConfig", {}) if isinstance(legacy, dict) else {}
                pvc = vc.get("prebuiltVoiceConfig", {}) if isinstance(vc, dict) else {}
                voice = pvc.get("voiceName") if isinstance(pvc, dict) else None
            if not voice:
                voice = resolve_voice(request.voice)
            item: dict[str, Any] = {"voice": voice}
            if language_code:
                item["language"] = language_code
            speech_config = [item]

        streaming = bool(request.stream) or request.stream_format == "sse"
        mime_type = (
            "audio/l16" if (self._wants_pcm(request.response_format) or streaming) else "audio/wav"
        )
        return {
            "model": request.model,
            "input": input_payload,
            "response_format": {"type": "audio", "mime_type": mime_type},
            "generation_config": {"speech_config": speech_config},
            "store": False,
        }

    @staticmethod
    def _extract_speech_audio(
        payload: dict[str, Any],
    ) -> tuple[list[bytes], int | None, str | None]:
        """Extract (audio chunks, sample rate, source MIME) from a Gemini payload.

        Works for complete responses and streaming chunks of both dialects: legacy
        ``candidates[].content.parts[].inlineData`` and Interactions
        ``steps[].content[].audio`` items / ``step.delta`` audio events.
        """
        chunks: list[bytes] = []
        sample_rate: int | None = None
        source_mime: str | None = None

        # Interactions dialect: audio lives in model_output step content or
        # step.delta events (the adapter also feeds parsed events here).
        audio_payloads: list[tuple[Any, Any]] = []
        for step in payload.get("steps", []) or []:
            if not isinstance(step, dict):
                continue
            for item in step.get("content", []) or []:
                if isinstance(item, dict) and item.get("type") == "audio":
                    audio_payloads.append((item.get("data"), item.get("mime_type") or ""))
        delta = payload.get("delta")
        if isinstance(delta, dict) and delta.get("type") == "audio":
            audio_payloads.append((delta.get("data"), delta.get("mime_type") or ""))
        for data, mime_type in audio_payloads:
            base_mime, rate = parse_audio_mime(str(mime_type))
            sample_rate = rate
            if source_mime is None and mime_type:
                source_mime = base_mime
            if isinstance(data, str) and data:
                try:
                    chunks.append(base64.b64decode(data))
                except ValueError:
                    logger.warning("Skipping malformed base64 audio chunk from Gemini TTS")
        if chunks:
            return chunks, sample_rate, source_mime

        for candidate in payload.get("candidates", []):
            if not isinstance(candidate, dict):
                continue
            content = candidate.get("content", {})
            for part in content.get("parts", []):
                if not isinstance(part, dict):
                    continue
                inline = part.get("inlineData") or part.get("inline_data")
                if not isinstance(inline, dict):
                    continue
                mime_type = inline.get("mimeType") or inline.get("mime_type") or ""
                if not str(mime_type).startswith("audio/"):
                    continue
                base_mime, rate = parse_audio_mime(str(mime_type))
                sample_rate = rate
                if source_mime is None:
                    source_mime = base_mime
                data = inline.get("data")
                if isinstance(data, str) and data:
                    try:
                        chunks.append(base64.b64decode(data))
                    except ValueError:
                        # binascii.Error subclasses ValueError; skip malformed chunks rather than
                        # crashing the whole request.
                        logger.warning("Skipping malformed base64 audio chunk from Gemini TTS")
        return chunks, sample_rate, source_mime

    def _encode_speech_output(
        self,
        data: bytes,
        sample_rate: int,
        response_format: str | None,
        source_mime: str | None = None,
    ) -> tuple[bytes, str]:
        """Encode provider audio into the negotiated wire format: (content, type)."""
        self._validate_speech_format(response_format)
        if self._wants_pcm(response_format):
            if data[:4] == b"RIFF":
                raise ProviderError(
                    message=(
                        "Gemini TTS returned a WAV container for a raw PCM request; "
                        "refusing to label it audio/L16."
                    ),
                    error_type="api_error",
                    status_code=502,
                    provider_name=self.provider_name,
                )
            return data, self._SPEECH_PCM_CONTENT_TYPE
        if data[:4] == b"RIFF":
            return data, self._SPEECH_WAV_CONTENT_TYPE
        return pcm_to_wav(data, sample_rate=sample_rate), self._SPEECH_WAV_CONTENT_TYPE

    async def speech(
        self, request: InternalSpeechRequest, **_kwargs: Any
    ) -> InternalSpeechResponse:
        """Generate speech via Gemini's generateContent endpoint."""
        url = self._speech_url(request)
        headers = self._build_headers()
        outbound = self._build_outbound_body(request, request_type="speech")
        if outbound.json_body is None:
            raise ValueError("Expected json_body for speech request, got None")
        body = outbound.json_body

        async def _make_request():
            client = await self._get_client()
            response = await client.post(url, headers=headers, json=body)
            await self._check_response_status(response)
            return response.json()

        response = await self._with_retry(_make_request)

        chunks, sample_rate, source_mime = self._extract_speech_audio(response)
        if not chunks:
            raise ProviderError(
                message=(
                    "Gemini TTS returned no audio in the response. "
                    "Check that the model supports speech generation "
                    "(e.g. gemini-3.1-flash-tts-preview)."
                ),
                error_type="api_error",
                status_code=500,
                provider_name=self.provider_name,
                original_error=response,
            )

        content, content_type = self._encode_speech_output(
            b"".join(chunks), sample_rate or 24000, request.response_format, source_mime
        )
        return InternalSpeechResponse(
            content=content,
            content_type=content_type,
            request_id=request.request_id,
        )

    async def stream_speech(
        self, request: InternalSpeechRequest, **_kwargs: Any
    ) -> AsyncIterator[bytes]:
        """Stream speech via Gemini's streamGenerateContent endpoint.

        Gemini streams JSON SSE chunks with base64 PCM inlineData; these are decoded
        into a raw audio byte stream (WAV header first unless raw PCM was requested).
        """
        url = self._speech_url(request, stream=True)
        headers = self._build_headers()
        outbound = self._build_outbound_body(request, request_type="speech")
        if outbound.json_body is None:
            raise ValueError("Expected json_body for speech request, got None")
        body = outbound.json_body
        if self._is_interactions_variant():
            body["stream"] = True
        stream_timeout = self._get_stream_timeout()
        wants_pcm = self._wants_pcm(request.response_format)

        async def _generator():
            client = await self._get_client()
            header_sent = False
            already_wav = False
            try:
                async with self._streaming_post(
                    client, url, headers=headers, json=body, timeout=stream_timeout
                ) as response:
                    await self._raise_for_stream_status(response)
                    self._stash_stream_response_headers(response)

                    async for line in cast(AsyncIterator[bytes], response.iter_lines()):
                        if not line:
                            continue
                        line_str = strip_sse_data_prefix(line.decode("utf-8"))
                        if not line_str or line_str == "[DONE]":
                            continue
                        try:
                            data = orjson.loads(line_str)
                        except orjson.JSONDecodeError:
                            continue
                        chunks, sample_rate, _mime = self._extract_speech_audio(data)
                        if not chunks:
                            continue
                        if not header_sent:
                            header_sent = True
                            if not wants_pcm:
                                already_wav = chunks[0][:4] == b"RIFF"
                                if not already_wav:
                                    # Streaming WAV: header with unknown length, then
                                    # raw PCM frames.
                                    yield wav_header(None, sample_rate=sample_rate or 24000)
                        for chunk in chunks:
                            yield chunk
            except ProviderError:
                raise
            except Exception as e:
                error = await self._handle_http_error(e)
                raise error from e

        return self._with_retry_generator(_generator)

    async def _embed_single(
        self, model: str, url: str, headers: dict[str, str], body: dict[str, Any]
    ) -> dict[str, Any]:
        async def _make_request():
            client = await self._get_client()
            response = await client.post(url, headers=headers, json=body)
            await self._check_response_status(response)
            return response.json()

        return await self._with_retry(_make_request)

    async def _embed_batch(
        self,
        model: str,
        headers: dict[str, str],
        inputs: list[str],
        dimensions: int | None = None,
    ) -> dict[str, Any]:
        url = f"{self._base_url}/models/{model}:batchEmbedContents"
        batch_requests = []
        for text in inputs:
            req_item: dict[str, Any] = {
                "model": f"models/{model}",
                "content": {"parts": [{"text": text}]},
            }
            if dimensions is not None:
                req_item["embedContentConfig"] = {"outputDimensionality": dimensions}
            batch_requests.append(req_item)

        async def _make_request():
            client = await self._get_client()
            response = await client.post(url, headers=headers, json={"requests": batch_requests})
            await self._check_response_status(response)
            return response.json()

        return await self._with_retry(_make_request)

    async def embeddings(
        self, request: InternalEmbeddingRequest, **_kwargs: Any
    ) -> InternalEmbeddingResponse:
        serializer = _serializer

        if is_token_id_input(request.input):
            raise ValidationError(
                message=(
                    "Gemini embeddings accept text inputs only; token-id arrays cannot "
                    "be mapped onto Gemini's text content parts."
                ),
                code="invalid_request_error",
                status_code=400,
            )

        model = request.model.removeprefix("models/")
        headers = self._build_headers()

        if not isinstance(request.input, list):
            url = f"{self._base_url}/models/{model}:embedContent"
            body = serializer.build_provider_embedding_request(request)
            response = await self._embed_single(model, url, headers, body)
            parsed = serializer.parse_provider_embedding_response(response, model=request.model)
            return self._normalize_embedding_encoding(parsed, request.encoding_format)

        inputs = cast(list[str], request.input)
        if len(inputs) == 1:
            url = f"{self._base_url}/models/{model}:embedContent"
            single_request = InternalEmbeddingRequest(
                model=request.model, input=inputs[0], dimensions=request.dimensions
            )
            body = serializer.build_provider_embedding_request(single_request)
            response = await self._embed_single(model, url, headers, body)
            parsed = serializer.parse_provider_embedding_response(response, model=request.model)
            return self._normalize_embedding_encoding(parsed, request.encoding_format)

        # Multiple inputs: batchEmbedContents first, falling back to single calls.
        try:
            response = await self._embed_batch(model, headers, inputs, request.dimensions)
            parsed = serializer.parse_provider_embedding_response(response, model=request.model)
            return self._normalize_embedding_encoding(parsed, request.encoding_format)
        except ProviderError as e:
            if e.status_code not in _EMBED_BATCH_FALLBACK_STATUSES:
                raise
            logger.warning(
                f"batchEmbedContents failed (HTTP {e.status_code}), "
                f"falling back to individual embedContent calls: {e.message}",
            )

        from llm_proxy.models.embedding import EmbeddingData
        from llm_proxy.models.types import Usage

        url = f"{self._base_url}/models/{model}:embedContent"
        data_list: list[EmbeddingData] = []
        total_input = 0
        for idx, text in enumerate(inputs):
            single_request = InternalEmbeddingRequest(
                model=request.model, input=text, dimensions=request.dimensions
            )
            body = serializer.build_provider_embedding_request(single_request)
            response = await self._embed_single(model, url, headers, body)
            parsed = serializer.parse_provider_embedding_response(response, model=request.model)
            for d in parsed.data:
                data_list.append(EmbeddingData(embedding=d.embedding, index=idx))
            if parsed.usage is not None:
                total_input += parsed.usage.input_tokens

        usage = None
        if total_input:
            usage = Usage(input_tokens=total_input)

        response_obj = InternalEmbeddingResponse(model=request.model, data=data_list, usage=usage)
        return self._normalize_embedding_encoding(response_obj, request.encoding_format)

    @staticmethod
    def _parse_image_size_to_gemini(size: ImageSize | None) -> dict[str, Any] | None:
        """Convert ImageSize to Gemini aspect_ratio and image_size."""
        if size is None:
            return None
        w, h = size.width, size.height
        if w <= 0 or h <= 0:
            return None

        # Compute reduced aspect ratio; map ratios Gemini does not support
        # (e.g. 7:4 from 1792x1024) to the nearest supported one.
        gcd = math.gcd(w, h)
        aspect_ratio = f"{w // gcd}:{h // gcd}"
        if aspect_ratio not in _SUPPORTED_ASPECT_RATIOS:
            mapped = _nearest_supported_aspect_ratio(w, h)
            logger.warning(
                f"Gemini image generation does not support aspect ratio {aspect_ratio}; "
                f"using {mapped} instead"
            )
            aspect_ratio = mapped

        # Map max dimension onto the supported 512/1K/2K/4K shorthand.
        max_dim = max(w, h)
        if max_dim <= 512:
            image_size = "512"
        elif max_dim <= 1024:
            image_size = "1K"
        elif max_dim <= 2048:
            image_size = "2K"
        else:
            image_size = "4K"

        return {"aspect_ratio": aspect_ratio, "image_size": image_size}

    @staticmethod
    def _output_format_from_mime(mime_type: Any) -> str | None:
        """Map a response MIME type onto the OpenAI ``output_format`` values."""
        if not isinstance(mime_type, str):
            return None
        return _IMAGE_MIME_TO_OUTPUT_FORMAT.get(mime_type.split(";", 1)[0].strip().lower())

    @staticmethod
    def _warn_unsupported_image_params(request: Any, *, edit: bool) -> None:
        """Log a warning for OpenAI image parameters Gemini cannot honor."""
        unsupported = [
            field
            for field in _UNSUPPORTED_IMAGE_PARAMS
            if getattr(request, field, None) is not None
        ]
        if unsupported:
            logger.warning(
                f"Gemini image {'editing' if edit else 'generation'} does not support "
                f"parameter(s): {', '.join(unsupported)}; they will be ignored"
            )

    @staticmethod
    def _warn_unsupported_image_count(request: Any, *, edit: bool) -> None:
        """Log a warning when a client requests more than one image."""
        n = getattr(request, "n", 1) or 1
        if n > 1:
            logger.warning(
                f"Gemini image {'editing' if edit else 'generation'} does not support "
                f"n>1 (requested n={n}); generating a single image"
            )

    def _build_gemini_image_request(
        self,
        prompt: str,
        model: str,
        size: ImageSize | None = None,
        background: str | None = None,
    ) -> dict[str, Any]:
        """Build a Gemini body for image generation, per the active variant.

        Does NOT merge request.extra; the dispatch's _finalize_body does that.
        ``background`` becomes generateContent's ``imageConfig.background`` and the
        Interactions dialect's ``response_format.background``.
        """
        gemini_size = self._parse_image_size_to_gemini(size)

        if self._is_interactions_variant():
            response_format: dict[str, Any] = {"type": "image"}
            if gemini_size is not None:
                response_format["aspect_ratio"] = gemini_size["aspect_ratio"]
                response_format["image_size"] = gemini_size["image_size"]
            if background is not None:
                response_format["background"] = background.lower()
            return {
                "model": model,
                "input": [{"type": "text", "text": prompt}],
                "response_format": response_format,
                "store": False,
            }

        # Image models are documented with TEXT + IMAGE; the text part carries
        # the model's commentary, which IMAGE-only requests drop (and which the
        # OpenAI Images response surfaces as ``revised_prompt``).
        generation_config: dict[str, Any] = {
            "responseModalities": ["TEXT", "IMAGE"],
        }
        image_config: dict[str, Any] = {}
        if gemini_size is not None:
            image_config["aspectRatio"] = gemini_size["aspect_ratio"]
            image_config["imageSize"] = gemini_size["image_size"]
        if background is not None:
            image_config["background"] = background.upper()
        if image_config:
            generation_config["imageConfig"] = image_config

        return {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": generation_config,
        }

    def _build_image_raw(self, request: Any) -> dict[str, Any]:
        """Build the Gemini image body; the dispatch's _finalize_body merges extra and
        applies the field policy."""
        self._warn_unsupported_image_params(request, edit=False)
        self._warn_unsupported_image_count(request, edit=False)
        return self._build_gemini_image_request(
            prompt=request.prompt,
            model=request.model,
            size=request.size,
            background=request.background,
        )

    async def _gemini_image_response_to_internal(
        self,
        response: dict[str, Any],
        model: str,
        background: str | None = None,
    ) -> InternalImageResponse:
        """Parse a Gemini response into InternalImageResponse (both dialects).

        ``background`` echoes the request; ``output_format`` is the returned MIME type,
        which may differ from the requested format.
        """
        images: list[ImageData] = []
        revised_prompt: str | None = None
        output_format: str | None = None
        usage = None

        if self._is_interactions_variant():
            # Interactions: images/text live in model_output step content.
            for step in response.get("steps", []) or []:
                if not isinstance(step, dict) or step.get("type") != "model_output":
                    continue
                for item in step.get("content", []) or []:
                    if not isinstance(item, dict):
                        continue
                    item_type = item.get("type")
                    if item_type == "image" and item.get("data"):
                        images.append(ImageData(b64_json=item["data"]))
                        output_format = output_format or self._output_format_from_mime(
                            item.get("mime_type")
                        )
                    elif item_type == "text" and item.get("text") and revised_prompt is None:
                        revised_prompt = item["text"]
            usage = self._parse_image_usage(response)
        else:
            candidates = response.get("candidates", [])
            if candidates:
                candidate = candidates[0]
                content = candidate.get("content", {})
                parts = content.get("parts", [])

                for part in parts:
                    inline_data = part.get("inlineData")
                    if isinstance(inline_data, dict) and isinstance(inline_data.get("data"), str):
                        images.append(ImageData(b64_json=inline_data["data"]))
                        output_format = output_format or self._output_format_from_mime(
                            inline_data.get("mimeType")
                        )
                    elif (
                        isinstance(part.get("text"), str)
                        and part["text"]
                        and revised_prompt is None
                    ):
                        revised_prompt = part["text"]

            usage = self._parse_image_usage(response)

        if not images:
            raise ProviderError(
                message=(
                    "Gemini image generation returned no images in the response. "
                    "Check that the model supports image generation."
                ),
                error_type="api_error",
                status_code=500,
                provider_name=self.provider_name,
                original_error=response,
            )

        if revised_prompt and images:
            images[0].revised_prompt = revised_prompt

        return InternalImageResponse(
            created=int(time.time()),
            data=images,
            model=model,
            background=background,
            output_format=output_format,
            usage=usage,
        )

    def _parse_image_usage(self, response: dict[str, Any]) -> Any:
        """Build the canonical Usage record from an image response.

        Dispatches on the active dialect: the Interactions vocabulary
        (``total_input_tokens`` / ``total_output_tokens``) or legacy ``usageMetadata``.
        Returns None when the response carries no usage.
        """
        from llm_proxy.models.types import Usage
        from llm_proxy.serialization.usage import parse_usage as parse_wire_usage

        if self._is_interactions_variant():
            raw_usage = response.get("usage")
            if not isinstance(raw_usage, dict):
                return None
            from llm_proxy.serialization.gemini_interactions.usage import (
                interactions_billable_token_counts,
            )

            input_tokens, output_tokens = interactions_billable_token_counts(
                raw_usage, has_search_grounding=False
            )
            return Usage(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=raw_usage.get("total_tokens"),
            )

        if "usageMetadata" not in response:
            return None
        # One parse for the gemini dialect (ADR-0025): the same mapping the chat body
        # parser applies, so an image response bills tool-use prompt tokens, thoughts
        # and cached content exactly like a text one.
        return parse_wire_usage("gemini", response)

    async def image_generation(
        self,
        request: InternalImageRequest,
        **kwargs: Any,
    ) -> InternalImageResponse:
        """Generate images using Gemini's generateContent endpoint."""
        url = self._build_url(request.model, stream=False)
        headers = self._build_headers()

        outbound = self._build_outbound_body(request, request_type="image_generation")
        if outbound.json_body is None:
            raise ValueError("_build_outbound_body returned no json_body for image_generation")
        body = outbound.json_body

        async def _make_request():
            client = await self._get_client()
            response = await client.post(url, headers=headers, json=body)
            await self._check_response_status(response)
            return response.json()

        response = await self._with_retry(_make_request)
        return await self._gemini_image_response_to_internal(
            response, model=request.model, background=request.background
        )

    async def stream_image_generation(
        self,
        request: InternalImageRequest,
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        """Stream image generation using Gemini's stream endpoint.

        The legacy dialect streams ``streamGenerateContent`` chunks; the Interactions
        dialect streams typed SSE events on ``/interactions``. Both are normalized to
        the OpenAI Images event shape.
        """
        url = self._build_url(request.model, stream=True)
        headers = self._build_headers()

        outbound = self._build_outbound_body(request, request_type="image_generation")
        if outbound.json_body is None:
            raise ValueError("_build_outbound_body returned no json_body for image_generation")
        body = outbound.json_body
        if self._is_interactions_variant():
            body["stream"] = True

        stream_timeout = self._get_stream_timeout()
        size = request.size
        size_value = f"{size.width}x{size.height}" if size is not None else None
        if size_value is None and request.size_auto:
            size_value = "auto"

        async def _generator():
            normalizer = ImageStreamEventNormalizer(
                event_prefix="image_generation",
                created_at=int(time.time()),
                background=request.background,
                output_format=request.output_format,
                quality=request.quality,
                size=size_value,
            )
            client = await self._get_client()
            try:
                async with self._streaming_post(
                    client, url, headers=headers, json=body, timeout=stream_timeout
                ) as response:
                    await self._raise_for_stream_status(response)

                    async for line in cast(AsyncIterator[bytes], response.iter_lines()):
                        if not line:
                            continue

                        line_str = strip_sse_data_prefix(line.decode("utf-8"))
                        if not line_str or line_str == "[DONE]":
                            continue

                        try:
                            data = orjson.loads(line_str)
                            if self._is_interactions_variant():
                                normalized = self._interactions_image_stream_events(
                                    data,
                                    normalizer=normalizer,
                                )
                            else:
                                normalized = normalizer.process_chunk(f"data: {line_str}\n\n")
                            for event in normalized:
                                event_type = event["type"]
                                yield (
                                    f"event: {event_type}\n"
                                    f"data: {orjson.dumps(event).decode('utf-8')}\n\n"
                                )
                        except orjson.JSONDecodeError:
                            continue

                final_event = normalizer.finalize()
                if final_event is not None:
                    event_type = final_event["type"]
                    yield (
                        f"event: {event_type}\n"
                        f"data: {orjson.dumps(final_event).decode('utf-8')}\n\n"
                    )
                yield "data: [DONE]\n\n"

            except ProviderError:
                raise
            except Exception as e:
                error = await self._handle_http_error(e)
                raise error from e

        return self._with_retry_generator(_generator)

    @staticmethod
    def _raise_interaction_stream_error(data: dict[str, Any], interaction: dict[str, Any]) -> None:
        status = interaction.get("status") or data.get("status")
        if status not in FAILED_STATUSES:
            return
        message = interaction_error_message(interaction) or interaction_error_message(data)
        raise ProviderError(
            message=message or f"Gemini interaction ended with status={status!r}",
            error_type="api_error",
            status_code=502,
            provider_name="gemini-interactions",
            original_error=data,
        )

    def _interactions_image_stream_events(
        self,
        data: dict[str, Any],
        *,
        normalizer: ImageStreamEventNormalizer,
    ) -> list[dict[str, Any]]:
        """Normalize Interactions SSE events into OpenAI Images event dicts."""
        event_type = data.get("type") or data.get("event_type")

        if event_type == "error":
            error = data.get("error") or {}
            message = (
                error.get("message")
                if isinstance(error, dict)
                else str(error)
                if error is not None
                else None
            )
            raise ProviderError(
                message=message or "Gemini interaction image stream error",
                error_type="api_error",
                status_code=502,
                provider_name="gemini-interactions",
                original_error=data,
            )

        if event_type in ("interaction.in_progress", "interaction.status_update"):
            interaction = data.get("interaction")
            interaction_payload = interaction if isinstance(interaction, dict) else {}
            self._raise_interaction_stream_error(data, interaction_payload)
            return []

        if event_type == "step.delta":
            delta = data.get("delta")
            if isinstance(delta, dict) and delta.get("type") == "image" and delta.get("data"):
                return [
                    normalizer.add_image(
                        delta["data"],
                        output_format=_image_format_from_mime(delta.get("mime_type")),
                    )
                ]
            return []

        if event_type == "interaction.completed":
            interaction = data.get("interaction") or {}
            interaction_payload = interaction if isinstance(interaction, dict) else {}
            self._raise_interaction_stream_error(data, interaction_payload)
            usage = interaction_payload.get("usage")
            usage_body: dict[str, Any] | None = None
            if isinstance(usage, dict):
                from llm_proxy.serialization.gemini_interactions.usage import (
                    interactions_billable_token_counts,
                    interactions_input_tokens_by_modality,
                    interactions_web_search_requests,
                )

                has_search = interactions_web_search_requests(usage) > 0
                input_tokens, output_tokens = interactions_billable_token_counts(
                    usage, has_search_grounding=has_search
                )
                total = usage.get("total_tokens")
                by_modality = interactions_input_tokens_by_modality(usage)
                usage_body = {
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "total_tokens": total if total is not None else input_tokens + output_tokens,
                    "input_tokens_details": {
                        "text_tokens": by_modality.get("text", input_tokens),
                        "image_tokens": by_modality.get("image", 0),
                    },
                }
            completed = normalizer.complete(usage_body)
            return [completed] if completed is not None else []

        return []

    def _build_image_edit_raw(self, request: Any) -> tuple[dict[str, Any], dict[str, Any]]:
        """Build the Gemini image edit body; the dispatch routes image_edit through
        the chokepoint, and downloads happen in image_edit() afterwards."""
        self._warn_unsupported_image_params(request, edit=True)
        self._warn_unsupported_image_count(request, edit=True)

        if self._is_interactions_variant():
            return self._build_interactions_image_edit_raw(request), {}

        # Tag the mask; the base needs a tag only when several images make it
        # ambiguous.
        mask_present = request.mask is not None
        parts: list[dict[str, Any]] = [{"text": request.prompt}]
        base_parts: list[dict[str, Any]] = []

        for img_ref in request.images:
            part = self._image_ref_to_part(img_ref)
            if part is not None:
                base_parts.append(part)
        if mask_present and len(base_parts) > 1:
            base_parts[0]["image_metadata"] = {"reference_type": "BASE_IMAGE"}
        parts.extend(base_parts)

        if request.mask:
            mask_part = self._image_ref_to_part(request.mask)
            if mask_part is not None:
                mask_part["image_metadata"] = {"reference_type": "MASK"}
                parts.append(mask_part)

        generation_config: dict[str, Any] = {"responseModalities": ["TEXT", "IMAGE"]}
        if request.background is not None:
            generation_config["imageConfig"] = {"background": request.background.upper()}

        body: dict[str, Any] = {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": generation_config,
        }

        return body, {}

    def _image_ref_to_part(self, img_ref: Any) -> dict[str, Any] | None:
        """Convert an image reference to a generateContent Part, or None if empty."""
        if img_ref.file is not None:
            return {
                "inline_data": {
                    "mime_type": img_ref.content_type or "image/png",
                    "data": base64.b64encode(bytes(img_ref.file)).decode("ascii"),
                }
            }
        if img_ref.file_id:
            return {"file_data": {"file_uri": img_ref.file_id, "mime_type": "image/png"}}
        if img_ref.image_url:
            if img_ref.image_url.startswith("data:"):
                mime_type, data = self._parse_data_url(img_ref.image_url)
                return {"inline_data": {"mime_type": mime_type, "data": data}}
            return {
                "file_data": {
                    "file_uri": img_ref.image_url,
                    "mime_type": "image/png",
                }
            }
        return None

    @staticmethod
    def _image_ref_to_input_item(img_ref: Any, mime_type: str = "image/png") -> dict[str, Any]:
        """Convert an image reference to an Interactions Content item."""
        if img_ref.file is not None:
            return {
                "type": "image",
                "data": base64.b64encode(bytes(img_ref.file)).decode("ascii"),
                "mime_type": img_ref.content_type or mime_type,
            }
        if img_ref.file_id:
            return {"type": "image", "uri": img_ref.file_id, "mime_type": mime_type}
        if img_ref.image_url:
            if img_ref.image_url.startswith("data:"):
                mime, data = GeminiAdapter._parse_data_url(img_ref.image_url)
                return {"type": "image", "data": data, "mime_type": mime}
            return {"type": "image", "uri": img_ref.image_url, "mime_type": mime_type}
        return {"type": "image", "uri": "", "mime_type": mime_type}

    def _build_interactions_image_edit_raw(self, request: Any) -> dict[str, Any]:
        """Build an Interactions image-edit body (input items + image format)."""
        input_items: list[dict[str, Any]] = [{"type": "text", "text": request.prompt}]
        base_items: list[dict[str, Any]] = []
        for img_ref in request.images:
            base_items.append(self._image_ref_to_input_item(img_ref))
        if request.mask is not None and len(base_items) > 1:
            base_items[0]["annotations"] = [
                {"type": "image_metadata", "reference_type": "base_image"}
            ]
        input_items.extend(base_items)
        if request.mask:
            mask_item = self._image_ref_to_input_item(request.mask)
            mask_item["annotations"] = [{"type": "image_metadata", "reference_type": "mask"}]
            input_items.append(mask_item)

        response_format: dict[str, Any] = {"type": "image"}
        if request.background is not None:
            response_format["background"] = request.background.lower()
        return {
            "model": request.model,
            "input": input_items,
            "response_format": response_format,
            "store": False,
        }

    async def image_edit(
        self,
        request: InternalImageEditRequest,
        **kwargs: Any,
    ) -> InternalImageResponse:
        """Edit images using Gemini's generateContent endpoint."""
        client = await self._get_client()
        url = self._build_url(request.model, stream=False)
        headers = self._build_headers()

        outbound = self._build_outbound_body(request, request_type="image_edit")
        if outbound.json_body is None:
            raise ValueError("_build_outbound_body returned no json_body for image_edit")
        body = outbound.json_body
        await self._prepare_input_images(body, client)

        async def _make_request():
            new_client = await self._get_client()
            response = await new_client.post(url, headers=headers, json=body)
            await self._check_response_status(response)
            return response.json()

        response = await self._with_retry(_make_request)
        return await self._gemini_image_response_to_internal(
            response, model=request.model, background=request.background
        )

    async def stream_image_edit(
        self,
        request: InternalImageEditRequest,
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        """Gemini does not support streaming image edits.

        Raising ProviderError instead of NotImplementedError keeps the failure a 400
        invalid_request_error rather than a 500.
        """
        raise ProviderError(
            message=(
                f"{self.provider_name} does not support streaming image editing; "
                "retry with stream=false"
            ),
            error_type="invalid_request_error",
            status_code=400,
            provider_name=self.provider_name,
        )

    # ListModels returns at most 50 models per page by default (max 1000);
    # fetch a full page per request so large catalogs are not truncated.
    _models_data_key = "models"
    _models_page_size = 1000

    def _models_url(self) -> str:
        return f"{self._base_url}/models"

    def _models_headers(self) -> dict[str, str]:
        return self._build_headers()

    def _parse_model(self, raw: dict[str, Any]) -> ProviderModelInfo:
        from llm_proxy.models.provider import ProviderModelInfo

        model_id = raw.get("name", "").removeprefix("models/")
        return ProviderModelInfo(
            id=model_id,
            name=raw.get("displayName", model_id),
            description=raw.get("description"),
            owned_by=None,
        )


def _map_gemini_error_status(status: str, _http_code: int) -> str:
    mapping = {
        "UNAUTHENTICATED": "authentication_error",
        "PERMISSION_DENIED": "permission_error",
        "RESOURCE_EXHAUSTED": "rate_limit_error",
        "INVALID_ARGUMENT": "invalid_request_error",
        "NOT_FOUND": "not_found_error",
    }
    return mapping.get(status, "api_error")


__all__ = ["GeminiAdapter"]
