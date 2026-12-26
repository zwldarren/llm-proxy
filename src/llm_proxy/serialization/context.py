from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from llm_proxy.config.types.server import UnknownFieldsPolicy, UnsupportedBlockPolicy
from llm_proxy.core.role_preferences import RoleName, resolve_role_override
from llm_proxy.models import InternalRequest

if TYPE_CHECKING:
    from llm_proxy.models import ContentBlock

# Policy vocabulary is owned by the config layer (``llm_proxy.config.types.server``);
# importing it never drags in this package's provider discovery.

TargetEndpoint = Literal["chat_completions", "responses"]


@dataclass
class BuildContext:
    """Parameters for building provider requests and parsing provider responses.

    Capability fields ride the build path: ``compatible_protocols`` is the
    WIRE_REUSE tier vocabulary read by ``llm_proxy.core.conversion.plan_conversion``;
    ``response_passthrough`` is the provider-metadata kill switch (False forces
    full response parsing); ``reasoning_object`` makes the OpenAI request builder
    emit the unified ``reasoning`` object instead of a bare ``reasoning_effort``;
    ``namespace_map`` lets provider serializers flatten history tool-call names
    to match the flattened tool definitions sent upstream;
    ``model_family_overrides`` pins Gemini family versions (ADR-0039).
    """

    stream: bool = False
    model: str | None = None
    request_id: str | None = None
    unknown_fields_policy: UnknownFieldsPolicy = "passthrough"
    unsupported_block_policy: UnsupportedBlockPolicy = "drop"
    base_url: str | None = None
    provider_name: str = "openai"
    #: Registered adapter/serializer type (e.g. ``openrouter``), distinct from
    #: ``provider_name`` (the operator-chosen label, possibly arbitrary). Wire
    #: decisions key on this; defaults to empty so callers that only set
    #: ``provider_name`` fall back to it.
    provider_type: str = ""
    target_endpoint: TargetEndpoint = "chat_completions"
    supported_content_blocks: frozenset[type[ContentBlock]] = field(default_factory=frozenset)
    compatible_protocols: frozenset[str] = frozenset()
    response_passthrough: bool = True
    reasoning_object: bool = False
    namespace_map: dict[str, list[str]] | None = None
    tenant_id: str | None = None
    model_family_overrides: dict[str, str] = field(default_factory=dict)
    #: Role to emit for system-level messages (``system`` or ``developer``),
    #: from a role-rejection retry or the learned per-target preference.
    role_override: RoleName | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_request(cls, request: InternalRequest, **kwargs: Any) -> BuildContext:
        base_url = kwargs.pop("base_url", None)
        unknown_fields_policy = kwargs.pop("unknown_fields_policy", "passthrough")
        unsupported_block_policy = kwargs.pop("unsupported_block_policy", "drop")
        provider_name = kwargs.pop("provider_name", "openai")
        provider_type = kwargs.pop("provider_type", "")
        target_endpoint = kwargs.pop("target_endpoint", "chat_completions")
        supported_content_blocks = kwargs.pop("supported_content_blocks", frozenset())
        compatible_protocols = kwargs.pop("compatible_protocols", frozenset())
        response_passthrough = kwargs.pop("response_passthrough", True)
        reasoning_object = kwargs.pop("reasoning_object", False)
        model_family_overrides = kwargs.pop("model_family_overrides", None)
        role_override = resolve_role_override(
            request,
            provider_type or provider_name,
            base_url,
        )
        return cls(
            stream=request.stream,
            model=request.model,
            request_id=request.metadata.request_id,
            unknown_fields_policy=unknown_fields_policy,
            unsupported_block_policy=unsupported_block_policy,
            base_url=base_url,
            provider_name=provider_name,
            provider_type=provider_type,
            target_endpoint=target_endpoint,
            supported_content_blocks=supported_content_blocks,
            compatible_protocols=compatible_protocols,
            response_passthrough=response_passthrough,
            reasoning_object=reasoning_object,
            namespace_map=request._namespace_map,
            tenant_id=request.tenant_id,
            model_family_overrides=dict(model_family_overrides or {}),
            role_override=role_override,
            extra=kwargs,
        )
