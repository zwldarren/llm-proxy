"""Pipeline stage: resolve openresponses previous_response_id after overrides."""

from llm_proxy.core import reasoning_cache
from llm_proxy.core.processing.base import RequestContext
from llm_proxy.core.processing.stages.base import (
    PipelineStage,
    PipelineState,
    accepts_upstream_response_id,
)
from llm_proxy.core.request_facts import get_request_identity
from llm_proxy.models.content_blocks import TOOL_CALL_BLOCK_TYPES, ThinkingBlock
from llm_proxy.observability.logger import get_logger

logger = get_logger(__name__)


def _repair_encrypted_blocks(state: PipelineState) -> None:
    """Patch ThinkingBlocks from the ``call_id -> reasoning`` cache.

    Per assistant message carrying tool calls: fill an empty ThinkingBlock, or
    insert one (with cached reasoning) before the first tool call, so the chat
    request carries reasoning instead of the "tool call" placeholder. The
    Responses->Chat serializer can split one assistant turn's reasoning and
    ``function_call`` into separate messages.
    """
    # Requests without a conversation (image generation, embeddings).
    conversation = getattr(state.unified_request, "conversation", None)
    if conversation is None or not hasattr(conversation, "messages"):
        return
    tenant = getattr(state.unified_request, "tenant_id", None)
    state_req = getattr(state, "req", None)
    if not tenant and state_req is not None:
        tenant = get_request_identity(state_req).api_key_name
    if not tenant:
        return

    restored = 0
    inserted = 0
    for msg in conversation.messages:
        if msg.role != "assistant":
            continue
        tool_blocks = [b for b in msg.content if isinstance(b, TOOL_CALL_BLOCK_TYPES)]
        if not tool_blocks:
            continue

        # Existing ThinkingBlock with empty thinking.
        for i, block in enumerate(msg.content):
            if isinstance(block, ThinkingBlock) and not block.thinking:
                next_tool = next(
                    (b for b in msg.content[i + 1 :] if isinstance(b, TOOL_CALL_BLOCK_TYPES)),
                    None,
                )
                if next_tool:
                    reasoning = reasoning_cache.get(next_tool.id, tenant=tenant)
                    if reasoning:
                        block.thinking = reasoning
                        restored += 1
                        logger.debug(
                            "Repair: restored reasoning for call_id="
                            f"{next_tool.id} ({len(reasoning)} chars)"
                        )
                    else:
                        logger.debug(
                            "Repair: no cached reasoning for call_id="
                            f"{next_tool.id}, will use placeholder"
                        )

        # Tool calls but no reasoning yet.
        has_thinking = any(isinstance(b, ThinkingBlock) and b.thinking for b in msg.content)
        if not has_thinking:
            for tool in tool_blocks:
                reasoning = reasoning_cache.get(tool.id, tenant=tenant)
                if reasoning:
                    insert_idx = min(
                        idx
                        for idx, b in enumerate(msg.content)
                        if isinstance(b, TOOL_CALL_BLOCK_TYPES)
                    )
                    msg.content.insert(
                        insert_idx,
                        ThinkingBlock(thinking=reasoning),
                    )
                    inserted += 1
                    logger.debug(
                        "Repair: inserted reasoning ThinkingBlock for call_id="
                        f"{tool.id} ({len(reasoning)} chars)"
                    )
                    break
    if restored or inserted:
        logger.debug(f"Repair: {restored} restored, {inserted} inserted from cache")
    else:
        logger.debug("Repair: no reasoning restored/inserted from cache")


class PreviousResponseResolutionStage(PipelineStage):
    """Prepend stored previous response items and repair encrypted reasoning.

    Primary: ``previous_response_id`` -> ResponseStore -> prepend + repair.
    Fallback: the in-memory reasoning cache (populated by streaming and
    serialization) with ambiguity detection, so a rewind does not restore stale
    reasoning.
    """

    async def process(self, state: PipelineState, context: RequestContext) -> None:
        req = state.unified_request

        if not hasattr(req, "extra"):
            return

        # Primary: ``previous_response_id`` -> ResponseStore.
        prev_id = req.extra.get("previous_response_id")
        if prev_id and context.response_store is None:
            # No local storage is configured. Forwarding the id only makes sense
            # for an upstream that holds responses it minted (OpenAI, xAI, the
            # opencode Responses dialect); every other provider's chat builder would
            # silently strip it and the client would lose the prior context without
            # an error. Per the OpenResponses spec, fail the turn loudly with
            # previous_response_not_found.
            if accepts_upstream_response_id(state.adapter, req):
                logger.info(
                    f"previous_response_id '{prev_id}' not resolvable locally "
                    "(response storage disabled); forwarding to native Responses upstream"
                )
                return
            from llm_proxy.core.exceptions import NotFoundError

            raise NotFoundError(
                message=f"Previous response with id '{prev_id}' not found.",
                code="previous_response_not_found",
                status_code=400,
            )
        if prev_id and context.response_store is not None:
            identity = get_request_identity(state.req) if state.req is not None else None
            api_key_name = getattr(identity, "api_key_name", None) if identity else None
            tenant = getattr(req, "tenant_id", None) or api_key_name
            if not api_key_name:
                logger.warning("previous_response_id requires API key; skipping")
                return
            try:
                prev_response = await context.response_store.retrieve(api_key_name, prev_id)
            except Exception:
                logger.warning(f"Failed to retrieve {prev_id}", exc_info=True)
                return
            if prev_response is None:
                # The upstream may hold the referenced response server-side
                # (created outside this proxy, or stored upstream-only). Forward the
                # id instead of failing.
                if accepts_upstream_response_id(state.adapter, req):
                    logger.info(
                        f"previous_response_id '{prev_id}' not in local store; "
                        "forwarding to native Responses upstream"
                    )
                    return
                # Spec: when the referenced response is unavailable, the server MUST
                # fail with previous_response_not_found rather than silently continue
                # without the prior context. OpenAI returns HTTP 400 for this code.
                from llm_proxy.core.exceptions import NotFoundError

                raise NotFoundError(
                    message=f"Previous response with id '{prev_id}' not found.",
                    code="previous_response_not_found",
                    status_code=400,
                )
            from llm_proxy.protocols.openresponses import replay_stored_response

            # Replay the stored items into the conversation, splicing item_reference
            # targets that point into the stored turn.
            unresolved = req._unresolved_item_references
            replay_stored_response(prev_response, req.conversation, unresolved, req)
            # The raw protocol body still carries the proxy-local
            # previous_response_id and none of the materialized items, so disable
            # native request passthrough (read by BaseAdapter.allows_native_request).
            state.unified_request.previous_response_materialized = True
            # The stream side follows the adapter's own veto
            # (``native_streaming_veto``): an upstream whose rebuilt body is not in
            # the client's protocol cannot answer a protocol-native stream either.
            # The prior context is materialized now; drop the id so a native
            # Responses provider does not load it again and double-apply the turn.
            req.extra.pop("previous_response_id", None)
            # Cache the stored turn's reasoning, keyed by the call it preceded:
            # the cache module owns the pairing rules and reads both carriers.
            reasoning_cache.cache_reasoning_from_responses_output(
                prev_response.get("output"), prev_response.get("id", ""), tenant=tenant
            )
            _repair_encrypted_blocks(state)
            return

        # Fallback: in-memory cache only (populated by streaming/serialization).
        _repair_encrypted_blocks(state)
