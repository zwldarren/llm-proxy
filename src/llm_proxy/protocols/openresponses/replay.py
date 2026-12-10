"""Replay stored Responses items back into the unified conversation.

The inverse of materialize (``conversation_to_input_items``). Used for
``previous_response_id`` continuations and for ``item_reference`` entries that
point at items stored with the previous response.
"""

from types import SimpleNamespace
from typing import Any

from llm_proxy.models import ConversationContext, Message, SystemMessage
from llm_proxy.observability.logger import get_logger
from llm_proxy.protocols.openresponses.serializer import (
    DiscoveredToolsCollector,
    _dispatch_input_item,
    _flush_pending_turn,
)

logger = get_logger(__name__)


def replay_stored_response(
    stored: dict[str, Any],
    conversation: ConversationContext,
    unresolved_refs: list[tuple[int, str]] | None = None,
    request: Any | None = None,
) -> int:
    """Prepend a stored response's items to the conversation; returns how many.

    Both item lists go through the request-parse dispatch, so every item type round-trips as
    it would in a request body, rehydrated compaction blobs and the assistant ``phase``
    included. ``unresolved_refs`` are spliced in at their recorded positions; ``request``
    receives the tools that ``tool_search_output`` items discovered in the stored turn."""
    prev_messages: list[Message] = []
    prev_system: list[SystemMessage] = []

    # A live turn's ``instructions`` replaces the stored turn's rather than
    # stacking, so inherit the stored value only when the live turn has none; skip
    # an identical message, since duplicates break prompt-cache prefix matching.
    client_supplied_instructions = bool(
        request is not None
        and isinstance(getattr(request, "_raw_protocol_data", None), dict)
        and request._raw_protocol_data.get("instructions")
    )
    prev_instructions = stored.get("instructions")
    if prev_instructions and not client_supplied_instructions:
        existing_texts = {m.text_content for m in conversation.system_messages}
        if prev_instructions not in existing_texts:
            prev_system.append(SystemMessage.from_text(role="system", text=prev_instructions))

    pending_blocks: list = []
    pending_ws: list = []
    pending_phase: list = [None]
    # item_reference entries resolve against items seen earlier in the
    # stored input/output.
    seen_items: dict[str, dict[str, Any]] = {}
    # ``additional_tools`` inside a stored turn is a turn-scoped injection; absorb
    # it into a throwaway holder instead of polluting ``InternalRequest.tools``.
    tools_sink = SimpleNamespace(tools=None)
    discovered = DiscoveredToolsCollector()

    for source in (stored.get("input"), stored.get("output")):
        if isinstance(source, str):
            source = [{"type": "message", "role": "user", "content": source}] if source else []
        if not isinstance(source, list):
            continue
        for item in source:
            if isinstance(item, dict):
                item_dict = item
            elif hasattr(item, "model_dump"):
                item_dict = item.model_dump()
            else:
                continue
            _dispatch_input_item(
                dict(item_dict),
                prev_messages,
                prev_system,
                pending_blocks,
                pending_ws,
                pending_phase,
                tools_sink,
                seen_items,
                None,
                discovered,
            )

    _flush_pending_turn(pending_blocks, pending_ws, prev_messages, pending_phase)

    if request is not None:
        discovered.attach_to(request)

    if prev_system:
        # Deduplicate against the live system messages and within prev_system, so a
        # chain whose intermediate turn inherited instructions into stored ``input``
        # does not stack duplicates.
        existing_texts = {m.text_content for m in conversation.system_messages}
        deduped_prev: list[SystemMessage] = []
        seen_prev: set[str] = set()
        for sys_msg in prev_system:
            text = sys_msg.text_content
            if text in existing_texts or text in seen_prev:
                continue
            seen_prev.add(text)
            deduped_prev.append(sys_msg)
        if deduped_prev:
            conversation.system_messages = [*deduped_prev, *conversation.system_messages]
    conversation.messages = prev_messages + conversation.messages

    prepended_count = len(prev_messages)
    if unresolved_refs:
        _splice_item_references(stored, conversation, unresolved_refs, prepended_count, request)
    return prepended_count


def _splice_item_references(
    stored: dict[str, Any],
    conversation: ConversationContext,
    unresolved_refs: list[tuple[int, str]],
    prepended_count: int,
    request: Any | None = None,
) -> None:
    """Splice stored ``item_reference`` targets into the conversation.

    Parse time only sees the current body, so references to a previous response's
    items are recorded as ``(message_index, ref_id)``; each resolves through the
    parse-time dispatch and lands at its recorded position, shifted by the
    prepended messages and by earlier insertions.
    """
    catalog: dict[str, dict[str, Any]] = {}
    for source in (stored.get("input"), stored.get("output")):
        if isinstance(source, list):
            for item in source:
                if isinstance(item, dict) and isinstance(item.get("id"), str) and item["id"]:
                    catalog[item["id"]] = item
    if not catalog:
        return

    inserted = 0
    for msg_index, ref_id in sorted(unresolved_refs):
        item = catalog.get(ref_id)
        if item is None:
            logger.warning(f"item_reference '{ref_id}' not found in previous response; skipping")
            continue
        produced: list[Message] = []
        pending_blocks: list = []
        pending_ws: list = []
        pending_phase: list = [None]
        # ``additional_tools`` in a resolved reference is a turn-scoped injection
        # from the previous turn; absorb it like replay_stored_response's sink.
        tools_sink = SimpleNamespace(tools=None)
        discovered = DiscoveredToolsCollector()
        try:
            _dispatch_input_item(
                dict(item),
                produced,
                conversation.system_messages,
                pending_blocks,
                pending_ws,
                pending_phase,
                tools_sink,
                {},
                None,
                discovered,
            )
            _flush_pending_turn(pending_blocks, pending_ws, produced, pending_phase)
        except Exception:
            logger.warning(f"Failed to resolve item_reference '{ref_id}'", exc_info=True)
            continue
        if request is not None:
            discovered.attach_to(request)
        if not produced:
            continue
        pos = min(prepended_count + msg_index + inserted, len(conversation.messages))
        conversation.messages[pos:pos] = produced
        inserted += len(produced)
