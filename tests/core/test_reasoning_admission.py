"""Reasoning admission: provenance, per-dialect rules, and tier equivalence (ADR-0072).

Each case states one row of the admission table and the failure it prevents: a
credential replayed to a vendor that did not mint it (a 400 at real Anthropic), a
block omitted where the wire demands one (a 400 at DeepSeek/Kimi), plaintext that
never reaches the endpoint that reads it (silent reasoning loss at
DeepSeek ``/responses``), or another vendor's ciphertext arriving as reasoning
text.
"""

from llm_proxy.core import reasoning_cache
from llm_proxy.core.conversion import prepare_native_body
from llm_proxy.core.reasoning_admission import (
    SignatureAdmission,
    ThinkingAdmission,
    WireDialect,
    admission_for,
    profile_for,
    sanitize_blocks,
    sanitize_conversation,
    sanitize_wire_body,
    wire_for_protocol,
)
from llm_proxy.core.reasoning_credentials import (
    PROXY_ISSUER,
    split_credential,
    stamp_credential_origins,
    tag_credential,
    untag_block_credential,
    untag_block_credentials,
)
from llm_proxy.models import (
    ConversationContext,
    InternalRequest,
    Message,
    RedactedThinkingBlock,
    ServerToolUseBlock,
    TextBlock,
    ThinkingBlock,
    ToolUseBlock,
)
from llm_proxy.protocols.openresponses.compaction import encode_compaction_blob

ANTHROPIC = WireDialect.ANTHROPIC_MESSAGES
RESPONSES = WireDialect.OPENAI_RESPONSES
CHAT = WireDialect.OPENAI_CHAT
GEMINI = WireDialect.GEMINI_GENERATE_CONTENT


# --------------------------------------------------------------------------- #
# Provenance tags
# --------------------------------------------------------------------------- #


class TestCredentialTag:
    def test_round_trip_preserves_the_payload_byte_for_byte(self):
        payload = "EqQBCkgIBRABGAIiQL3v0Q+/abc=="
        tagged = tag_credential("anthropic", payload)
        assert tagged.startswith("llmp1.anthropic.")
        assert split_credential(tagged) == ("anthropic", payload)

    def test_untagged_value_is_returned_unchanged(self):
        assert split_credential("raw-signature") == (None, "raw-signature")
        assert split_credential(None) == (None, None)
        assert tag_credential(None, "raw") == "raw"

    def test_a_payload_that_looks_like_a_tag_is_not_misread(self):
        # A vendor value starting with the prefix parses as an issuer only when the
        # issuer half is a valid provider name and the payload decodes.
        assert split_credential("llmp1.not a provider")[0] is None

    def test_stamp_fills_missing_origins_only(self):
        owned = ThinkingBlock(thinking="t", signature="sig")
        foreign = ThinkingBlock(thinking="t", signature="sig", signature_origin="gemini")
        redacted = RedactedThinkingBlock(data="blob")
        call = ToolUseBlock(id="c", name="f", input={}, extra={"thought_signature": "ts"})
        stamp_credential_origins([owned, foreign, redacted, call], "deepseek")
        assert owned.signature_origin == "deepseek"
        assert foreign.signature_origin == "gemini"
        assert redacted.signature_origin == "deepseek"
        assert call.thought_signature_origin == "deepseek"

    def test_untag_restores_the_issuer_on_every_carrier(self):
        blocks = [
            ThinkingBlock(thinking="t", signature=tag_credential("deepseek", "sig")),
            RedactedThinkingBlock(data=tag_credential("anthropic", "blob")),
            ToolUseBlock(
                id="c",
                name="f",
                input={},
                extra={"thought_signature": tag_credential("gemini", "ts")},
            ),
        ]
        untag_block_credentials(blocks)
        assert blocks[0].signature == "sig"
        assert blocks[0].signature_origin == "deepseek"
        assert blocks[1].data == "blob"
        assert blocks[1].signature_origin == "anthropic"
        assert blocks[2].thought_signature == "ts"
        assert blocks[2].thought_signature_origin == "gemini"

    def test_a_hosted_tool_call_carries_its_issuer_too(self):
        """``ServerToolUseBlock`` holds a ``thoughtSignature`` just as ``ToolUseBlock``
        does, so it is stamped and unwrapped on the same carriers (ADR-0072 item 1)."""
        hosted = ServerToolUseBlock(
            id="c", name="web_search", input={}, extra={"thought_signature": "TS"}
        )
        stamp_credential_origins([hosted], "gemini")
        assert hosted.thought_signature_origin == "gemini"
        hosted.extra["thought_signature"] = tag_credential("gemini", "TS")
        hosted.thought_signature_origin = None
        untag_block_credential(hosted)
        assert hosted.thought_signature == "TS"
        assert hosted.thought_signature_origin == "gemini"


# --------------------------------------------------------------------------- #
# The table
# --------------------------------------------------------------------------- #


class TestAdmissionTable:
    def test_real_anthropic_is_the_only_strict_anthropic_wire(self):
        strict = profile_for("anthropic", ANTHROPIC)
        tolerant = profile_for("deepseek", ANTHROPIC)
        assert strict.thinking is ThinkingAdmission.NATIVE_ONLY
        assert strict.accepts_redacted is True
        # DeepSeek rejects ``redacted_thinking`` (422) and requires the block to be
        # present on a tool turn, whatever the signature says.
        assert tolerant.thinking is ThinkingAdmission.REQUIRE_TEXT
        assert tolerant.accepts_redacted is False

    def test_reasoning_details_belongs_to_its_two_homes(self):
        assert profile_for("openrouter", CHAT).forwards_reasoning_details is True
        assert profile_for("nanogpt", CHAT).forwards_reasoning_details is True
        assert profile_for("minimax", CHAT).forwards_reasoning_details is True
        assert profile_for("deepseek", CHAT).forwards_reasoning_details is False

    def test_an_unlisted_provider_falls_back_to_strip_credentials(self):
        profile = profile_for("some-new-vendor", CHAT)
        assert profile.thinking is ThinkingAdmission.KEEP_TEXT
        assert profile.thought_signature is SignatureAdmission.SAME_ISSUER
        assert profile.accepts_redacted is False
        # Untagged credentials are read as native; a tagged foreign one is stripped.
        assert profile.permits(None, "some-new-vendor") is True
        assert profile.permits("anthropic", "some-new-vendor") is False

    def test_protocol_to_wire_mapping(self):
        assert wire_for_protocol("anthropic") is ANTHROPIC
        assert wire_for_protocol("openresponses") is RESPONSES
        assert wire_for_protocol("openai") is CHAT
        assert wire_for_protocol("systemone") is None


# --------------------------------------------------------------------------- #
# Rebuilt tier: canonical blocks
# --------------------------------------------------------------------------- #


class TestSanitizeBlocks:
    def test_a_foreign_signature_drops_the_whole_block_at_real_anthropic(self):
        """An unsigned or foreign thinking block is schema-invalid there; omitting
        it loses the reasoning but keeps the turn (documented by Anthropic)."""
        blocks = [ThinkingBlock(thinking="plan", signature="GEM", signature_origin="gemini")]
        assert sanitize_blocks(blocks, admission_for(ANTHROPIC, "anthropic")) == []

    def test_a_text_only_block_is_dropped_at_real_anthropic(self):
        """A summary-only reasoning item from another vendor has no signature.

        Sending it as an unsigned thinking block is a 400; omitting it is accepted
        (the model continues without that reasoning).
        """
        blocks = [ThinkingBlock(thinking="plan"), ToolUseBlock(id="c1", name="exec", input={})]
        kept = sanitize_blocks(blocks, admission_for(ANTHROPIC, "anthropic"))
        assert [type(block) for block in kept] == [ToolUseBlock]

    def test_an_untagged_unsigned_block_is_dropped_on_the_wire_too(self):
        body = {
            "messages": [
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "plan"},
                        {"type": "tool_use", "id": "c1", "name": "exec", "input": {}},
                    ],
                }
            ]
        }
        sanitize_wire_body(body, wire=ANTHROPIC, admission=admission_for(ANTHROPIC, "anthropic"))
        assert [block["type"] for block in body["messages"][0]["content"]] == ["tool_use"]

    def test_an_untagged_signature_is_replayed_to_anthropic(self):
        """No tag means the client echoed what this vendor gave it."""
        blocks = [ThinkingBlock(thinking="plan", signature="UUID-SIG")]
        kept = sanitize_blocks(blocks, admission_for(ANTHROPIC, "anthropic"))
        assert kept == blocks

    def test_the_same_block_is_kept_but_stripped_at_a_tolerant_endpoint(self):
        blocks = [
            ThinkingBlock(thinking="plan", signature="UUID", signature_origin="kimi-code"),
            ToolUseBlock(id="c1", name="exec", input={}),
        ]
        kept = sanitize_blocks(blocks, admission_for(ANTHROPIC, "deepseek"))
        assert isinstance(kept[0], ThinkingBlock)
        assert kept[0].thinking == "plan"
        assert kept[0].signature is None

    def test_redacted_payloads_only_survive_at_their_own_vendor(self):
        block = RedactedThinkingBlock(data="blob", signature_origin="anthropic")
        assert sanitize_blocks([block], admission_for(ANTHROPIC, "anthropic"))
        assert sanitize_blocks([block], admission_for(ANTHROPIC, "deepseek")) == []
        assert sanitize_blocks([block], admission_for(RESPONSES, "openai")) == []

    def test_gemini_drops_a_signature_it_did_not_mint_and_keeps_the_text(self):
        blocks = [ThinkingBlock(thinking="plan", signature="A", signature_origin="anthropic")]
        kept = sanitize_blocks(blocks, admission_for(GEMINI, "gemini"))
        assert kept[0].thinking == "plan"
        assert kept[0].signature is None

    def test_thought_signature_follows_its_issuer(self):
        foreign = ToolUseBlock(
            id="c1",
            name="exec",
            input={},
            extra={"thought_signature": "S"},
            thought_signature_origin="gemini",
        )
        kept = sanitize_blocks([foreign], admission_for(CHAT, "deepseek"))
        assert kept[0].thought_signature is None
        assert kept[0].thought_signature_origin is None
        same = ToolUseBlock(
            id="c1",
            name="exec",
            input={},
            extra={"thought_signature": "S"},
            thought_signature_origin="gemini",
        )
        kept = sanitize_blocks([same], admission_for(GEMINI, "gemini"))
        assert kept[0].thought_signature == "S"

    def test_a_hosted_tool_call_is_gated_like_a_function_call(self):
        hosted = ServerToolUseBlock(
            id="c1",
            name="web_search",
            input={},
            extra={"thought_signature": "S"},
            thought_signature_origin="gemini",
        )
        kept = sanitize_blocks([hosted], admission_for(CHAT, "deepseek"))
        assert kept[0].thought_signature is None
        assert kept[0].thought_signature_origin is None

    def test_reasoning_details_survive_only_at_their_home_on_rebuilt(self):
        details = [{"type": "reasoning.encrypted", "data": "X"}]
        block = ThinkingBlock(thinking="plan", extra={"reasoning_details": details})
        stripped = sanitize_blocks([block], admission_for(CHAT, "deepseek"))
        assert stripped[0].thinking == "plan"
        assert "reasoning_details" not in stripped[0].extra
        # The caller's block is untouched (fallback sanitizes it again).
        assert block.extra["reasoning_details"] == details
        kept = sanitize_blocks([block], admission_for(CHAT, "openrouter"))
        assert kept[0].extra["reasoning_details"] == details

    def test_details_only_block_survives_at_a_reasoning_details_home(self):
        """Encrypted/summarized-only reasoning has no text; the array is its payload."""
        details = [{"type": "reasoning.encrypted", "data": "X"}]
        block = ThinkingBlock(thinking="", extra={"reasoning_details": details})
        kept = sanitize_blocks([block], admission_for(CHAT, "openrouter"))
        assert kept and kept[0].extra["reasoning_details"] == details
        assert sanitize_blocks([block], admission_for(CHAT, "deepseek")) == []

    def test_a_gateway_serving_gemini_matches_the_gemini_issuer(self):
        """A Gemini thoughtSignature is Google-minted whoever serves the dialect."""
        admission = admission_for(GEMINI, "opencode-zen")
        assert admission.issuer == "gemini"
        blocks = [
            ThinkingBlock(thinking="plan", signature="A", signature_origin="gemini"),
            ToolUseBlock(
                id="c1",
                name="exec",
                input={},
                extra={"thought_signature": "S"},
                thought_signature_origin="gemini",
            ),
            ThinkingBlock(thinking="plan", signature="B", signature_origin="anthropic"),
        ]
        kept = sanitize_blocks(blocks, admission)
        assert kept[0].signature == "A"
        assert kept[1].thought_signature == "S"
        assert kept[2].signature is None

    def test_a_tool_turn_gets_a_thinking_block_where_the_wire_demands_one(self):
        """DeepSeek/Kimi answer 400 when the replayed tool turn has no block."""
        conversation = ConversationContext(
            messages=[
                Message(role="user", content=[TextBlock(text="list files")]),
                Message(
                    role="assistant",
                    content=[ToolUseBlock(id="call_1", name="exec", input={})],
                ),
            ]
        )
        reasoning_cache.store("resp_prev", "call_1", "I should run ls.", tenant="t1")
        try:
            sanitized = sanitize_conversation(
                conversation, admission_for(ANTHROPIC, "deepseek", tenant_id="t1")
            )
        finally:
            reasoning_cache.store("resp_prev", "call_1", "", tenant="t1")
        assert isinstance(sanitized.messages[1].content[0], ThinkingBlock)
        assert sanitized.messages[1].content[0].thinking == "I should run ls."
        # The caller's history is untouched: a fallback sanitizes it again.
        assert not any(isinstance(b, ThinkingBlock) for b in conversation.messages[1].content)

    def test_a_tool_turn_without_cache_text_is_left_unchanged(self):
        conversation = ConversationContext(
            messages=[
                Message(role="assistant", content=[ToolUseBlock(id="c_miss", name="f", input={})])
            ]
        )
        sanitized = sanitize_conversation(conversation, admission_for(ANTHROPIC, "deepseek"))
        assert [type(block) for block in sanitized.messages[0].content] == [ToolUseBlock]

    def test_a_disabled_thinking_request_gets_no_synthesized_block(self):
        """A target rejects a thinking block it did not ask for.

        With thinking explicitly off, the "block must be present" rule does not
        apply, so the seam must not invent one.
        """
        from llm_proxy.models.types import ThinkingConfig

        conversation = ConversationContext(
            messages=[
                Message(role="assistant", content=[ToolUseBlock(id="c1", name="f", input={})])
            ]
        )
        sanitized = sanitize_conversation(
            conversation,
            admission_for(ANTHROPIC, "deepseek", ensure_tool_turn_text=False),
        )
        assert [type(block) for block in sanitized.messages[0].content] == [ToolUseBlock]

        request = InternalRequest(
            model="deepseek-v4-pro",
            conversation=conversation,
        )
        request.params.thinking = ThinkingConfig(type="disabled")
        request._raw_protocol_data = {
            "model": "deepseek-v4-pro",
            "messages": [
                {"role": "user", "content": "go"},
                {
                    "role": "assistant",
                    "content": [{"type": "tool_use", "id": "c1", "name": "f", "input": {}}],
                },
                {
                    "role": "user",
                    "content": [{"type": "tool_result", "tool_use_id": "c1", "content": "ok"}],
                },
            ],
        }
        request.metadata.protocol_name = "anthropic"
        from llm_proxy.providers.deepseek.adapter import DeepSeekAdapter

        native = prepare_native_body(DeepSeekAdapter(api_key="k"), request)
        assert [b["type"] for b in native["messages"][1]["content"]] == ["tool_use"]


# --------------------------------------------------------------------------- #
# Verbatim tiers: the client's JSON body
# --------------------------------------------------------------------------- #


class TestSanitizeAnthropicBody:
    def test_a_tagged_foreign_signature_drops_the_block(self):
        body = {
            "messages": [
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "thinking",
                            "thinking": "plan",
                            "signature": tag_credential("gemini", "GEM"),
                        },
                        {"type": "tool_use", "id": "c1", "name": "exec", "input": {}},
                    ],
                }
            ]
        }
        sanitize_wire_body(body, wire=ANTHROPIC, admission=admission_for(ANTHROPIC, "anthropic"))
        assert [b["type"] for b in body["messages"][0]["content"]] == ["tool_use"]

    def test_a_tagged_native_signature_is_unwrapped_for_its_issuer(self):
        body = {
            "messages": [
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "thinking",
                            "thinking": "plan",
                            "signature": tag_credential("anthropic", "REAL"),
                        }
                    ],
                }
            ]
        }
        sanitize_wire_body(body, wire=ANTHROPIC, admission=admission_for(ANTHROPIC, "anthropic"))
        block = body["messages"][0]["content"][0]
        assert block["signature"] == "REAL"

    def test_a_turn_with_nothing_left_to_say_is_omitted(self):
        """Anthropic rejects ``content: []``: a turn whose only block was dropped
        is dropped with it rather than turned into a 400 (ADR-0072 item 8)."""
        body = {
            "messages": [
                {"role": "user", "content": "hi"},
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "thinking",
                            "thinking": "plan",
                            "signature": tag_credential("kimi", "UUID"),
                        }
                    ],
                },
            ]
        }
        sanitize_wire_body(body, wire=ANTHROPIC, admission=admission_for(ANTHROPIC, "anthropic"))
        assert [message["role"] for message in body["messages"]] == ["user"]

    def test_redacted_blocks_never_reach_deepseek(self):
        body = {
            "messages": [
                {
                    "role": "assistant",
                    "content": [
                        {"type": "redacted_thinking", "data": "opaque"},
                        {"type": "tool_use", "id": "c1", "name": "exec", "input": {}},
                    ],
                }
            ]
        }
        sanitize_wire_body(body, wire=ANTHROPIC, admission=admission_for(ANTHROPIC, "deepseek"))
        # The payload is dropped; with no cached reasoning the turn is forwarded
        # without a thinking block so the upstream enforces its own rule.
        assert [b["type"] for b in body["messages"][0]["content"]] == ["tool_use"]
        assert "data" not in body["messages"][0]["content"][0]

    def test_a_tool_turn_without_cached_text_gains_no_thinking_block(self):
        body = {
            "messages": [
                {
                    "role": "assistant",
                    "content": [{"type": "tool_use", "id": "call_zz", "name": "exec", "input": {}}],
                }
            ]
        }
        sanitize_wire_body(body, wire=ANTHROPIC, admission=admission_for(ANTHROPIC, "deepseek"))
        content = body["messages"][0]["content"]
        assert [b["type"] for b in content] == ["tool_use"]


class TestSanitizeResponsesBody:
    def test_plaintext_rides_both_carriers(self):
        """DeepSeek reads only ``content[].reasoning_text``; OpenAI reads ``summary``."""
        body = {
            "input": [
                {
                    "type": "reasoning",
                    "id": "rs_1",
                    "content": [],
                    "summary": [{"type": "summary_text", "text": "I should run ls."}],
                }
            ]
        }
        sanitize_wire_body(body, wire=RESPONSES, admission=admission_for(RESPONSES, "deepseek"))
        item = body["input"][0]
        assert item["summary"][0]["text"] == "I should run ls."
        assert item["content"] == [{"type": "reasoning_text", "text": "I should run ls."}]

    def test_a_foreign_blob_never_reaches_another_responses_vendor(self):
        body = {
            "input": [
                {
                    "type": "reasoning",
                    "summary": [{"type": "summary_text", "text": "plan"}],
                    "encrypted_content": tag_credential("anthropic", "SIG"),
                }
            ]
        }
        sanitize_wire_body(body, wire=RESPONSES, admission=admission_for(RESPONSES, "openai"))
        assert "encrypted_content" not in body["input"][0]
        # The reasoning text survives: losing the carrier is not losing the turn.
        assert body["input"][0]["content"][0]["text"] == "plan"

    def test_a_native_blob_is_unwrapped_and_kept(self):
        body = {
            "input": [
                {
                    "type": "reasoning",
                    "summary": [{"type": "summary_text", "text": "plan"}],
                    "encrypted_content": tag_credential("openai", "BLOB"),
                }
            ]
        }
        sanitize_wire_body(body, wire=RESPONSES, admission=admission_for(RESPONSES, "openai"))
        assert body["input"][0]["encrypted_content"] == "BLOB"

    def test_a_proxy_compaction_blob_is_rehydrated_for_any_target(self):
        """A native Responses upstream cannot decrypt our blob; a chat-shaped one
        ignores the item type, losing the history inside it."""
        blob = encode_compaction_blob(
            [
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "old"}],
                },
                {
                    "type": "reasoning",
                    "summary": [{"type": "summary_text", "text": "why"}],
                },
            ]
        )
        body = {
            "input": [
                {"type": "compaction", "encrypted_content": blob},
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "new"}],
                },
            ]
        }
        sanitize_wire_body(body, wire=RESPONSES, admission=admission_for(RESPONSES, "deepseek"))
        assert [item["type"] for item in body["input"]] == ["message", "reasoning", "message"]
        assert body["input"][1]["content"][0]["text"] == "why"

    def test_a_foreign_compaction_blob_is_dropped_for_another_vendor(self):
        body = {
            "input": [
                {"type": "compaction", "encrypted_content": tag_credential("openai", "FOREIGN")},
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "new"}],
                },
            ]
        }
        sanitize_wire_body(body, wire=RESPONSES, admission=admission_for(RESPONSES, "deepseek"))
        assert [item["type"] for item in body["input"]] == ["message"]

    def test_a_proxy_compaction_blob_names_the_proxy_as_its_issuer(self):
        """The carrier is proxy-manufactured, so its issuer is foreign to every
        vendor and it is rehydrated locally instead (ADR-0072 item 3)."""
        blob = encode_compaction_blob([{"type": "message", "role": "user", "content": []}])
        assert split_credential(blob)[0] == PROXY_ISSUER

    def test_a_function_call_thought_signature_follows_its_issuer(self):
        """A ``thoughtSignature`` rides a ``function_call`` here, so a foreign one
        must not reach another vendor (the table's same-issuer row)."""
        body = {
            "input": [
                {
                    "type": "function_call",
                    "call_id": "call_1",
                    "name": "exec",
                    "arguments": "{}",
                    "thought_signature": tag_credential("gemini", "TS"),
                }
            ]
        }
        sanitize_wire_body(body, wire=RESPONSES, admission=admission_for(RESPONSES, "openai"))
        assert "thought_signature" not in body["input"][0]

    def test_a_native_function_call_signature_is_unwrapped_for_its_issuer(self):
        body = {
            "input": [
                {
                    "type": "function_call",
                    "call_id": "call_1",
                    "name": "exec",
                    "arguments": "{}",
                    "thought_signature": tag_credential("gemini", "TS"),
                }
            ]
        }
        sanitize_wire_body(body, wire=RESPONSES, admission=admission_for(RESPONSES, "gemini"))
        assert body["input"][0]["thought_signature"] == "TS"


class TestSanitizeChatBody:
    def test_a_foreign_signature_is_removed_from_the_replayed_message(self):
        body = {
            "messages": [
                {
                    "role": "assistant",
                    "content": "ok",
                    "reasoning_content": "plan",
                    "reasoning_signature": tag_credential("anthropic", "ANTH_SIG"),
                    "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "f"}}],
                }
            ]
        }
        sanitize_wire_body(body, wire=CHAT, admission=admission_for(CHAT, "deepseek"))
        message = body["messages"][0]
        assert "reasoning_signature" not in message
        assert message["reasoning_content"] == "plan"

    def test_a_redacted_payload_and_its_marker_are_removed(self):
        body = {
            "messages": [
                {
                    "role": "assistant",
                    "content": "ok",
                    "reasoning_content": "[redacted]",
                    "reasoning_is_redacted": True,
                    "encrypted_content": "OPAQUE",
                }
            ]
        }
        sanitize_wire_body(body, wire=CHAT, admission=admission_for(CHAT, "deepseek"))
        message = body["messages"][0]
        assert "encrypted_content" not in message
        assert "reasoning_is_redacted" not in message
        # The placeholder is not reasoning and would only pollute the context.
        assert "reasoning_content" not in message

    def test_structured_details_survive_only_at_their_home(self):
        body = {
            "messages": [
                {
                    "role": "assistant",
                    "content": "ok",
                    "reasoning_details": [{"type": "reasoning.encrypted", "data": "X"}],
                }
            ]
        }
        sanitize_wire_body(body, wire=CHAT, admission=admission_for(CHAT, "deepseek"))
        assert "reasoning_details" not in body["messages"][0]

        body["messages"][0]["reasoning_details"] = [{"type": "reasoning.encrypted", "data": "X"}]
        sanitize_wire_body(body, wire=CHAT, admission=admission_for(CHAT, "openrouter"))
        assert body["messages"][0]["reasoning_details"]


# --------------------------------------------------------------------------- #
# The seams
# --------------------------------------------------------------------------- #


def _responses_body(reasoning_item: dict) -> dict:
    return {
        "model": "deepseek-v4-pro",
        "input": [
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]},
            reasoning_item,
            {"type": "function_call", "call_id": "c1", "name": "exec", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "c1", "output": "a.txt"},
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "go"}]},
        ],
    }


def _deepseek_request(body: dict) -> InternalRequest:
    request = InternalRequest(
        model="deepseek-v4-pro",
        conversation=ConversationContext(messages=[]),
    )
    request._raw_protocol_data = body
    request.metadata.protocol_name = "openresponses"
    return request


class TestNativePassthroughSeam:
    def test_summary_only_reasoning_reaches_deepseek_as_plaintext(self):
        """The reported case: the client replays a summary-only reasoning item and
        DeepSeek, which reads only ``content``, would drop the reasoning."""
        from llm_proxy.providers.deepseek.adapter import DeepSeekAdapter

        body = _responses_body(
            {
                "type": "reasoning",
                "id": "item_abc",
                "status": "completed",
                "content": [],
                "summary": [{"type": "summary_text", "text": "I should run ls."}],
            }
        )
        request = _deepseek_request(body)
        adapter = DeepSeekAdapter(api_key="sk-test")

        native = prepare_native_body(adapter, request, stream=False)

        reasoning = [item for item in native["input"] if item["type"] == "reasoning"]
        assert reasoning[0]["content"] == [{"type": "reasoning_text", "text": "I should run ls."}]
        assert reasoning[0]["summary"][0]["text"] == "I should run ls."

    def test_the_stashed_client_body_is_never_mutated(self):
        from llm_proxy.providers.deepseek.adapter import DeepSeekAdapter

        body = _responses_body(
            {"type": "reasoning", "content": [], "summary": [{"type": "summary_text", "text": "p"}]}
        )
        request = _deepseek_request(body)
        prepare_native_body(DeepSeekAdapter(api_key="sk-test"), request, stream=False)
        assert body["input"][1] == {
            "type": "reasoning",
            "content": [],
            "summary": [{"type": "summary_text", "text": "p"}],
        }


class TestOperatorOverride:
    """A vendor type can front a different implementation; metadata settles it."""

    def test_tolerant_override_keeps_the_block_at_an_anthropic_typed_endpoint(self):
        from llm_proxy.providers.anthropic.adapter import AnthropicAdapter

        default = AnthropicAdapter(api_key="k", base_url="https://third-party.example")
        overridden = AnthropicAdapter(
            api_key="k",
            base_url="https://third-party.example",
            reasoning_admission="tolerant",
        )
        wire = ANTHROPIC
        assert default.reasoning_profile(wire).thinking is ThinkingAdmission.NATIVE_ONLY
        assert overridden.reasoning_profile(wire).thinking is ThinkingAdmission.REQUIRE_TEXT

    def test_strict_override_drops_foreign_blocks_at_a_tolerant_type(self):
        from llm_proxy.providers.deepseek.adapter import DeepSeekAdapter

        adapter = DeepSeekAdapter(api_key="k", reasoning_admission="strict")
        profile = adapter.reasoning_profile(ANTHROPIC)
        assert profile.thinking is ThinkingAdmission.NATIVE_ONLY
        assert profile.accepts_redacted is True


class TestNativeAnthropicSeam:
    """The verbatim Anthropic tier: the client body reaches the vendor as-is."""

    def _body(self, signature: str) -> dict:
        return {
            "model": "claude-sonnet-5",
            "messages": [
                {"role": "user", "content": "list files"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "plan", "signature": signature},
                        {"type": "tool_use", "id": "call_1", "name": "exec", "input": {}},
                    ],
                },
                {
                    "role": "user",
                    "content": [{"type": "tool_result", "tool_use_id": "call_1", "content": "a"}],
                },
            ],
        }

    def _request(self, body: dict) -> InternalRequest:
        request = InternalRequest(model="m", conversation=ConversationContext(messages=[]))
        request._raw_protocol_data = body
        request.metadata.protocol_name = "anthropic"
        return request

    def test_anthropic_drops_a_block_it_did_not_mint(self):
        from llm_proxy.providers.anthropic.adapter import AnthropicAdapter

        body = self._body(tag_credential("kimi-code", "UUID"))
        request = self._request(body)
        native = prepare_native_body(
            AnthropicAdapter(api_key="k", base_url="https://api.anthropic.com"), request
        )
        content = native["messages"][1]["content"]
        assert [block["type"] for block in content] == ["tool_use"]

    def test_a_compatible_endpoint_keeps_the_block(self):
        from llm_proxy.providers.deepseek.adapter import DeepSeekAdapter

        body = self._body(tag_credential("anthropic", "REAL"))
        request = self._request(body)
        native = prepare_native_body(DeepSeekAdapter(api_key="k"), request)
        content = native["messages"][1]["content"]
        # Present (the wire rejects a tool turn without it), value irrelevant:
        # DeepSeek and Kimi do not validate the signature they receive.
        assert [block["type"] for block in content] == ["thinking", "tool_use"]
        assert "signature" not in content[0]


class TestRebuiltAnthropicSeam:
    """Rebuilt bodies go straight to the vendor: admitted credentials ride raw.

    The client-facing formatter tags provenance into the value; the provider
    serializer shares that formatter, so without the split a same-vendor
    signature reaches Anthropic as ``llmp1.anthropic.…`` — a modified
    signature the vendor rejects.
    """

    def _request(self, blocks: list) -> InternalRequest:
        from llm_proxy.models import TextBlock, ToolResultBlock

        return InternalRequest(
            model="claude-sonnet-5",
            conversation=ConversationContext(
                messages=[
                    Message(role="user", content=[TextBlock(text="hi")]),
                    Message(role="assistant", content=blocks),
                    Message(
                        role="tool",
                        content=[ToolResultBlock(tool_use_id="call_1", content="a")],
                    ),
                ]
            ),
        )

    def _assistant_content(self, request: InternalRequest) -> list:
        from llm_proxy.providers.anthropic.adapter import AnthropicAdapter

        adapter = AnthropicAdapter(api_key="k", base_url="https://api.anthropic.com")
        outbound = adapter._build_outbound_body(request, request_type="chat")
        return outbound.json_body["messages"][1]["content"]

    def test_same_vendor_signature_and_redacted_ride_raw(self):
        from llm_proxy.models import RedactedThinkingBlock

        request = self._request(
            [
                ThinkingBlock(thinking="plan", signature="SIG", signature_origin="anthropic"),
                RedactedThinkingBlock(data="OPAQUE", signature_origin="anthropic"),
                ToolUseBlock(id="call_1", name="exec", input={}),
            ]
        )
        content = self._assistant_content(request)
        assert content[0] == {"type": "thinking", "thinking": "plan", "signature": "SIG"}
        assert content[1] == {"type": "redacted_thinking", "data": "OPAQUE"}

    def test_foreign_signature_block_is_dropped(self):
        request = self._request(
            [
                ThinkingBlock(thinking="plan", signature="GEM", signature_origin="gemini"),
                ToolUseBlock(id="call_1", name="exec", input={}),
            ]
        )
        content = self._assistant_content(request)
        assert [block["type"] for block in content] == ["tool_use"]


class TestAnthropicClientEmitTagging:
    """The client-facing Anthropic formatter tags what the proxy *bridged*.

    A value Anthropic minted stays untagged: untagged already reads as native on
    this wire, and re-encoding every signature would inflate every thinking block
    the client stores for no information gained (ADR-0072 item 3).
    """

    def _emit(self, block) -> list[dict]:
        from llm_proxy.protocols.anthropic.serializer import AnthropicProtocolSerializer

        return AnthropicProtocolSerializer().format_content_blocks([block])

    def test_an_anthropic_signature_is_emitted_untagged(self):
        emitted = self._emit(ThinkingBlock(thinking="plan", signature="SIG"))
        assert emitted[0]["signature"] == "SIG"

    def test_a_foreign_signature_is_emitted_tagged(self):
        emitted = self._emit(
            ThinkingBlock(thinking="plan", signature="GEM", signature_origin="gemini")
        )
        assert emitted[0]["signature"] == tag_credential("gemini", "GEM")

    def test_a_foreign_redacted_payload_is_emitted_tagged(self):
        emitted = self._emit(RedactedThinkingBlock(data="OPAQUE", signature_origin="openai"))
        assert emitted[0]["data"] == tag_credential("openai", "OPAQUE")


class TestStreamingEmitProvenance:
    """The streaming Responses emit is a client round-trip boundary like any
    other: the plaintext rides both carriers and a bridged credential carries
    its issuer tag (the non-streaming formatter already did both)."""

    def _run(self, deltas: list[dict]) -> tuple[list[dict], list[dict]]:
        import orjson

        from llm_proxy.protocols.openresponses.streaming import (
            OpenResponsesStreamingTransformer,
        )

        transformer = OpenResponsesStreamingTransformer(model="m", request_id="r1")
        transformer.state.include_reasoning_encrypted = True
        events: list[dict] = []
        for i, delta in enumerate(deltas):
            chunk = {
                "id": "c1",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": "m",
                "choices": [
                    {
                        "index": 0,
                        "delta": delta,
                        "finish_reason": "stop" if i == len(deltas) - 1 else None,
                    }
                ],
            }
            raw = transformer._transform_chat_completions_chunk(chunk)
            for line in raw.strip().split("\n\n"):
                data_line = next((ln for ln in line.splitlines() if ln.startswith("data: ")), None)
                if data_line is not None:
                    events.append(orjson.loads(data_line[6:]))
        factory = transformer._emitter._factory
        return events, factory._build_final_output()

    def test_reasoning_done_item_carries_both_carriers_and_tagged_blob(self):
        events, snapshot = self._run(
            [
                {
                    "reasoning_content": "thinking",
                    "encrypted_content": "blob",
                    "signature_origin": "openai",
                }
            ]
        )
        done = [
            e["item"]
            for e in events
            if e.get("type") == "response.output_item.done" and e["item"]["type"] == "reasoning"
        ]
        assert done[0]["content"] == [{"type": "reasoning_text", "text": "thinking"}]
        assert done[0]["encrypted_content"] == tag_credential("openai", "blob")
        snap = [o for o in snapshot if o["type"] == "reasoning"]
        assert snap[0]["content"] == done[0]["content"]
        assert snap[0]["encrypted_content"] == done[0]["encrypted_content"]

    def test_bridged_signature_is_tagged_with_its_issuer(self):
        events, _snapshot = self._run(
            [
                {
                    "reasoning_content": "thinking",
                    "reasoning_signature": "SIG",
                    "signature_origin": "anthropic",
                }
            ]
        )
        done = [
            e["item"]
            for e in events
            if e.get("type") == "response.output_item.done" and e["item"]["type"] == "reasoning"
        ]
        assert done[0]["encrypted_content"] == tag_credential("anthropic", "SIG")

    def test_tool_thought_signature_is_tagged(self):
        events, snapshot = self._run(
            [
                {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "exec", "arguments": "{}"},
                            "thought_signature": "TS",
                            "thought_signature_origin": "gemini",
                        }
                    ]
                }
            ]
        )
        tagged = tag_credential("gemini", "TS")
        added = [e["item"] for e in events if e.get("type") == "response.output_item.added"]
        assert any(item.get("thought_signature") == tagged for item in added)
        snap = [o for o in snapshot if o["type"] == "function_call"]
        assert snap[0]["thought_signature"] == tagged


class TestStoredInputProvenance:
    """``conversation_to_input_items`` (the stored-input replay path) tags and
    dual-carries exactly like the client-facing formatter."""

    def test_reasoning_and_tool_credentials_ride_tagged(self):
        from llm_proxy.models import RedactedThinkingBlock as Redacted
        from llm_proxy.protocols.openresponses.serializer import conversation_to_input_items

        conversation = ConversationContext(
            messages=[
                Message(
                    role="assistant",
                    content=[
                        ThinkingBlock(
                            thinking="plan", signature="SIG", signature_origin="anthropic"
                        ),
                        Redacted(data="OPAQUE", signature_origin="anthropic"),
                        ToolUseBlock(
                            id="c1",
                            name="exec",
                            input={},
                            extra={"thought_signature": "TS"},
                            thought_signature_origin="gemini",
                        ),
                    ],
                )
            ]
        )
        items = conversation_to_input_items(conversation)
        reasoning = [i for i in items if i["type"] == "reasoning"]
        assert reasoning[0]["content"] == [{"type": "reasoning_text", "text": "plan"}]
        assert reasoning[0]["encrypted_content"] == tag_credential("anthropic", "SIG")
        assert reasoning[1]["encrypted_content"] == tag_credential("anthropic", "OPAQUE")
        calls = [i for i in items if i["type"] == "function_call"]
        assert calls[0]["thought_signature"] == tag_credential("gemini", "TS")


class TestTierEquivalence:
    """The two projections must reach the same credential decision.

    Same logical history — a tool turn carrying a foreign signature — expressed as
    (a) canonical blocks for the rebuilt tier and (b) a client wire body for the
    verbatim tiers. Both must drop the credential for a target that cannot admit it
    and both must keep it for the vendor that minted it.
    """

    def _blocks(self) -> list:
        return [
            ThinkingBlock(thinking="plan", signature="SIG", signature_origin="anthropic"),
            ToolUseBlock(id="c1", name="exec", input={}),
        ]

    def _anthropic_body(self) -> dict:
        return {
            "messages": [
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "thinking",
                            "thinking": "plan",
                            "signature": tag_credential("anthropic", "SIG"),
                        },
                        {"type": "tool_use", "id": "c1", "name": "exec", "input": {}},
                    ],
                }
            ]
        }

    def test_real_anthropic_hosts_its_own_signature_on_both_projections(self):
        kept = sanitize_blocks(self._blocks(), admission_for(ANTHROPIC, "anthropic"))
        assert kept[0].signature == "SIG"

        body = self._anthropic_body()
        sanitize_wire_body(body, wire=ANTHROPIC, admission=admission_for(ANTHROPIC, "anthropic"))
        assert body["messages"][0]["content"][0]["signature"] == "SIG"

    def test_a_tolerant_endpoint_drops_the_block_on_neither_projection(self):
        kept = sanitize_blocks(self._blocks(), admission_for(ANTHROPIC, "deepseek"))
        assert isinstance(kept[0], ThinkingBlock) and kept[0].signature is None

        body = self._anthropic_body()
        sanitize_wire_body(body, wire=ANTHROPIC, admission=admission_for(ANTHROPIC, "deepseek"))
        block = body["messages"][0]["content"][0]
        assert block["type"] == "thinking" and "signature" not in block

    def test_real_anthropic_drops_the_block_on_both_projections(self):
        foreign = [
            ThinkingBlock(thinking="plan", signature="GEM", signature_origin="gemini"),
            ToolUseBlock(id="c1", name="exec", input={}),
        ]
        kept = sanitize_blocks(foreign, admission_for(ANTHROPIC, "anthropic"))
        assert [type(block) for block in kept] == [ToolUseBlock]

        body = {
            "messages": [
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "thinking",
                            "thinking": "plan",
                            "signature": tag_credential("gemini", "GEM"),
                        },
                        {"type": "tool_use", "id": "c1", "name": "exec", "input": {}},
                    ],
                }
            ]
        }
        sanitize_wire_body(body, wire=ANTHROPIC, admission=admission_for(ANTHROPIC, "anthropic"))
        assert [b["type"] for b in body["messages"][0]["content"]] == ["tool_use"]
