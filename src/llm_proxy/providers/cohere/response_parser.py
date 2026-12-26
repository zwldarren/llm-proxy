import json
from typing import Any

from llm_proxy.models import (
    ContentBlock,
    InternalResponse,
    TextBlock,
    ThinkingBlock,
    ToolUseBlock,
)
from llm_proxy.models.types import ChoiceLogprobs, TokenLogprob
from llm_proxy.serialization.usage import parse_usage as parse_wire_usage

#: Cohere's documented ``finish_reason`` enum, onto the canonical OpenAI
#: vocabulary. ``ERROR`` and ``TIMEOUT`` are upstream failures rather than generation
#: stops: the raw value stays in ``provider_info`` and the status flips, while the
#: client-facing reason stays inside the OpenAI enum.
COHERE_TO_OPENAI_FINISH_REASONS: frozendict[str, str] = frozendict(
    {
        "COMPLETE": "stop",
        "STOP_SEQUENCE": "stop_sequence",
        "MAX_TOKENS": "length",
        "TOOL_CALL": "tool_calls",
        "ERROR": "stop",
        "TIMEOUT": "length",
    }
)

#: Finish reasons that mean the turn did not end normally.
_COHERE_ERROR_REASONS = frozenset({"ERROR"})
_COHERE_INCOMPLETE_REASONS = frozenset({"TIMEOUT", "MAX_TOKENS"})


class CohereResponseParserMixin:
    def parse_provider_response(
        self, response: dict[str, Any], model: str | None = None, **kwargs: Any
    ) -> InternalResponse:
        raw_message = response.get("message")
        message = raw_message if isinstance(raw_message, dict) else {}
        content = message.get("content", [])
        output: list[ContentBlock] = []
        # Citations name their content block by index; keep the text blocks
        # addressable so each citation lands on the block it cites.
        text_blocks: dict[int, TextBlock] = {}

        if isinstance(content, str):
            # v2 accepts a bare string for an all-text answer; both shapes are read.
            text = TextBlock(text=content)
            output.append(text)
            text_blocks[0] = text
        for index, item in enumerate(content if isinstance(content, list) else []):
            match item:
                case {"type": "text", "text": str(text)}:
                    block = TextBlock(text=text)
                    text_blocks[index] = block
                    output.append(block)
                case {"type": "thinking", "thinking": str(thinking)}:
                    output.append(ThinkingBlock(thinking=thinking))

        tool_plan = message.get("tool_plan")
        # The plan arrives once per turn, ahead of the calls it describes, so it is
        # parked on the first call rather than repeated on every one.
        plan = tool_plan if isinstance(tool_plan, str) and tool_plan else None
        plan_extra = {"cohere_tool_plan": plan} if plan else {}
        tool_calls = message.get("tool_calls")
        for call in tool_calls if isinstance(tool_calls, list) else []:
            if not isinstance(call, dict):
                continue
            function = call.get("function") or {}
            output.append(
                ToolUseBlock(
                    id=str(call.get("id") or ""),
                    name=str(function.get("name") or ""),
                    input=_parse_arguments(function.get("arguments")),
                    extra=plan_extra,
                )
            )
            plan_extra = {}

        if plan:
            insert_at = 0
            for block in output:
                if not isinstance(block, ThinkingBlock):
                    break
                insert_at += 1
            output.insert(insert_at, ThinkingBlock(thinking=plan))

        self._attach_citations(output, message.get("citations"), text_blocks)

        raw_reason = response.get("finish_reason")
        finish_reason = COHERE_TO_OPENAI_FINISH_REASONS.get(raw_reason or "")
        provider_info: dict[str, Any] = {"provider": "cohere"}
        if raw_reason:
            provider_info["cohere_finish_reason"] = raw_reason
        for key in ("meta", "logprobs"):
            value = response.get(key)
            if value:
                provider_info[f"cohere_{key}"] = value

        return InternalResponse(
            id=str(response.get("id") or ""),
            model=model or "",
            output=output,
            usage=parse_wire_usage("cohere", response),
            status=(
                "error"
                if raw_reason in _COHERE_ERROR_REASONS
                else "incomplete"
                if raw_reason in _COHERE_INCOMPLETE_REASONS
                else "completed"
            ),
            finish_reason=finish_reason,
            request_id=kwargs.get("request_id"),
            provider_info=provider_info,
            logprobs=normalize_cohere_logprobs(response.get("logprobs")),
        )

    @staticmethod
    def _attach_citations(
        output: list[ContentBlock],
        citations: Any,
        text_blocks: dict[int, TextBlock],
    ) -> None:
        """Fold Cohere's citations onto the text block each one cites.

        A citation carries ``content_index``, so it rides the same ``TextBlock.citations``
        slot an Anthropic/OpenAI citation arrives in and the protocol formatter can
        re-emit it without knowing where it came from.
        """
        if not isinstance(citations, list) or not citations:
            return
        fallback = next((block for block in output if isinstance(block, TextBlock)), None)
        for citation in citations:
            if not isinstance(citation, dict):
                continue
            index = citation.get("content_index")
            if isinstance(index, int) and not isinstance(index, bool):
                target = text_blocks.get(index)
            else:
                target = fallback
            if target is None:
                continue
            normalized = normalize_cohere_citation(citation)
            if normalized is None:
                continue
            target.citations = [*(target.citations or []), normalized]


def normalize_cohere_citation(citation: Any) -> dict[str, Any] | None:
    """Translate one Cohere citation into the shared citation vocabulary.

    Thinking/plan citations do not cite answer text and are dropped; text
    citations become ``url_citation`` when a source names a URL, otherwise an
    Anthropic-shaped ``char_location`` that every protocol formatter understands.
    """
    if not isinstance(citation, dict) or not citation:
        return None
    citation_type = citation.get("type")
    if isinstance(citation_type, str) and citation_type:
        if citation_type.upper() in ("THINKING_CONTENT", "PLAN"):
            return None
        if citation_type.upper() != "TEXT_CONTENT":
            return None

    sources = citation.get("sources")
    first_source: dict[str, Any] = (
        sources[0] if isinstance(sources, list) and sources and isinstance(sources[0], dict) else {}
    )
    raw_document = first_source.get("document")
    document: dict[str, Any] = raw_document if isinstance(raw_document, dict) else {}
    title = first_source.get("title") or document.get("title") or document.get("name") or ""
    url = (
        first_source.get("url")
        or document.get("url")
        or first_source.get("uri")
        or document.get("uri")
    )
    start = citation.get("start")
    start = start if isinstance(start, int) and not isinstance(start, bool) else 0
    end = citation.get("end")
    end = end if isinstance(end, int) and not isinstance(end, bool) else start
    text = citation.get("text") if isinstance(citation.get("text"), str) else ""

    if isinstance(url, str) and url:
        return {
            "type": "url_citation",
            "url_citation": {
                "start_index": start,
                "end_index": end,
                "url": url,
                "title": title if isinstance(title, str) else "",
            },
        }

    raw_id = first_source.get("id") or document.get("id")
    document_index = 0
    if isinstance(raw_id, int) and not isinstance(raw_id, bool):
        document_index = raw_id
    elif isinstance(raw_id, str) and raw_id:
        suffix = raw_id.rsplit(":", 1)[-1]
        if suffix.isdigit():
            document_index = int(suffix)
    return {
        "type": "char_location",
        "cited_text": text,
        "document_index": document_index,
        "document_title": title if isinstance(title, str) else "",
        "start_char_index": start,
        "end_char_index": end,
    }


def normalize_cohere_logprobs(raw: Any) -> ChoiceLogprobs | None:
    """Convert Cohere ``LogprobItem`` entries into canonical token logprobs."""
    if isinstance(raw, dict):
        raw = [raw]
    if not isinstance(raw, list) or not raw:
        return None
    tokens: list[TokenLogprob] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        token_ids = item.get("token_ids") if isinstance(item.get("token_ids"), list) else []
        values = item.get("logprobs") if isinstance(item.get("logprobs"), list) else []
        text = item.get("text") if isinstance(item.get("text"), str) else None
        count = max(len(token_ids), len(values), 1 if text else 0)
        for index in range(count):
            value = values[index] if index < len(values) else 0.0
            if isinstance(value, bool) or not isinstance(value, int | float):
                value = 0.0
            token_id = token_ids[index] if index < len(token_ids) else None
            if count == 1 and text is not None:
                token = text
            elif token_id is not None:
                token = str(token_id)
            else:
                token = text or ""
            tokens.append(TokenLogprob(token=token, logprob=float(value)))
    return ChoiceLogprobs(content=tokens) if tokens else None


def cohere_logprobs_wire(raw: Any) -> dict[str, Any] | None:
    """Cohere logprobs as the OpenAI streaming choice ``logprobs`` payload."""
    parsed = normalize_cohere_logprobs(raw)
    if parsed is None or not parsed.content:
        return None
    return {
        "content": [{"token": token.token, "logprob": token.logprob} for token in parsed.content]
    }


def _parse_arguments(arguments: Any) -> dict[str, Any]:
    """Decode a tool call's ``arguments`` string; v2 always sends JSON text.

    A malformed payload surfaces as a single ``_raw`` key rather than being dropped
    or raised: the call's id and name are still valid.
    """
    if isinstance(arguments, dict):
        return arguments
    if not isinstance(arguments, str) or not arguments:
        return {}
    try:
        parsed = json.loads(arguments)
    except ValueError:
        return {"_raw": arguments}
    return parsed if isinstance(parsed, dict) else {"_raw": parsed}


__all__ = [
    "CohereResponseParserMixin",
    "COHERE_TO_OPENAI_FINISH_REASONS",
    "cohere_logprobs_wire",
    "normalize_cohere_citation",
    "normalize_cohere_logprobs",
]
