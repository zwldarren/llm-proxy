from typing import Any

import orjson

from llm_proxy.core.utils import generate_response_id
from llm_proxy.models import (
    ContentBlock,
    ImageBlock,
    InternalResponse,
    TextBlock,
    ThinkingBlock,
    ToolUseBlock,
)
from llm_proxy.models.embedding import (
    EmbeddingData,
    InternalEmbeddingResponse,
)
from llm_proxy.models.types import ChoiceLogprobs, ImageSource
from llm_proxy.serialization.ollama.metrics import extract_ollama_metrics
from llm_proxy.serialization.ollama.tool_utils import (
    normalize_logprob_entries,
    normalize_tool_calls,
)
from llm_proxy.serialization.usage import parse_usage as parse_wire_usage


class OllamaResponseParserMixin:
    def parse_provider_response(
        self,
        response: dict[str, Any],
        model: str | None = None,
        **kwargs: Any,
    ) -> InternalResponse:
        request_id: str | None = kwargs.get("request_id")
        logprobs: bool = kwargs.get("logprobs", False)
        raw_message = response.get("message")
        message = raw_message if isinstance(raw_message, dict) else {}
        content = message.get("content") or ""
        thinking = message.get("thinking")

        output: list[ContentBlock] = []

        # Thinking precedes answer text: Anthropic rendering preserves block
        # order (thinking is only valid before text) and streaming emits it
        # first, so non-streaming must match.
        if thinking and isinstance(thinking, str) and thinking.strip():
            output.append(ThinkingBlock(thinking=thinking))

        if content:
            output.append(TextBlock(text=content))

        if message.get("tool_calls"):
            tool_calls = normalize_tool_calls(
                message.get("tool_calls"),
                include_index=False,
                created_at=response.get("created_at"),
            )
            if tool_calls:
                for tc in tool_calls:
                    if isinstance(tc, dict):
                        fn_dict = tc.get("function", {})
                        args = _parse_tool_arguments_object(fn_dict.get("arguments", {}))
                        output.append(
                            ToolUseBlock(
                                id=tc.get("id", generate_response_id()),
                                name=fn_dict.get("name", ""),
                                input=args,
                            )
                        )

        done_reason = response.get("done_reason", "stop")
        valid_reasons = ("stop", "length", "tool_calls")
        finish_reason = done_reason if done_reason in valid_reasons else "stop"
        # Ollama ends a function-call turn with done_reason "stop", which makes
        # spec-strict agent clients never execute the tool; promote to the OpenAI
        # convention, as the streaming converter and Gemini parsers do.
        if finish_reason == "stop" and any(isinstance(b, ToolUseBlock) for b in output):
            finish_reason = "tool_calls"

        # Ollama also reports "load" and "unload" as done_reason; neither maps to
        # an OpenAI finish_reason, so the wire value falls back to "stop" while the
        # raw reason is preserved.
        provider_info: dict[str, Any] = {"provider": "ollama"}
        if done_reason:
            provider_info["done_reason"] = done_reason

        # One parse for the turn's counters (ADR-0025): the cache count is a
        # subset of the input total, which the seam clamps.
        usage = parse_wire_usage("ollama", response)

        response_id = response.get("id") or generate_response_id()

        duration_metrics = extract_ollama_metrics(response)
        if duration_metrics:
            provider_info["ollama_metrics"] = duration_metrics

        if message.get("images"):
            for img_data in message["images"]:
                output.append(
                    ImageBlock(
                        source=ImageSource(
                            type="base64",
                            data=img_data,
                            media_type=None,
                        )
                    )
                )

        logprobs_obj: ChoiceLogprobs | None = None
        if logprobs and response.get("logprobs"):
            entries = normalize_logprob_entries(response.get("logprobs"))
            if entries:
                logprobs_obj = ChoiceLogprobs(content=entries)

        return InternalResponse(
            id=response_id,
            model=model or "unknown",
            output=output,
            usage=usage,
            finish_reason=finish_reason,
            request_id=request_id,
            provider_info=provider_info,
            logprobs=logprobs_obj,
        )

    def parse_provider_embedding_response(
        self, response: dict[str, Any], model: str = ""
    ) -> InternalEmbeddingResponse:
        embeddings = response.get("embeddings", [])
        data_list: list[EmbeddingData] = []

        for index, embedding in enumerate(embeddings):
            data_list.append(EmbeddingData(embedding=embedding, index=index))

        # /api/embed reports prompt_eval_count only (no output tokens); the
        # dialect parser surfaces it as usage.
        usage = parse_wire_usage("ollama", response)

        return InternalEmbeddingResponse(
            model=response.get("model") or model,
            data=data_list,
            usage=usage,
        )

    # Tool-call and logprob normalization come from OllamaStreamingMixin via MRO
    # (serialization/ollama/streaming.py).


def _parse_tool_arguments_object(arguments: Any) -> dict[str, Any]:
    """Decode Ollama tool arguments into a JSON object, preserving malformed text."""
    if isinstance(arguments, dict):
        return arguments
    if not isinstance(arguments, str) or not arguments.strip():
        return {}
    try:
        parsed = orjson.loads(arguments)
    except orjson.JSONDecodeError:
        return {"_raw": arguments}
    return parsed if isinstance(parsed, dict) else {"_raw": parsed}
