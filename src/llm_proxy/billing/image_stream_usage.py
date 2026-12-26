"""Parse provider SSE chunks for image-generation billing data.

Supported wire shapes: OpenAI Images streaming (``image_generation.completed``/
``image_edit.completed`` events carrying ``usage``), Gemini generateContent
(``usageMetadata`` plus inlineData images), and Gemini Interactions (``step.delta``
image deltas plus ``interaction.completed`` usage).
"""

from typing import Any

from llm_proxy.models.types import PromptTokensDetails, Usage
from llm_proxy.observability.event_context import EventContext
from llm_proxy.serialization.usage import parse_usage as parse_wire_usage
from llm_proxy.streaming.sse_parse import iter_sse_data_events


class ImageStreamUsageTracker:
    def __init__(self) -> None:
        self._images_completed = 0
        self._usage: dict[str, Any] | None = None
        # The whole Gemini payload, not just its usageMetadata block: the intake
        # seam reads the candidates beside it for the grounding fact, which decides
        # whether tool-use prompt tokens are billed as input (ADR-0025).
        self._gemini_payload: dict[str, Any] | None = None
        # Interactions API usage (its own vocabulary: total_input_tokens, ...).
        self._interactions_usage: dict[str, Any] | None = None

    @property
    def images_completed(self) -> int:
        return self._images_completed

    @property
    def captured_usage(self) -> dict[str, Any] | None:
        return self._usage

    @property
    def gemini_usage(self) -> dict[str, Any] | None:
        if self._gemini_payload is None:
            return None
        usage = self._gemini_payload.get("usageMetadata")
        return usage if isinstance(usage, dict) else None

    @property
    def interactions_usage(self) -> dict[str, Any] | None:
        return self._interactions_usage

    def observe(self, chunk: Any) -> None:
        if not isinstance(chunk, str):
            return
        for _event_type, data in iter_sse_data_events(chunk):
            if isinstance(data, dict):
                self._observe_json(data)

    def _observe_json(self, data: dict[str, Any]) -> None:
        event_type = data.get("type")
        if event_type in {"image_generation.completed", "image_edit.completed"}:
            self._images_completed += 1
            usage = data.get("usage")
            if isinstance(usage, dict):
                self._usage = usage
            return

        # Gemini Interactions. Accept both discriminator keys: the API reference
        # uses ``event_type``, the migration guide ``type``.
        gemini_event = data.get("type") or data.get("event_type")
        if gemini_event == "step.delta":
            delta = data.get("delta")
            if isinstance(delta, dict) and delta.get("type") == "image" and delta.get("data"):
                self._images_completed += 1
            return
        if gemini_event == "interaction.completed":
            interaction = data.get("interaction")
            usage = interaction.get("usage") if isinstance(interaction, dict) else None
            if isinstance(usage, dict):
                self._interactions_usage = usage
            return

        gemini_usage = data.get("usageMetadata")
        if isinstance(gemini_usage, dict):
            self._gemini_payload = data
        candidates = data.get("candidates")
        if isinstance(candidates, list):
            for c in candidates:
                if isinstance(c, dict):
                    parts = c.get("content", {}).get("parts", [])
                    if isinstance(parts, list):
                        for p in parts:
                            if isinstance(p, dict):
                                inline = p.get("inlineData")
                                if (
                                    isinstance(inline, dict)
                                    and isinstance(inline.get("mimeType", ""), str)
                                    and inline["mimeType"].startswith("image/")
                                ):
                                    self._images_completed += 1

    def apply_to(self, ctx: EventContext) -> None:
        """Write captured billing data into an EventContext.

        Each dialect becomes a canonical record, so the merge rule that
        reconciles a turn's observations applies here too (ADR-0025).
        ``images_generated`` is the proxy's own count, so it stays a dimension.
        """
        if self._images_completed > 0:
            # Overwrite the request-side estimate with the provider's actual count.
            ctx.images_generated = self._images_completed

        usage = self._usage
        if isinstance(usage, dict):
            image_details = usage.get("input_tokens_details")
            details = image_details if isinstance(image_details, dict) else {}
            cost = usage.get("cost")
            provider_cost = (
                float(cost)
                if isinstance(cost, int | float) and not isinstance(cost, bool) and cost > 0
                else None
            )
            prompt_details = PromptTokensDetails(
                image_tokens=details.get("image_tokens"),
                text_tokens=details.get("text_tokens"),
                cached_tokens=details.get("cached_tokens"),
            )
            if all(value is None for value in vars(prompt_details).values()):
                prompt_details = None
            ctx.update_usage(
                Usage(
                    input_tokens=usage.get("input_tokens") or 0,
                    output_tokens=usage.get("output_tokens") or 0,
                    total_tokens=usage.get("total_tokens"),
                    prompt_tokens_details=prompt_details,
                    provider_reported_cost=provider_cost,
                )
            )
        elif self._interactions_usage is not None:
            iu = self._interactions_usage
            from llm_proxy.serialization.gemini_interactions.usage import (
                interactions_billable_token_counts,
                interactions_web_search_requests,
            )

            search_requests = interactions_web_search_requests(iu)
            input_tokens, output_tokens = interactions_billable_token_counts(
                iu, has_search_grounding=search_requests > 0
            )
            ctx.update_usage(
                Usage(
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    total_tokens=iu.get("total_tokens"),
                    cache_read_input_tokens=iu.get("total_cached_tokens") or None,
                    reasoning_tokens=iu.get("total_thought_tokens") or None,
                    web_search_requests=search_requests or None,
                )
            )
        elif self._gemini_payload is not None:
            # Through the same seam the response parsers use, so an image stream
            # and a JSON body bill the same wire shape the same way (ADR-0025).
            ctx.update_usage(parse_wire_usage("gemini", self._gemini_payload))
