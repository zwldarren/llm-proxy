"""Signal B: structural text classifier wrapping ``ScriptAgnosticClassifier``.

Classifies the last user message from structural features, Unicode block
proportions and character n-grams; maps 3 tiers to 4 via the complexity score.
When the caller supplies a precomputed ``RoutingTextContext`` on the row
(``row["text_context"]``) the message scan, closed-form ask and compact system
prompt are reused instead of recomputed.
"""

from typing import TYPE_CHECKING, Any

from llm_proxy.routing.classifier import classify
from llm_proxy.routing.ensemble_policy import is_continuation_relay
from llm_proxy.routing.signal_tuning import (
    compact_structural_system_prompt,
    extract_closed_form_ask,
    strip_client_wrapper_blocks,
)
from llm_proxy.routing.signals.base import TierVote
from llm_proxy.routing.types import Tier

if TYPE_CHECKING:
    from llm_proxy.routing.text_context import RoutingTextContext


def _extract_latest_system_message(messages: list[dict[str, Any]]) -> str | None:
    for message in reversed(messages):
        if message.get("role") != "system":
            continue
        content = message.get("content", "")
        if isinstance(content, str) and content.strip():
            return content
    return None


def _compact_system_prompt_for_classification(messages: list[dict[str, Any]]) -> str | None:
    system_prompt = _extract_latest_system_message(messages)
    return compact_structural_system_prompt(system_prompt)


def _normalize_content(content: Any) -> str:
    """Normalize message content — handles string, list, and dataclass formats."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        has_multimodal = False
        for part in content:
            if isinstance(part, dict):
                part_type = part.get("type")
                if part_type == "text":
                    parts.append(part.get("text", ""))
                elif part_type in {
                    "input_image",
                    "image",
                    "image_url",
                    "input_file",
                    "input_audio",
                    "input_video",
                }:
                    has_multimodal = True
                elif part_type == "input_text":
                    parts.append(part.get("text", ""))
                elif part_type == "tool_result":
                    # Anthropic tool_result / OpenAI function_call_output shapes
                    result_content = part.get("content", "")
                    if isinstance(result_content, str):
                        parts.append(result_content)
                    elif isinstance(result_content, list):
                        for item in result_content:
                            if isinstance(item, dict) and item.get("type") == "text":
                                parts.append(item.get("text", ""))
            elif not isinstance(part, (dict, str)) and hasattr(part, "text"):
                parts.append(getattr(part, "text", ""))
            elif isinstance(part, str):
                parts.append(part)
        result = " ".join(parts)
        # Multimodal content with no text: add a marker so signals do not abstain
        if not result and has_multimodal:
            return "[multimodal_content]"
        return result
    # Single dataclass object with a text attribute (e.g. TextBlock)
    if not isinstance(content, (dict, str)) and hasattr(content, "text"):
        return str(getattr(content, "text", ""))
    if isinstance(content, dict):
        content_type = content.get("type")
        if content_type == "text":
            return content.get("text", "")
        if content_type in {"input_text", "input_image", "image", "image_url"}:
            return content.get("text", "") or content.get("image_url", "") or ""
        if content_type == "tool_result":
            result_content = content.get("content", "")
            if isinstance(result_content, str):
                return result_content
    return str(content) if content else ""


def extract_last_user_message(messages: list[dict[str, Any]]) -> str:
    for m in reversed(messages):
        if m.get("role") == "user":
            text = _normalize_content(m.get("content", ""))
            stripped = strip_client_wrapper_blocks(text)
            return stripped if stripped else text
    return ""


def _map_v1_to_v2_tier_id(tier: Tier | None, complexity: float) -> int | None:
    if tier is None:
        return None
    if tier is Tier.SIMPLE:
        return 0  # low
    if tier is Tier.MEDIUM:
        return 1  # mid
    # COMPLEX → split into mid_high vs high based on complexity
    if complexity >= 0.80:
        return 3  # high
    return 2  # mid_high


class StructuralSignal:
    """Predict tier from text structure using v1's learned classifier."""

    def _resolve_text_and_system(self, row: dict[str, Any]) -> tuple[str, str, str | None]:
        """Return ``(latest_user_text, classification_text, system_prompt)``."""
        ctx: RoutingTextContext | None = row.get("text_context")
        if ctx is not None:
            latest = ctx.latest_user_text
            classification_text, system_prompt = ctx.classification_text_and_system()
            return latest, classification_text, system_prompt

        messages = row.get("messages", [])
        text = extract_last_user_message(messages)
        # Signal B is intended to classify the current user ask. Claude Code
        # injects a large system prompt and tool scaffold into every request;
        # including all of that text makes trivial prompts like "hello" look
        # complex. Short system constraints still matter, e.g. JSON output.
        system_prompt = _compact_system_prompt_for_classification(messages)
        # The same volume-does-not-imply-difficulty argument applies to the
        # user turn: when a message's bulk is reference material terminated by
        # a closed-form ask (yes/no directive, lettered options), classify the
        # ask — the selection it demands — not the corpus it cites.
        classification_text = extract_closed_form_ask(text) or text
        return text, classification_text, system_prompt

    def _predict_from_parts(
        self,
        latest_text: str,
        classification_text: str,
        system_prompt: str | None,
        row_ctx: RoutingTextContext | None = None,
    ) -> tuple[TierVote, float]:
        if not latest_text.strip() and not classification_text.strip():
            return TierVote(tier_id=None, confidence=0.0), 0.0
        # A bare tool-loop continuation carries no ask of its own; the pending
        # tool chain (MetadataSignal) owns its complexity.
        if is_continuation_relay(latest_text):
            return TierVote(tier_id=None, confidence=0.0), 0.0
        if not classification_text.strip():
            classification_text = latest_text

        precomputed = None
        pre_tokens = None
        if (
            row_ctx is not None
            and not system_prompt
            and classification_text == row_ctx.stripped_user_text
        ):
            row_ctx.ensure_structural(classification_text)
            precomputed = row_ctx.ensure_classifier_features()
            pre_tokens = row_ctx.full_token_estimate
        result = classify(
            classification_text,
            system_prompt=system_prompt,
            precomputed_features=precomputed,
            precomputed_tokens=pre_tokens,
        )
        tier_id = _map_v1_to_v2_tier_id(result.tier, result.complexity)
        confidence = max(0.0, min(1.0, result.confidence))

        # Dampen confidence for very short prompts — structural features
        # are unreliable when there's little text to analyze.
        # Use word count for Latin scripts, character count for CJK.
        length_text = (
            classification_text
            if not system_prompt
            else f"{system_prompt}\n\n{classification_text}"
        )
        word_count = len(length_text.split())
        if word_count <= 2 and len(length_text) > 15:
            # CJK or no-space script: use character length instead
            word_count = len(length_text) // 3  # rough CJK word estimate
        if word_count <= 8:
            confidence = min(confidence, 0.50)
        elif word_count <= 15:
            confidence = min(confidence, 0.70)
        if system_prompt and tier_id is not None and tier_id >= 1:
            confidence = max(confidence, 0.70)

        return TierVote(tier_id=tier_id, confidence=confidence), float(result.complexity)

    def predict_details(self, row: dict[str, Any]) -> tuple[TierVote, float]:
        """Return ``(vote, classifier_complexity)`` for continuous blending.

        ``vote`` is the same object :meth:`predict` returns; the complexity
        score is the classifier's scalar difficulty (0..1) that mapped onto the
        v2 tier, exposed so callers can blend signals continuously.
        """
        latest_text, classification_text, system_prompt = self._resolve_text_and_system(row)
        return self._predict_from_parts(
            latest_text, classification_text, system_prompt, row.get("text_context")
        )

    def predict_with_details(self, row: dict[str, Any]) -> tuple[TierVote, float, str]:
        """Return ``(vote, classifier_complexity, classification_text)``."""
        latest_text, classification_text, system_prompt = self._resolve_text_and_system(row)
        vote, complexity = self._predict_from_parts(
            latest_text, classification_text, system_prompt, row.get("text_context")
        )
        return vote, complexity, classification_text or latest_text

    def predict(self, row: dict[str, Any]) -> TierVote:
        vote, _complexity = self.predict_details(row)
        return vote
