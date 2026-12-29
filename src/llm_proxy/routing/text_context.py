"""Request-scoped, compute-once text facts for the routing pipeline.

One ``RoutingTextContext`` per ``classify()`` / ``route()`` call parses message
roles, latest user text, stripped text, bounded excerpt, character counts,
token estimates, structural features, substance scores and the closed-form
ask once, so ``classifier``, ``signals``, ``signal_tuning`` and ``api`` share
results instead of rescanning the same text.
"""

from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

from llm_proxy.routing.signal_tuning import (
    compact_structural_system_prompt,
    extract_closed_form_ask,
    strip_client_wrapper_blocks,
    substance_scores_from_features,
)
from llm_proxy.routing.structural import (
    DimensionScore,
    _structural_features_from_text,
    estimate_tokens,
    extract_unicode_block_features,
)

_FEATURE_BUDGET_HEAD_CHARS = 6000
_FEATURE_BUDGET_TAIL_CHARS = 2000


@lru_cache(maxsize=2048)
def bounded_feature_text(text: str) -> str:
    budget = _FEATURE_BUDGET_HEAD_CHARS + _FEATURE_BUDGET_TAIL_CHARS
    if len(text) <= budget:
        return text
    return text[:_FEATURE_BUDGET_HEAD_CHARS] + text[-_FEATURE_BUDGET_TAIL_CHARS:]


def _content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        has_multimodal = False
        for part in content:
            if isinstance(part, dict):
                p_type = part.get("type")
                if p_type in {"text", "input_text"}:
                    parts.append(str(part.get("text") or ""))
                elif p_type in {
                    "input_image",
                    "image",
                    "image_url",
                    "input_file",
                    "input_audio",
                    "input_video",
                }:
                    has_multimodal = True
                elif p_type == "tool_result":
                    inner = part.get("content", "")
                    if isinstance(inner, str):
                        parts.append(inner)
                    elif isinstance(inner, list):
                        for item in inner:
                            if isinstance(item, dict) and item.get("type") == "text":
                                parts.append(str(item.get("text") or ""))
            elif isinstance(part, str):
                parts.append(part)
            elif hasattr(part, "text"):
                parts.append(str(getattr(part, "text", "")))
        joined = " ".join(parts)
        if not joined and has_multimodal:
            return "[multimodal_content]"
        return joined
    if isinstance(content, dict):
        if content.get("type") == "text":
            return str(content.get("text") or "")
        return str(content.get("text") or content.get("image_url") or "")
    if content and hasattr(content, "text"):
        return str(getattr(content, "text", ""))
    return str(content) if content else ""


@dataclass(slots=True)
class RoutingTextContext:
    messages: list[dict[str, Any]]
    msg_count: int = 0
    user_turn_count: int = 0
    assistant_turn_count: int = 0
    tool_msg_count: int = 0
    tool_call_count: int = 0
    tool_result_count: int = 0
    has_tool_defs: bool = False
    has_system_prompt: bool = False
    latest_user_text: str = ""
    raw_user_text: str = ""
    stripped_user_text: str = ""
    system_prompt: str | None = None
    compact_system_prompt: str | None = None
    prior_user_texts: list[str] = field(default_factory=list)
    tool_result_texts: list[str] = field(default_factory=list)
    tool_names: list[str] = field(default_factory=list)
    user_turn_index: int = -1
    conversation_tokens: int = 0
    user_tokens: int = 0
    bounded_text: str = ""
    counts: Counter[str] = field(default_factory=Counter)
    full_token_estimate: int = 0
    structural_features: list[DimensionScore] = field(default_factory=list)
    unicode_blocks: dict[str, float] = field(default_factory=dict)
    text_substance: float = 0.0
    text_high_substance: float = 0.0
    closed_form_ask: str | None = None
    closed_form_max_context_tokens: int = 8000
    _closed_form_computed: bool = False
    _classifier_features: dict[str, float] | None = None

    @classmethod
    def from_messages(
        cls,
        messages: list[dict[str, Any]] | None,
        *,
        has_tool_defs: bool = False,
        closed_form_max_context_tokens: int = 8000,
    ) -> RoutingTextContext:
        ctx = cls(messages=messages or [], has_tool_defs=has_tool_defs)
        raw_last_user = ""
        sys_latest: str | None = None
        conv_tokens = 0
        user_turns: list[str] = []
        last_user_idx = -1

        for i, m in enumerate(ctx.messages):
            if not isinstance(m, dict):
                continue
            role = m.get("role")
            text = _content_to_text(m.get("content"))
            if role == "system":
                ctx.has_system_prompt = True
                if text.strip():
                    sys_latest = text
            elif role == "user":
                ctx.user_turn_count += 1
                last_user_idx = i
                raw_last_user = text
                user_turns.append(text)
            elif role == "tool" or m.get("tool_calls"):
                ctx.tool_msg_count += 1
            if role == "tool":
                ctx.tool_result_count += 1
                if text:
                    ctx.tool_result_texts.append(text)
            tc = m.get("tool_calls")
            if isinstance(tc, list) and tc:
                ctx.tool_call_count += len(tc)
                for call in tc:
                    fn = call.get("function") if isinstance(call, dict) else None
                    name = fn.get("name") if isinstance(fn, dict) else None
                    if name:
                        ctx.tool_names.append(str(name))
            conv_tokens += estimate_tokens(text) + 4

        ctx.msg_count = len(ctx.messages)
        ctx.conversation_tokens = conv_tokens
        ctx.assistant_turn_count = sum(
            1 for m in ctx.messages if isinstance(m, dict) and m.get("role") == "assistant"
        )
        ctx.user_turn_index = last_user_idx
        ctx.prior_user_texts = user_turns[:-1] if len(user_turns) > 1 else []
        ctx.raw_user_text = raw_last_user
        stripped = strip_client_wrapper_blocks(raw_last_user)
        ctx.stripped_user_text = stripped if stripped else raw_last_user
        ctx.latest_user_text = ctx.stripped_user_text
        ctx.system_prompt = sys_latest
        ctx.compact_system_prompt = compact_structural_system_prompt(sys_latest)
        ctx.user_tokens = estimate_tokens(ctx.stripped_user_text)
        ctx.bounded_text = bounded_feature_text(ctx.stripped_user_text)
        ctx.counts = Counter(ctx.bounded_text)
        ctx.full_token_estimate = estimate_tokens(ctx.stripped_user_text)
        ctx.closed_form_max_context_tokens = closed_form_max_context_tokens
        return ctx

    def ensure_closed_form_ask(self) -> str | None:
        if not self._closed_form_computed:
            from llm_proxy.routing.signal_tuning import RoutingSignalTuning

            tuning = RoutingSignalTuning(
                closed_form_max_context_tokens=self.closed_form_max_context_tokens
            )
            self.closed_form_ask = extract_closed_form_ask(self.stripped_user_text, tuning=tuning)
            self._closed_form_computed = True
        return self.closed_form_ask

    def classification_text_and_system(self) -> tuple[str, str | None]:
        ask = self.ensure_closed_form_ask()
        return (ask if ask is not None else self.stripped_user_text), self.compact_system_prompt

    def ensure_structural(self, classification_text: str | None = None) -> None:
        text = self.stripped_user_text if classification_text is None else classification_text
        if not text:
            self.structural_features = []
            self.unicode_blocks = extract_unicode_block_features("")
            self.text_substance, self.text_high_substance = 0.0, 0.0
            self._classifier_features = None
            return
        bounded = bounded_feature_text(text)
        full_toks = estimate_tokens(text)
        feats = _structural_features_from_text(bounded, full_toks)
        self.structural_features = feats
        from llm_proxy.routing.structural import _unicode_blocks_from_counts

        self.unicode_blocks = _unicode_blocks_from_counts(Counter(bounded))
        self.text_substance, self.text_high_substance = substance_scores_from_features(
            bounded, feats, full_toks
        )
        self._classifier_features = None

    def ensure_classifier_features(self) -> dict[str, float]:
        """The classifier feature vector for this context, built once."""
        if self._classifier_features is None:
            from llm_proxy.routing.classifier import _ensure_model_loaded, _features_from_scores

            _ensure_model_loaded()
            structural_scores = {d.name: d.score for d in self.structural_features}
            self._classifier_features = _features_from_scores(
                structural_scores, self.unicode_blocks, self.bounded_text
            )
        return self._classifier_features
