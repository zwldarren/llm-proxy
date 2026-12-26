"""Message and ConversationContext for unified protocol format."""

from dataclasses import dataclass, field
from typing import Any, Literal

from llm_proxy.models.content_blocks import ContentBlock, TextBlock

RoleName = Literal["system", "developer"]


@dataclass
class SystemMessage:
    """System or developer message. Content is always a list of blocks for
    consistency with ``Message``; OpenAI allows ``name`` for disambiguation."""

    role: RoleName
    content: list[ContentBlock]
    name: str | None = None

    @classmethod
    def from_text(
        cls,
        role: RoleName,
        text: str,
        name: str | None = None,
    ) -> SystemMessage:
        return cls(
            role=role,
            content=[TextBlock(text=text)],
            name=name,
        )

    @property
    def text_content(self) -> str:
        return "".join(block.text for block in self.content if isinstance(block, TextBlock))


@dataclass
class Message:
    role: Literal["user", "assistant", "tool", "developer", "function", "system"]
    content: list[ContentBlock]
    name: str | None = None
    # OpenResponses assistant message phase ("commentary" | "final_answer"),
    # preserved so follow-up requests can resend it (spec 2026-04-24).
    phase: str | None = None
    # Message-level provider extras keyed by dialect. Anthropic mid-conversation
    # system messages carry ``clear_at`` and per-message ``output_config``, both
    # re-emitted verbatim on the rebuilt request path.
    anthropic_extra: dict[str, Any] | None = None
    # Provider-specific assistant fields that must survive a rebuild (Mistral
    # ``prefix: true``). Emitted only by dialects that document the field.
    provider_extra: dict[str, Any] | None = None

    @property
    def text_content(self) -> str:
        return "".join(block.text for block in self.content if isinstance(block, TextBlock))


@dataclass
class ConversationContext:
    """System/developer messages plus conversation messages."""

    system_messages: list[SystemMessage] = field(default_factory=list)
    messages: list[Message] = field(default_factory=list)
