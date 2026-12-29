"""Unified audio request and response models."""

from dataclasses import dataclass, field
from typing import Any

from llm_proxy.models.internal import RequestMetadata
from llm_proxy.models.params import GenerationParams
from llm_proxy.models.tools import ToolDefinition
from llm_proxy.models.types import Usage


@dataclass
class InternalSpeechRequest:
    model: str
    input: str
    voice: str
    instructions: str | None = None
    response_format: str = "mp3"
    speed: float = 1.0
    stream_format: str | None = None
    stream: bool = False
    request_type: str = field(default="speech", init=False)
    request_id: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)
    tools: list[ToolDefinition] | None = None
    params: GenerationParams = field(default_factory=GenerationParams)
    metadata: RequestMetadata = field(default_factory=RequestMetadata)
    _raw_protocol_data: dict[str, Any] = field(default_factory=dict, repr=False)

    def raw_protocol_data(self) -> dict[str, Any]:
        return self._raw_protocol_data


@dataclass
class InternalSpeechResponse:
    content: bytes
    content_type: str = "audio/mpeg"
    request_id: str | None = None
    provider_info: dict[str, Any] = field(default_factory=dict)


@dataclass
class InternalTranscriptionRequest:
    model: str
    file: bytes
    filename: str
    language: str | None = None
    prompt: str | None = None
    response_format: str = "json"
    temperature: float = 0.0
    timestamp_granularities: list[str] | None = None
    include: list[str] | None = None
    chunking_strategy: str | dict[str, Any] | None = None
    languages: list[str] | None = None
    keywords: list[str] | None = None
    known_speaker_names: list[str] | None = None
    known_speaker_references: list[str] | None = None
    stream: bool = False
    request_type: str = field(default="transcription", init=False)
    request_id: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)
    tools: list[ToolDefinition] | None = None
    params: GenerationParams = field(default_factory=GenerationParams)
    metadata: RequestMetadata = field(default_factory=RequestMetadata)
    _raw_protocol_data: dict[str, Any] = field(default_factory=dict, repr=False)

    def raw_protocol_data(self) -> dict[str, Any]:
        return self._raw_protocol_data


@dataclass
class InternalTranscriptionResponse:
    text: str
    task: str | None = None
    language: str | None = None
    duration: float | None = None
    segments: list[dict[str, Any]] | None = None
    words: list[dict[str, Any]] | None = None
    logprobs: list[dict[str, Any]] | None = None
    languages: list[dict[str, Any]] | None = None
    usage: Usage | None = None
    request_id: str | None = None
    provider_info: dict[str, Any] = field(default_factory=dict)
    _response_format: str = field(default="json", repr=False)


@dataclass
class InternalTranslationRequest:
    model: str
    file: bytes
    filename: str
    prompt: str | None = None
    response_format: str = "json"
    temperature: float = 0.0
    request_type: str = field(default="translation", init=False)
    request_id: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)
    tools: list[ToolDefinition] | None = None
    params: GenerationParams = field(default_factory=GenerationParams)
    metadata: RequestMetadata = field(default_factory=RequestMetadata)
    stream: bool = False
    _raw_protocol_data: dict[str, Any] = field(default_factory=dict, repr=False)

    def raw_protocol_data(self) -> dict[str, Any]:
        return self._raw_protocol_data


@dataclass
class InternalTranslationResponse:
    text: str
    language: str = "english"
    duration: float | None = None
    segments: list[dict[str, Any]] | None = None
    usage: Usage | None = None
    request_id: str | None = None
    provider_info: dict[str, Any] = field(default_factory=dict)
    _response_format: str = field(default="json", repr=False)
