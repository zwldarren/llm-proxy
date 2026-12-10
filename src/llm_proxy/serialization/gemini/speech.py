"""Shared helpers for Gemini text-to-speech support.

Gemini TTS models generate audio through ``generateContent`` with
``generationConfig.responseModalities = ["AUDIO"]`` and a ``speechConfig``, and
return base64 raw PCM (``audio/L16;codec=pcm;rate=24000``) in ``inlineData``
parts. This module is the single source for voice resolution, ``speechConfig``
construction, MIME parsing and WAV wrapping; the chat path
(``request_builder``) and the speech path (``GeminiAdapter.speech``) both build
on it.
"""

import struct
from contextlib import suppress
from typing import Any

# The 30 prebuilt voices supported by Gemini TTS models.
GEMINI_TTS_VOICES: tuple[str, ...] = (
    "Zephyr",
    "Puck",
    "Charon",
    "Kore",
    "Fenrir",
    "Leda",
    "Orus",
    "Aoede",
    "Callirrhoe",
    "Autonoe",
    "Enceladus",
    "Iapetus",
    "Umbriel",
    "Algieba",
    "Despina",
    "Erinome",
    "Algenib",
    "Rasalgethi",
    "Laomedeia",
    "Achernar",
    "Alnilam",
    "Schedar",
    "Gacrux",
    "Pulcherrima",
    "Achird",
    "Zubenelgenubi",
    "Vindemiatrix",
    "Sadachbia",
    "Sadaltager",
    "Sulafat",
)

DEFAULT_GEMINI_VOICE = "Kore"

# OpenAI voice names mapped to Gemini voices with a similar character; anything
# unknown falls back to DEFAULT_GEMINI_VOICE.
_OPENAI_TO_GEMINI_VOICE: frozendict[str, str] = frozendict(
    {
        "alloy": "Kore",  # neutral, firm
        "ash": "Charon",  # informative
        "ballad": "Leda",  # youthful
        "coral": "Aoede",  # breezy
        "echo": "Orus",  # firm
        "fable": "Puck",  # upbeat
        "nova": "Sulafat",  # warm
        "onyx": "Algenib",  # gravelly, deep
        "sage": "Despina",  # smooth
        "shimmer": "Vindemiatrix",  # gentle
        "verse": "Schedar",  # even
    }
)


def resolve_voice(voice: str | None) -> str:
    """Resolve a client voice name to a Gemini prebuilt voice, matching Gemini
    names case-insensitively and falling back to ``DEFAULT_GEMINI_VOICE``.
    """
    if not voice:
        return DEFAULT_GEMINI_VOICE
    lowered = voice.strip().lower()
    for gemini_voice in GEMINI_TTS_VOICES:
        if gemini_voice.lower() == lowered:
            return gemini_voice
    return _OPENAI_TO_GEMINI_VOICE.get(lowered, DEFAULT_GEMINI_VOICE)


def build_speech_config(
    voice: str | None = None,
    *,
    language_code: str | None = None,
) -> dict[str, Any]:
    """Build a single-speaker ``speechConfig``:
    ``{"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": ...}}}``.
    """
    config: dict[str, Any] = {
        "voiceConfig": {"prebuiltVoiceConfig": {"voiceName": resolve_voice(voice)}}
    }
    if language_code:
        config["languageCode"] = language_code
    return config


def is_gemini_tts_model(model: str | None) -> bool:
    """Whether *model* is a Gemini TTS model (``-tts`` in the id)."""
    if not model:
        return False
    return "-tts" in model.lower()


DEFAULT_SAMPLE_RATE = 24000


def parse_audio_mime(mime_type: str | None) -> tuple[str, int]:
    """Parse ``audio/L16;codec=pcm;rate=24000`` into ``(base type, sample rate)``;
    a missing or unparseable rate falls back to ``DEFAULT_SAMPLE_RATE``.
    """
    if not mime_type:
        return "audio/l16", DEFAULT_SAMPLE_RATE
    parts = [p.strip() for p in mime_type.split(";")]
    base = parts[0].lower()
    rate = DEFAULT_SAMPLE_RATE
    for param in parts[1:]:
        key, _, value = param.partition("=")
        if key.strip().lower() == "rate":
            with suppress(ValueError):
                rate = int(value.strip())
    return base, rate


def wav_header(
    data_size: int | None,
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    channels: int = 1,
    sample_width: int = 2,
) -> bytes:
    """Build a 44-byte RIFF/WAV header for 16-bit PCM data.

    ``data_size=None`` yields a streaming header whose size fields are
    ``0xFFFFFFFF``, which players accept for chunked playback.
    """
    # Both size fields must carry the "unknown" marker: computing RIFF size + 36
    # would wrap around to 35, an invalid header some players reject.
    riff_size = 0xFFFFFFFF if data_size is None else (data_size + 36) & 0xFFFFFFFF
    byte_rate = sample_rate * channels * sample_width
    block_align = channels * sample_width
    return (
        b"RIFF"
        + struct.pack("<I", riff_size)
        + b"WAVE"
        + b"fmt "
        + struct.pack(
            "<IHHIIHH", 16, 1, channels, sample_rate, byte_rate, block_align, 8 * sample_width
        )
        + b"data"
        + struct.pack("<I", 0xFFFFFFFF if data_size is None else data_size)
    )


def pcm_to_wav(
    pcm: bytes,
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    channels: int = 1,
    sample_width: int = 2,
) -> bytes:
    return (
        wav_header(len(pcm), sample_rate=sample_rate, channels=channels, sample_width=sample_width)
        + pcm
    )


__all__ = [
    "DEFAULT_GEMINI_VOICE",
    "DEFAULT_SAMPLE_RATE",
    "GEMINI_TTS_VOICES",
    "build_speech_config",
    "is_gemini_tts_model",
    "parse_audio_mime",
    "pcm_to_wav",
    "resolve_voice",
    "wav_header",
]
