"""Bridge between the Decisions and System One evaluation shapes.

Decisions (``/v1/decisions``) and System One (``/v1/systemone``) answer the same
primitives under different names and envelopes. A provider that speaks one can
serve the other endpoint by converting here; every lossy step is marked
``# lossy``. Both directions preserve ``model``, the shared pipeline fields and
the override markers so a bridged request stays field-policy-correct.
"""

import base64
import json
from typing import Any, Literal

from llm_proxy.core.exceptions import ValidationError
from llm_proxy.models.decisions import (
    InternalDecisionRequest,
    InternalDecisionResponse,
)
from llm_proxy.models.systemone import (
    InternalSystemOneRequest,
    InternalSystemOneResponse,
    SystemOneImageChannel,
)

#: System One keys questions in a map, so a Decisions question without a
#: ``name`` needs a synthetic key. The prefix is stripped on the way back; the
#: Decisions schema rejects it so a client name cannot collide with a synthetic
#: key (one question silently lost).
UNNAMED_KEY_PREFIX = "__unnamed_question_"


def _unnamed_key(index: int) -> str:
    return f"{UNNAMED_KEY_PREFIX}{index}"


def _json_text(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False)


def _question_name(question: dict[str, Any] | None) -> str | None:
    name = (question or {}).get("name")
    return name if isinstance(name, str) and name else None


def choice_key(value: Any) -> str:
    """Key a Decisions choice value for a System One ``criteria`` map.

    Decisions types its values (``true`` and ``"true"`` are distinct) while a
    criteria map is keyed by strings, so booleans become lowercase words and are
    restored by matching the request's own options.
    """
    if isinstance(value, bool):
        return "true" if value else "false"
    return value if isinstance(value, str) else str(value)


def _base64_from_data_url(value: Any) -> str | None:
    split = _split_data_url(value)
    return split[1] if split else None


#: Prefix of the placeholder strings TypeSafe substitutes for an image asset.
#: A fixed prefix keeps the body deterministic and clear of ordinary text.
ASSET_PLACEHOLDER_PREFIX = "llm-proxy-image-"

#: TypeSafe's asset format enum. Its image channel accepts PNG and JPEG only.
_ASSET_FORMATS: frozendict[str, str] = frozendict({"image/png": "png", "image/jpeg": "jpeg"})

#: One rendered piece of Decisions content: ``("text", text)`` or
#: ``("image", url)``, in request order.
_Segment = tuple[str, str]

#: Where a rendered image lands: the shared evidence (``state``, or Gemini's
#: ``input``) or one question's instructions.
_Place = Literal["input", "instructions"]


class _ImageSink:
    """Collect the images of one bridged request for a System One image channel.

    The channel decides where an image goes, not whether it survives: inline
    channels keep its position, ``images`` collects it for Ollama, ``None`` drops
    it knowingly. A ``content_parts`` question image joins the shared evidence.
    """

    def __init__(self, channel: SystemOneImageChannel | None) -> None:
        self.channel = channel
        self.images: list[str] = []
        self.assets: dict[str, Any] = {}
        #: Content blocks a question carried, for a channel whose questions take
        #: text only: they join the shared evidence every question is asked about.
        self.collected: list[dict[str, Any]] = []

    def takes_inline(self, place: _Place) -> bool:
        """Whether this channel places an image where it appears, at ``place``."""
        if self.channel == "content_parts":
            # Gemini takes question instructions as text only; only the shared
            # input keeps an image in position.
            return place == "input"
        return self.channel in ("state_parts", "assets")

    def inline_text(self, value: str) -> Any:
        """The element one text segment becomes when the content is placed inline.

        Every channel but ``content_parts`` keeps text as a plain string.
        """
        if value and self.channel == "content_parts":
            return {"type": "text", "text": value}
        return value

    def inline(self, data_url: str) -> Any:
        """Take one image, returning the element to place inline for it.

        Returns ``None`` for channels that do not carry images inline (the shared
        array has collected the payload; a channel-less upstream drops it).
        """
        if self.channel == "state_parts":
            return {"type": "image_url", "image_url": {"url": data_url}}
        if self.channel == "assets":
            placeholder, asset = _asset_for(data_url, len(self.assets) + 1)
            self.assets[placeholder] = asset
            return placeholder
        if self.channel == "content_parts":
            return _content_block_for(data_url)
        if self.channel == "images":
            payload = _base64_from_data_url(data_url)
            if payload is not None:
                self.images.append(payload)
        return None

    def collect(self, data_url: str) -> None:
        """Take one image a question carries, on a channel that takes none there."""
        if self.channel == "images":
            payload = _base64_from_data_url(data_url)
            if payload is not None:
                self.images.append(payload)
        elif self.channel == "content_parts":
            self.collected.append(_content_block_for(data_url))


def _content_block_for(data_url: str) -> dict[str, Any]:
    """Build one Gemini content block from an inline image data URL.

    Gemini takes media as ``data`` plus a ``mime_type``. A non-data-URL value has
    no media type to declare, and guessing one is worse than rejecting it.
    """
    split = _split_data_url(data_url)
    if split is None:
        raise ValidationError(
            message=(
                "Gemini content blocks take inline base64 data URLs; "
                f"got '{data_url[:32]}'. Inline the image or use a provider with "
                "a wider image channel."
            ),
            code="invalid_request_error",
            status_code=400,
        )
    media_type, payload = split
    return {"type": "image", "data": payload, "mime_type": media_type}


def _asset_for(data_url: str, index: int) -> tuple[str, dict[str, Any]]:
    split = _split_data_url(data_url)
    if split is None:
        raise ValidationError(
            message=(
                "TypeSafe image assets take inline base64 data URLs; "
                f"got '{data_url[:32]}'. Inline the image or use a provider with "
                "a wider image channel."
            ),
            code="invalid_request_error",
            status_code=400,
        )
    media_type, payload = split
    asset_format = _ASSET_FORMATS.get(media_type)
    if asset_format is None:
        raise ValidationError(
            message=(
                f"TypeSafe image assets accept PNG and JPEG only; got '{media_type}'. "
                "Re-encode the image or use a provider with a wider image channel."
            ),
            code="invalid_request_error",
            status_code=400,
        )
    return f"{ASSET_PLACEHOLDER_PREFIX}{index}", {
        "type": "image",
        "format": asset_format,
        "data_base64": payload,
    }


def _split_data_url(value: Any) -> tuple[str, str] | None:
    """Split an inline base64 data URL into its media type and payload."""
    if not isinstance(value, str) or not value.startswith("data:"):
        return None
    header, separator, payload = value.partition(",")
    if not separator or ";base64" not in header or not payload:
        return None
    media_type = header.removeprefix("data:").split(";", 1)[0]
    return media_type or "image/png", payload


def _content_segments(parts: Any) -> list[_Segment]:
    """Render one content-part array (a message's, or an output's) into segments."""
    if not isinstance(parts, list):
        return []
    segments: list[_Segment] = []
    for part in parts:
        if isinstance(part, str):
            segments.append(("text", part))
            continue
        if not isinstance(part, dict):
            segments.append(("text", _json_text(part)))
            continue
        kind = part.get("type")
        match kind:
            case "input_text" | "output_text" if isinstance(part.get("text"), str):
                segments.append(("text", part["text"]))
            case "refusal" if isinstance(part.get("refusal"), str):
                segments.append(("text", part["refusal"]))
            case "input_json":
                segments.append(("text", _json_text(part.get("data"))))
            case "input_image" if isinstance(part.get("image_url"), str):
                segments.append(("image", part["image_url"]))
            case _:
                segments.append(("text", _json_text(part)))
    return segments


def _decision_input_segments(payload: Any) -> list[_Segment]:
    """Flatten Decisions ``input`` into ordered text and image segments.

    A conversation is rendered in request order, with tool calls and their
    outputs as their own JSON (``# lossy``: System One has no field for them).
    """
    if isinstance(payload, str):
        return [("text", payload)]
    if not isinstance(payload, list):
        # The schema admits a string or a conversation only; anything else is
        # rendered as its JSON rather than dropped.
        return [("text", _json_text(payload))]

    segments: list[_Segment] = []
    for item in payload:
        if not isinstance(item, dict):
            segments.append(("text", _json_text(item)))
            continue
        content = item.get("content")
        if isinstance(content, str | list):
            segments.extend(
                [("text", content)] if isinstance(content, str) else _content_segments(content)
            )
        elif isinstance(item.get("output"), str | list):
            output = item["output"]
            segments.extend(
                [("text", output)] if isinstance(output, str) else _content_segments(output)
            )
        else:
            segments.append(("text", _json_text(item)))
    return segments


def _render_segments(segments: list[_Segment], sink: _ImageSink, place: _Place) -> Any:
    """Render segments for the upstream's channel and the place they land in.

    Text-only content stays a string; images on an inline channel become an array
    with the text between them. Other channels still offer each image to the sink.
    """
    texts = [value for kind, value in segments if kind == "text"]
    if not any(kind == "image" for kind, _ in segments):
        return "\n\n".join(texts)
    if not sink.takes_inline(place):
        for kind, value in segments:
            if kind == "image":
                sink.collect(value)
        return "\n\n".join(texts)
    rendered: list[Any] = []
    for kind, value in segments:
        if kind == "text":
            if value:
                rendered.append(sink.inline_text(value))
        else:
            rendered.append(sink.inline(value))
    return rendered


def _render_instructions(instructions: Any, sink: _ImageSink) -> Any:
    """Render a question's instructions for the upstream's channel.

    A string passes through; a part array is rendered like message content.
    """
    if isinstance(instructions, str):
        return instructions
    if not isinstance(instructions, list):
        # The schema admits a string or a part array; anything else is passed
        # through rather than dropped.
        return instructions
    return _render_segments(_content_segments(instructions), sink, place="instructions")


def _with_collected_media(state: Any, blocks: list[dict[str, Any]]) -> Any:
    """Append the content blocks a question carried to the shared evidence."""
    if isinstance(state, str):
        head = [{"type": "text", "text": state}] if state else []
        return [*head, *blocks]
    if isinstance(state, list):
        return [*state, *blocks]
    return [{"type": "text", "text": _json_text(state)}, *blocks]


def _score_instructions(instructions: Any, levels: list[dict[str, Any]]) -> Any:
    """Fold Decisions level descriptions into the System One instructions.

    System One echoes the level strings back as the answer legend, so descriptions
    can only live in the question text. ``# lossy``: placement only.
    """
    if not any(
        isinstance(level.get("description"), str) and level["description"] for level in levels
    ):
        return instructions
    lines = []
    for index, level in enumerate(levels):
        label = level.get("label")
        description = level.get("description")
        if isinstance(description, str) and description:
            lines.append(f"{index}. {label} — {description}")
        else:
            lines.append(f"{index}. {label}")
    rubric = "Levels, lowest to highest:\n" + "\n".join(lines)
    if isinstance(instructions, list):
        # Instructions that carry their own image stay an array; the rubric is
        # one more text block at the end.
        return [*instructions, rubric]
    return f"{instructions}\n\n{rubric}"


def _decision_question_to_systemone(question: dict[str, Any], sink: _ImageSink) -> dict[str, Any]:
    kind = question.get("type")
    instructions = _render_instructions(question.get("instructions"), sink)
    if kind == "predicate":
        # lossy: Decisions predicates carry no rubric, so the ``noul`` criteria
        # map is omitted rather than invented.
        return {"type": "noul", "instructions": instructions}
    if kind == "choice":
        criteria: dict[str, Any] = {}
        for option in question.get("choices") or []:
            if not isinstance(option, dict):
                continue
            criteria[choice_key(option.get("value"))] = option.get("description")
        return {"type": "choice", "instructions": instructions, "criteria": criteria}
    if kind == "score":
        levels = [level for level in question.get("levels") or [] if isinstance(level, dict)]
        return {
            "type": "score",
            "instructions": _score_instructions(instructions, levels),
            "criteria": [level.get("label") for level in levels],
        }
    # A question type System One cannot express is passed through unchanged, so
    # an upstream that understands it still receives the question.
    return dict(question)


def decisions_to_systemone_request(
    request: InternalDecisionRequest,
    image_channel: SystemOneImageChannel | None = None,
) -> InternalSystemOneRequest:
    """Convert a Decisions request into the System One request that answers it.

    ``image_channel`` is the target upstream's declaration; a channel-less upstream
    receives the text alone.
    """
    sink = _ImageSink(image_channel)
    state = _render_segments(_decision_input_segments(request.input), sink, place="input")
    questions: dict[str, Any] = {}
    for index, question in enumerate(request.questions):
        if not isinstance(question, dict):
            continue
        name = _question_name(question)
        questions[name or _unnamed_key(index)] = _decision_question_to_systemone(question, sink)
    if sink.collected:
        # An image a question carried on a channel whose questions take text:
        # it joins the shared evidence. # lossy: its position and question scoping.
        state = _with_collected_media(state, sink.collected)
    extra: dict[str, Any] = {}
    if sink.images:
        extra["images"] = sink.images
    if sink.assets:
        extra["assets"] = sink.assets
    return InternalSystemOneRequest(
        model=request.model,
        state=state,
        questions=questions,
        extra=extra,
        metadata=request.metadata,
        params=request.params,
        _override_injected_keys=set(request._override_injected_keys),
        user_facing_model=request.user_facing_model,
    )


def _question_for_answer(
    questions: list[Any], key: str, index: int
) -> tuple[dict[str, Any] | None, str | None]:
    """Find the Decisions question an answer belongs to.

    Prefers the answer key (the question's ``name`` or its synthetic key); the
    positional fallback serves an upstream that kept order but renamed keys.
    """
    for position, question in enumerate(questions):
        if not isinstance(question, dict):
            continue
        name = _question_name(question)
        if (name or _unnamed_key(position)) == key:
            return question, name
    if 0 <= index < len(questions) and isinstance(questions[index], dict):
        return questions[index], key
    return None, key


def _typed_choice_value(question: dict[str, Any] | None, value: Any) -> Any:
    """Restore a System One choice key to the typed value the client sent."""
    for option in (question or {}).get("choices") or []:
        if isinstance(option, dict) and choice_key(option.get("value")) == value:
            return option.get("value")
    return value


def _choice_probabilities(question: dict[str, Any] | None, raw: Any) -> list[dict[str, Any]]:
    if not isinstance(raw, dict):
        return []
    return [
        {"value": _typed_choice_value(question, key), "probability": probability}
        for key, probability in raw.items()
    ]


def _score_probabilities(
    question: dict[str, Any] | None, raw: Any, legend: Any
) -> list[dict[str, Any]]:
    """Convert System One's index-keyed score distribution into Decisions' array.

    Labels come from the question the client sent; the upstream's legend is the
    fallback for a level the question did not declare.
    """
    if not isinstance(raw, dict):
        return []
    levels = [level for level in (question or {}).get("levels") or [] if isinstance(level, dict)]
    legend = legend if isinstance(legend, dict) else {}
    probabilities: list[dict[str, Any]] = []
    for key, probability in raw.items():
        try:
            value = int(key)
        except TypeError, ValueError:
            continue
        label: str | None = None
        if 0 <= value < len(levels):
            declared = levels[value].get("label")
            if isinstance(declared, str):
                label = declared
        if label is None:
            reported = legend.get(str(key))
            label = reported if isinstance(reported, str) else str(key)
        probabilities.append({"value": value, "label": label, "probability": probability})
    return probabilities


def _systemone_answer_to_decision(
    raw: Any, question: dict[str, Any] | None, name: str | None
) -> dict[str, Any]:
    """Convert one System One answer into its Decisions form.

    ``name`` is always written, ``None`` for an unnamed question: the official
    response contract requires it on every completed answer.
    """
    if not isinstance(raw, dict):
        # A bare scalar from an upstream that omitted the answer envelope:
        # a predicate probability (number) or a choice value (string).
        numeric = isinstance(raw, (int, float)) and not isinstance(raw, bool)
        answer = (
            {"type": "predicate", "probability": raw}
            if numeric
            else {"type": "choice", "choice": raw}
        )
    elif raw.get("type") == "noul":
        answer = {"type": "predicate", "probability": raw.get("noul")}
    elif raw.get("type") == "choice":
        answer = {
            "type": "choice",
            "choice": _typed_choice_value(question, raw.get("choice")),
            "probabilities": _choice_probabilities(question, raw.get("probabilities")),
        }
        if raw.get("confidence") is not None:
            answer["confidence"] = raw["confidence"]
    elif raw.get("type") == "score":
        answer = {
            "type": "score",
            "score": raw.get("score"),
            "probabilities": _score_probabilities(
                question, raw.get("probabilities"), raw.get("legend")
            ),
        }
        if raw.get("confidence") is not None:
            answer["confidence"] = raw["confidence"]
    else:
        # Unknown or already-Decisions shape: pass it through rather than dropping
        # a question's answer.
        answer = dict(raw)
    answer["name"] = name
    return answer


def systemone_to_decisions_response(
    response: InternalSystemOneResponse, request: InternalDecisionRequest
) -> InternalDecisionResponse:
    """Convert the System One answers to a Decisions response.

    The wire promises one answer per question, in question order, so answers are
    looked up by key and unclaimed upstream answers are appended, never dropped.
    ``systemone_usage`` is dropped: it is not the Decisions usage shape.
    """
    answers: list[dict[str, Any]] = []
    claimed_keys: set[str] = set()
    for position, question in enumerate(request.questions):
        if not isinstance(question, dict):
            continue
        key = _question_name(question) or _unnamed_key(position)
        raw = response.answers.get(key)
        if raw is None:
            continue
        claimed_keys.add(key)
        answers.append(_systemone_answer_to_decision(raw, question, _question_name(question)))
    for index, (key, raw) in enumerate(response.answers.items()):
        if key in claimed_keys:
            continue
        question, name = _question_for_answer(request.questions, key, index)
        answers.append(_systemone_answer_to_decision(raw, question, name))
    return InternalDecisionResponse(
        model=response.model,
        answers=answers,
        usage=response.usage,
        id=response.id,
        provider=response.provider,
        request_id=response.request_id,
        provider_info={
            key: value for key, value in response.provider_info.items() if key != "systemone_usage"
        },
    )


def _noul_instructions(instructions: str, criteria: Any) -> str:
    """Fold a ``noul`` rubric into the instructions Decisions can carry.

    ``# lossy``: the ``predicate`` envelope has no rubric field.
    """
    if not isinstance(criteria, dict):
        return instructions
    parts = []
    for key in ("true", "false"):
        description = criteria.get(key)
        if isinstance(description, str) and description:
            parts.append(f"Answer {key} when: {description}")
    return f"{instructions}\n\n" + "\n".join(parts) if parts else instructions


def _level_from_systemone(entry: Any) -> dict[str, Any]:
    if isinstance(entry, str):
        return {"label": entry}
    if isinstance(entry, dict):
        label = entry.get("label")
        if isinstance(label, str):
            level: dict[str, Any] = {"label": label}
            description = entry.get("description")
            if isinstance(description, str):
                level["description"] = description
            return level
    # A structured level with no label: keep the whole thing readable as one.
    return {"label": _json_text(entry)}


def _systemone_question_to_decision(
    question: dict[str, Any], name: str, model: str
) -> dict[str, Any]:
    instructions = question.get("instructions")
    if not isinstance(instructions, str):
        # Decisions requires a string; System One accepts a structured payload
        # holding the question plus the data it references.
        instructions = _json_text(instructions)
    kind = question.get("type")
    criteria = question.get("criteria")
    if kind == "noul":
        return {
            "type": "predicate",
            "name": name,
            "instructions": _noul_instructions(instructions, criteria),
        }
    if kind == "choice":
        choices: list[dict[str, Any]] = []
        if isinstance(criteria, dict):
            for value, description in criteria.items():
                option: dict[str, Any] = {"value": value}
                if isinstance(description, str):
                    option["description"] = description
                choices.append(option)
        return {
            "type": "choice",
            "name": name,
            "instructions": instructions,
            "choices": choices,
        }
    if kind == "score":
        levels = (
            [_level_from_systemone(entry) for entry in criteria]
            if isinstance(criteria, list)
            else []
        )
        return {
            "type": "score",
            "name": name,
            "instructions": instructions,
            "levels": levels,
        }
    raise ValidationError(
        message=(
            f"Question '{name}' uses the System One '{kind}' type, which the Decisions "
            f"endpoint has no counterpart for, so model '{model}' cannot answer it "
            "through /v1/decisions. Send it to /v1/systemone on a provider that serves "
            "that question type."
        ),
        code="invalid_request_error",
        status_code=400,
    )


def _image_part(base64_data: str) -> dict[str, Any]:
    """Build an ``input_image`` part from raw base64.

    Decisions needs a data URL, so the media type is sniffed from the payload's
    magic bytes. ``# lossy``: an unrecognized format is declared PNG, which is
    what System One's own image channel assumes.
    """
    media_type = _sniff_image_media_type(base64_data)
    return {
        "type": "input_image",
        "image_url": f"data:{media_type};base64,{base64_data}",
    }


def _sniff_image_media_type(base64_data: str) -> str:
    """Identify an image's media type from the leading bytes of its base64.

    Only the first bytes are decoded, so a truncated payload still yields its
    magic number; an undecodable one falls back to PNG.
    """
    try:
        header = base64.b64decode(base64_data[:24], validate=False)
    except ValueError:
        # binascii.Error is a ValueError: bad padding or alphabet.
        return "image/png"
    if header.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if header.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if header.startswith(b"GIF8"):
        return "image/gif"
    if header[:4] == b"RIFF" and header[8:12] == b"WEBP":
        return "image/webp"
    return "image/png"


def systemone_to_decisions_request(request: InternalSystemOneRequest) -> InternalDecisionRequest:
    state = request.state if isinstance(request.state, str) else _json_text(request.state)
    # Ollama's raw-base64 ``images`` is the only System One image channel; the
    # other upstreams strip it under the unknown-fields policy, so images here
    # mean the request was addressed to an image-capable upstream.
    images = request.extra.get("images")
    image_parts = (
        [_image_part(entry) for entry in images if isinstance(entry, str)]
        if isinstance(images, list)
        else []
    )
    payload: Any = (
        [{"role": "user", "content": [{"type": "input_text", "text": state}, *image_parts]}]
        if image_parts
        else state
    )
    questions = [
        _systemone_question_to_decision(question, key, request.model)
        for key, question in request.questions.items()
        if isinstance(question, dict)
    ]
    return InternalDecisionRequest(
        model=request.model,
        input=payload,
        questions=questions,
        metadata=request.metadata,
        params=request.params,
        _override_injected_keys=set(request._override_injected_keys),
        user_facing_model=request.user_facing_model,
    )


def _decision_answer_to_systemone(
    answer: dict[str, Any], question: dict[str, Any] | None
) -> dict[str, Any]:
    kind = answer.get("type")
    if kind == "predicate":
        return {"type": "noul", "noul": answer.get("probability")}
    if kind == "choice":
        probabilities = {
            choice_key(entry.get("value")): entry.get("probability")
            for entry in answer.get("probabilities") or []
            if isinstance(entry, dict)
        }
        result: dict[str, Any] = {
            "type": "choice",
            "choice": choice_key(answer.get("choice")),
            "probabilities": probabilities,
        }
        if answer.get("confidence") is not None:
            result["confidence"] = answer["confidence"]
        return result
    if kind == "score":
        probabilities: dict[str, Any] = {}
        legend: dict[str, Any] = {}
        for entry in answer.get("probabilities") or []:
            if not isinstance(entry, dict):
                continue
            index = entry.get("value")
            probabilities[str(index)] = entry.get("probability")
            legend[str(index)] = entry.get("label")
        result = {
            "type": "score",
            "score": answer.get("score"),
            "probabilities": probabilities,
            "legend": legend,
        }
        if answer.get("confidence") is not None:
            result["confidence"] = answer["confidence"]
        return result
    # Refusal or an answer type System One does not model: passed through so the
    # client sees what the upstream gave. ``name`` moves to the map key.
    return {key: value for key, value in answer.items() if key != "name"}


def decisions_to_systemone_response(
    response: InternalDecisionResponse, request: InternalSystemOneRequest
) -> InternalSystemOneResponse:
    """Convert the Decisions answers to a System One response.

    Answers are keyed by the client's question ids, in the client's order;
    ``decisions_usage`` is dropped because the wire reports a flat pair.
    """
    keys = list(request.questions)
    answers: dict[str, Any] = {}
    for index, answer in enumerate(response.answers):
        if not isinstance(answer, dict):
            continue
        key = keys[index] if index < len(keys) else f"answer_{index}"
        question = request.questions.get(key)
        answers[key] = _decision_answer_to_systemone(
            answer, question if isinstance(question, dict) else None
        )
    return InternalSystemOneResponse(
        model=response.model,
        answers=answers,
        usage=response.usage,
        id=response.id,
        provider=response.provider,
        request_id=response.request_id,
        provider_info={
            key: value for key, value in response.provider_info.items() if key != "decisions_usage"
        },
    )


__all__ = [
    "ASSET_PLACEHOLDER_PREFIX",
    "UNNAMED_KEY_PREFIX",
    "choice_key",
    "decisions_to_systemone_request",
    "decisions_to_systemone_response",
    "systemone_to_decisions_request",
    "systemone_to_decisions_response",
]
