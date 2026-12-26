"""Content emission for OpenResponses streaming: type transitions and their SSE events."""

from typing import Any

from llm_proxy.models.tools import is_web_search_tool_name
from llm_proxy.protocols.openresponses.serializer import (
    match_custom_tool_name,
    normalize_responses_annotation,
)
from llm_proxy.protocols.openresponses.streaming_events import StreamingEventFactory
from llm_proxy.serialization.responses_toolkit import generate_item_id

# Item types that carry tool calls rather than text. Text/reasoning deltas must
# never be attributed to them, so an open tool-call item is closed first.
_TOOL_CALL_ITEM_TYPES = (
    "function_call",
    "custom_tool_call",
    "web_search_call",
    "tool_search_call",
)


class StreamingContentEmitter:
    """Emit content events for reasoning/text/refusal, tracking item positions in the state."""

    def __init__(
        self,
        state: Any,  # OpenResponsesStreamingState - avoids circular import
        factory: StreamingEventFactory,
    ) -> None:
        self.state = state
        self._factory = factory

    def _emit_reasoning_content(self, content: str, *, is_summary: bool = False) -> str:
        if is_summary:
            return self._emit_reasoning_summary_content(content)
        return self._emit_content(content, "reasoning_text")

    def _emit_reasoning_summary_content(self, content: str) -> str:
        """Emit a reasoning summary delta without mixing it into raw content."""
        events = ""
        item_idx = self.state.current_item_index
        if item_idx not in self.state.pending_items:
            pending_entry = {"id": generate_item_id(), "type": "reasoning"}
            self.state.pending_items[item_idx] = pending_entry
            events += self._factory._create_output_item_added_event(
                item_id=pending_entry["id"],
                item_type="reasoning",
            )
        key = (item_idx, 0)
        item_id = self.state.pending_items[item_idx]["id"]
        if key not in self.state.reasoning_summary_text:
            self.state.reasoning_summary_text[key] = ""
            events += self._factory._create_reasoning_summary_part_added_event(
                item_index=item_idx,
                summary_index=0,
                item_id=item_id,
            )
        self.state.reasoning_summary_text[key] += content
        events += self._factory._create_reasoning_summary_text_delta_event(
            item_index=item_idx,
            summary_index=0,
            text=content,
            item_id=item_id,
        )
        return events

    def _emit_text_content(self, content: str) -> str:
        return self._emit_content(content, "output_text")

    def _emit_refusal_content(self, content: str) -> str:
        return self._emit_content(content, "refusal")

    def _emit_annotations(self, annotations: list[Any]) -> str:
        """Buffer annotations until the target content part is open, then emit them."""
        item_idx = self.state.current_item_index
        content_idx = self.state.current_content_index.get(item_idx, 0)
        key = (item_idx, content_idx)
        bucket: list[dict[str, Any]] = self.state.accumulated_annotations.setdefault(key, [])
        for annotation in annotations:
            if isinstance(annotation, dict):
                bucket.append(normalize_responses_annotation(annotation) or annotation)
        if key not in self.state.accumulated_text:
            return ""
        pending_item = self.state.pending_items.get(item_idx)
        if pending_item is None:
            return ""
        return self._flush_annotation_events(item_idx, content_idx, key, pending_item["id"])

    def _flush_annotation_events(
        self, item_idx: int, content_idx: int, key: tuple[int, int], item_id: str
    ) -> str:
        bucket = self.state.accumulated_annotations.get(key, [])
        emitted = self.state.emitted_annotation_count.get(key, 0)
        events = ""
        for index in range(emitted, len(bucket)):
            events += self._factory._create_annotation_added_event(
                item_index=item_idx,
                content_index=content_idx,
                annotation_index=index,
                annotation=bucket[index],
                item_id=item_id,
            )
        self.state.emitted_annotation_count[key] = len(bucket)
        return events

    def _emit_audio(self, audio: dict[str, Any]) -> str:
        """Emit the native ``output_audio`` item's delta events.

        Audio cannot ride a message item (``ResponseOutputMessage.content`` is text or
        refusal), so an open content item is closed first and the audio item keeps its
        slot for the rest of the turn.
        """
        data = audio.get("data")
        transcript = audio.get("transcript")
        data = data if isinstance(data, str) else ""
        transcript = transcript if isinstance(transcript, str) else ""
        if not data and not transcript:
            return ""

        events = ""
        item_idx = self.state.audio_item_index
        if item_idx is None:
            if self.state.current_item_index in self.state.pending_items:
                events += self._close_current_item()
            item_idx = self.state.current_item_index
            self.state.audio_item_index = item_idx
            self.state.pending_items[item_idx] = {
                "id": generate_item_id(),
                "type": "output_audio",
            }
            self.state.accumulated_audio[item_idx] = {"data": "", "transcript": ""}
            events += self._factory._create_output_item_added_event(
                item_id=self.state.pending_items[item_idx]["id"],
                item_type="output_audio",
                item_index=item_idx,
            )
            # Text that resumes later opens a fresh item instead of appending to
            # the audio one.
            self.state.current_item_index += 1
        elif self.state.current_item_index in self.state.pending_items:
            # Text opened after the audio item: close it so the audio lane stays
            # its own item and the two never interleave.
            events += self._close_current_item()

        bucket = self.state.accumulated_audio[item_idx]
        if data:
            bucket["data"] += data
            events += self._factory._create_audio_delta_event(data)
        if transcript:
            bucket["transcript"] += transcript
            events += self._factory._create_audio_transcript_delta_event(transcript)
        return events

    def _close_audio_item(self, item_idx: int, status: str = "completed") -> str:
        """Emit the ``output_audio`` item's terminal events, once."""
        item = self.state.pending_items.get(item_idx)
        if item is None or item_idx in self.state.closed_items:
            return ""
        events = self._factory._create_audio_done_event()
        if self.state.accumulated_audio.get(item_idx, {}).get("transcript"):
            events += self._factory._create_audio_transcript_done_event()
        events += self._factory._create_output_item_done_event(
            item_id=item["id"],
            item_index=item_idx,
            item_type="output_audio",
            status=status,
        )
        self.state.closed_items.add(item_idx)
        return events

    def _emit_content(self, content: str, content_type: str) -> str:
        """Emit one content delta, closing the current item when the content type changes."""
        events = ""

        if (
            self.state.current_content_type is not None
            and self.state.current_content_type != content_type
        ):
            events += self._close_current_item()

        # A tool-call item holds no text. When the model interleaves text between
        # calls, close it so the delta starts a fresh item instead of referencing
        # the tool-call id; loop because the next slot may hold one too.
        current_pending = self.state.pending_items.get(self.state.current_item_index)
        while current_pending is not None and current_pending.get("type") in _TOOL_CALL_ITEM_TYPES:
            events += self._close_current_item()
            current_pending = self.state.pending_items.get(self.state.current_item_index)

        self.state.current_content_type = content_type

        if self.state.current_item_index not in self.state.pending_items:
            item_id = generate_item_id()
            item_type = "reasoning" if content_type == "reasoning_text" else "message"
            pending_entry: dict[str, Any] = {"id": item_id, "type": item_type}
            phase = getattr(self.state, "current_message_phase", None)
            if item_type == "message" and phase in ("commentary", "final_answer"):
                pending_entry["phase"] = phase
            self.state.pending_items[self.state.current_item_index] = pending_entry
            events += self._factory._create_output_item_added_event(
                item_id=item_id,
                item_type=item_type,
            )

        item_idx = self.state.current_item_index
        content_idx = self.state.current_content_index.get(item_idx, 0)
        key = (item_idx, content_idx)
        if key not in self.state.accumulated_text:
            item_id = self.state.pending_items[item_idx]["id"]
            if content_type == "reasoning_text":
                # Reasoning streams through the summary-part lifecycle
                # (``response.reasoning_summary_part.added``), identical in the spec
                # and the OpenAI Responses API.
                events += self._factory._create_reasoning_summary_part_added_event(
                    item_index=item_idx,
                    summary_index=0,
                    item_id=item_id,
                )
            else:
                events += self._factory._create_content_part_added_event(
                    item_index=item_idx,
                    content_index=content_idx,
                    content_type=content_type,
                    item_id=item_id,
                )
            self.state.accumulated_text[key] = ""
            self.state.content_types[key] = content_type
            events += self._flush_annotation_events(
                item_idx, content_idx, key, self.state.pending_items[item_idx]["id"]
            )

        item_id = self.state.pending_items[item_idx]["id"]
        if content_type == "reasoning_text":
            events += self._factory._create_reasoning_summary_text_delta_event(
                item_index=item_idx,
                summary_index=0,
                text=content,
                item_id=item_id,
            )
        elif content_type == "refusal":
            events += self._factory._create_refusal_delta_event(
                item_index=item_idx,
                content_index=content_idx,
                text=content,
                item_id=item_id,
            )
        else:
            events += self._factory._create_output_text_delta_event(
                item_index=item_idx,
                content_index=content_idx,
                text=content,
                item_id=item_id,
            )

        self.state.accumulated_text[key] += content

        return events

    def _close_current_item(self) -> str:
        """Close the current item (content part, item, then index) at a content-type transition."""
        events = ""
        item_idx = self.state.current_item_index

        if item_idx not in self.state.pending_items:
            self.state.current_item_index += 1
            return events

        item = self.state.pending_items[item_idx]
        item_id = item["id"]
        item_type = item["type"]

        if item_type in _TOOL_CALL_ITEM_TYPES:
            # Tool-call items close through the tool-call family
            # (``function_call_arguments.done``), not text events.
            events += self._close_tool_call_item(item_idx)
            return events

        if item_type == "output_audio":
            events += self._close_audio_item(item_idx)
            self.state.current_item_index += 1
            return events

        content_idx = self.state.current_content_index.get(item_idx, 0)
        key = (item_idx, content_idx)
        accumulated = self.state.accumulated_text.get(key, "")
        content_type = self.state.content_types.get(key, "output_text")

        annotations = self.state.accumulated_annotations.get(key)
        if accumulated:
            events += self._factory._create_content_done_event(
                item_index=item_idx,
                content_index=content_idx,
                text=accumulated,
                item_id=item_id,
                content_type=content_type,
                item_type=item_type,
            )

        if content_type == "reasoning_text" or item_type == "reasoning":
            if accumulated:
                events += self._factory._create_reasoning_summary_part_done_event(
                    item_index=item_idx,
                    summary_index=0,
                    text=accumulated,
                    item_id=item_id,
                )
        else:
            events += self._factory._create_content_part_done_event(
                item_index=item_idx,
                content_index=content_idx,
                item_id=item_id,
                content_type=content_type,
                text=accumulated,
                annotations=annotations,
            )

        events += self._factory._create_output_item_done_event(
            item_id=item_id,
            item_index=item_idx,
            item_type=item_type,
            status="completed",
            content_type=content_type,
            text=accumulated,
            annotations=annotations,
        )

        self.state.closed_items.add(item_idx)
        self.state.current_item_index += 1

        return events

    def _close_tool_call_item(self, item_idx: int) -> str:
        """Close a tool-call item with ``function_call_arguments.done`` + ``output_item.done``.

        ``web_search_call`` items stay open: their ``output_item.added`` is
        deferred to ``_process_finish``, where the complete query is available, so
        only the index advances.
        """
        events = ""
        item = self.state.pending_items.get(item_idx)
        if item is None:
            self.state.current_item_index += 1
            return events

        item_type = item["type"]
        if item_type == "web_search_call" or item_idx in self.state.web_search_tool_indices:
            self.state.current_item_index += 1
            return events

        item_id = item["id"]
        if item_type == "function_call":
            arguments = self.state.accumulated_tool_args.get(item_idx, "")
            events += self._factory._create_function_call_arguments_done_event(
                item_index=item_idx,
                arguments=arguments,
                item_id=item_id,
            )
        elif item_type == "custom_tool_call":
            from llm_proxy.protocols.openresponses.serializer import (
                unwrap_custom_tool_arguments,
            )

            arguments = self.state.accumulated_tool_args.get(item_idx, "")
            events += self._factory._create_custom_tool_call_input_done_event(
                item_index=item_idx,
                input_text=unwrap_custom_tool_arguments(arguments),
                item_id=item_id,
            )

        events += self._factory._create_output_item_done_event(
            item_id=item_id,
            item_index=item_idx,
            item_type=item_type,
            status="completed",
        )

        self.state.closed_items.add(item_idx)
        self.state.current_item_index += 1

        return events

    def _get_output_index_for_tool_call(self, provider_index: int | None) -> int:
        """Map the provider's tool_call index to a collision-free output item index.

        Providers such as DeepSeek interleave text with tool calls and may reset
        their indices, so the output index must avoid pending and closed items.
        """
        if provider_index is not None and provider_index in self.state.tool_call_index_map:
            return self.state.tool_call_index_map[provider_index]

        output_idx = self.state.current_item_index
        while (
            output_idx in self.state.pending_items
            or output_idx in self.state.closed_items
            or output_idx in self.state.tool_call_index_map.values()
        ):
            output_idx += 1

        if provider_index is not None:
            self.state.tool_call_index_map[provider_index] = output_idx

        return output_idx

    def _emit_tool_calls(self, tool_calls: list[dict[str, Any]]) -> str:
        """Emit tool-call events, skipping server-side web_search calls."""
        events = ""
        self.state.has_tool_calls = True

        # Close any open content item first: a text item would collide with the
        # tool call's output index.
        if (
            self.state.current_item_index in self.state.pending_items
            and self.state.pending_items.get(self.state.current_item_index, {}).get("type")
            not in ("function_call", "custom_tool_call", "web_search_call", "tool_search_call")
        ):
            events += self._close_current_item()

        for tc in tool_calls:
            if not isinstance(tc, dict):
                continue

            tc_index = self._get_output_index_for_tool_call(tc.get("index"))
            tc_id = tc.get("id")
            raw_function = tc.get("function")
            function = raw_function if isinstance(raw_function, dict) else {}
            raw_custom = tc.get("custom")
            custom = raw_custom if isinstance(raw_custom, dict) else None
            thought_sig = tc.get("thought_signature")
            raw_name = custom.get("name") if custom is not None else function.get("name")
            tool_name = raw_name if isinstance(raw_name, str) else ""

            is_web_search = is_web_search_tool_name(tool_name)
            # Tolerant matching: models often echo the short history name (``exec``)
            # rather than the flattened ``functions__exec`` in custom_tool_names.
            is_custom = (
                tc.get("type") == "custom"
                or custom is not None
                or match_custom_tool_name(tool_name, self.state.custom_tool_names) is not None
            )
            is_tool_search = tool_name == "tool_search"
            if is_tool_search:
                item_type = "tool_search_call"
            elif is_custom:
                item_type = "custom_tool_call"
            else:
                item_type = "function_call"

            already_created = tc_index in self.state.tool_call_ids or (
                tc_index in self.state.tool_search_call_ids
            )
            if (tc_id or is_tool_search) and not already_created:
                raw_item_id = tc.get("item_id")
                item_id = (
                    raw_item_id
                    if isinstance(raw_item_id, str) and raw_item_id
                    else generate_item_id()
                )
                if is_tool_search:
                    self.state.tool_search_call_ids[tc_index] = (
                        tc_id if isinstance(tc_id, str) else None
                    )
                else:
                    self.state.tool_call_ids[tc_index] = tc_id
                    self.state.tool_call_names[tc_index] = tool_name
                if isinstance(tc.get("execution"), str) and tc["execution"]:
                    self.state.tool_call_executions[tc_index] = tc["execution"]
                if isinstance(tc.get("status"), str) and tc["status"]:
                    self.state.tool_call_statuses[tc_index] = tc["status"]
                self.state.accumulated_tool_args[tc_index] = ""
                if thought_sig:
                    self.state.tool_call_thought_signatures[tc_index] = thought_sig
                    thought_origin = tc.get("thought_signature_origin")
                    if isinstance(thought_origin, str) and thought_origin:
                        self.state.tool_call_thought_signature_origins[tc_index] = thought_origin

                if is_web_search and not self.state.intercept_web_search:
                    # Native provider-executed search: count for billing.
                    self.state.native_web_search_call_count += 1

                if is_web_search and self.state.intercept_web_search:
                    # The interceptor runs the search, so nothing is emitted.
                    self.state.web_search_tool_indices.add(tc_index)
                elif is_web_search and not self.state.web_search_as_function:
                    # Builtin ``{"type": "web_search"}``: the client expects a
                    # server-side search, so report a completed web_search_call;
                    # ``output_item.added`` waits for _process_finish's full query.
                    self.state.pending_items[tc_index] = {
                        "id": item_id,
                        "type": "web_search_call",
                    }
                else:
                    # Emit a regular output item, including web_search declared as a
                    # client function tool (e.g. Hermes Agent): a web_search_call
                    # would make the client think the search already ran.
                    self.state.pending_items[tc_index] = {
                        "id": item_id,
                        "type": item_type,
                    }
                    events += self._factory._create_output_item_added_event(
                        item_id=item_id,
                        item_type=item_type,
                        call_id=tc_id if isinstance(tc_id, str) else None,
                        name=None if is_tool_search else tool_name,
                        thought_signature=thought_sig,
                        item_index=tc_index,
                    )

            args = custom.get("input") if custom is not None else function.get("arguments")
            if args:
                if tc_index not in self.state.accumulated_tool_args:
                    self.state.accumulated_tool_args[tc_index] = ""
                self.state.accumulated_tool_args[tc_index] += args

                # web_search, custom and tool_search calls carry their final content in
                # output_item.done. Key on the registered pending item type, not per-chunk
                # flags: argument-only chunks omit the tool name.
                pending_item = self.state.pending_items.get(tc_index)
                pending_type = pending_item.get("type") if pending_item else None
                if tc_index not in self.state.web_search_tool_indices and pending_type not in (
                    "web_search_call",
                    "tool_search_call",
                ):
                    if pending_item is None:
                        # Arguments chunk without a call id: no item to reference.
                        # _process_finish still emits them in
                        # function_call_arguments.done.
                        continue
                    if pending_type == "custom_tool_call":
                        from llm_proxy.protocols.openresponses.serializer import (
                            unwrap_custom_tool_arguments,
                        )

                        events += self._factory._create_custom_tool_call_input_delta_event(
                            item_index=tc_index,
                            text=unwrap_custom_tool_arguments(args),
                            item_id=pending_item["id"],
                        )
                    else:
                        events += self._factory._create_function_call_arguments_delta_event(
                            item_index=tc_index,
                            text=args,
                            item_id=pending_item["id"],
                        )

        return events
