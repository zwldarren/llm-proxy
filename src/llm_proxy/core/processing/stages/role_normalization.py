"""Role normalization utility.

A pure function rather than a PipelineStage: it is applied on demand, when a
provider rejects a role during retry, not during the initial linear pass.

The transform diverges the parsed conversation from the stashed raw protocol
body, so it sets ``native_request_disabled`` and keeps every raw-reuse path from
resurrecting the rejected roles on the wire.
"""

from llm_proxy.models import InternalRequest
from llm_proxy.models.conversation import SystemMessage


def normalize_developer_roles(request: InternalRequest) -> bool:
    """Transform developer roles to system. Returns True if any were transformed."""
    transformed = False

    for i, msg in enumerate(request.conversation.system_messages):
        if msg.role == "developer":
            request.conversation.system_messages[i] = SystemMessage(
                role="system",
                content=msg.content,
                name=msg.name,
            )
            transformed = True

    developer_msgs = [msg for msg in request.conversation.messages if msg.role == "developer"]
    if developer_msgs:
        for msg in developer_msgs:
            request.conversation.system_messages.append(
                SystemMessage.from_text(
                    role="system",
                    text=msg.text_content,
                    name=msg.name,
                )
            )
            request.conversation.messages.remove(msg)
        transformed = True

    if transformed:
        # Raw reuse would re-send the rejected developer roles and fail
        # identically, so the rest of this request stays on the rebuilt path.
        request.native_request_disabled = True

    return transformed
