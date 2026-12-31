/**
 * Session-only payloads for the chat run inspector. Transcripts persist to
 * localStorage, but request bodies can be large or contain sensitive prompts,
 * so payloads live only in memory and are not serialized with the transcript.
 */
const payloads = new Map<string, Record<string, unknown>>();

export function setChatRunPayload(messageId: string, payload: Record<string, unknown>): void {
  if (payloads.size >= 50 && !payloads.has(messageId)) {
    const oldest = payloads.keys().next().value;
    if (oldest) payloads.delete(oldest);
  }
  payloads.set(messageId, payload);
}

export function getChatRunPayload(messageId: string | undefined): Record<string, unknown> | null {
  return messageId ? (payloads.get(messageId) ?? null) : null;
}

export function clearChatRunPayloads(): void {
  payloads.clear();
}
