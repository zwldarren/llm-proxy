import type { LogListItem as LogListItemType } from "@/types/schemas";
import { formatDuration } from "@/utils/format";

// A 5xx row that records 0/1ms or no timing didn't really complete a round
// trip — render "failed" instead of a misleading "0ms" / em dash.
export const isFailedRequest = (log: LogListItemType): boolean => (log.status_code ?? 0) >= 500;

export const formatDurationOrFailed = (
  log: LogListItemType,
  ms: number | null | undefined,
  failedLabel: string
): string => {
  if (isFailedRequest(log) && (ms == null || ms <= 1)) return failedLabel;
  return formatDuration(ms);
};
