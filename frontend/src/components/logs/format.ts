import type { LogListItem as LogListItemType } from "@/types/schemas";
import { formatDuration } from "@/utils/format";

// A 5xx request failed upstream regardless of whether the failure took 0ms or
// 2ms: showing one 500 row as "failed" and the next as "2ms" makes the status
// badge look inconsistent with its duration. The real latency stays in `title`.
export const isFailedRequest = (log: LogListItemType): boolean => (log.status_code ?? 0) >= 500;

export const formatDurationOrFailed = (
  log: LogListItemType,
  ms: number | null | undefined,
  failedLabel: string
): string => {
  if (isFailedRequest(log)) return failedLabel;
  return formatDuration(ms);
};

export const durationTitleOrFailed = (
  log: LogListItemType,
  ms: number | null | undefined,
  failedLabel: string
): string => {
  if (isFailedRequest(log) && ms != null) return `${failedLabel} · ${formatDuration(ms)}`;
  return formatDurationOrFailed(log, ms, failedLabel);
};
