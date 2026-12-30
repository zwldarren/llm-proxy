/**
 * Local-time window helpers for the Usage dashboard.
 *
 * The Usage presets name local wall-clock windows ("Last 24 hours" is a rolling
 * 24h window ending now; "Last 7 days" starts at local midnight 6 days ago).
 * Both bounds are sent to the backend as ISO-8601 instants with an explicit UTC
 * offset, plus `tz_offset_minutes` so bucket boundaries align with local
 * midnight instead of UTC midnight (ADR-0068 addendum).
 */

export type UsagePreset = "24h" | "today" | "7d" | "30d" | "90d" | "custom";

export interface IsoWindow {
  startIso: string;
  endIso: string;
}

function pad(n: number): string {
  return String(n).padStart(2, "0");
}

/** Format a Date as a local ISO-8601 string carrying the local UTC offset. */
export function toLocalIsoWithOffset(date: Date): string {
  const offsetMinutes = -date.getTimezoneOffset();
  const sign = offsetMinutes >= 0 ? "+" : "-";
  const abs = Math.abs(offsetMinutes);
  const tz = `${sign}${pad(Math.floor(abs / 60))}:${pad(abs % 60)}`;
  return (
    `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())}` +
    `T${pad(date.getHours())}:${pad(date.getMinutes())}:${pad(date.getSeconds())}.${String(date.getMilliseconds()).padStart(3, "0")}${tz}`
  );
}

/** Local UTC offset in minutes (e.g. -480 for America/Los_Angeles in winter). */
export function localTzOffsetMinutes(at: Date = new Date()): number {
  return -at.getTimezoneOffset();
}

/** Compute the local-time start/end instants for a preset. */
export function presetToIsoWindow(
  preset: Exclude<UsagePreset, "custom">,
  now: Date = new Date()
): IsoWindow {
  const end = new Date(now.getTime());
  const start = new Date(now.getTime());
  switch (preset) {
    case "24h":
      start.setTime(end.getTime() - 24 * 3_600_000);
      break;
    case "today":
      start.setHours(0, 0, 0, 0);
      break;
    case "7d":
      start.setDate(start.getDate() - 6);
      start.setHours(0, 0, 0, 0);
      break;
    case "30d":
      start.setDate(start.getDate() - 29);
      start.setHours(0, 0, 0, 0);
      break;
    case "90d":
      start.setDate(start.getDate() - 89);
      start.setHours(0, 0, 0, 0);
      break;
  }
  return { startIso: toLocalIsoWithOffset(start), endIso: toLocalIsoWithOffset(end) };
}

/** Build a local-time ISO window from calendar dates `YYYY-MM-DD` (inclusive end day). */
export function localDatesToIsoWindow(startDate: string, endDate: string): IsoWindow {
  const start = new Date(`${startDate}T00:00:00`);
  const end = new Date(`${endDate}T23:59:59.999`);
  return { startIso: toLocalIsoWithOffset(start), endIso: toLocalIsoWithOffset(end) };
}

/** Format an ISO instant in local time: "HH:mm" or "MMM d HH:mm" when crossing days. */
export function formatBucketHour(
  isoOrLocal: string,
  includeDate: boolean,
  locale?: string
): string {
  const d = new Date(
    isoOrLocal.includes("Z") || isoOrLocal.includes("+") ? isoOrLocal : isoOrLocal.replace(" ", "T")
  );
  if (Number.isNaN(d.getTime())) return isoOrLocal;
  const hm = `${pad(d.getHours())}:${pad(d.getMinutes())}`;
  if (!includeDate) return hm;
  return `${d.toLocaleDateString(locale, { month: "short", day: "numeric" })} ${hm}`;
}

/** Hours span of an ISO window. */
export function windowSpanHours(startIso: string, endIso: string): number {
  return (Date.parse(endIso) - Date.parse(startIso)) / 3_600_000;
}
