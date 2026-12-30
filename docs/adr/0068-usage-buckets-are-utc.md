# Usage buckets are UTC days and hours

## Status

Accepted (2026-11).

## Context

`GET /api/logs/usage-stats` takes `start_date`/`end_date` and answers with a
`daily_usage` series (and an hourly one on `/usage-stats/hourly`). A date-only
parameter names a UTC day — `_parse_iso_datetime_to_ts` attaches `UTC` — and the
grouped queries zero-fill the days or hours no row covered, so the bucket keys
and the fill keys have to be the same strings.

They agreed only on a UTC host. SQLite bucketed with
`date(timestamp, 'unixepoch', 'localtime')` and `strftime(…, 'localtime')`, while
`_fill_gaps` rendered its keys through `datetime.fromtimestamp(ts)` in the
process's zone. PostgreSQL cast `to_timestamp(timestamp)` to `date`, which reads
the connection's `TimeZone` rather than UTC.

The visible failure: a server in UTC-8 asked for `2024-01-01`..`2024-01-02`
returned `2023-12-31` and `2024-01-01`. The series was shifted one column off the
range the client had requested and the last chart column was missing. The suite
only caught it under a non-UTC locale, because CI runs in UTC.

## Decision

**A usage bucket is a UTC day (`YYYY-MM-DD`) or a UTC hour
(`YYYY-MM-DD HH:00`), on both backends.**

- SQLite drops `'localtime'`: `'unixepoch'` already renders the epoch in UTC.
- PostgreSQL pins the wall clock with `timezone('UTC', to_timestamp(timestamp))`
  instead of casting a `timestamptz`, so the bucket no longer follows the
  connection's `TimeZone` setting.
- The expressions live in `_day_bucket_expr` and `_hour_bucket_expr`, and
  `_fill_gaps` renders its keys in UTC, so aggregated and filled keys are the
  same string by construction rather than by matching two independent guesses.

## Alternatives rejected

- **Bucket by the server's zone (the SQLite behaviour).** A date-only parameter
  would then name a different instant per deployment, and a Postgres deployment
  would still follow the connection's `TimeZone`, which the proxy never sets.
- **Parse date-only parameters in the server's zone.** The same ambiguity moves
  to the input side, and stored timestamps are UTC either way. A client that
  needs a local day can send a full ISO timestamp with an offset.

## Consequences

The day rolls over at 00:00 UTC — 08:00 in UTC+8, 16:00 the previous afternoon in
UTC-8 — so a dashboard whose readers are not on UTC sees the boundary mid-day.
That is the price of one contract for every deployment: the requested range and
the returned series always match, and the database backend no longer changes the
answer.

`test_base_usage.py` pins both halves: `TestBucketExpressions` compiles the SQL
for the SQLite and Postgres dialects, and the `west_of_utc` fixture reruns the
daily and hourly fill with the process in `America/Los_Angeles`.

## Addendum (2026-12): optional local-timezone bucketing

Default bucket keys remain UTC days and hours (`tz_offset_minutes=0`), so the
contract above is unchanged for existing callers and date-only parameters.
Clients that need local wall-time boundaries — for example a dashboard viewer
reading a chart in their own zone — pass full ISO-8601 `start_date` and
`end_date` values carrying an explicit offset (such as
`2026-12-28T18:30:00.000-08:00`) together with `tz_offset_minutes` (bounded to
`[-840, 840]`).

When `tz_offset_minutes` is non-zero, the bucket expressions add
`tz_offset_minutes * 60` seconds to the stored epoch timestamp and still render
the result in UTC, and `_fill_gaps` renders its zero-fill keys from the same
shifted instant. Shifting the epoch before rendering avoids any dependence on
the server's timezone or the database connection's `TimeZone`, and handles
half-hour offsets such as `+330` (India) without SQL interval arithmetic.

Hourly responses also include `bucket_start`: the exact UTC start instant of
the bucket as an ISO string (e.g. `"2026-12-29T08:00:00Z"`), computed from the
bucket label minus `tz_offset_minutes`. The label `bucket` stays a local
wall-time label when an offset is supplied, so `new Date(bucket_start)` in the
browser is exact across timezones and DST transitions.

`UsageSummary` gains two defaulted counters so summary cards can distinguish
measurement sources: `recorded_requests` reports `total_requests` from the
`usage_records` aggregation before `request_logs` overrides it, and
`fallback_requests` reports how many `endpoint` rows in `request_logs` in the
window had `fallback_count > 0` (respecting user and model filters).
