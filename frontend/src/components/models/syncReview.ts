import { TIER_RATE_KEYS } from "@/utils/pricingTiers";

import type {
  MetadataUpdateItem,
  ModelMetadataOption,
  PricingTier,
  PricingUpdateItem,
  ServiceTierPricing,
  ServiceTierRates,
  SyncMetadataResult,
  SyncPricingResult,
} from "@/types/schemas";

/**
 * Pure row model for the unified models.dev review table.
 *
 * One row is one provider mapping (or a model-only row when a model has no
 * mapping or the pricing preview failed). Both price and capability diffs are
 * computed against the row's single catalog source, and a single apply writes
 * both payloads (metadata deduped per model name).
 */

type PricingOption = SyncPricingResult["available_sources"][number];

export type FilterKey = "changes" | "unchanged" | "nodata";
export type PriceField = "input" | "output" | "reasoning" | "audioInput" | "audioOutput";
export type ExtraField = PriceField | "cachedRead" | "cachedWrite";

export type MetadataField = Extract<
  keyof ModelMetadataOption,
  | "supports_images"
  | "supports_audio_input"
  | "supports_video_input"
  | "attachment"
  | "reasoning"
  | "tool_call"
  | "structured_output"
  | "temperature"
  | "open_weights"
  | "status"
  | "family"
  | "knowledge"
  | "release_date"
  | "context_length"
  | "max_output_tokens"
>;

interface FieldDef {
  field: MetadataField;
  labelKey: string;
  kind: "bool" | "text" | "num";
}

const FIELD_DEFS: FieldDef[] = [
  { field: "supports_images", labelKey: "plaza.capability.vision", kind: "bool" },
  { field: "supports_audio_input", labelKey: "plaza.capability.audioInput", kind: "bool" },
  { field: "supports_video_input", labelKey: "plaza.capability.videoInput", kind: "bool" },
  { field: "attachment", labelKey: "plaza.capability.attachment", kind: "bool" },
  { field: "reasoning", labelKey: "plaza.capability.reasoning", kind: "bool" },
  { field: "tool_call", labelKey: "plaza.capability.toolCall", kind: "bool" },
  { field: "structured_output", labelKey: "plaza.capability.structuredOutput", kind: "bool" },
  { field: "temperature", labelKey: "plaza.capability.temperature", kind: "bool" },
  { field: "open_weights", labelKey: "plaza.capability.openWeights", kind: "bool" },
  { field: "status", labelKey: "models.capabilitySync.fields.status", kind: "text" },
  { field: "family", labelKey: "models.capabilitySync.fields.family", kind: "text" },
  { field: "knowledge", labelKey: "models.capabilitySync.fields.knowledge", kind: "text" },
  { field: "release_date", labelKey: "models.capabilitySync.fields.releaseDate", kind: "text" },
  { field: "context_length", labelKey: "models.capabilitySync.fields.contextLength", kind: "num" },
  {
    field: "max_output_tokens",
    labelKey: "models.capabilitySync.fields.maxOutputTokens",
    kind: "num",
  },
];

export const EXTRA_DIMS: { field: ExtraField; labelKey: string }[] = [
  { field: "cachedRead", labelKey: "models.pricingSync.dimCacheRead" },
  { field: "cachedWrite", labelKey: "models.pricingSync.dimCacheWrite" },
  { field: "reasoning", labelKey: "models.pricingSync.dimReasoning" },
  { field: "audioInput", labelKey: "models.pricingSync.dimAudioInput" },
  { field: "audioOutput", labelKey: "models.pricingSync.dimAudioOutput" },
];

export interface PriceCandidate {
  input: number | null;
  output: number | null;
  cachedRead: number | null;
  cachedWrite: number | null;
  reasoning: number | null;
  audioInput: number | null;
  audioOutput: number | null;
  tiers: PricingTier[];
  serviceTiers: ServiceTierPricing;
}

export interface FieldChange {
  field: MetadataField;
  labelKey: string;
  rawOld: boolean | string | number | null;
  rawNew: boolean | string | number | null;
  oldLabel: string;
  newLabel: string;
  noOld: boolean;
}

export type RowStatus = "new" | "changed" | "unchanged" | "nodata";

export interface ReviewRow {
  key: string;
  mappingId: number | null;
  modelName: string;
  provider: string;
  providerModelName: string;
  selected: boolean;
  sourceKey: string | null;
  sourceOptions: string[];
  pricingSources: PricingOption[];
  metadataSources: ModelMetadataOption[];
  hasMetadataPreview: boolean;
  oldPrice: PriceCandidate;
  candidatePrice: PriceCandidate | null;
  oldMeta: ModelMetadataOption;
  candidateMeta: ModelMetadataOption | null;
  initialBucket: FilterKey;
}

export interface ExtraChip {
  labelKey: string;
  oldV: number | null;
  newV: number | null;
}

export interface TierChip {
  key: number;
  label: string;
  oldText: string | null;
  newText: string;
  changed: boolean;
}

export interface ServiceTierChip {
  name: string;
  oldText: string | null;
  newText: string | null;
  changed: boolean;
}

export function emptyMeta(): ModelMetadataOption {
  return {
    source: "",
    supports_images: null,
    supports_audio_input: null,
    supports_video_input: null,
    attachment: null,
    reasoning: null,
    tool_call: null,
    structured_output: null,
    temperature: null,
    open_weights: null,
    status: null,
    family: null,
    knowledge: null,
    release_date: null,
    context_length: null,
    max_output_tokens: null,
  };
}

function candidateFromOption(opt: PricingOption): PriceCandidate {
  return {
    input: opt.input_cost_per_1m ?? null,
    output: opt.output_cost_per_1m ?? null,
    cachedRead: opt.cached_read_cost_per_1m ?? null,
    cachedWrite: opt.cached_write_cost_per_1m ?? null,
    reasoning: opt.reasoning_cost_per_1m ?? null,
    audioInput: opt.audio_input_cost_per_1m ?? null,
    audioOutput: opt.audio_output_cost_per_1m ?? null,
    tiers: opt.tiers ?? [],
    serviceTiers: opt.service_tier_pricing ?? {},
  };
}

function oldPriceFrom(r: SyncPricingResult): PriceCandidate {
  return {
    input: r.old_input_cost ?? null,
    output: r.old_output_cost ?? null,
    cachedRead: r.old_cached_read_cost ?? null,
    cachedWrite: r.old_cached_write_cost ?? null,
    reasoning: r.old_reasoning_cost ?? null,
    audioInput: r.old_audio_input_cost ?? null,
    audioOutput: r.old_audio_output_cost ?? null,
    tiers: r.old_pricing_tiers ?? [],
    serviceTiers: r.old_service_tier_pricing ?? {},
  };
}

function candidatePriceFromSource(
  options: PricingOption[],
  source: string | null
): PriceCandidate | null {
  if (!source) return null;
  const opt = options.find((o) => o.source === source);
  return opt ? candidateFromOption(opt) : null;
}

function candidateMetaFromSource(
  options: ModelMetadataOption[],
  source: string | null
): ModelMetadataOption | null {
  if (!source) return null;
  return options.find((o) => o.source === source) ?? null;
}

export function samePrice(a: number | null, b: number | null): boolean {
  if (a === null || b === null) return a === b;
  return Math.abs(a - b) < 1e-9;
}

function tiersEqual(a: PricingTier[], b: PricingTier[]): boolean {
  if (a.length !== b.length) return false;
  const normalize = (tiers: PricingTier[]) =>
    [...tiers]
      .map((tier) => ({
        threshold: tier.threshold,
        rates: TIER_RATE_KEYS.map((key) => tier[key] ?? null),
      }))
      .sort((x, y) => x.threshold - y.threshold);
  const left = normalize(a);
  const right = normalize(b);
  return left.every(
    (tier, i) =>
      tier.threshold === right[i]!.threshold &&
      tier.rates.every((rate, j) => samePrice(rate, right[i]!.rates[j]!))
  );
}

function serviceTiersEqual(a: ServiceTierPricing, b: ServiceTierPricing): boolean {
  const left = Object.keys(a).sort();
  const right = Object.keys(b).sort();
  if (left.length !== right.length || left.some((key, i) => key !== right[i])) return false;
  return left.every((key) =>
    TIER_RATE_KEYS.every((field) => samePrice(a[key]?.[field] ?? null, b[key]?.[field] ?? null))
  );
}

export function priceHasDiff(
  row: Pick<ReviewRow, "mappingId" | "candidatePrice" | "oldPrice">
): boolean {
  if (row.mappingId === null || !row.candidatePrice) return false;
  const a = row.candidatePrice;
  const b = row.oldPrice;
  return (
    !samePrice(a.input, b.input) ||
    !samePrice(a.output, b.output) ||
    !samePrice(a.cachedRead, b.cachedRead) ||
    !samePrice(a.cachedWrite, b.cachedWrite) ||
    !samePrice(a.reasoning, b.reasoning) ||
    !samePrice(a.audioInput, b.audioInput) ||
    !samePrice(a.audioOutput, b.audioOutput) ||
    !tiersEqual(a.tiers, b.tiers) ||
    !serviceTiersEqual(a.serviceTiers, b.serviceTiers)
  );
}

export function priceStatus(
  row: Pick<ReviewRow, "mappingId" | "candidatePrice" | "oldPrice" | "sourceOptions">
): RowStatus {
  if (!row.candidatePrice || row.sourceOptions.length === 0) return "nodata";
  if (!priceHasDiff(row)) return "unchanged";
  const old = row.oldPrice;
  const oldEmpty =
    old.input === null &&
    old.output === null &&
    old.tiers.length === 0 &&
    old.reasoning === null &&
    Object.keys(old.serviceTiers).length === 0;
  return oldEmpty ? "new" : "changed";
}

function formatField(def: FieldDef, value: boolean | string | number | null | undefined): string {
  if (value === null || value === undefined) return "—";
  if (def.kind === "bool") return value ? "✓" : "—";
  if (def.kind === "num") return Number(value).toLocaleString("en-US");
  return String(value);
}

export function metaChanges(row: Pick<ReviewRow, "candidateMeta" | "oldMeta">): FieldChange[] {
  const candidate = row.candidateMeta;
  if (!candidate) return [];
  const changes: FieldChange[] = [];
  for (const def of FIELD_DEFS) {
    const newV = candidate[def.field] ?? null;
    if (newV === null) continue;
    const oldV = row.oldMeta[def.field] ?? null;
    if (newV === oldV) continue;
    changes.push({
      field: def.field,
      labelKey: def.labelKey,
      rawOld: oldV,
      rawNew: newV,
      oldLabel: formatField(def, oldV),
      newLabel: formatField(def, newV),
      noOld: oldV === null || oldV === undefined,
    });
  }
  return changes;
}

/** True when every change only fills a value that was unset (or a default false). */
export function isPureAddition(changes: FieldChange[]): boolean {
  return changes.every((c) => c.rawOld === null || c.rawOld === false);
}

/**
 * Infer which source previously saved a mapping's rates, so reopening the
 * dialog does not flag saved prices as "changed" against another source.
 * `pricingSources` arrives best-ranked first, breaking ties toward official APIs.
 */
function inferSavedSource(r: SyncPricingResult): string | null {
  const hasOld =
    (r.old_input_cost !== null && r.old_input_cost !== undefined) ||
    (r.old_output_cost !== null && r.old_output_cost !== undefined);
  if (!hasOld) return null;
  const matches = r.available_sources.filter(
    (o) =>
      samePrice(o.input_cost_per_1m ?? null, r.old_input_cost ?? null) &&
      samePrice(o.output_cost_per_1m ?? null, r.old_output_cost ?? null)
  );
  if (matches.length === 0) return null;
  if (matches.length === 1) return matches[0].source;
  const exact = matches.find(
    (o) =>
      samePrice(o.cached_read_cost_per_1m ?? null, r.old_cached_read_cost ?? null) &&
      samePrice(o.cached_write_cost_per_1m ?? null, r.old_cached_write_cost ?? null) &&
      samePrice(o.audio_input_cost_per_1m ?? null, r.old_audio_input_cost ?? null) &&
      samePrice(o.audio_output_cost_per_1m ?? null, r.old_audio_output_cost ?? null)
  );
  return (exact ?? matches[0]).source;
}

/** Blend the ranked pricing and metadata source lists, selected source first. */
function mergeSourceOptions(
  pricing: PricingOption[],
  meta: ModelMetadataOption[],
  preferred: string | null
): string[] {
  const idxP = new Map(pricing.map((o, i) => [o.source, i]));
  const idxM = new Map(meta.map((o, i) => [o.source, i]));
  const all = [...new Set([...idxP.keys(), ...idxM.keys()])];
  const score = (s: string) => (idxP.get(s) ?? 500) + (idxM.get(s) ?? 500);
  const ordered = all.sort((a, b) => score(a) - score(b) || a.localeCompare(b));
  if (preferred && ordered.includes(preferred)) {
    return [preferred, ...ordered.filter((s) => s !== preferred)];
  }
  return ordered;
}

function finalizeRow(row: Omit<ReviewRow, "selected" | "initialBucket">): ReviewRow {
  const hasDiff = priceHasDiff(row) || metaChanges(row).length > 0;
  const priceSafe = !priceHasDiff(row) || priceStatus(row) === "new";
  const changes = metaChanges(row);
  const metaSafe = changes.length === 0 || isPureAddition(changes);
  const initialBucket: FilterKey =
    row.sourceOptions.length === 0 ? "nodata" : hasDiff ? "changes" : "unchanged";
  return {
    ...row,
    initialBucket,
    // Only preselect rows whose entire write is a gap fill; a row mixing a fill
    // with an overwrite must never auto-overwrite through the shared checkbox.
    selected: hasDiff && priceSafe && metaSafe,
  };
}

export function buildUnifiedRows(
  pricingResults: SyncPricingResult[],
  metadataResults: SyncMetadataResult[] | null
): ReviewRow[] {
  const metaByModel = new Map((metadataResults ?? []).map((m) => [m.model_name, m]));
  const seenModels = new Set<string>();
  const rows: ReviewRow[] = [];

  for (const r of pricingResults) {
    seenModels.add(r.model_name);
    const meta = metaByModel.get(r.model_name);
    const pricingSources = r.available_sources;
    const metadataSources = meta?.available_sources ?? [];
    const savedSource = inferSavedSource(r);
    const sourceKey =
      savedSource ??
      (pricingSources.length > 0 ? (r.selected_source ?? pricingSources[0].source) : null) ??
      meta?.selected_source ??
      metadataSources[0]?.source ??
      null;
    rows.push(
      finalizeRow({
        key: `m-${r.mapping_id}`,
        mappingId: r.mapping_id,
        modelName: r.model_name,
        provider: r.provider,
        providerModelName: r.provider_model_name,
        sourceKey,
        sourceOptions: mergeSourceOptions(pricingSources, metadataSources, sourceKey),
        pricingSources,
        metadataSources,
        hasMetadataPreview: metadataResults !== null,
        oldPrice: oldPriceFrom(r),
        candidatePrice: candidatePriceFromSource(pricingSources, sourceKey),
        oldMeta: meta?.old ?? emptyMeta(),
        candidateMeta: candidateMetaFromSource(metadataSources, sourceKey),
      })
    );
  }

  // Models the metadata preview knows that had no pricing row (no mappings or
  // pricing preview failed) still get a capability-only review row.
  for (const meta of metadataResults ?? []) {
    if (seenModels.has(meta.model_name)) continue;
    const metadataSources = meta.available_sources;
    const sourceKey =
      meta.selected_source ?? (metadataSources[0] ? metadataSources[0].source : null);
    const pricingSources: PricingOption[] = [];
    rows.push(
      finalizeRow({
        key: `meta-${meta.model_name}`,
        mappingId: null,
        modelName: meta.model_name,
        provider: "",
        providerModelName: meta.model_name,
        sourceKey,
        sourceOptions: mergeSourceOptions(pricingSources, metadataSources, sourceKey),
        pricingSources,
        metadataSources,
        hasMetadataPreview: true,
        oldPrice: emptyPriceCandidate(),
        candidatePrice: null,
        oldMeta: meta.old,
        candidateMeta: candidateMetaFromSource(metadataSources, sourceKey),
      })
    );
  }

  return rows;
}

function emptyPriceCandidate(): PriceCandidate {
  return {
    input: null,
    output: null,
    cachedRead: null,
    cachedWrite: null,
    reasoning: null,
    audioInput: null,
    audioOutput: null,
    tiers: [],
    serviceTiers: {},
  };
}

export function isActionable(row: ReviewRow): boolean {
  return row.sourceOptions.length > 0;
}

export function rowHasAnyDiff(row: ReviewRow): boolean {
  return priceHasDiff(row) || metaChanges(row).length > 0;
}

/** Unchecked rows that would replace stored values, not pure fills. */
export function isRowPureFill(row: ReviewRow): boolean {
  const changes = metaChanges(row);
  const priceSafe = !priceHasDiff(row) || priceStatus(row) === "new";
  return priceSafe && (changes.length === 0 || isPureAddition(changes));
}

export function applySourceToRow(row: ReviewRow, source: string): void {
  row.sourceKey = source;
  row.candidatePrice = candidatePriceFromSource(row.pricingSources, source);
  row.candidateMeta = candidateMetaFromSource(row.metadataSources, source);
}

export function buildPricingUpdate(row: ReviewRow): PricingUpdateItem | null {
  if (!row.selected || row.mappingId === null || !row.candidatePrice) return null;
  const a = row.candidatePrice;
  const b = row.oldPrice;
  const item: PricingUpdateItem = { mapping_id: row.mappingId };
  if (!samePrice(a.input, b.input)) item.input_cost_per_1m = a.input;
  if (!samePrice(a.output, b.output)) item.output_cost_per_1m = a.output;
  if (!samePrice(a.cachedRead, b.cachedRead)) item.cached_read_cost_per_1m = a.cachedRead;
  if (!samePrice(a.cachedWrite, b.cachedWrite)) item.cached_write_cost_per_1m = a.cachedWrite;
  if (!samePrice(a.reasoning, b.reasoning)) item.reasoning_cost_per_1m = a.reasoning;
  if (!samePrice(a.audioInput, b.audioInput)) item.audio_input_cost_per_1m = a.audioInput;
  if (!samePrice(a.audioOutput, b.audioOutput)) item.audio_output_cost_per_1m = a.audioOutput;
  if (!tiersEqual(a.tiers, b.tiers)) item.pricing_tiers = a.tiers;
  if (!serviceTiersEqual(a.serviceTiers, b.serviceTiers))
    item.service_tier_pricing = a.serviceTiers;

  const changed =
    "input_cost_per_1m" in item ||
    "output_cost_per_1m" in item ||
    "cached_read_cost_per_1m" in item ||
    "cached_write_cost_per_1m" in item ||
    "reasoning_cost_per_1m" in item ||
    "audio_input_cost_per_1m" in item ||
    "audio_output_cost_per_1m" in item ||
    "pricing_tiers" in item ||
    "service_tier_pricing" in item;
  return changed ? item : null;
}

function buildMetadataUpdate(row: ReviewRow): MetadataUpdateItem | null {
  const changes = metaChanges(row);
  if (changes.length === 0 || !row.candidateMeta) return null;
  const item: MetadataUpdateItem = { model_name: row.modelName };
  const fields = item as unknown as Record<MetadataField, unknown>;
  for (const change of changes) {
    fields[change.field] = row.candidateMeta[change.field] ?? null;
  }
  return item;
}

export function buildSelectedUpdates(rows: ReviewRow[]): {
  pricingUpdates: PricingUpdateItem[];
  metadataUpdates: MetadataUpdateItem[];
} {
  const pricingUpdates: PricingUpdateItem[] = [];
  const metadataUpdates: MetadataUpdateItem[] = [];
  const seenMetaModels = new Set<string>();

  for (const row of rows) {
    if (!row.selected) continue;
    const priceItem = buildPricingUpdate(row);
    if (priceItem) pricingUpdates.push(priceItem);
    // Metadata is stored per model, so two mappings of one model write once.
    if (!seenMetaModels.has(row.modelName)) {
      const metaItem = buildMetadataUpdate(row);
      if (metaItem) {
        metadataUpdates.push(metaItem);
        seenMetaModels.add(row.modelName);
      }
    }
  }
  return { pricingUpdates, metadataUpdates };
}

export function extraChips(row: ReviewRow): ExtraChip[] {
  if (!row.candidatePrice) return [];
  const chips: ExtraChip[] = [];
  for (const dim of EXTRA_DIMS) {
    const newV = row.candidatePrice[dim.field];
    const oldV = row.oldPrice[dim.field];
    if (newV === null && oldV === null) continue;
    chips.push({ labelKey: dim.labelKey, oldV, newV });
  }
  return chips;
}

export function changedExtraChips(row: ReviewRow): ExtraChip[] {
  return extraChips(row).filter((chip) => !samePrice(chip.oldV, chip.newV));
}

export function fmtPrice(v: number | null): string {
  if (v === null) return "—";
  return v.toLocaleString("en-US", { maximumFractionDigits: 4 });
}

function fmtTierRates(tier: PricingTier | undefined): string | null {
  if (!tier) return null;
  return `${fmtPrice(tier.input_cost_per_1m ?? null)} / ${fmtPrice(tier.output_cost_per_1m ?? null)}`;
}

export function changedTierChips(row: ReviewRow): Omit<TierChip, "label">[] {
  if (!row.candidatePrice) return [];
  const oldBy = new Map(row.oldPrice.tiers.map((tier) => [tier.threshold, tier]));
  const newBy = new Map(row.candidatePrice.tiers.map((tier) => [tier.threshold, tier]));
  const thresholds = [...new Set([...oldBy.keys(), ...newBy.keys()])].sort((a, b) => a - b);
  const out: Omit<TierChip, "label">[] = [];
  for (const threshold of thresholds) {
    const oldTier = oldBy.get(threshold);
    const newTier = newBy.get(threshold);
    const changed =
      !oldTier ||
      !newTier ||
      TIER_RATE_KEYS.some((key) => !samePrice(oldTier[key] ?? null, newTier[key] ?? null));
    if (!changed) continue;
    out.push({
      key: threshold,
      oldText: fmtTierRates(oldTier),
      newText: fmtTierRates(newTier) ?? "—",
      changed,
    });
  }
  return out;
}

function fmtServiceTierRates(rates: ServiceTierRates | undefined): string {
  return `${fmtPrice(rates?.input_cost_per_1m ?? null)} / ${fmtPrice(rates?.output_cost_per_1m ?? null)}`;
}

export function changedServiceTierChips(row: ReviewRow): ServiceTierChip[] {
  if (!row.candidatePrice) return [];
  const names = [
    ...new Set([
      ...Object.keys(row.oldPrice.serviceTiers),
      ...Object.keys(row.candidatePrice.serviceTiers),
    ]),
  ].sort();
  return names
    .map((name) => {
      const oldRates = row.oldPrice.serviceTiers[name];
      const newRates = row.candidatePrice?.serviceTiers[name];
      const changed =
        !oldRates ||
        !newRates ||
        TIER_RATE_KEYS.some(
          (field) => !samePrice(oldRates[field] ?? null, newRates[field] ?? null)
        );
      return {
        name,
        oldText: oldRates ? fmtServiceTierRates(oldRates) : null,
        newText: newRates ? fmtServiceTierRates(newRates) : null,
        changed,
      };
    })
    .filter((chip) => chip.changed);
}
