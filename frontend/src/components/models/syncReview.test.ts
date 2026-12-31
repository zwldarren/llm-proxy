import { describe, expect, it } from "vitest";
import {
  applySourceToRow,
  buildSelectedUpdates,
  buildUnifiedRows,
  metaChanges,
} from "./syncReview";

import type { ModelMetadataOption } from "@/types/schemas";

function meta(source: string, over: Partial<ModelMetadataOption> = {}): ModelMetadataOption {
  return {
    source,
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
    ...over,
  };
}

function priceSource(source: string, input: number, output: number) {
  return { source, input_cost_per_1m: input, output_cost_per_1m: output };
}

describe("buildUnifiedRows", () => {
  it("keeps one source selector driving both price and capability candidates", () => {
    const rows = buildUnifiedRows(
      [
        {
          mapping_id: 1,
          model_name: "gemini-2.5-pro",
          provider_model_name: "gemini-2.5-pro",
          provider: "gemini",
          updated: false,
          message: "",
          selected_source: "google",
          new_input_cost: 1.25,
          new_output_cost: 10,
          available_sources: [priceSource("google", 1.25, 10), priceSource("aihubmix", 1.3, 10.5)],
        },
      ],
      [
        {
          model_name: "gemini-2.5-pro",
          old: meta(""),
          available_sources: [
            meta("google", { max_output_tokens: 65536, tool_call: true }),
            meta("aihubmix", { max_output_tokens: 32768, tool_call: false }),
          ],
          selected_source: "google",
          message: "",
        },
      ]
    );

    expect(rows).toHaveLength(1);
    const row = rows[0]!;
    expect(row.sourceKey).toBe("google");
    expect(row.sourceOptions[0]).toBe("google");
    expect(row.candidatePrice?.input).toBe(1.25);
    expect(row.candidateMeta?.max_output_tokens).toBe(65536);

    applySourceToRow(row, "aihubmix");
    expect(row.candidatePrice?.input).toBe(1.3);
    expect(row.candidateMeta?.max_output_tokens).toBe(32768);
  });

  it("never preselects a row where either price or capability overwrites a stored value", () => {
    // Price is a safe fill, but reasoning flips true -> false (overwrite).
    const [row] = buildUnifiedRows(
      [
        {
          mapping_id: 1,
          model_name: "gpt-4o",
          provider_model_name: "gpt-4o",
          provider: "openai",
          old_input_cost: null,
          old_output_cost: null,
          updated: false,
          message: "",
          selected_source: "openai",
          new_input_cost: 2.5,
          new_output_cost: 10,
          available_sources: [priceSource("openai", 2.5, 10)],
        },
      ],
      [
        {
          model_name: "gpt-4o",
          old: meta("", { reasoning: true }),
          available_sources: [meta("openai", { reasoning: false, tool_call: true })],
          selected_source: "openai",
          message: "",
        },
      ]
    );

    expect(row!.selected).toBe(false);
    expect(metaChanges(row!)).toHaveLength(2);

    // Selecting it manually writes both diffs.
    row!.selected = true;
    const { pricingUpdates, metadataUpdates } = buildSelectedUpdates([row!]);
    expect(pricingUpdates).toEqual([
      { mapping_id: 1, input_cost_per_1m: 2.5, output_cost_per_1m: 10 },
    ]);
    expect(metadataUpdates).toEqual([{ model_name: "gpt-4o", reasoning: false, tool_call: true }]);
  });

  it("dedupes model-level metadata updates across multiple mappings of one model", () => {
    const pricingResults = [1, 2].map((id) => ({
      mapping_id: id,
      model_name: "gpt-4o",
      provider_model_name: "gpt-4o",
      provider: id === 1 ? "openai" : "azure",
      updated: false,
      message: "",
      selected_source: "openai",
      new_input_cost: 2.5 + id,
      new_output_cost: 10,
      available_sources: [priceSource("openai", 2.5 + id, 10)],
    }));
    const metaResult = [
      {
        model_name: "gpt-4o",
        old: meta(""),
        available_sources: [meta("openai", { tool_call: true })],
        selected_source: "openai",
        message: "",
      },
    ];
    const rows = buildUnifiedRows(pricingResults, metaResult);
    // Both rows are pure fills -> both preselected.
    expect(rows.every((r) => r.selected)).toBe(true);

    const { pricingUpdates, metadataUpdates } = buildSelectedUpdates(rows);
    expect(pricingUpdates).toHaveLength(2);
    expect(metadataUpdates).toEqual([{ model_name: "gpt-4o", tool_call: true }]);
  });

  it("keeps capability-only rows when a model has no pricing mapping row", () => {
    const rows = buildUnifiedRows(
      [],
      [
        {
          model_name: "orphan-model",
          old: meta(""),
          available_sources: [meta("openai", { tool_call: true })],
          selected_source: "openai",
          message: "",
        },
      ]
    );
    expect(rows[0]!.mappingId).toBeNull();
    expect(rows[0]!.selected).toBe(true);
    expect(buildSelectedUpdates(rows).metadataUpdates).toEqual([
      { model_name: "orphan-model", tool_call: true },
    ]);
  });
});
