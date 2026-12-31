import { describe, expect, it } from "vitest";
import { buildImageEditBody, buildImageGenerationBody } from "@/utils/imageRequest";
import type { ImageRequestSettings } from "@/utils/imageRequest";

/** Every setting at its default, so a test only states what it changes. */
function settings(overrides: Partial<ImageRequestSettings> = {}): ImageRequestSettings {
  return {
    model: "gpt-image-2.6-flare",
    prompt: "a looping mascot",
    n: 3,
    size: "1024x1024",
    quality: "high",
    background: "transparent",
    moderation: "auto",
    outputFormat: "webp",
    outputCompression: 80,
    frameCount: null,
    frameDurationMs: null,
    ...overrides,
  };
}

/**
 * The body as the proxy receives it. The builders leave absent fields as
 * `undefined`, which JSON drops — assert on the wire shape, not the object.
 */
function wire(body: object): Record<string, unknown> {
  return JSON.parse(JSON.stringify(body));
}

describe("buildImageGenerationBody", () => {
  it("keeps JPEG/WebP compression and never sends non-streaming partial images", () => {
    const body = wire(buildImageGenerationBody(settings({ outputFormat: "webp" })));

    expect(body.n).toBe(3);
    expect(body.output_format).toBe("webp");
    expect(body.output_compression).toBe(80);
    expect(body).not.toHaveProperty("partial_images");
    expect(body).not.toHaveProperty("frame_count");
    expect(body).not.toHaveProperty("frame_duration_ms");
  });

  it("drops compression for PNG, unset format, and envelope formats", () => {
    for (const outputFormat of [null, "png", "gif", "svg"]) {
      const body = wire(buildImageGenerationBody(settings({ outputFormat })));
      expect(body).not.toHaveProperty("output_compression");
    }
  });

  it("sends frame controls within the backend 2-16 range only with animated GIF", () => {
    const tooHigh = wire(
      buildImageGenerationBody(
        settings({ outputFormat: "gif", frameCount: 64, frameDurationMs: 5 })
      )
    );
    expect(tooHigh.frame_count).toBe(16);
    expect(tooHigh.frame_duration_ms).toBe(20);
    expect(tooHigh).not.toHaveProperty("output_compression");

    const png = wire(buildImageGenerationBody(settings({ outputFormat: "png", frameCount: 8 })));
    expect(png).not.toHaveProperty("frame_count");
  });

  it("pins the count to 1 for SVG and bounds n to the backend 1-12 range", () => {
    const svg = wire(buildImageGenerationBody(settings({ outputFormat: "svg", n: 9 })));
    expect(svg.n).toBe(1);

    expect(wire(buildImageGenerationBody(settings({ n: 40 }))).n).toBe(12);
    expect(wire(buildImageGenerationBody(settings({ n: 0 }))).n).toBe(1);
  });

  it("maps size auto and unset optional fields to undefined", () => {
    const body = wire(
      buildImageGenerationBody(
        settings({ size: "auto", background: null, moderation: null, outputCompression: null })
      )
    );

    expect(body).not.toHaveProperty("size");
    expect(body).not.toHaveProperty("background");
    expect(body).not.toHaveProperty("moderation");
    expect(body).not.toHaveProperty("output_compression");
    expect(body.response_format).toBe("url");
  });
});

describe("buildImageEditBody", () => {
  it("maps the uploaded images and the mask", () => {
    const body = buildImageEditBody(
      settings({ outputFormat: "jpeg" }),
      ["data:a", "data:b"],
      "data:m"
    );

    expect(body.images).toEqual([{ image_url: "data:a" }, { image_url: "data:b" }]);
    expect(body.mask).toEqual({ image_url: "data:m" });
    expect(body.output_format).toBe("jpeg");
    expect(body.output_compression).toBe(80);
    expect(body.n).toBe(3);
  });

  it("omits the mask key when no mask was uploaded and never sends partial_images", () => {
    const body = wire(buildImageEditBody(settings(), ["data:a"], null));
    expect(body).not.toHaveProperty("mask");
    expect(body).not.toHaveProperty("partial_images");
  });

  it("never forwards a gif/svg format the endpoint rejects", () => {
    for (const outputFormat of ["gif", "svg"]) {
      const body = wire(buildImageEditBody(settings({ outputFormat }), ["data:a"], null));
      expect(body).not.toHaveProperty("output_format");
      expect(body).not.toHaveProperty("frame_count");
      expect(body).not.toHaveProperty("frame_duration_ms");
      expect(body).not.toHaveProperty("output_compression");
    }
  });
});
