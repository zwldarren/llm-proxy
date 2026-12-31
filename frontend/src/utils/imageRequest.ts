/**
 * Request bodies for the images playground.
 *
 * The cross-field rules of GPT Image 2.6 live in the backend serializer
 * (`ImageGenerationsSerializer._validate_output_format_constraints`); these
 * builders apply the same rules client-side so the console never sends a body
 * the proxy would reject with a 400.
 */
import type { ImageEditRequest, ImageGenerationRequest } from "@/types/schemas";
import { isEnvelopeOutputFormat, isGifOutputFormat } from "@/utils/imageOutputFormat";

/** The settings sheet's current values, as the view holds them. */
export interface ImageRequestSettings {
  model: string;
  prompt: string;
  n: number;
  /** "auto" or a WIDTHxHEIGHT resolution. */
  size: string;
  quality: string;
  background: string | null;
  moderation: string | null;
  outputFormat: string | null;
  outputCompression: number | null;
  frameCount: number | null;
  frameDurationMs: number | null;
}

function clampInt(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, Math.round(value)));
}

/** `output_compression` is meaningful to upstream image APIs only for JPEG/WebP. */
export function supportsOutputCompression(format?: string | null): boolean {
  return format === "jpeg" || format === "webp";
}

function outputCompressionFor(format: string | null, value: number | null): number | undefined {
  if (!supportsOutputCompression(format) || value === null) return undefined;
  return clampInt(value, 0, 100);
}

/**
 * Body for `POST /v1/images/generations`.
 *
 * GIF/SVG output drops compression, SVG pins `n` to 1, and the frame controls
 * only travel with GIF (the proxy rejects them otherwise). `partial_images` is
 * only sent for streaming image requests, which this non-streaming view does
 * not issue, so it is intentionally absent from the builder.
 */
export function buildImageGenerationBody(settings: ImageRequestSettings): ImageGenerationRequest {
  const gif = isGifOutputFormat(settings.outputFormat);
  return {
    prompt: settings.prompt,
    model: settings.model,
    // SVG is one vector document, so the count is not the user's to choose.
    n: settings.outputFormat === "svg" ? 1 : clampInt(settings.n, 1, 12),
    size: settings.size !== "auto" ? settings.size : undefined,
    quality: settings.quality,
    background: settings.background || undefined,
    moderation: settings.moderation || undefined,
    output_compression: outputCompressionFor(settings.outputFormat, settings.outputCompression),
    output_format: settings.outputFormat || undefined,
    frame_count:
      gif && settings.frameCount !== null ? clampInt(settings.frameCount, 2, 16) : undefined,
    frame_duration_ms:
      gif && settings.frameDurationMs !== null
        ? Math.max(20, Math.round(settings.frameDurationMs))
        : undefined,
    response_format: "url",
  };
}

/**
 * Body for `POST /v1/images/edits`.
 *
 * The edits endpoint is generation-format only (png/jpeg/webp), so an envelope
 * format is never forwarded even if the caller still holds one.
 */
export function buildImageEditBody(
  settings: ImageRequestSettings,
  images: string[],
  mask: string | null
): ImageEditRequest {
  const body: ImageEditRequest = {
    prompt: settings.prompt,
    model: settings.model,
    images: images.slice(0, 16).map((imageUrl) => ({ image_url: imageUrl })),
    n: clampInt(settings.n, 1, 12),
    size: settings.size !== "auto" ? settings.size : undefined,
    quality: settings.quality,
    background: settings.background || undefined,
    moderation: settings.moderation || undefined,
    output_compression: outputCompressionFor(settings.outputFormat, settings.outputCompression),
    output_format: isEnvelopeOutputFormat(settings.outputFormat)
      ? undefined
      : settings.outputFormat || undefined,
  };
  // The mask key is omitted rather than nulled so the wire shape matches a
  // request that never set one.
  if (mask) body.mask = { image_url: mask };
  return body;
}
