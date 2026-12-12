import {
  AudioLines,
  Binary,
  Brain,
  Braces,
  Eye,
  FlaskConical,
  ImagePlus,
  ListOrdered,
  LockOpen,
  Mic,
  Paperclip,
  Radio,
  Scale,
  Thermometer,
  Video,
  Volume2,
  Wrench,
  type LucideIcon,
} from "@lucide/vue";
import type { ModelCapability } from "@/types/schemas";

interface CapabilityMeta {
  /** i18n key under the `plaza.capability` namespace */
  labelKey: string;
  icon: LucideIcon;
  /** Subtle semantic tint classes (badge/chip), per DESIGN.md action palette */
  badgeClass: string;
  /** Text tint used when the icon appears outside a badge */
  iconClass: string;
  /**
   * Whether the flag sits in this section rather than the informational one. The
   * media-input flags filter the smart-routing candidate pool; rerank, evaluation
   * and realtime decide whether an endpoint accepts the model; image generation,
   * TTS, STT and embedding only label the catalog.
   */
  bound: boolean;
}

/**
 * Display metadata for model capability tags shown in the model plaza.
 * Order here defines the display order of badges and filter chips: proxy-bound
 * capabilities first, then informational models.dev attributes.
 */
export const CAPABILITY_META: Record<ModelCapability, CapabilityMeta> = {
  vision: {
    labelKey: "plaza.capability.vision",
    icon: Eye,
    badgeClass: "border-action-blue/30 bg-action-blue/15 text-action-blue",
    iconClass: "text-action-blue",
    bound: true,
  },
  audio_input: {
    labelKey: "plaza.capability.audioInput",
    icon: Volume2,
    badgeClass: "border-action-amber/30 bg-action-amber/15 text-action-amber",
    iconClass: "text-action-amber",
    bound: true,
  },
  video_input: {
    labelKey: "plaza.capability.videoInput",
    icon: Video,
    badgeClass: "border-action-violet/30 bg-action-violet/15 text-action-violet",
    iconClass: "text-action-violet",
    bound: true,
  },
  image_generation: {
    labelKey: "plaza.capability.imageGeneration",
    icon: ImagePlus,
    badgeClass: "border-action-violet/30 bg-action-violet/15 text-action-violet",
    iconClass: "text-action-violet",
    bound: true,
  },
  tts: {
    labelKey: "plaza.capability.tts",
    icon: AudioLines,
    badgeClass: "border-action-amber/30 bg-action-amber/15 text-action-amber",
    iconClass: "text-action-amber",
    bound: true,
  },
  stt: {
    labelKey: "plaza.capability.stt",
    icon: Mic,
    badgeClass: "border-action-blue/30 bg-action-blue/15 text-action-blue",
    iconClass: "text-action-blue",
    bound: true,
  },
  embedding: {
    labelKey: "plaza.capability.embedding",
    icon: Binary,
    badgeClass: "border-action-teal/30 bg-action-teal/15 text-action-teal",
    iconClass: "text-action-teal",
    bound: true,
  },
  rerank: {
    labelKey: "plaza.capability.rerank",
    icon: ListOrdered,
    badgeClass: "border-action-teal/30 bg-action-teal/15 text-action-teal",
    iconClass: "text-action-teal",
    bound: true,
  },
  realtime: {
    labelKey: "plaza.capability.realtime",
    icon: Radio,
    badgeClass: "border-action-blue/30 bg-action-blue/15 text-action-blue",
    iconClass: "text-action-blue",
    bound: true,
  },
  systemone: {
    labelKey: "plaza.capability.systemone",
    icon: Scale,
    badgeClass: "border-action-violet/30 bg-action-violet/15 text-action-violet",
    iconClass: "text-action-violet",
    bound: true,
  },
  reasoning: {
    labelKey: "plaza.capability.reasoning",
    icon: Brain,
    badgeClass: "border-action-violet/30 bg-action-violet/15 text-action-violet",
    iconClass: "text-action-violet",
    bound: false,
  },
  tool_call: {
    labelKey: "plaza.capability.toolCall",
    icon: Wrench,
    badgeClass: "border-action-teal/30 bg-action-teal/15 text-action-teal",
    iconClass: "text-action-teal",
    bound: false,
  },
  structured_output: {
    labelKey: "plaza.capability.structuredOutput",
    icon: Braces,
    badgeClass: "border-action-teal/30 bg-action-teal/15 text-action-teal",
    iconClass: "text-action-teal",
    bound: false,
  },
  attachment: {
    labelKey: "plaza.capability.attachment",
    icon: Paperclip,
    badgeClass: "border-action-blue/30 bg-action-blue/15 text-action-blue",
    iconClass: "text-action-blue",
    bound: false,
  },
  temperature: {
    labelKey: "plaza.capability.temperature",
    icon: Thermometer,
    badgeClass: "border-action-amber/30 bg-action-amber/15 text-action-amber",
    iconClass: "text-action-amber",
    bound: false,
  },
  open_weights: {
    labelKey: "plaza.capability.openWeights",
    icon: LockOpen,
    badgeClass: "border-action-teal/30 bg-action-teal/15 text-action-teal",
    iconClass: "text-action-teal",
    bound: false,
  },
  experimental: {
    labelKey: "plaza.capability.experimental",
    icon: FlaskConical,
    badgeClass: "border-action-amber/30 bg-action-amber/15 text-action-amber",
    iconClass: "text-action-amber",
    bound: false,
  },
};

export const CAPABILITY_ORDER = Object.keys(CAPABILITY_META) as ModelCapability[];

/** Capabilities that steer routing or endpoint access. */
export const BOUND_CAPABILITIES = (Object.keys(CAPABILITY_META) as ModelCapability[]).filter(
  (cap) => CAPABILITY_META[cap].bound
);

/** Informational capabilities mirroring models.dev attributes (display-only). */
export const INFO_CAPABILITIES = (Object.keys(CAPABILITY_META) as ModelCapability[]).filter(
  (cap) => !CAPABILITY_META[cap].bound
);
