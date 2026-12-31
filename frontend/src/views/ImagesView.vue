<script setup lang="ts">
import {
  ImageIcon,
  Loader2,
  Plus,
  Settings2,
  Trash2,
  Upload,
  X,
  AlertTriangle,
  FileJson2,
  RotateCcw,
  ChevronLeft,
  ChevronRight,
  Square,
} from "@lucide/vue";

defineOptions({ name: "ImagesView" });
import { computed, onActivated, onBeforeUnmount, onMounted, ref, watch } from "vue";
import { RouterLink } from "vue-router";
import { useI18n } from "vue-i18n";
import { toast } from "vue-sonner";
import ImagesSettings from "@/components/images/ImagesSettings.vue";
import ModelPickerPlaceholder from "@/components/common/ModelPickerPlaceholder.vue";
import PlaygroundModelPicker from "@/components/common/PlaygroundModelPicker.vue";
import RunInspector from "@/components/playground/RunInspector.vue";
import StatusBadge from "@/components/common/StatusBadge.vue";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogDescription, DialogTitle } from "@/components/ui/dialog";
import { Textarea } from "@/components/ui/textarea";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { imagesApi } from "@/services/api/images";
import { HttpError, TimeoutError } from "@/services/http";
import { getErrorMessage } from "@/utils/error";
import { safeImageUrl } from "@/utils/safeUrl";
import {
  imageFileExtension,
  imageMimeType,
  isEnvelopeOutputFormat,
} from "@/utils/imageOutputFormat";
import { buildImageEditBody, buildImageGenerationBody } from "@/utils/imageRequest";
import type { ImageRequestSettings } from "@/utils/imageRequest";
import { STORAGE_KEYS } from "@/constants/storageKeys";
import { HEADER_CHIP_CLASS, SELECTED_CLASS } from "@/lib/controlMetric";
import { formatClock, formatLatency, makeRunId } from "@/utils/runs";
import { useAuthStore } from "@/stores/auth";
import { useModelStore } from "@/stores/models";
import type { ImageData, UploadedImage } from "@/types/schemas";
import type { ImageRun, RunStatus } from "@/types/runs";
import { useModelCatalog } from "@/composables/useModelCatalog";

const { t } = useI18n();

const authStore = useAuthStore();

const {
  models,
  selectedModel,
  isLoadingModels,
  modelsError,
  modelsPlaceholderLabel,
  loadModels,
  refreshModels,
} = useModelCatalog({
  storageKey: STORAGE_KEYS.IMAGES_MODEL,
  namespace: "images",
  // Only a model configured for image generation can serve /v1/images/*.
  capability: "image_generation",
  emptyLabelKey: "images.noImageModels",
});

const modelStore = useModelStore();

// Prompt
const prompt = ref("");

// Uploaded images
const uploadedImages = ref<UploadedImage[]>([]);
const maskImage = ref<UploadedImage | null>(null);
const imageInputRef = ref<HTMLInputElement | null>(null);
const maskInputRef = ref<HTMLInputElement | null>(null);
const isDragOverMain = ref(false);
let dragDepth = 0;

// Settings
const showSettings = ref(false);
const numberOfImages = ref(1);
const size = ref("auto");
const quality = ref("auto");
const background = ref<string | null>(null);
const moderation = ref<string | null>(null);
const outputCompression = ref<number | null>(null);
const outputFormat = ref<string | null>(null);
const frameCount = ref<number | null>(null);
const frameDurationMs = ref<number | null>(null);

// GIF and SVG responses use a different envelope: no streaming, no partial
// images, no compression (and SVG requires exactly one image).
const isEnvelopeFormat = computed(() => isEnvelopeOutputFormat(outputFormat.value));

// Session-scoped run history so a new run never silently destroys the batch
// an operator was comparing against. Payloads stay in memory only.
const runs = ref<ImageRun[]>([]);
const activeRunId = ref<string | null>(null);
const currentRun = computed(() => runs.value.find((run) => run.id === activeRunId.value) ?? null);
const inFlightRunId = ref<string | null>(null);
const isGenerating = computed(() => inFlightRunId.value !== null);
let activeAbortController: AbortController | null = null;

const showInspector = ref(false);
const previewIndex = ref<number | null>(null);
const imageDimensions = ref<Record<string, { width: number; height: number }>>({});

// Modal Sheets share one modal layer at a time.
watch(showSettings, (open) => {
  if (open) showInspector.value = false;
});
watch(showInspector, (open) => {
  if (open) showSettings.value = false;
});
watch(activeRunId, () => {
  previewIndex.value = null;
});

// Computed
const isEditMode = computed(() => uploadedImages.value.length > 0);
const hasMaskWithoutBaseImage = computed(
  () => Boolean(maskImage.value) && uploadedImages.value.length === 0
);
const noImageCapability = computed(
  () => !isLoadingModels.value && !modelsError.value && models.value.length === 0
);

watch(isEditMode, (editing) => {
  if (editing && isEnvelopeFormat.value) {
    outputFormat.value = null;
  }
});

// A live elapsed clock for streaming runs avoids a placeholder "…" while the
// provider is still working; settled runs show their measured total duration.
const nowTick = ref(Date.now());
let elapsedTimer: ReturnType<typeof setInterval> | null = null;
watch(
  isGenerating,
  (active) => {
    if (elapsedTimer) {
      clearInterval(elapsedTimer);
      elapsedTimer = null;
    }
    if (active) {
      nowTick.value = Date.now();
      elapsedTimer = setInterval(() => {
        nowTick.value = Date.now();
      }, 250);
    }
  },
  { immediate: true }
);

const displayLatencyMs = computed(() => {
  const run = currentRun.value;
  if (!run) return undefined;
  if (run.latencyMs !== undefined) return run.latencyMs;
  return run.status === "streaming" ? Math.max(0, nowTick.value - run.startedAt) : undefined;
});

const runEndpoint = (run: ImageRun): string =>
  run.mode === "edits" ? "/v1/images/edits" : "/v1/images/generations";

const sizeDisplayLabel = (value: string): string =>
  value === "auto" ? t("images.sizeAuto") : value;

const qualityLabel = (value: string): string => {
  const keys: Record<string, string> = {
    auto: "images.qualityAuto",
    low: "images.qualityLow",
    medium: "images.qualityMedium",
    high: "images.qualityHigh",
    xhigh: "images.qualityXhigh",
    max: "images.qualityMax",
  };
  return keys[value] ? t(keys[value]) : value;
};

const currentRunNumber = computed(() => {
  if (!currentRun.value) return undefined;
  const index = runs.value.findIndex((r) => r.id === currentRun.value?.id);
  return index >= 0 ? index + 1 : undefined;
});

const runStatusLabel = (status: RunStatus): string => {
  switch (status) {
    case "ok":
      return t("playground.statusOk");
    case "error":
      return t("playground.statusError");
    case "stopped":
      return t("playground.statusStopped");
    default:
      return t("playground.statusStreaming");
  }
};

const measuredFirstSize = computed(() => {
  const run = currentRun.value;
  if (!run) return null;
  for (let i = 0; i < run.images.length; i++) {
    const dims = imageDimensions.value[`${run.id}:${i}`];
    if (dims) return `${dims.width}×${dims.height}`;
  }
  return null;
});

const inspectorExtraRows = computed(() => {
  const run = currentRun.value;
  if (!run) return [];
  const rows: { label: string; value: string }[] = [
    {
      label: t("images.size"),
      value: measuredFirstSize.value ?? sizeDisplayLabel(run.size),
    },
    { label: t("images.quality"), value: qualityLabel(run.quality) },
    { label: t("images.numberOfImages"), value: String(run.n) },
  ];
  if (run.outputFormat) {
    rows.push({ label: t("images.outputFormat"), value: run.outputFormat.toUpperCase() });
  }
  if (run.httpStatus !== undefined) {
    rows.push({ label: "HTTP", value: String(run.httpStatus) });
  }
  return rows;
});

const clearRuns = () => {
  if (runs.value.length === 0 || isGenerating.value) return;
  const snapshot = [...runs.value];
  const previousActiveId = activeRunId.value;
  runs.value = [];
  activeRunId.value = null;
  showInspector.value = false;
  previewIndex.value = null;
  toast.success(t("images.resultsCleared"), {
    duration: 10000,
    action: {
      label: t("common.undo"),
      onClick: () => {
        runs.value = snapshot;
        activeRunId.value = snapshot.some((r) => r.id === previousActiveId)
          ? previousActiveId
          : (snapshot.at(-1)?.id ?? null);
      },
    },
  });
};

const settingsSummary = computed(
  () =>
    `${t("images.size")} · ${size.value === "auto" ? t("images.sizeAuto") : size.value} · ${numberOfImages.value}`
);

const isSubmitDisabled = computed(
  () =>
    !prompt.value.trim() ||
    isGenerating.value ||
    !selectedModel.value ||
    hasMaskWithoutBaseImage.value
);

const submitHint = computed(() => {
  if (isGenerating.value) return t("images.hintGenerating");
  if (hasMaskWithoutBaseImage.value) return "";
  if (!selectedModel.value) {
    return noImageCapability.value ? t("images.hintEnableImageModel") : t("images.hintNoModel");
  }
  if (!prompt.value.trim()) return t("images.hintNoPrompt");
  return "";
});

// File helpers
function fileToBase64(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result as string);
    reader.onerror = () => reject(new Error("Failed to read file"));
    reader.readAsDataURL(file);
  });
}

import { uuid } from "@/utils/uuid";

async function handleImageFiles(files: FileList | File[]) {
  const fileArr = Array.from(files);
  const newImages: UploadedImage[] = [];
  for (const file of fileArr) {
    if (!file.type.startsWith("image/")) continue;
    const base64 = await fileToBase64(file);
    newImages.push({ id: uuid(), base64, file });
  }
  uploadedImages.value = [...uploadedImages.value, ...newImages].slice(0, 16);
}

async function handleMaskFile(file: File) {
  if (!file.type.startsWith("image/")) return;
  const base64 = await fileToBase64(file);
  maskImage.value = { id: uuid(), base64, file };
}

function removeUploadedImage(id: string) {
  uploadedImages.value = uploadedImages.value.filter((img) => img.id !== id);
}

function removeMaskImage() {
  maskImage.value = null;
  if (maskInputRef.value) maskInputRef.value.value = "";
}

function onImagesInputChange(e: Event) {
  const input = e.target as HTMLInputElement;
  if (input.files?.length) void handleImageFiles(input.files);
  input.value = "";
}

function onMaskInputChange(e: Event) {
  const input = e.target as HTMLInputElement;
  if (input.files?.[0]) void handleMaskFile(input.files[0]);
  input.value = "";
}

const hasDraggedFiles = (e: DragEvent) => Boolean(e.dataTransfer?.types?.includes("Files"));

function onDragEnterMain(e: DragEvent) {
  if (!hasDraggedFiles(e)) return;
  e.preventDefault();
  dragDepth += 1;
  isDragOverMain.value = true;
}

function onDragOverMain(e: DragEvent) {
  if (!hasDraggedFiles(e)) return;
  e.preventDefault();
  if (e.dataTransfer) e.dataTransfer.dropEffect = "copy";
}

function onDragLeaveMain() {
  dragDepth = Math.max(0, dragDepth - 1);
  if (dragDepth === 0) isDragOverMain.value = false;
}

function onDropMain(e: DragEvent) {
  e.preventDefault();
  dragDepth = 0;
  isDragOverMain.value = false;
  if (e.dataTransfer?.files?.length) void handleImageFiles(e.dataTransfer.files);
}

// Dropping files outside the main canvas must never navigate the browser away.
function preventWindowFileDrop(e: DragEvent) {
  if (hasDraggedFiles(e)) e.preventDefault();
}

function resetSettings() {
  numberOfImages.value = 1;
  size.value = "auto";
  quality.value = "auto";
  background.value = null;
  moderation.value = null;
  outputCompression.value = null;
  outputFormat.value = null;
  frameCount.value = null;
  frameDurationMs.value = null;
}

function patchRun(id: string, patch: Partial<ImageRun>) {
  const index = runs.value.findIndex((r) => r.id === id);
  if (index !== -1) runs.value[index] = { ...runs.value[index], ...patch };
}

function extractRequestId(data: unknown): string | null {
  if (!data || typeof data !== "object") return null;
  const record = data as Record<string, unknown>;
  const err = record.error as Record<string, unknown> | undefined;
  for (const candidate of [err?.request_id, record.request_id, record.requestId, record.error_id]) {
    if (typeof candidate === "string" && candidate) return candidate;
  }
  return null;
}

function stopGeneration() {
  activeAbortController?.abort();
}

async function handleSubmit() {
  if (isGenerating.value) return;
  if (!prompt.value.trim()) {
    toast.warning(t("images.noPrompt"));
    return;
  }
  if (!selectedModel.value) {
    toast.warning(t("images.noModel"));
    return;
  }
  if (hasMaskWithoutBaseImage.value) {
    toast.warning(t("images.hintMaskNeedsBase"));
    return;
  }

  const controller = new AbortController();
  activeAbortController = controller;

  // Snapshot everything at submit time so an in-flight run never reads later
  // edits to the prompt or file inputs.
  const editMode = isEditMode.value;
  const settings: ImageRequestSettings = {
    model: selectedModel.value,
    prompt: prompt.value.trim(),
    n: numberOfImages.value,
    size: size.value,
    quality: quality.value,
    background: background.value,
    moderation: moderation.value,
    outputFormat: outputFormat.value,
    outputCompression: outputCompression.value,
    frameCount: frameCount.value,
    frameDurationMs: frameDurationMs.value,
  };
  const generationBody = editMode ? null : buildImageGenerationBody(settings);
  const editBody = editMode
    ? buildImageEditBody(
        settings,
        uploadedImages.value.map((img) => img.base64),
        maskImage.value?.base64 ?? null
      )
    : null;
  const sentBody = generationBody ?? editBody;

  const run: ImageRun = {
    id: makeRunId(),
    mode: editMode ? "edits" : "generations",
    model: settings.model,
    prompt: settings.prompt,
    n: sentBody?.n ?? settings.n,
    size: settings.size,
    quality: settings.quality,
    startedAt: Date.now(),
    status: "streaming",
    payload: JSON.parse(JSON.stringify(sentBody)) as Record<string, unknown>,
    images: [],
    outputFormat: settings.outputFormat,
  };
  runs.value = [...runs.value.slice(-11), run];
  activeRunId.value = run.id;
  inFlightRunId.value = run.id;
  const runStart = performance.now();

  try {
    const options = {
      signal: controller.signal,
      onHeaders: (meta: { httpStatus: number; requestId: string | null }) => {
        patchRun(run.id, { httpStatus: meta.httpStatus, requestId: meta.requestId });
      },
    };
    let images: ImageData[];
    if (generationBody) {
      const response = await imagesApi.generateImage(generationBody, options);
      images = response.data || [];
    } else if (editBody) {
      const response = await imagesApi.editImage(editBody, options);
      images = response.data || [];
    } else {
      return;
    }

    if (controller.signal.aborted) throw new DOMException("Request aborted", "AbortError");
    patchRun(run.id, {
      images,
      status: "ok",
      latencyMs: Math.round(performance.now() - runStart),
    });
    if (images.length === 0) {
      toast.warning(t("images.noResults"));
    }
  } catch (error) {
    const latencyMs = Math.round(performance.now() - runStart);
    if (controller.signal.aborted) {
      patchRun(run.id, { status: "stopped", latencyMs });
    } else {
      const settled = runs.value.find((r) => r.id === run.id);
      const httpStatus = error instanceof HttpError ? error.status : settled?.httpStatus;
      const requestId =
        settled?.requestId ?? (error instanceof HttpError ? extractRequestId(error.data) : null);
      const message =
        error instanceof TimeoutError ? t("images.timeoutError") : getErrorMessage(error);
      patchRun(run.id, {
        status: "error",
        latencyMs,
        errorMessage: message,
        httpStatus,
        requestId,
      });
      // The persistent error card carries status, request id, logs link and
      // retry — a duplicate toast saying the same sentence is pure noise.
    }
  } finally {
    if (activeAbortController === controller) {
      activeAbortController = null;
      inFlightRunId.value = null;
    }
  }
}

const retryCurrentRun = () => {
  if (isGenerating.value) return;
  if (!prompt.value.trim() && currentRun.value) prompt.value = currentRun.value.prompt;
  void handleSubmit();
};

function b64DataUrl(image: ImageData, run?: ImageRun | null): string {
  return `data:${imageMimeType(run?.outputFormat)};base64,${image.b64_json}`;
}

function getImageSource(image: ImageData): string | null {
  if (image.url) return safeImageUrl(image.url) ?? null;
  if (image.b64_json) return b64DataUrl(image, currentRun.value);
  return null;
}

function canOpenInNewTab(image: ImageData): boolean {
  return Boolean(safeImageUrl(getImageSource(image)));
}

async function downloadImage(image: ImageData, index: number) {
  try {
    let blob: Blob;
    if (image.b64_json) {
      const binaryStr = atob(image.b64_json);
      const bytes = Uint8Array.from(binaryStr, (c) => c.charCodeAt(0));
      blob = new Blob([bytes], { type: imageMimeType(currentRun.value?.outputFormat) });
    } else if (image.url) {
      const source = safeImageUrl(image.url);
      if (!source) return;
      const response = await fetch(source);
      blob = await response.blob();
    } else {
      return;
    }
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `image-${index + 1}.${imageFileExtension(currentRun.value?.outputFormat)}`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  } catch {
    toast.error(t("common.error"));
  }
}

function openInNewTab(image: ImageData) {
  const src = safeImageUrl(getImageSource(image));
  if (src) window.open(src, "_blank", "noopener,noreferrer");
}

function aspectRatioForSize(sizeValue: string): string {
  const match = /^(\d+)x(\d+)$/.exec(sizeValue);
  return match ? `${Number(match[1])} / ${Number(match[2])}` : "1 / 1";
}

function cardAspectRatio(run: ImageRun, index: number): string {
  const dims = imageDimensions.value[`${run.id}:${index}`];
  return dims ? `${dims.width} / ${dims.height}` : aspectRatioForSize(run.size);
}

function onImageLoad(runId: string, index: number, event: Event) {
  const el = event.target as HTMLImageElement;
  if (!el.naturalWidth || !el.naturalHeight) return;
  imageDimensions.value = {
    ...imageDimensions.value,
    [`${runId}:${index}`]: { width: el.naturalWidth, height: el.naturalHeight },
  };
}

const previewImage = computed(() =>
  previewIndex.value !== null && currentRun.value
    ? (currentRun.value.images[previewIndex.value] ?? null)
    : null
);
const previewSource = computed(() =>
  previewImage.value ? getImageSource(previewImage.value) : null
);

const openPreview = (index: number) => {
  previewIndex.value = index;
};
const stepPreview = (delta: number) => {
  const total = currentRun.value?.images.length ?? 0;
  if (!total || previewIndex.value === null) return;
  previewIndex.value = (previewIndex.value + delta + total) % total;
};

const isFirstLoad = ref(true);

onMounted(async () => {
  window.addEventListener("dragover", preventWindowFileDrop);
  window.addEventListener("drop", preventWindowFileDrop);
  if (isFirstLoad.value) {
    if (authStore.isAdmin) {
      try {
        await modelStore.fetchModels();
      } catch (err) {
        console.error("Failed to fetch models store in images view:", err);
      }
    }
    await loadModels();
    isFirstLoad.value = false;
  }
});

onBeforeUnmount(() => {
  window.removeEventListener("dragover", preventWindowFileDrop);
  window.removeEventListener("drop", preventWindowFileDrop);
  if (elapsedTimer) clearInterval(elapsedTimer);
  activeAbortController?.abort();
});

onActivated(async () => {
  if (isFirstLoad.value) return;

  if (authStore.isAdmin) {
    try {
      await modelStore.fetchModels(true);
    } catch (err) {
      console.error("Failed to fetch models store in images view on activation:", err);
    }
  }

  if (models.value.length === 0 && !isLoadingModels.value) {
    void loadModels();
  }
});
</script>

<template>
  <AppLayout layoutMode="full">
    <template #header>
      <header
        class="config-header-bar flex min-h-14 h-auto items-center justify-between gap-2 py-1.5 sm:h-14 sm:py-0 z-20 shrink-0"
      >
        <div class="flex min-w-0 flex-1 items-center gap-2">
          <h1 class="sr-only">{{ t("images.title") }}</h1>
          <PlaygroundModelPicker
            v-if="models.length > 0"
            v-model="selectedModel"
            :models="models"
            :aria-label="t('images.selectModel')"
            trigger-class="max-w-[54vw] sm:max-w-[240px] xl:max-w-[280px]"
          />

          <!-- Same fallback surface as Chat: loading, retry, and empty states stay aligned. -->
          <ModelPickerPlaceholder
            v-else
            class="max-w-[54vw]"
            :loading="isLoadingModels"
            :error="modelsError"
            :label="modelsPlaceholderLabel"
            :to="authStore.isAdmin ? '/models' : undefined"
            @retry="refreshModels"
          />

          <div class="hidden sm:block h-4 w-px bg-border/60 shrink-0" aria-hidden="true" />

          <!-- Fixed/auto-switched endpoint: read-only chip with the same h-9 surface as the picker. -->
          <div
            :title="t('chat.protocolEndpoint')"
            :class="[
              HEADER_CHIP_CLASS,
              'touch-target hidden cursor-default select-none items-center font-mono text-xs hover:border-border/60 hover:bg-transparent dark:hover:bg-transparent sm:flex',
            ]"
          >
            <span class="font-sans text-muted-foreground">API</span>
            <span class="truncate text-foreground/85">
              {{ isEditMode ? "/v1/images/edits" : "/v1/images/generations" }}
            </span>
          </div>
        </div>

        <div class="flex items-center gap-1 shrink-0">
          <Tooltip v-if="runs.length > 0">
            <TooltipTrigger asChild>
              <span>
                <Button
                  variant="ghost"
                  size="icon-sm"
                  :disabled="isGenerating"
                  @click="clearRuns"
                  :aria-label="t('images.clearResults')"
                  class="rounded-lg text-muted-foreground hover:text-destructive hover:bg-destructive/10"
                >
                  <Trash2 class="w-4 h-4" />
                </Button>
              </span>
            </TooltipTrigger>
            <TooltipContent side="bottom">
              <p>
                {{ isGenerating ? t("images.clearWhileGeneratingHint") : t("images.clearResults") }}
              </p>
            </TooltipContent>
          </Tooltip>
        </div>
      </header>
    </template>

    <!-- Main Content: drag/drop and window-level guards cover the whole canvas -->
    <div
      class="brand-main-shell flex-1 flex relative overflow-hidden"
      @dragenter="onDragEnterMain"
      @dragover="onDragOverMain"
      @dragleave="onDragLeaveMain"
      @drop="onDropMain"
    >
      <div class="flex-1 flex flex-col overflow-hidden">
        <div class="flex-1 overflow-y-auto px-4 sm:px-6 py-4 sm:py-6">
          <div class="max-w-3xl mx-auto space-y-5">
            <section
              class="flight-card overflow-hidden transition-all duration-200 focus-within:border-primary/50 focus-within:ring-1 focus-within:ring-primary/40"
              :class="{ 'border-primary/60 bg-muted/10 ring-1 ring-primary/30': isDragOverMain }"
              aria-labelledby="images-generator-heading"
            >
              <header
                class="flex flex-wrap items-center justify-between gap-x-3 gap-y-1 border-b border-border/55 px-4 py-3 sm:px-5"
              >
                <div class="flex min-w-0 items-center gap-2.5">
                  <div class="icon-container icon-container-sm shrink-0" aria-hidden="true">
                    <ImageIcon class="w-4 h-4 text-primary" />
                  </div>
                  <div class="min-w-0">
                    <h2
                      id="images-generator-heading"
                      class="text-base font-semibold text-foreground"
                    >
                      {{ t("images.title") }}
                    </h2>
                    <p class="text-xs text-muted-foreground">
                      {{ t("images.description") }}
                    </p>
                  </div>
                </div>
                <code class="font-mono text-xs text-muted-foreground">
                  {{ isEditMode ? "POST /v1/images/edits" : "POST /v1/images/generations" }}
                </code>
              </header>

              <!-- Prompt Area -->
              <div class="px-4 pt-4 sm:px-5 sm:pt-5">
                <Textarea
                  v-model="prompt"
                  :placeholder="t('images.enterPrompt')"
                  class="min-h-32 resize-none border-0 bg-transparent shadow-none text-base leading-relaxed placeholder:text-muted-foreground focus-visible:ring-0 focus-visible:ring-offset-0"
                  :disabled="isGenerating"
                />
                <p v-if="!uploadedImages.length" class="mt-1.5 text-xs text-muted-foreground">
                  {{ t("images.uploadImagesHint") }}
                </p>
              </div>

              <!-- Thumbnails strip -->
              <div v-if="uploadedImages.length > 0" class="px-4 sm:px-5 pt-3 pb-3">
                <div class="flex items-center gap-2 overflow-x-auto pb-1">
                  <div
                    v-for="img in uploadedImages"
                    :key="img.id"
                    class="relative group shrink-0 w-16 h-16 rounded-md overflow-hidden border border-border/80 bg-background"
                  >
                    <img
                      :src="img.base64"
                      class="w-full h-full object-cover"
                      :alt="img.file.name"
                    />
                    <button
                      type="button"
                      @click.stop="removeUploadedImage(img.id)"
                      :aria-label="t('images.removeImage', { name: img.file.name })"
                      class="absolute top-1 right-1 min-w-6 min-h-6 w-6 h-6 rounded-full bg-overlay/60 flex items-center justify-center opacity-0 group-hover:opacity-100 group-focus-within:opacity-100 active:opacity-100 [@media(hover:none)]:opacity-100 transition-opacity focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring/50"
                    >
                      <X class="w-3.5 h-3.5 text-white" />
                    </button>
                  </div>

                  <button
                    type="button"
                    @click="imageInputRef?.click()"
                    :aria-label="t('images.addImages')"
                    class="shrink-0 w-16 h-16 rounded-md border border-dashed border-border/70 flex items-center justify-center text-muted-foreground hover:text-foreground hover:border-muted-foreground/50 transition-colors focus-visible:outline-none focus-visible:ring-[3px] focus-visible:ring-ring/50"
                  >
                    <Plus class="w-5 h-5" />
                  </button>
                </div>
              </div>

              <!-- Mask thumbnail: no redundant center badge, keep pixels unobscured -->
              <div v-if="maskImage" class="px-4 sm:px-5 pb-3 space-y-2">
                <div class="flex items-center gap-2">
                  <span class="text-xs font-medium text-primary-ink">{{
                    t("images.maskLabel")
                  }}</span>
                  <div
                    class="relative group w-16 h-16 rounded-md overflow-hidden border border-primary/40 bg-background"
                  >
                    <img
                      :src="maskImage.base64"
                      class="w-full h-full object-cover"
                      :alt="maskImage.file.name"
                    />
                    <button
                      type="button"
                      @click.stop="removeMaskImage()"
                      :aria-label="t('images.removeMask')"
                      class="absolute top-1 right-1 min-w-6 min-h-6 w-6 h-6 rounded-full bg-overlay/60 flex items-center justify-center opacity-0 group-hover:opacity-100 group-focus-within:opacity-100 active:opacity-100 [@media(hover:none)]:opacity-100 transition-opacity focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring/50"
                    >
                      <X class="w-3.5 h-3.5 text-white" />
                    </button>
                  </div>
                </div>
                <p
                  v-if="hasMaskWithoutBaseImage"
                  class="flex items-start gap-1.5 text-xs text-foreground leading-relaxed"
                  role="status"
                  data-test="mask-needs-base-hint"
                >
                  <AlertTriangle
                    class="size-3.5 text-status-warning shrink-0 mt-0.5"
                    aria-hidden="true"
                  />
                  <span>{{ t("images.hintMaskNeedsBase") }}</span>
                </p>
              </div>

              <!-- Action Toolbar -->
              <div
                class="flex items-center flex-wrap gap-1.5 border-t border-border/50 bg-muted/15 px-3 py-2.5 sm:px-4"
              >
                <Button
                  variant="ghost"
                  size="sm"
                  class="h-8 gap-1.5 text-xs text-muted-foreground hover:text-foreground"
                  @click="imageInputRef?.click()"
                >
                  <ImageIcon class="w-3.5 h-3.5" />
                  <span v-if="uploadedImages.length > 0">{{ uploadedImages.length }}</span>
                  <span v-else>{{ t("images.addImages") }}</span>
                </Button>

                <Button
                  variant="ghost"
                  size="sm"
                  class="h-8 gap-1.5 border border-transparent text-xs text-muted-foreground hover:text-foreground"
                  :class="
                    maskImage
                      ? hasMaskWithoutBaseImage
                        ? 'border-status-warning/50'
                        : SELECTED_CLASS
                      : undefined
                  "
                  @click="maskInputRef?.click()"
                >
                  <Upload class="w-3.5 h-3.5" />
                  {{ maskImage ? t("images.maskAdded") : t("images.addMask") }}
                </Button>

                <div class="flex-1"></div>

                <p
                  v-if="submitHint"
                  class="w-full text-left text-xs text-muted-foreground sm:mr-2 sm:w-auto"
                >
                  {{ submitHint }}
                </p>

                <Button
                  variant="outline"
                  size="sm"
                  :aria-label="t('images.settings')"
                  :aria-expanded="showSettings"
                  class="h-9 gap-1.5 px-3 text-xs font-normal"
                  :class="showSettings ? 'border-primary/45 bg-primary/15' : ''"
                  @click="showSettings = !showSettings"
                >
                  <Settings2 class="w-3.5 h-3.5 text-muted-foreground" />
                  <span class="text-data">{{ settingsSummary }}</span>
                </Button>

                <Button
                  v-if="isGenerating"
                  variant="outline"
                  size="sm"
                  class="h-9 px-4 gap-1.5 border-status-error/40 text-status-error hover:bg-status-error/10"
                  data-test="image-stop-button"
                  @click="stopGeneration"
                >
                  <Square class="w-3 h-3 fill-current" aria-hidden="true" />
                  <span>{{ t("chat.stopGeneration") }}</span>
                </Button>
                <Button
                  v-else
                  size="sm"
                  :disabled="isSubmitDisabled"
                  class="h-9 px-5 gap-1.5 disabled:bg-muted/70 disabled:text-muted-foreground disabled:opacity-100"
                  data-test="image-create-button"
                  @click="handleSubmit"
                >
                  <ImageIcon class="w-4 h-4" />
                  <span>{{ isEditMode ? t("images.editAction") : t("images.create") }}</span>
                </Button>
              </div>

              <input
                ref="imageInputRef"
                type="file"
                accept="image/*"
                multiple
                class="hidden"
                @change="onImagesInputChange"
              />
              <input
                ref="maskInputRef"
                type="file"
                accept="image/*"
                class="hidden"
                @change="onMaskInputChange"
              />
            </section>

            <p
              v-if="!uploadedImages.length && !isDragOverMain"
              class="text-center text-xs text-muted-foreground"
            >
              {{ t("images.dragHint") }}
            </p>

            <!-- Results canvas: renders the active run -->
            <section class="min-w-0" aria-labelledby="images-results-heading">
              <h2 id="images-results-heading" class="sr-only">{{ t("images.results") }}</h2>

              <!-- Session history strip: previous batches stay one click away -->
              <div
                v-if="runs.length > 1"
                class="flex items-center gap-1.5 overflow-x-auto pb-3 mb-1"
                role="group"
                :aria-label="t('images.runHistoryLabel')"
              >
                <span class="shrink-0 text-xs text-muted-foreground mr-1">
                  {{ t("images.runHistoryLabel") }}
                </span>
                <button
                  v-for="(run, idx) in runs"
                  :key="run.id"
                  type="button"
                  class="flex shrink-0 items-center gap-2 rounded-md border border-border/60 px-2.5 py-1 text-xs transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring/50"
                  :class="
                    run.id === activeRunId
                      ? SELECTED_CLASS
                      : 'bg-muted/20 text-muted-foreground hover:text-foreground'
                  "
                  :aria-pressed="run.id === activeRunId"
                  @click="activeRunId = run.id"
                >
                  <span class="font-mono">#{{ idx + 1 }}</span>
                  <span class="font-mono">{{ formatClock(run.startedAt) }}</span>
                  <span class="text-muted-foreground">{{ runStatusLabel(run.status) }}</span>
                </button>
              </div>

              <div
                v-if="!currentRun"
                class="flight-card flex flex-col items-center justify-center px-6 py-14 text-center"
              >
                <div class="icon-container mb-4" aria-hidden="true">
                  <ImageIcon class="w-6 h-6 text-primary" />
                </div>
                <template v-if="noImageCapability">
                  <p class="text-sm font-semibold text-foreground">
                    {{ t("images.noImageModels") }}
                  </p>
                  <p class="mt-1.5 max-w-md text-xs leading-relaxed text-muted-foreground">
                    {{ t("images.noImageModelsHelp") }}
                  </p>
                  <Button
                    v-if="authStore.isAdmin"
                    as-child
                    variant="outline"
                    size="sm"
                    class="mt-4"
                  >
                    <RouterLink to="/models">{{ t("images.goToModels") }}</RouterLink>
                  </Button>
                  <p v-else class="mt-3 text-xs text-muted-foreground">
                    {{ t("images.askAdminForImageModel") }}
                  </p>
                </template>
                <template v-else>
                  <p class="text-sm font-semibold text-foreground">{{ t("images.noResults") }}</p>
                  <p class="mt-1.5 max-w-sm text-xs leading-relaxed text-muted-foreground">
                    {{ t("images.startGenerating") }}
                  </p>
                </template>
              </div>

              <template v-else>
                <div class="flex flex-wrap items-center justify-between gap-2 mb-4">
                  <div class="flex items-center gap-2 min-w-0 text-data-xs text-muted-foreground">
                    <span class="shrink-0 font-mono">{{ runEndpoint(currentRun) }}</span>
                    <span class="hidden sm:inline truncate font-mono">{{ currentRun.model }}</span>
                  </div>
                  <div
                    class="flex flex-wrap items-center gap-x-2.5 gap-y-1 text-data-xs text-muted-foreground"
                  >
                    <span class="font-mono">
                      {{ t("images.size") }}
                      {{ measuredFirstSize ?? sizeDisplayLabel(currentRun.size) }}
                    </span>
                    <span aria-hidden="true" class="text-border">·</span>
                    <span class="font-mono">
                      {{ currentRun.n }}
                      {{ currentRun.n === 1 ? t("images.image") : t("images.images") }}
                    </span>
                    <span aria-hidden="true" class="text-border">·</span>
                    <span class="font-mono">{{ formatLatency(displayLatencyMs) }}</span>
                    <Tooltip>
                      <TooltipTrigger as-child>
                        <button
                          type="button"
                          class="ml-1 flex items-center justify-center min-h-6 min-w-6 size-7 rounded-md text-muted-foreground hover:text-foreground hover:bg-muted/50 transition-colors cursor-pointer focus-visible:outline-none focus-visible:ring-[3px] focus-visible:ring-ring/50"
                          :aria-label="t('playground.inspectRun')"
                          @click="showInspector = true"
                        >
                          <FileJson2 class="w-3.5 h-3.5" />
                        </button>
                      </TooltipTrigger>
                      <TooltipContent>{{ t("playground.inspectRun") }}</TooltipContent>
                    </Tooltip>
                  </div>
                </div>

                <!-- In-flight: skeleton frames follow the requested geometry -->
                <div v-if="currentRun.status === 'streaming'" class="space-y-4">
                  <div class="grid grid-cols-1 sm:grid-cols-2 gap-4">
                    <div
                      v-for="i in currentRun.n"
                      :key="i"
                      class="rounded-lg border border-border/60 bg-muted/30 animate-pulse"
                      :style="{ aspectRatio: aspectRatioForSize(currentRun.size) }"
                    />
                  </div>
                  <p
                    class="flex items-center justify-center gap-2 text-xs text-muted-foreground"
                    role="status"
                  >
                    <Loader2 class="size-3.5 animate-spin" aria-hidden="true" />
                    {{ currentRun.mode === "edits" ? t("images.editing") : t("images.generating") }}
                  </p>
                </div>

                <!-- Persistent failure tableau with recovery actions -->
                <div
                  v-else-if="currentRun.status === 'error'"
                  class="rounded-lg border border-status-error/30 bg-status-error/5 p-3.5 flex flex-wrap items-start gap-3"
                  role="alert"
                  data-test="image-error-card"
                >
                  <AlertTriangle class="w-4 h-4 text-status-error shrink-0 mt-0.5" />
                  <div class="flex-1 min-w-[200px] space-y-1.5">
                    <div class="flex flex-wrap items-center gap-2">
                      <p class="text-sm font-medium text-status-error">
                        {{ t("images.generationFailed") }}
                      </p>
                      <StatusBadge
                        v-if="currentRun.httpStatus"
                        variant="status"
                        status="error"
                        mono
                      >
                        HTTP {{ currentRun.httpStatus }}
                      </StatusBadge>
                    </div>
                    <p
                      class="text-xs text-foreground/90 break-words leading-relaxed whitespace-pre-wrap"
                    >
                      {{ currentRun.errorMessage }}
                    </p>
                    <div
                      v-if="currentRun.requestId"
                      class="flex flex-wrap items-center gap-x-3 gap-y-1 pt-0.5 font-mono text-xs text-muted-foreground"
                    >
                      <span class="truncate break-all">
                        {{ t("chat.requestIdLabel") }}: {{ currentRun.requestId }}
                      </span>
                      <RouterLink
                        :to="{ path: '/logs', query: { search: currentRun.requestId } }"
                        class="font-sans text-primary-ink hover:underline underline-offset-2"
                      >
                        {{ t("chat.viewInLogs") }}
                      </RouterLink>
                    </div>
                  </div>
                  <Button
                    variant="outline"
                    size="sm"
                    class="shrink-0 h-8 gap-1.5 border-status-error/40 text-status-error hover:bg-status-error/10 text-xs"
                    :disabled="isGenerating || !selectedModel"
                    data-test="image-retry-button"
                    @click="retryCurrentRun"
                  >
                    <RotateCcw class="w-3.5 h-3.5" />
                    {{ t("chat.retry") }}
                  </Button>
                </div>

                <div
                  v-else-if="currentRun.status === 'stopped'"
                  class="rounded-lg border border-status-warning/30 bg-status-warning/5 p-4 space-y-1.5"
                  data-test="image-stopped-card"
                >
                  <StatusBadge variant="status" status="warning">
                    {{ t("playground.statusStopped") }}
                  </StatusBadge>
                  <p class="text-xs text-muted-foreground leading-relaxed">
                    {{ t("images.stoppedHint") }}
                  </p>
                </div>

                <div
                  v-else-if="currentRun.images.length === 0"
                  class="flight-card flex items-center justify-center px-6 py-10 text-center text-xs text-muted-foreground"
                >
                  {{ t("images.emptyResponse") }}
                </div>

                <!-- Gallery: true aspect ratio, full pixels via object-contain -->
                <div
                  v-if="currentRun.images.length > 0"
                  class="grid grid-cols-1 sm:grid-cols-2 gap-4 stagger-fast"
                >
                  <div
                    v-for="(image, index) in currentRun.images"
                    :key="image.url || image.b64_json || `img-${index}`"
                    class="group relative overflow-hidden rounded-lg border border-border/60 bg-card/60 transition-colors hover:border-primary/30"
                  >
                    <div class="relative">
                      <button
                        type="button"
                        class="block w-full cursor-zoom-in overflow-hidden bg-muted/20 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring"
                        :style="{ aspectRatio: cardAspectRatio(currentRun, index) }"
                        :aria-label="t('images.previewImage', { n: index + 1 })"
                        @click="openPreview(index)"
                      >
                        <img
                          :src="getImageSource(image) ?? undefined"
                          :alt="`${t('images.image')}: ${currentRun.prompt}`"
                          loading="lazy"
                          class="h-full w-full object-contain"
                          @load="onImageLoad(currentRun.id, index, $event)"
                        />
                      </button>
                      <div
                        class="hidden sm:flex absolute inset-x-0 bottom-0 items-center justify-end gap-2 bg-overlay/75 p-2 opacity-0 transition-opacity group-hover:opacity-100 group-focus-within:opacity-100 pointer-events-none"
                      >
                        <Button
                          v-if="canOpenInNewTab(image)"
                          variant="secondary"
                          size="sm"
                          class="h-8 px-3 pointer-events-auto text-xs"
                          @click.stop="openInNewTab(image)"
                        >
                          {{ t("images.openInNewTab") }}
                        </Button>
                        <Button
                          v-if="image.url || image.b64_json"
                          variant="secondary"
                          size="sm"
                          class="h-8 px-3 pointer-events-auto text-xs"
                          @click.stop="downloadImage(image, index)"
                        >
                          {{ t("images.download") }}
                        </Button>
                      </div>
                    </div>
                    <div
                      v-if="image.url || image.b64_json"
                      class="flex sm:hidden items-center justify-center gap-2 p-2 border-t border-border bg-muted/50"
                    >
                      <Button
                        v-if="canOpenInNewTab(image)"
                        variant="secondary"
                        size="sm"
                        class="h-10 px-4 flex-1"
                        @click="openInNewTab(image)"
                      >
                        {{ t("images.openInNewTab") }}
                      </Button>
                      <Button
                        variant="secondary"
                        size="sm"
                        class="h-10 px-4 flex-1"
                        @click="downloadImage(image, index)"
                      >
                        {{ t("images.download") }}
                      </Button>
                    </div>
                    <div
                      v-if="image.revised_prompt"
                      class="p-2.5 border-t border-border bg-muted/50"
                    >
                      <p class="text-xs text-muted-foreground line-clamp-3 leading-relaxed">
                        <span class="font-medium text-foreground/85"
                          >{{ t("images.revisedPrompt") }}:</span
                        >
                        {{ image.revised_prompt }}
                      </p>
                    </div>
                  </div>
                </div>
              </template>
            </section>
          </div>
        </div>
      </div>

      <RunInspector
        v-if="currentRun"
        :open="showInspector"
        :run-number="currentRunNumber"
        :status="currentRun.status"
        :endpoint="runEndpoint(currentRun)"
        :model="currentRun.model"
        :started-at="currentRun.startedAt"
        :latency-ms="displayLatencyMs"
        :error-message="currentRun.errorMessage"
        :request-id="currentRun.requestId"
        :payload="currentRun.payload"
        :extra-rows="inspectorExtraRows"
        @close="showInspector = false"
      />

      <ImagesSettings
        v-model:open="showSettings"
        v-model:numberOfImages="numberOfImages"
        v-model:size="size"
        v-model:quality="quality"
        v-model:background="background"
        v-model:moderation="moderation"
        v-model:outputCompression="outputCompression"
        v-model:outputFormat="outputFormat"
        v-model:frameCount="frameCount"
        v-model:frameDurationMs="frameDurationMs"
        :allow-envelope-formats="!isEditMode"
        :endpoint="isEditMode ? '/v1/images/edits' : '/v1/images/generations'"
        @reset="resetSettings"
      />
    </div>

    <!-- In-app full-image lightbox: keeps untrusted SVG bytes inside <img> -->
    <Dialog :open="previewIndex !== null" @update:open="(v) => !v && (previewIndex = null)">
      <DialogContent variant="media" :show-close-button="false" @click="previewIndex = null">
        <DialogTitle class="sr-only">{{ t("images.previewTitle") }}</DialogTitle>
        <DialogDescription class="sr-only">{{ t("images.previewTitle") }}</DialogDescription>
        <button
          type="button"
          class="focus-visible-ring absolute top-6 right-6 rounded-md p-2 text-muted-foreground transition-colors hover:text-foreground cursor-pointer"
          :aria-label="t('common.close')"
          @click.stop="previewIndex = null"
        >
          <X class="w-6 h-6" aria-hidden="true" />
        </button>
        <button
          v-if="(currentRun?.images.length ?? 0) > 1"
          type="button"
          class="focus-visible-ring absolute left-4 top-1/2 -translate-y-1/2 rounded-md bg-card/90 p-2.5 text-foreground hover:bg-card cursor-pointer"
          :aria-label="t('images.previousImage')"
          @click.stop="stepPreview(-1)"
        >
          <ChevronLeft class="size-5" aria-hidden="true" />
        </button>
        <div class="flex flex-col items-center gap-4 max-w-full" @click.stop>
          <img
            v-if="previewSource && previewImage"
            :src="previewSource"
            :alt="t('images.image')"
            class="max-w-[92vw] max-h-[78vh] object-contain shadow-lg"
          />
          <div class="flex flex-wrap items-center justify-center gap-2">
            <span
              v-if="previewIndex !== null && currentRun"
              class="font-mono text-xs text-muted-foreground mr-2"
            >
              {{ previewIndex + 1 }} / {{ currentRun.images.length }}
            </span>
            <Button
              v-if="previewImage && canOpenInNewTab(previewImage)"
              variant="secondary"
              size="sm"
              class="h-9 text-xs"
              @click="previewImage && openInNewTab(previewImage)"
            >
              {{ t("images.openInNewTab") }}
            </Button>
            <Button
              v-if="previewImage"
              variant="secondary"
              size="sm"
              class="h-9 text-xs"
              @click="previewImage && downloadImage(previewImage, previewIndex ?? 0)"
            >
              {{ t("images.download") }}
            </Button>
          </div>
        </div>
        <button
          v-if="(currentRun?.images.length ?? 0) > 1"
          type="button"
          class="focus-visible-ring absolute right-4 top-1/2 -translate-y-1/2 rounded-md bg-card/90 p-2.5 text-foreground hover:bg-card cursor-pointer"
          :aria-label="t('images.nextImage')"
          @click.stop="stepPreview(1)"
        >
          <ChevronRight class="size-5" aria-hidden="true" />
        </button>
      </DialogContent>
    </Dialog>
  </AppLayout>
</template>
