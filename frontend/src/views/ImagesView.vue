<script setup lang="ts">
import {
  ImageIcon,
  Loader2,
  Plus,
  Settings2,
  Trash2,
  Upload,
  X,
  AlertCircle,
  AlertTriangle,
  FileJson2,
} from "@lucide/vue";

defineOptions({ name: "ImagesView" });
import { computed, onActivated, onMounted, ref, watch } from "vue";
import { useI18n } from "vue-i18n";
import { toast } from "vue-sonner";
import BrandMark from "@/components/common/BrandMark.vue";
import ImagesSettings from "@/components/images/ImagesSettings.vue";
import RunInspector from "@/components/playground/RunInspector.vue";
import { Button } from "@/components/ui/button";
import { Select, SelectContent, SelectItem, SelectTrigger } from "@/components/ui/select";
import { Textarea } from "@/components/ui/textarea";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { imagesApi } from "@/services/api/images";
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
import {
  HEADER_ACTIVE_CLASS,
  HEADER_CHIP_CLASS,
  HEADER_ICON_BUTTON_CLASS,
  SELECTED_CLASS,
} from "@/lib/controlMetric";
import { formatLatency, makeRunId } from "@/utils/runs";
import { useAuthStore } from "@/stores/auth";
import type { ImageData, UploadedImage } from "@/types/schemas";
import type { ImageRun } from "@/types/runs";
import ModelPickerPlaceholder from "@/components/common/ModelPickerPlaceholder.vue";
import { modelIcon } from "@/utils/icons";
import { useModelStore } from "@/stores/models";
import { useModelCatalog } from "@/composables/useModelCatalog";

const { t } = useI18n();

const authStore = useAuthStore();

// Models — loaded, retried and persisted by the catalog composable shared with
// the Chat picker; this view only renders its state.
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

const getModelIcon = (modelId: string | null | undefined) => {
  if (!modelId) return null;
  const model = models.value.find((m) => m.id === modelId);
  return modelIcon({ name: modelId, provider: model?.provider });
};

// Prompt
const prompt = ref("");

// Uploaded images
const uploadedImages = ref<UploadedImage[]>([]);
const maskImage = ref<UploadedImage | null>(null);
const imageInputRef = ref<HTMLInputElement | null>(null);
const maskInputRef = ref<HTMLInputElement | null>(null);
const isDragOverMain = ref(false);

// Settings
const showSettings = ref(false);
const numberOfImages = ref(1);
const size = ref("auto");
const quality = ref("auto");
const background = ref<string | null>(null);
const moderation = ref<string | null>(null);
const outputCompression = ref<number | null>(null);
const outputFormat = ref<string | null>(null);
const partialImages = ref<number | null>(null);
const frameCount = ref<number | null>(null);
const frameDurationMs = ref<number | null>(null);

// GIF and SVG responses use a different envelope: no streaming, no partial
// images, no compression (and SVG requires exactly one image). The request
// builders in utils/imageRequest enforce the same rules.
const isEnvelopeFormat = computed(() => isEnvelopeOutputFormat(outputFormat.value));

// Results — the canvas renders the latest generation/edit run.
const currentRun = ref<ImageRun | null>(null);
const isGenerating = ref(false);

// Computed
const isEditMode = computed(() => uploadedImages.value.length > 0);

// The edits endpoint documents png/jpeg/webp only; drop a format that the
// generation endpoint allowed once the canvas switches to edit mode.
watch(isEditMode, (editing) => {
  if (editing && isEnvelopeFormat.value) {
    outputFormat.value = null;
  }
});

// The run inspector opens from the canvas readout.
const showInspector = ref(false);

const runEndpoint = (run: ImageRun): string =>
  run.mode === "edits" ? "/v1/images/edits" : "/v1/images/generations";

const clearRuns = () => {
  currentRun.value = null;
};

/**
 * The settings the idle canvas previews, labelled.
 *
 * They used to render as three bare mono chips (`auto`, `n1`, `Default`),
 * which read as debug output: nothing said which was the size, the count or
 * the format. `Default` is dropped rather than shown as a value — an
 * unconfigured format means the provider picks one, and that is what the
 * absence of a FORMAT chip says.
 */
const setupChips = computed(() => {
  const chips = [
    { label: t("images.size"), value: size.value },
    { label: t("images.numberOfImages"), value: String(numberOfImages.value) },
  ];
  if (outputFormat.value) {
    chips.push({ label: t("images.outputFormat"), value: outputFormat.value.toUpperCase() });
  }
  return chips;
});

const isSubmitDisabled = computed(
  () => !prompt.value.trim() || isGenerating.value || !selectedModel.value
);

// The reason the Create button is disabled, in the user's words. A control
// that is greyed out with no explanation reads as a broken console.
const submitHint = computed(() => {
  if (isGenerating.value) return "";
  if (!selectedModel.value) return t("images.hintNoModel");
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
  if (input.files?.length) handleImageFiles(input.files);
  input.value = "";
}

function onMaskInputChange(e: Event) {
  const input = e.target as HTMLInputElement;
  if (input.files?.[0]) handleMaskFile(input.files[0]);
  input.value = "";
}

function onDragOverMain(e: DragEvent) {
  e.preventDefault();
  isDragOverMain.value = true;
}

function onDragLeaveMain() {
  isDragOverMain.value = false;
}

function onDropMain(e: DragEvent) {
  e.preventDefault();
  isDragOverMain.value = false;
  if (e.dataTransfer?.files?.length) handleImageFiles(e.dataTransfer.files);
}

function resetSettings() {
  numberOfImages.value = 1;
  size.value = "auto";
  quality.value = "auto";
  background.value = null;
  moderation.value = null;
  outputCompression.value = null;
  outputFormat.value = null;
  partialImages.value = null;
  frameCount.value = null;
  frameDurationMs.value = null;
}

async function handleSubmit() {
  if (!prompt.value.trim()) {
    toast.warning(t("images.noPrompt"));
    return;
  }
  if (!selectedModel.value) {
    toast.warning(t("images.noModel"));
    return;
  }

  isGenerating.value = true;

  // Read the settings once; the builders apply the envelope rules, so the run
  // below records exactly what goes on the wire.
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
    partialImages: partialImages.value,
    frameCount: frameCount.value,
    frameDurationMs: frameDurationMs.value,
  };
  // Built before the run is deposited so the readout shows the sent count
  // (SVG pins it to 1).
  const generationBody = isEditMode.value ? null : buildImageGenerationBody(settings);

  // Deposit the run immediately — it settles to ok or error.
  const run: ImageRun = {
    id: makeRunId(),
    mode: isEditMode.value ? "edits" : "generations",
    model: settings.model,
    prompt: settings.prompt,
    n: generationBody?.n ?? settings.n,
    size: settings.size,
    quality: settings.quality,
    startedAt: Date.now(),
    status: "streaming",
    payload: {},
    images: [],
    outputFormat: settings.outputFormat,
  };
  currentRun.value = run;
  const runStart = performance.now();

  try {
    let images: ImageData[];
    if (generationBody) {
      run.payload = JSON.parse(JSON.stringify(generationBody));
      const response = await imagesApi.generateImage(generationBody);
      images = response.data || [];
    } else {
      const body = buildImageEditBody(
        settings,
        uploadedImages.value.map((img) => img.base64),
        maskImage.value?.base64 ?? null
      );
      run.payload = JSON.parse(JSON.stringify(body));
      const response = await imagesApi.editImage(body);
      images = response.data || [];
    }

    run.images = images;
    run.status = "ok";
    run.latencyMs = Math.round(performance.now() - runStart);

    if (images.length === 0) {
      toast.warning(t("images.noResults"));
    }
  } catch (error) {
    run.status = "error";
    run.latencyMs = Math.round(performance.now() - runStart);
    run.errorMessage = getErrorMessage(error);
    toast.error(t("images.generationFailed"), { description: run.errorMessage });
  } finally {
    isGenerating.value = false;
  }
}

/** Base64 payload as a data URL in the format the run requested. */
function b64DataUrl(image: ImageData): string {
  return `data:${imageMimeType(currentRun.value?.outputFormat)};base64,${image.b64_json}`;
}

function getImageSource(image: ImageData): string | null {
  // Provider-controlled URL: never hand a javascript:/data:text scheme to
  // window.open or fetch.
  if (image.url) return safeImageUrl(image.url) ?? null;
  if (image.b64_json) return b64DataUrl(image);
  return null;
}

/**
 * True when the image can be opened as a top-level document. Base64 SVG bytes
 * are deliberately excluded: `safeImageUrl` rejects `data:image/svg+xml`, and a
 * generated SVG is untrusted markup that would run in the dashboard origin.
 */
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
  // SVG bytes have no navigable form here; the download button covers them.
  const src = safeImageUrl(getImageSource(image));
  if (src) window.open(src, "_blank", "noopener,noreferrer");
}

const isFirstLoad = ref(true);

onMounted(async () => {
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

onActivated(async () => {
  // First activation is the mount itself; onMounted already owns that load.
  if (isFirstLoad.value) return;

  if (authStore.isAdmin) {
    try {
      await modelStore.fetchModels(true);
    } catch (err) {
      console.error("Failed to fetch models store in images view on activation:", err);
    }
  }

  // Re-entry is the natural retry point. KeepAlive never re-runs onMounted, so
  // a load that failed while the page was hidden would otherwise leave the
  // selector empty for the rest of the session.
  if (models.value.length === 0 && !isLoadingModels.value) {
    void loadModels();
  }
});
</script>

<template>
  <AppLayout layoutMode="full">
    <template #header>
      <header class="config-header-bar flex items-center justify-between h-14 z-20 shrink-0">
        <h1 class="sr-only">{{ t("images.title") }}</h1>
        <div class="flex items-center gap-2">
          <!-- Model Selector -->
          <Select v-if="models.length > 0" v-model="selectedModel">
            <SelectTrigger
              :aria-label="t('images.selectModel')"
              :class="[HEADER_CHIP_CLASS, 'flex min-w-0 items-center font-mono text-[11px]']"
            >
              <div class="flex items-center gap-2 min-w-0">
                <BrandMark
                  v-if="selectedModel"
                  size="xs"
                  :icon="getModelIcon(selectedModel)"
                  :label="selectedModel"
                />
                <span class="font-medium truncate min-w-0 max-w-[200px]" v-if="selectedModel">
                  {{ selectedModel }}
                </span>
                <span v-else class="text-muted-foreground">{{ t("images.selectModel") }}</span>
              </div>
            </SelectTrigger>
            <SelectContent class="min-w-64">
              <SelectItem
                v-for="modelOption in models"
                :key="modelOption.id"
                :value="modelOption.id"
                class="rounded-sm"
              >
                <div class="flex items-center gap-2.5 min-w-0 w-full py-0.5">
                  <BrandMark
                    size="xs"
                    :icon="getModelIcon(modelOption.id)"
                    :label="modelOption.id"
                  />
                  <span
                    class="min-w-0 truncate max-w-[40vw] sm:max-w-[250px] text-[11px] font-mono text-foreground leading-none"
                    :title="modelOption.id"
                    >{{ modelOption.id }}</span
                  >
                </div>
              </SelectItem>
            </SelectContent>
          </Select>

          <!-- A failed catalog load is an error, not an advisory: it retries
               in place with the high-contrast error ink. -->
          <button
            v-else-if="modelsError"
            type="button"
            :aria-label="modelsPlaceholderLabel"
            :title="modelsError ?? undefined"
            :class="[
              HEADER_CHIP_CLASS,
              'touch-target min-w-0 font-mono text-[11px] font-medium border-status-error/45 text-status-error hover:bg-status-error/10 dark:hover:bg-status-error/10',
            ]"
            @click="refreshModels"
          >
            <span class="flex min-w-0 items-center gap-2">
              <AlertCircle class="w-3 h-3 shrink-0" aria-hidden="true" />
              <span class="min-w-0 max-w-[200px] truncate">{{ modelsPlaceholderLabel }}</span>
            </span>
          </button>

          <!-- Non-error fallback states: loading, or an empty catalog. -->
          <ModelPickerPlaceholder
            v-else
            :loading="isLoadingModels"
            :error="null"
            :label="modelsPlaceholderLabel"
            :to="authStore.isAdmin ? '/models' : undefined"
            @retry="refreshModels"
          />

          <!-- Hairline divider between the primary model picker and the secondary endpoint -->
          <div class="hidden sm:block h-4 w-px bg-border/60 shrink-0" aria-hidden="true" />

          <!-- Endpoint: read-only. The playground derives it from the mode, so a
               disabled select would show a chevron for a menu that cannot open.
               The chip keeps the weight of the picker beside it without
               pretending to be one. -->
          <div
            :title="t('chat.protocolEndpoint')"
            :class="[
              HEADER_CHIP_CLASS,
              'hidden cursor-default items-center gap-2 font-mono text-[11px] hover:border-border/60 hover:bg-transparent sm:flex',
            ]"
          >
            <span class="text-muted-foreground font-mono text-[11px] select-none">API</span>
            <span class="font-medium text-muted-foreground">
              {{ isEditMode ? "/v1/images/edits" : "/v1/images/generations" }}
            </span>
          </div>
        </div>

        <div class="flex items-center gap-1">
          <!-- Settings Toggle -->
          <Tooltip>
            <TooltipTrigger asChild>
              <Button
                variant="ghost"
                size="icon-sm"
                @click="showSettings = !showSettings"
                :aria-label="t('images.settings')"
                class="relative"
                :class="[HEADER_ICON_BUTTON_CLASS, showSettings ? HEADER_ACTIVE_CLASS : '']"
              >
                <Settings2 class="w-4 h-4" />
              </Button>
            </TooltipTrigger>
            <TooltipContent side="bottom">
              <p>{{ t("images.settings") }}</p>
            </TooltipContent>
          </Tooltip>

          <!-- Clear Results -->
          <Tooltip v-if="currentRun">
            <TooltipTrigger asChild>
              <Button
                variant="ghost"
                size="icon-sm"
                @click="clearRuns"
                :aria-label="t('images.clearResults')"
                class="rounded-lg text-muted-foreground hover:text-destructive hover:bg-destructive/10"
              >
                <Trash2 class="w-4 h-4" />
              </Button>
            </TooltipTrigger>
            <TooltipContent side="bottom">
              <p>{{ t("images.clearResults") }}</p>
            </TooltipContent>
          </Tooltip>
        </div>
      </header>
    </template>

    <!-- Main Content -->
    <div class="brand-main-shell flex-1 flex relative overflow-hidden">
      <div class="flex-1 flex flex-col overflow-hidden">
        <div class="flex-1 overflow-y-auto px-4 sm:px-6 py-4 sm:py-6">
          <div class="max-w-3xl mx-auto space-y-5">
            <!-- Generator: one flight plate, prompt first -->
            <section
              class="flight-card overflow-hidden transition-all duration-200 focus-within:border-primary/50 focus-within:ring-1 focus-within:ring-primary/40"
              :class="{ 'border-primary/60 bg-muted/10 ring-1 ring-primary/30': isDragOverMain }"
              aria-labelledby="images-generator-heading"
              @dragover="onDragOverMain"
              @dragleave="onDragLeaveMain"
              @drop="onDropMain"
            >
              <header class="flex items-center gap-2.5 border-b border-border/55 px-4 py-3 sm:px-5">
                <div class="icon-container icon-container-sm" aria-hidden="true">
                  <ImageIcon class="w-4 h-4 text-primary" />
                </div>
                <div class="min-w-0">
                  <h2
                    id="images-generator-heading"
                    class="truncate font-mono text-[11px] font-medium text-foreground"
                  >
                    {{ isEditMode ? "/v1/images/edits" : "/v1/images/generations" }}
                  </h2>
                  <p class="truncate text-[11px] text-muted-foreground">
                    {{ t("images.description") }}
                  </p>
                </div>
              </header>

              <!-- Prompt Area -->
              <div class="px-4 pt-4 sm:px-5 sm:pt-5">
                <Textarea
                  v-model="prompt"
                  :placeholder="t('images.enterPrompt')"
                  class="min-h-32 resize-none border-0 bg-transparent shadow-none text-base leading-relaxed placeholder:text-muted-foreground focus-visible:ring-0 focus-visible:ring-offset-0"
                  :disabled="isGenerating"
                />
                <p v-if="!uploadedImages.length" class="mt-1.5 text-[11px] text-muted-foreground">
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
                      class="absolute top-1 right-1 min-w-6 min-h-6 w-6 h-6 rounded-full bg-overlay/60 flex items-center justify-center opacity-0 group-hover:opacity-100 focus-visible:opacity-100 active:opacity-100 [@media(hover:none)]:opacity-100 transition-opacity focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring/50"
                    >
                      <X class="w-3.5 h-3.5 text-white" />
                    </button>
                  </div>

                  <button
                    @click="imageInputRef?.click()"
                    class="shrink-0 w-16 h-16 rounded-md border border-dashed border-border/70 flex items-center justify-center text-muted-foreground hover:text-foreground hover:border-muted-foreground/50 transition-colors focus-visible:outline-none focus-visible:ring-[3px] focus-visible:ring-ring/50"
                  >
                    <Plus class="w-5 h-5" />
                  </button>
                </div>
              </div>

              <!-- Mask thumbnail -->
              <div v-if="maskImage" class="px-4 sm:px-5 pb-3 flex items-center gap-2">
                <span class="text-xs font-medium text-primary-ink">{{
                  t("images.maskLabel")
                }}</span>
                <div
                  class="relative group w-16 h-16 rounded-md overflow-hidden border border-dashed border-primary/40 bg-primary/5"
                >
                  <img
                    :src="maskImage.base64"
                    class="w-full h-full object-cover opacity-70"
                    :alt="maskImage.file.name"
                  />
                  <div
                    class="absolute inset-0 flex items-center justify-center pointer-events-none"
                  >
                    <span
                      class="text-code-xs text-primary-ink bg-background/80 px-1.5 py-0.5 rounded"
                    >
                      {{ t("images.maskAdded") }}
                    </span>
                  </div>
                  <button
                    type="button"
                    @click.stop="removeMaskImage()"
                    :aria-label="t('images.removeMask')"
                    class="absolute top-1 right-1 min-w-6 min-h-6 w-6 h-6 rounded-full bg-overlay/60 flex items-center justify-center opacity-0 group-hover:opacity-100 focus-visible:opacity-100 active:opacity-100 [@media(hover:none)]:opacity-100 transition-opacity focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring/50"
                  >
                    <X class="w-3.5 h-3.5 text-white" />
                  </button>
                </div>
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
                  :class="maskImage ? SELECTED_CLASS : undefined"
                  @click="maskInputRef?.click()"
                >
                  <Upload class="w-3.5 h-3.5" />
                  {{ maskImage ? t("images.maskAdded") : t("images.addMask") }}
                </Button>

                <div class="flex-1"></div>

                <!-- Why the button is disabled: a greyed-out control with no
                     reason reads as broken. -->
                <p
                  v-if="submitHint"
                  class="w-full text-left text-[11px] text-muted-foreground sm:mr-2 sm:w-auto"
                >
                  {{ submitHint }}
                </p>

                <Button
                  size="sm"
                  :disabled="isSubmitDisabled"
                  class="h-9 px-5 gap-1.5"
                  @click="handleSubmit"
                >
                  <Loader2 v-if="isGenerating" class="w-4 h-4 animate-spin" />
                  <ImageIcon v-else class="w-4 h-4" />
                  <span>
                    {{
                      isGenerating
                        ? isEditMode
                          ? t("images.editing")
                          : t("images.generating")
                        : t("images.create")
                    }}
                  </span>
                </Button>
              </div>

              <!-- Hidden file inputs -->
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

            <!-- Drag hint -->
            <p
              v-if="!uploadedImages.length && !isDragOverMain"
              class="text-center text-xs text-muted-foreground"
            >
              {{ t("images.dragHint") }}
            </p>

            <!-- Results canvas: renders the active run -->
            <section class="min-w-0" aria-labelledby="images-results-heading">
              <h2 id="images-results-heading" class="sr-only">{{ t("images.results") }}</h2>

              <div
                v-if="!currentRun"
                class="flight-card flex flex-col items-center justify-center px-6 py-14 text-center"
              >
                <div class="icon-container mb-4" aria-hidden="true">
                  <ImageIcon class="w-6 h-6 text-primary" />
                </div>
                <p class="text-sm font-semibold text-foreground">{{ t("images.noResults") }}</p>
                <p class="mt-1.5 max-w-sm text-xs leading-relaxed text-muted-foreground">
                  {{ t("images.startGenerating") }}
                </p>
                <!-- The settings the next run will use. Each chip carries its
                     own label: `auto` and `n1` alone were three unlabelled
                     mono tokens whose meaning depended on remembering the
                     settings sheet. -->
                <div class="mt-5 flex flex-wrap items-center justify-center gap-1.5">
                  <span
                    v-for="chip in setupChips"
                    :key="chip.label"
                    class="inline-flex items-center gap-1.5 rounded border border-border/60 bg-muted/20 px-2 py-0.5 text-[10px]"
                  >
                    <span class="font-medium uppercase tracking-wider text-muted-foreground/80">{{
                      chip.label
                    }}</span>
                    <span class="text-data text-foreground">{{ chip.value }}</span>
                  </span>
                </div>
              </div>

              <template v-else-if="currentRun">
                <!-- Run readout: mono telemetry line above the canvas -->
                <div class="flex items-center justify-between gap-3 mb-4">
                  <div class="flex items-center gap-2 min-w-0 text-data-xs text-muted-foreground">
                    <span class="shrink-0">
                      {{
                        currentRun.mode === "edits" ? "/v1/images/edits" : "/v1/images/generations"
                      }}
                    </span>
                    <span class="hidden sm:inline truncate">{{ currentRun.model }}</span>
                  </div>
                  <div class="flex items-center gap-2 shrink-0 text-data-xs text-muted-foreground">
                    <span>{{ currentRun.size }}</span>
                    <span aria-hidden="true" class="text-border">·</span>
                    <span>n{{ currentRun.n }}</span>
                    <span aria-hidden="true" class="text-border">·</span>
                    <span>{{ formatLatency(currentRun.latencyMs) }}</span>
                    <Tooltip>
                      <TooltipTrigger as-child>
                        <button
                          type="button"
                          class="ml-1 flex items-center justify-center size-7 rounded-md text-muted-foreground hover:text-foreground hover:bg-muted/50 transition-colors cursor-pointer focus-visible:outline-none focus-visible:ring-[3px] focus-visible:ring-ring/50"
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

                <!-- In-flight: skeleton frames sized to the expected grid -->
                <div v-if="currentRun.status === 'streaming'" class="space-y-4">
                  <div class="grid grid-cols-1 sm:grid-cols-2 gap-4">
                    <div
                      v-for="i in currentRun.n"
                      :key="i"
                      class="aspect-square rounded-lg border border-border/60 bg-muted/30 animate-pulse"
                    />
                  </div>
                  <p class="text-center text-code-xs text-muted-foreground">
                    {{
                      currentRun.mode === "edits" ? t("images.editing") : t("images.generating")
                    }}…
                  </p>
                </div>

                <!-- Held failure: the run freezes on the canvas with its error -->
                <div
                  v-else-if="currentRun.status === 'error'"
                  class="rounded-xl border border-status-error/30 bg-status-error/5 p-4 flex items-start gap-3"
                  role="alert"
                >
                  <AlertTriangle class="w-4 h-4 text-status-error shrink-0 mt-0.5" />
                  <div class="space-y-1 min-w-0">
                    <p class="text-sm font-medium text-status-error">
                      {{ t("playground.runFailed") }}
                    </p>
                    <p class="text-code-xs text-status-error/90 break-words leading-relaxed">
                      {{ currentRun.errorMessage }}
                    </p>
                  </div>
                </div>

                <!-- Gallery -->
                <div v-else class="grid grid-cols-1 sm:grid-cols-2 gap-4 stagger-fast">
                  <div
                    v-for="(image, index) in currentRun.images"
                    :key="image.url || image.b64_json || `img-${index}`"
                    class="group relative overflow-hidden rounded-lg border border-border/60 bg-card/60 transition-colors hover:border-primary/30"
                  >
                    <img
                      v-if="safeImageUrl(image.url)"
                      :src="safeImageUrl(image.url)"
                      :alt="`Generated image: ${currentRun.prompt}`"
                      loading="lazy"
                      class="w-full aspect-square object-cover"
                    />
                    <img
                      v-else-if="image.b64_json"
                      :src="b64DataUrl(image)"
                      :alt="`Generated image: ${currentRun.prompt}`"
                      loading="lazy"
                      class="w-full aspect-square object-cover"
                    />
                    <div
                      class="hidden sm:flex absolute inset-0 bg-overlay/50 opacity-0 group-hover:opacity-100 transition-opacity items-center justify-center gap-2"
                    >
                      <Button
                        v-if="canOpenInNewTab(image)"
                        variant="secondary"
                        size="sm"
                        class="h-10 px-4"
                        @click="openInNewTab(image)"
                      >
                        {{ t("images.openInNewTab") }}
                      </Button>
                      <Button
                        v-if="image.url || image.b64_json"
                        variant="secondary"
                        size="sm"
                        class="h-10 px-4"
                        @click="downloadImage(image, index)"
                      >
                        {{ t("images.download") }}
                      </Button>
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
                    <div v-if="image.revised_prompt" class="p-2 border-t border-border bg-muted/50">
                      <p class="text-xs text-muted-foreground line-clamp-2">
                        <span class="font-medium">{{ t("images.revisedPrompt") }}:</span>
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
        :status="currentRun.status"
        :endpoint="runEndpoint(currentRun)"
        :model="currentRun.model"
        :started-at="currentRun.startedAt"
        :latency-ms="currentRun.latencyMs"
        :error-message="currentRun.errorMessage"
        :payload="currentRun.payload"
        :extra-rows="[
          { label: t('images.size'), value: currentRun.size },
          { label: t('images.quality'), value: currentRun.quality },
          { label: t('images.numberOfImages'), value: String(currentRun.n) },
        ]"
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
        v-model:partialImages="partialImages"
        v-model:frameCount="frameCount"
        v-model:frameDurationMs="frameDurationMs"
        :allow-envelope-formats="!isEditMode"
        @reset="resetSettings"
      />
    </div>
  </AppLayout>
</template>
