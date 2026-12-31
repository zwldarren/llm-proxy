<script setup lang="ts">
import {
  ArrowUp,
  ChevronDown,
  Code,
  File,
  FileText,
  Globe,
  Loader2,
  Paperclip,
  Square,
  X,
} from "@lucide/vue";
import { ref } from "vue";
import { useI18n } from "vue-i18n";
import { toast } from "vue-sonner";
import { Button } from "@/components/ui/button";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { SELECTED_CLASS } from "@/lib/controlMetric";

export interface AttachedFile {
  id: string;
  name: string;
  size: number;
  type: string;
  url: string;
  base64?: string;
  text?: string;
}

const props = withDefaults(
  defineProps<{
    selectedEndpoint: string;
    isLoading: boolean;
    isSubmitting: boolean;
    canSend: boolean;
    showScrollToBottom: boolean;
    isMobile: boolean;
    hasPendingTools?: boolean;
    speechVoices?: string[];
    /** false = selected model explicitly lacks vision; null = unknown. */
    supportsVision?: boolean | null;
    webSearchServerEnabled?: boolean | null;
  }>(),
  {
    hasPendingTools: false,
    speechVoices: () => [],
    supportsVision: null,
    webSearchServerEnabled: null,
  }
);

const input = defineModel<string>("input", { required: true });
const attachedFiles = defineModel<AttachedFile[]>("attachedFiles", { required: true });
const webSearchEnabled = defineModel<boolean>("webSearchEnabled", { required: true });
const isKeyboardVisible = defineModel<boolean>("isKeyboardVisible", { default: false });
const processingFiles = defineModel<boolean>("processingFiles", { default: false });

const emit = defineEmits<{
  send: [];
  stop: [];
  scrollToBottom: [];
}>();

const { t } = useI18n();

const fileInputRef = ref<HTMLInputElement | null>(null);
const textareaRef = ref<HTMLTextAreaElement | null>(null);
const isDragging = ref(false);

const MAX_FILE_SIZE = 5 * 1024 * 1024; // 5MB limit

const formatFileSize = (bytes: number): string => {
  if (bytes === 0) return "0 B";
  const k = 1024;
  const sizes = ["B", "KB", "MB", "GB"];
  const i = Math.floor(Math.log(bytes) / Math.log(k));
  return parseFloat((bytes / Math.pow(k, i)).toFixed(1)) + " " + sizes[i];
};

const TEXT_FILE_EXTENSIONS = new Set([
  "txt",
  "md",
  "markdown",
  "py",
  "js",
  "ts",
  "tsx",
  "jsx",
  "html",
  "css",
  "json",
  "yaml",
  "yml",
  "xml",
  "csv",
  "sh",
  "bash",
  "sql",
  "rs",
  "go",
  "c",
  "cpp",
  "h",
  "java",
  "kt",
  "rb",
  "pl",
  "pm",
  "php",
  "ini",
  "conf",
  "env",
  "toml",
  "gradle",
  "bat",
  "ps1",
]);

const FILE_ACCEPT = ["image/*", ...[...TEXT_FILE_EXTENSIONS].map((ext) => `.${ext}`)].join(",");

const isTextFile = (filename: string): boolean => {
  const ext = filename.split(".").pop()?.toLowerCase();
  return ext ? TEXT_FILE_EXTENSIONS.has(ext) : false;
};

const isSupportedFile = (file: File): boolean =>
  file.type.startsWith("image/") || isTextFile(file.name);

const triggerFileInput = () => {
  fileInputRef.value?.click();
};

const removeAttachedFile = (id: string) => {
  const file = attachedFiles.value.find((f) => f.id === id);
  if (file?.url.startsWith("blob:")) {
    URL.revokeObjectURL(file.url);
  }
  attachedFiles.value = attachedFiles.value.filter((f) => f.id !== id);
};

let activeReads = 0;
let nonVisionWarnedBatch = false;

const beginRead = () => {
  activeReads += 1;
  processingFiles.value = true;
};

const endRead = () => {
  activeReads = Math.max(0, activeReads - 1);
  if (activeReads === 0) processingFiles.value = false;
};

const processFiles = (files: FileList | File[]) => {
  nonVisionWarnedBatch = false;
  let warnedNonVision = false;

  Array.from(files).forEach((file) => {
    if (file.size > MAX_FILE_SIZE) {
      toast.warning(t("chat.fileSizeLimit", { size: formatFileSize(MAX_FILE_SIZE) }));
      return;
    }
    if (!isSupportedFile(file)) {
      toast.warning(t("chat.unsupportedFileType", { name: file.name }));
      return;
    }

    const isImage = file.type.startsWith("image/");
    if (isImage && props.supportsVision === false && !warnedNonVision && !nonVisionWarnedBatch) {
      warnedNonVision = true;
      nonVisionWarnedBatch = true;
      toast.warning(t("chat.visionUnsupportedWarning"));
    }

    const id = `file_${Date.now()}_${Math.random().toString(36).slice(2, 9)}`;
    const url = URL.createObjectURL(file);
    const reader = new FileReader();
    let settled = false;

    const finishOnce = () => {
      if (settled) return false;
      settled = true;
      endRead();
      return true;
    };

    reader.onload = (e) => {
      if (!finishOnce()) return;
      const attached: AttachedFile = {
        id,
        name: file.name,
        size: file.size,
        type: file.type,
        url,
      };
      // Publish only after the body is read, so no half-read attachment can send.
      if (isTextFile(file.name)) {
        attached.text = (e.target?.result as string) ?? "";
      } else {
        attached.base64 = (e.target?.result as string) ?? "";
      }
      attachedFiles.value = [...attachedFiles.value, attached];
    };

    reader.onerror = () => {
      if (!finishOnce()) return;
      URL.revokeObjectURL(url);
      toast.error(t("chat.fileReadFailed", { name: file.name }));
    };

    beginRead();
    if (isTextFile(file.name)) reader.readAsText(file);
    else reader.readAsDataURL(file);
  });
};

const handleFileChange = (e: Event) => {
  const target = e.target as HTMLInputElement;
  if (target.files && target.files.length > 0) {
    processFiles(target.files);
    target.value = "";
  }
};

const handleDrop = (e: DragEvent) => {
  isDragging.value = false;
  const files = e.dataTransfer?.files;
  if (files && files.length > 0) {
    processFiles(files);
  }
};

const handlePaste = (e: ClipboardEvent) => {
  const files = e.clipboardData?.files;
  if (files && files.length > 0) {
    e.preventDefault();
    processFiles(files);
  }
};

const handleFocus = () => {
  if (props.isMobile) {
    isKeyboardVisible.value = true;
    // Use requestAnimationFrame for more reliable timing after keyboard appears
    requestAnimationFrame(() => {
      requestAnimationFrame(() => {
        textareaRef.value?.scrollIntoView({ behavior: "smooth", block: "center" });
      });
    });
  }
};

const handleBlur = () => {
  isKeyboardVisible.value = false;
};

const focusInput = () => {
  textareaRef.value?.focus();
};

defineExpose({
  focus: focusInput,
  openFilePicker: triggerFileInput,
});
</script>

<template>
  <div class="flex-none p-4 pb-4 bg-background z-10">
    <div class="max-w-3xl mx-auto relative">
      <!-- Scroll to Bottom Button (positioned above input) -->
      <Transition
        enter-active-class="transition duration-300 ease-out"
        enter-from-class="translate-y-4 opacity-0"
        enter-to-class="translate-y-0 opacity-100"
        leave-active-class="transition duration-300 ease-in"
        leave-from-class="translate-y-0 opacity-100"
        leave-to-class="translate-y-4 opacity-0"
      >
        <button
          type="button"
          v-if="showScrollToBottom"
          @click="emit('scrollToBottom')"
          class="absolute -top-12 right-0 z-50 bg-background/90 backdrop-blur-sm border border-border text-muted-foreground p-1.5 rounded-full shadow-sm hover:bg-muted hover:text-foreground transition-all focus-visible:outline-none focus-visible:ring-[3px] focus-visible:ring-ring/50"
          :aria-label="t('chat.scrollToBottom')"
        >
          <ChevronDown class="w-4.5 h-4.5" />
        </button>
      </Transition>

      <form
        @submit.prevent="emit('send')"
        @dragover.prevent="isDragging = true"
        @dragleave.prevent="isDragging = false"
        @drop.prevent="handleDrop"
        class="relative flex flex-col flight-card transition-all duration-200 p-3 focus-within:border-primary/50 focus-within:ring-1 focus-within:ring-primary/40"
        :class="{ 'border-primary bg-muted/10 ring-1 ring-primary': isDragging }"
      >
        <!-- Attached Files Preview Grid -->
        <div
          v-if="attachedFiles.length > 0"
          class="flex flex-wrap gap-2 px-1 pb-3 border-b border-border/20 mb-2.5"
        >
          <div
            v-for="file in attachedFiles"
            :key="file.id"
            class="relative flex items-center gap-2 p-1.5 pr-2.5 rounded-md border border-border/60 bg-muted/20 text-foreground text-xs font-medium animate-in fade-in zoom-in-95 duration-150 group/item"
          >
            <img
              v-if="file.type.startsWith('image/')"
              :src="file.url"
              class="w-7 h-7 object-cover rounded-sm border border-border/50"
            />
            <FileText
              v-else-if="file.type === 'application/pdf'"
              class="w-5 h-5 text-muted-foreground shrink-0 ml-1"
            />
            <Code
              v-else-if="isTextFile(file.name)"
              class="w-5 h-5 text-muted-foreground shrink-0 ml-1"
            />
            <File v-else class="w-5 h-5 text-muted-foreground shrink-0 ml-1" />

            <div class="min-w-0 max-w-32">
              <p class="truncate text-xs font-semibold font-sans" :title="file.name">
                {{ file.name }}
              </p>
              <p
                v-if="file.text === undefined && file.base64 === undefined"
                class="text-xs text-muted-foreground font-mono leading-none"
              >
                {{ t("chat.attachmentsReading") }}
              </p>
              <p v-else class="text-xs text-muted-foreground font-mono leading-none">
                {{ formatFileSize(file.size) }}
              </p>
            </div>

            <button
              type="button"
              @click="removeAttachedFile(file.id)"
              class="p-0.5 rounded-full hover:bg-muted text-muted-foreground hover:text-foreground transition-colors cursor-pointer relative after:absolute after:-inset-3.5 after:content-[''] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring/50"
            >
              <X class="w-3.5 h-3.5" />
            </button>
          </div>
          <div
            v-if="processingFiles"
            class="flex items-center gap-1.5 text-xs text-muted-foreground w-full"
            role="status"
          >
            <Loader2 class="w-3.5 h-3.5 animate-spin text-primary" aria-hidden="true" />
            <span>{{ t("chat.attachmentsReading") }}</span>
          </div>
          <p
            v-if="
              supportsVision === false && attachedFiles.some((f) => f.type.startsWith('image/'))
            "
            class="flex items-center gap-1.5 text-xs text-status-warning w-full"
          >
            {{ t("chat.visionUnsupportedInline") }}
          </p>
        </div>

        <!-- Textarea Row -->
        <textarea
          ref="textareaRef"
          v-model="input"
          rows="1"
          :placeholder="t('chat.typeMessage')"
          :aria-label="t('chat.typeMessage')"
          class="w-full bg-transparent border-0 outline-none ring-0 focus:outline-none focus:ring-0 py-2 px-2.5 min-h-[38px] max-h-48 resize-none text-[14.5px] leading-relaxed placeholder:text-muted-foreground field-sizing-content text-foreground font-sans"
          @focus="handleFocus"
          @blur="handleBlur"
          @paste="handlePaste"
          @keydown.enter="
            (e) => {
              // IME composition (pinyin/kana) confirms candidates with Enter.
              if (e.isComposing || e.keyCode === 229) return;
              if (!e.shiftKey) {
                e.preventDefault();
                emit('send');
              }
            }
          "
        />

        <!-- Actions Footer Row -->
        <div
          class="flex items-center justify-between border-t border-border/20 pt-2.5 mt-1.5 px-1 pb-0.5"
        >
          <div class="flex items-center gap-1.5">
            <!-- Attach file button -->
            <Tooltip>
              <TooltipTrigger as-child>
                <button
                  type="button"
                  @click="triggerFileInput"
                  :disabled="selectedEndpoint === '/v1/audio/speech'"
                  class="touch-target touch-target-square h-8.5 w-8.5 flex items-center justify-center rounded-lg text-muted-foreground hover:text-foreground hover:bg-muted/60 transition-all duration-150 shrink-0 cursor-pointer focus-visible:outline-none focus-visible:ring-[3px] focus-visible:ring-ring/50 disabled:opacity-40 disabled:cursor-not-allowed"
                  :aria-label="
                    selectedEndpoint === '/v1/audio/speech'
                      ? t('chat.attachmentsNotSupportedForSpeech')
                      : t('chat.uploadFile')
                  "
                >
                  <Paperclip class="w-4 h-4" />
                </button>
              </TooltipTrigger>
              <TooltipContent>{{
                selectedEndpoint === "/v1/audio/speech"
                  ? t("chat.attachmentsNotSupportedForSpeech")
                  : t("chat.uploadFile")
              }}</TooltipContent>
            </Tooltip>

            <!-- Web Search Toggle -->
            <Tooltip>
              <TooltipTrigger as-child>
                <button
                  type="button"
                  @click="webSearchEnabled = !webSearchEnabled"
                  class="touch-target touch-target-square h-8.5 w-8.5 flex items-center justify-center rounded-lg border border-transparent text-muted-foreground hover:text-foreground transition-all duration-150 shrink-0 cursor-pointer focus-visible:outline-none focus-visible:ring-[3px] focus-visible:ring-ring/50"
                  :class="webSearchEnabled ? SELECTED_CLASS : 'hover:bg-muted/60'"
                  :aria-label="t('chat.webSearch')"
                  :aria-pressed="webSearchEnabled"
                >
                  <Globe class="w-4 h-4" />
                </button>
              </TooltipTrigger>
              <TooltipContent class="max-w-64">
                <p>{{ t("chat.webSearch") }}</p>
                <p
                  v-if="webSearchEnabled && webSearchServerEnabled === false"
                  class="mt-1 text-xs opacity-85"
                >
                  {{ t("chat.webSearchServerDisabledHelp") }}
                </p>
                <p
                  v-else-if="webSearchEnabled && webSearchServerEnabled == null"
                  class="mt-1 text-xs opacity-85"
                >
                  {{ t("chat.webSearchStatusUnknownHelp") }}
                </p>
              </TooltipContent>
            </Tooltip>

            <input
              type="file"
              ref="fileInputRef"
              class="hidden"
              multiple
              :accept="FILE_ACCEPT"
              @change="handleFileChange"
            />
          </div>

          <div class="flex items-center gap-3">
            <span
              v-if="hasPendingTools"
              class="hidden sm:inline text-xs text-status-warning select-none"
            >
              {{ t("chat.pendingToolsComposerHint") }}
            </span>
            <span
              v-else
              class="hidden md:inline text-xs text-muted-foreground font-mono select-none"
            >
              {{ t("chat.composerHint") }}
            </span>

            <!-- While a stream is in flight the send button becomes a
                 stop button — aborting must always be one tap away. -->
            <Button
              v-if="isLoading"
              type="button"
              variant="outline"
              size="icon"
              @click="emit('stop')"
              class="h-11 w-11 shrink-0 flex items-center justify-center rounded-md border-destructive/30 bg-destructive/10 text-destructive transition-[transform,colors] duration-200 hover:bg-destructive/15 hover:text-destructive dark:border-destructive/35 dark:bg-destructive/12 dark:hover:bg-destructive/18 dark:hover:text-destructive active:scale-95"
              :aria-label="t('chat.stopGeneration')"
            >
              <Square class="w-3.5 h-3.5 fill-current" />
            </Button>
            <Button
              v-else
              type="submit"
              size="icon"
              :disabled="!canSend"
              class="h-11 w-11 shrink-0 flex items-center justify-center rounded-md bg-primary text-primary-foreground transition-[transform,colors] duration-200 hover:bg-primary/90 active:scale-95 disabled:bg-muted/40 disabled:text-muted-foreground"
              :aria-label="isSubmitting ? t('chat.sending') : t('chat.sendMessage')"
            >
              <Loader2 v-if="isSubmitting" class="w-4 h-4 animate-spin" />
              <ArrowUp v-else class="w-4 h-4" />
            </Button>
          </div>
        </div>
      </form>
    </div>
  </div>
</template>
