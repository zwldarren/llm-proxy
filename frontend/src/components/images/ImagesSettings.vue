<script setup lang="ts">
/**
 * Images generation settings — right-side drawer sharing the ChatSettings
 * grammar (fixed overlay on mobile, relative lane on desktop).
 */
import { Sliders, Paintbrush, X } from "@lucide/vue";
import { computed, watch } from "vue";
import { useI18n } from "vue-i18n";
import { Button } from "@/components/ui/button";
import { Label } from "@/components/ui/label";
import { NumberInput } from "@/components/ui/number-input";
import { isEnvelopeOutputFormat, isGifOutputFormat } from "@/utils/imageOutputFormat";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";

const open = defineModel<boolean>("open", { required: true });
const numberOfImages = defineModel<number>("numberOfImages", { required: true });
const size = defineModel<string>("size", { required: true });
const quality = defineModel<string>("quality", { required: true });
const background = defineModel<string | null>("background", { required: true });
const moderation = defineModel<string | null>("moderation", { required: true });
const outputCompression = defineModel<number | null>("outputCompression", { required: true });
const outputFormat = defineModel<string | null>("outputFormat", { required: true });
const partialImages = defineModel<number | null>("partialImages", { required: true });
const frameCount = defineModel<number | null>("frameCount", { required: true });
const frameDurationMs = defineModel<number | null>("frameDurationMs", { required: true });

const props = defineProps<{
  /** GIF/SVG output is generation-only; the edits endpoint rejects both. */
  allowEnvelopeFormats?: boolean;
}>();

const emit = defineEmits<{
  reset: [];
}>();

const { t } = useI18n();

const close = () => {
  open.value = false;
};

// Animated GIF and vector SVG change the response envelope: they cannot
// stream, return partial images, or compress. SVG also requires exactly one
// image per request. The shared predicates mirror the backend format sets.
const isGifOutput = computed(() => isGifOutputFormat(outputFormat.value));
const isEnvelopeFormat = computed(() => isEnvelopeOutputFormat(outputFormat.value));
const countLocked = computed(() => outputFormat.value === "svg");

// SVG locks the count to 1; picking a raster format again restores the user's
// own choice instead of leaving the field stuck on 1.
let countBeforeLock = numberOfImages.value;
watch(countLocked, (locked) => {
  if (locked) {
    countBeforeLock = numberOfImages.value;
    numberOfImages.value = 1;
  } else {
    numberOfImages.value = countBeforeLock;
  }
});

watch(isEnvelopeFormat, (locked) => {
  if (!locked) return;
  outputCompression.value = null;
  partialImages.value = null;
});

const sizeOptions = [
  { value: "auto", label: t("images.sizeAuto") },
  { value: "512x512", label: t("images.size512") },
  { value: "1024x1024", label: t("images.size1024x1024") },
  { value: "1536x1024", label: t("images.size1536x1024") },
  { value: "1024x1536", label: t("images.size1024x1536") },
  { value: "2048x2048", label: t("images.size2048x2048") },
  { value: "2048x1152", label: t("images.size2048x1152") },
  { value: "3840x2160", label: t("images.size3840x2160") },
  { value: "2160x3840", label: t("images.size2160x3840") },
];
</script>

<template>
  <!-- Settings overlay (mobile) -->
  <transition
    enter-active-class="settings-overlay-enter-active"
    leave-active-class="settings-overlay-leave-active"
  >
    <div
      v-if="open"
      class="fixed inset-0 overlay-light backdrop-blur-[2px] z-40 lg:hidden"
      @click="close"
    />
  </transition>

  <!-- Settings panel -->
  <transition
    enter-active-class="settings-panel-enter-active"
    leave-active-class="settings-panel-leave-active"
  >
    <aside
      v-if="open"
      class="fixed right-0 top-0 bottom-0 w-80 z-40 lg:relative lg:z-auto shrink-0 border-l border-border/60 bg-card overflow-hidden will-change-transform"
      :aria-label="t('images.settings')"
    >
      <div class="h-full flex flex-col">
        <!-- Panel header -->
        <div class="p-4 border-b border-border/50 lg:pt-4 pt-[calc(env(safe-area-inset-top)+1rem)]">
          <div class="flex items-center justify-between">
            <div class="flex items-center gap-2">
              <div class="icon-container icon-container-sm">
                <Sliders class="w-4 h-4 text-primary" />
              </div>
              <h2 class="font-semibold text-sm">{{ t("images.settings") }}</h2>
            </div>
            <div class="flex items-center gap-1">
              <Button
                variant="ghost"
                size="sm"
                @click="emit('reset')"
                class="px-2 text-xs text-muted-foreground hover:text-foreground"
              >
                <Paintbrush class="w-3 h-3" />
                {{ t("chat.resetSettings") }}
              </Button>
              <Button variant="ghost" size="icon-sm" :aria-label="t('common.close')" @click="close">
                <X class="w-4 h-4" />
              </Button>
            </div>
          </div>
        </div>

        <!-- Settings content. Grouped by what the operator is changing: the
             canvas the image is drawn on, the file it comes back as, and the
             safety filter. Eight ungrouped controls made every visit a scan. -->
        <div class="flex-1 overflow-y-auto p-4 space-y-6">
          <section class="space-y-3" aria-labelledby="images-canvas-heading">
            <h3
              id="images-canvas-heading"
              class="text-[11px] font-semibold uppercase tracking-wider text-muted-foreground"
            >
              {{ t("images.canvasGroup") }}
            </h3>

            <div class="space-y-2">
              <Label class="text-xs font-medium text-muted-foreground">{{
                t("images.numberOfImages")
              }}</Label>
              <Select v-model="numberOfImages" :disabled="countLocked">
                <SelectTrigger class="h-9" :aria-label="t('images.numberOfImages')">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem v-for="n in 4" :key="n" :value="n">{{ n }}</SelectItem>
                </SelectContent>
              </Select>
            </div>

            <div class="space-y-2">
              <Label class="text-xs font-medium text-muted-foreground">{{
                t("images.size")
              }}</Label>
              <Select v-model="size">
                <SelectTrigger class="h-9" :aria-label="t('images.size')">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem v-for="opt in sizeOptions" :key="opt.value" :value="opt.value">
                    {{ opt.label }}
                  </SelectItem>
                </SelectContent>
              </Select>
            </div>

            <div class="space-y-2">
              <Label class="text-xs font-medium text-muted-foreground">{{
                t("images.quality")
              }}</Label>
              <Select v-model="quality">
                <SelectTrigger class="h-9" :aria-label="t('images.quality')">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="auto">{{ t("images.qualityAuto") }}</SelectItem>
                  <SelectItem value="low">{{ t("images.qualityLow") }}</SelectItem>
                  <SelectItem value="medium">{{ t("images.qualityMedium") }}</SelectItem>
                  <SelectItem value="high">{{ t("images.qualityHigh") }}</SelectItem>
                  <SelectItem value="xhigh">{{ t("images.qualityXhigh") }}</SelectItem>
                  <SelectItem value="max">{{ t("images.qualityMax") }}</SelectItem>
                </SelectContent>
              </Select>
            </div>

            <div class="space-y-2">
              <Label class="text-xs font-medium text-muted-foreground">{{
                t("images.background")
              }}</Label>
              <Select v-model="background">
                <SelectTrigger class="h-9" :aria-label="t('images.background')">
                  <SelectValue :placeholder="t('images.backgroundAuto')" />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="auto">{{ t("images.backgroundAuto") }}</SelectItem>
                  <SelectItem value="transparent">{{
                    t("images.backgroundTransparent")
                  }}</SelectItem>
                  <SelectItem value="opaque">{{ t("images.backgroundOpaque") }}</SelectItem>
                </SelectContent>
              </Select>
            </div>
          </section>

          <section
            class="space-y-3 border-t border-border/50 pt-5"
            aria-labelledby="images-output-heading"
          >
            <h3
              id="images-output-heading"
              class="text-[11px] font-semibold uppercase tracking-wider text-muted-foreground"
            >
              {{ t("images.outputGroup") }}
            </h3>

            <div class="space-y-2">
              <Label class="text-xs font-medium text-muted-foreground">{{
                t("images.outputFormat")
              }}</Label>
              <Select v-model="outputFormat">
                <SelectTrigger class="h-9" :aria-label="t('images.outputFormat')">
                  <SelectValue :placeholder="t('common.select')" />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="png">{{ t("images.outputFormatPNG") }}</SelectItem>
                  <SelectItem value="jpeg">{{ t("images.outputFormatJPEG") }}</SelectItem>
                  <SelectItem value="webp">{{ t("images.outputFormatWebP") }}</SelectItem>
                  <SelectItem v-if="props.allowEnvelopeFormats !== false" value="gif">
                    {{ t("images.outputFormatGIF") }}
                  </SelectItem>
                  <SelectItem v-if="props.allowEnvelopeFormats !== false" value="svg">
                    {{ t("images.outputFormatSVG") }}
                  </SelectItem>
                </SelectContent>
              </Select>
              <p v-if="isEnvelopeFormat" class="text-xs text-muted-foreground">
                {{ t("images.envelopeHint") }}
              </p>
            </div>

            <div v-if="isGifOutput" class="space-y-2">
              <Label class="text-xs font-medium text-muted-foreground">{{
                t("images.frameCount")
              }}</Label>
              <NumberInput
                v-model.number="frameCount"
                :aria-label="t('images.frameCount')"
                class="h-9"
                :placeholder="t('common.optional')"
                min="2"
                max="64"
              />
            </div>

            <div v-if="isGifOutput" class="space-y-2">
              <Label class="text-xs font-medium text-muted-foreground">{{
                t("images.frameDurationMs")
              }}</Label>
              <NumberInput
                v-model.number="frameDurationMs"
                :aria-label="t('images.frameDurationMs')"
                class="h-9"
                :placeholder="t('common.optional')"
                min="20"
                max="2000"
              />
            </div>

            <div class="space-y-2">
              <Label class="text-xs font-medium text-muted-foreground">{{
                t("images.outputCompression")
              }}</Label>
              <NumberInput
                v-model.number="outputCompression"
                :aria-label="t('images.outputCompression')"
                class="h-9"
                :placeholder="t('common.optional')"
                :disabled="isEnvelopeFormat"
              />
            </div>

            <div class="space-y-2">
              <Label class="text-xs font-medium text-muted-foreground">{{
                t("images.partialImages")
              }}</Label>
              <NumberInput
                v-model.number="partialImages"
                :aria-label="t('images.partialImages')"
                class="h-9"
                :placeholder="t('common.optional')"
                :disabled="isEnvelopeFormat"
                min="0"
                max="3"
              />
            </div>
          </section>

          <section
            class="space-y-3 border-t border-border/50 pt-5"
            aria-labelledby="images-moderation-heading"
          >
            <h3
              id="images-moderation-heading"
              class="text-[11px] font-semibold uppercase tracking-wider text-muted-foreground"
            >
              {{ t("images.moderationGroup") }}
            </h3>

            <div class="space-y-2">
              <Label class="text-xs font-medium text-muted-foreground">{{
                t("images.moderation")
              }}</Label>
              <Select v-model="moderation">
                <SelectTrigger class="h-9" :aria-label="t('images.moderation')">
                  <SelectValue :placeholder="t('images.moderationAuto')" />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="auto">{{ t("images.moderationAuto") }}</SelectItem>
                  <SelectItem value="low">{{ t("images.moderationLow") }}</SelectItem>
                </SelectContent>
              </Select>
            </div>
          </section>
        </div>
      </div>
    </aside>
  </transition>
</template>
