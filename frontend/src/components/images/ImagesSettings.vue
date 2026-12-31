<script setup lang="ts">
/**
 * Images generation settings — modal Sheet sharing ChatSettings' dialog
 * semantics (Escape, focus trap, focus return) and trigger sizing.
 */
import { Sliders, Paintbrush } from "@lucide/vue";
import { computed, watch } from "vue";
import { useI18n } from "vue-i18n";
import { Button } from "@/components/ui/button";
import { Label } from "@/components/ui/label";
import { NumberInput } from "@/components/ui/number-input";
import { Sheet, SheetContent, SheetHeader } from "@/components/ui/sheet";
import { isEnvelopeOutputFormat, isGifOutputFormat } from "@/utils/imageOutputFormat";
import { supportsOutputCompression } from "@/utils/imageRequest";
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
const frameCount = defineModel<number | null>("frameCount", { required: true });
const frameDurationMs = defineModel<number | null>("frameDurationMs", { required: true });

const props = defineProps<{
  /** GIF/SVG output is generation-only; the edits endpoint rejects both. */
  allowEnvelopeFormats?: boolean;
  /** The endpoint path the next run will hit, shown for context. */
  endpoint?: string;
}>();

const emit = defineEmits<{
  reset: [];
}>();

const { t } = useI18n();

const isGifOutput = computed(() => isGifOutputFormat(outputFormat.value));
const isEnvelopeFormat = computed(() => isEnvelopeOutputFormat(outputFormat.value));
const compressionAllowed = computed(() => supportsOutputCompression(outputFormat.value));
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
  if (locked) outputCompression.value = null;
});

// Compression only applies to JPEG/WebP on the wire; never leave a value
// editable for PNG/GIF/SVG that the request builder will silently drop.
watch(compressionAllowed, (allowed) => {
  if (!allowed) outputCompression.value = null;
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
  <Sheet v-model:open="open">
    <SheetContent side="right" size="sm" class="images-settings-sheet">
      <SheetHeader :icon="Sliders" :title="t('images.settings')">
        <template #description>
          <span v-if="props.endpoint" class="font-mono text-xs">{{ props.endpoint }}</span>
          <span v-else class="text-xs">{{ t("images.settingsDescription") }}</span>
        </template>
        <template #actions>
          <Button
            variant="ghost"
            size="sm"
            class="px-2 text-xs text-muted-foreground hover:text-foreground"
            @click="emit('reset')"
          >
            <Paintbrush class="w-3 h-3 mr-1" />
            {{ t("chat.resetSettings") }}
          </Button>
        </template>
      </SheetHeader>

      <div class="flex-1 overflow-y-auto p-4 sm:px-6 space-y-6">
        <section class="space-y-3" aria-labelledby="images-canvas-heading">
          <h3 id="images-canvas-heading" class="text-xs font-semibold text-muted-foreground">
            {{ t("images.canvasGroup") }}
          </h3>

          <div class="space-y-2">
            <Label class="text-xs font-medium text-muted-foreground">{{
              t("images.numberOfImages")
            }}</Label>
            <Select v-model="numberOfImages" :disabled="countLocked">
              <SelectTrigger class="h-9 w-full" :aria-label="t('images.numberOfImages')">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem v-for="n in 12" :key="n" :value="n">{{ n }}</SelectItem>
              </SelectContent>
            </Select>
            <p v-if="countLocked" class="text-xs text-muted-foreground">
              {{ t("images.svgCountHint") }}
            </p>
          </div>

          <div class="space-y-2">
            <Label class="text-xs font-medium text-muted-foreground">{{ t("images.size") }}</Label>
            <Select v-model="size">
              <SelectTrigger class="h-9 w-full" :aria-label="t('images.size')">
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
              <SelectTrigger class="h-9 w-full" :aria-label="t('images.quality')">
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
              <SelectTrigger class="h-9 w-full" :aria-label="t('images.background')">
                <SelectValue :placeholder="t('images.backgroundAuto')" />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="auto">{{ t("images.backgroundAuto") }}</SelectItem>
                <SelectItem value="transparent">{{ t("images.backgroundTransparent") }}</SelectItem>
                <SelectItem value="opaque">{{ t("images.backgroundOpaque") }}</SelectItem>
              </SelectContent>
            </Select>
          </div>
        </section>

        <section
          class="space-y-3 border-t border-border/50 pt-5"
          aria-labelledby="images-output-heading"
        >
          <h3 id="images-output-heading" class="text-xs font-semibold text-muted-foreground">
            {{ t("images.outputGroup") }}
          </h3>

          <div class="space-y-2">
            <Label class="text-xs font-medium text-muted-foreground">{{
              t("images.outputFormat")
            }}</Label>
            <Select v-model="outputFormat">
              <SelectTrigger class="h-9 w-full" :aria-label="t('images.outputFormat')">
                <SelectValue :placeholder="t('images.formatAuto')" />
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
              v-model="frameCount"
              :aria-label="t('images.frameCount')"
              :aria-describedby="'images-frame-count-hint'"
              class="h-9"
              :placeholder="t('common.optional')"
              min="2"
              max="16"
            />
            <p id="images-frame-count-hint" class="text-xs text-muted-foreground">
              {{ t("images.frameCountHint") }}
            </p>
          </div>

          <div v-if="isGifOutput" class="space-y-2">
            <Label class="text-xs font-medium text-muted-foreground">{{
              t("images.frameDurationMs")
            }}</Label>
            <NumberInput
              v-model="frameDurationMs"
              :aria-label="t('images.frameDurationMs')"
              :aria-describedby="'images-frame-duration-hint'"
              class="h-9"
              :placeholder="t('common.optional')"
              min="20"
            />
            <p id="images-frame-duration-hint" class="text-xs text-muted-foreground">
              {{ t("images.frameDurationHint") }}
            </p>
          </div>

          <div class="space-y-2">
            <Label class="text-xs font-medium text-muted-foreground">{{
              t("images.outputCompression")
            }}</Label>
            <NumberInput
              v-model="outputCompression"
              :aria-label="t('images.outputCompression')"
              :aria-describedby="'images-compression-hint'"
              class="h-9"
              :placeholder="t('common.optional')"
              :disabled="!compressionAllowed"
              min="0"
              max="100"
            />
            <p id="images-compression-hint" class="text-xs text-muted-foreground">
              {{ t("images.compressionHint") }}
            </p>
          </div>
        </section>

        <section
          class="space-y-3 border-t border-border/50 pt-5"
          aria-labelledby="images-moderation-heading"
        >
          <h3 id="images-moderation-heading" class="text-xs font-semibold text-muted-foreground">
            {{ t("images.moderationGroup") }}
          </h3>

          <div class="space-y-2">
            <Label class="text-xs font-medium text-muted-foreground">{{
              t("images.moderation")
            }}</Label>
            <Select v-model="moderation">
              <SelectTrigger class="h-9 w-full" :aria-label="t('images.moderation')">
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
    </SheetContent>
  </Sheet>
</template>
