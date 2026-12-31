import { computed, onUnmounted, ref, watch } from "vue";
import { STORAGE_KEYS } from "@/constants/storageKeys";

export const GPT_TTS_VOICES = ["alloy", "echo", "fable", "onyx", "nova", "shimmer"] as const;

const parseSpeed = (raw: string | null): number => {
  const v = Number.parseFloat(raw || "1.0");
  return Number.isNaN(v) ? 1.0 : Math.min(4.0, Math.max(0.25, v));
};

export interface TtsCapableModel {
  name: string;
  supports_tts?: boolean | null;
}

const speechVoice = ref(localStorage.getItem(STORAGE_KEYS.SPEECH_VOICE) || "alloy");
const speechSpeed = ref(parseSpeed(localStorage.getItem(STORAGE_KEYS.SPEECH_SPEED)));
const speechModel = ref(localStorage.getItem(STORAGE_KEYS.SPEECH_MODEL) || "browser");

watch(speechVoice, (val) => localStorage.setItem(STORAGE_KEYS.SPEECH_VOICE, val));

watch(speechSpeed, (val) => {
  const next = Number.isNaN(val) ? 1.0 : Math.min(4.0, Math.max(0.25, val));
  if (next !== val) {
    speechSpeed.value = next;
    return;
  }
  localStorage.setItem(STORAGE_KEYS.SPEECH_SPEED, String(next));
});

watch(speechModel, (val) => localStorage.setItem(STORAGE_KEYS.SPEECH_MODEL, val));

export function useTtsSettings() {
  const ttsModels = ref<TtsCapableModel[]>([]);
  const browserVoices = ref<SpeechSynthesisVoice[]>([]);

  let updateVoices: (() => void) | null = null;
  if (typeof speechSynthesis !== "undefined") {
    updateVoices = () => {
      browserVoices.value = speechSynthesis.getVoices();
    };
    updateVoices();
    speechSynthesis.addEventListener("voiceschanged", updateVoices);
  }

  onUnmounted(() => {
    if (typeof speechSynthesis !== "undefined" && updateVoices) {
      speechSynthesis.removeEventListener("voiceschanged", updateVoices);
    }
  });

  const availableVoiceNames = computed(() => browserVoices.value.map((v) => v.name));
  const isBrowserTts = computed(() => speechModel.value === "browser");
  const isGptTts = computed(() => ["tts-1", "tts-1-hd"].includes(speechModel.value));

  /** Only models explicitly marked supports_tts qualify; never default to chat models. */
  const resolveModel = (configuredModels: TtsCapableModel[]): string => {
    const ttsList = configuredModels.filter((m) => m.supports_tts);
    if (speechModel.value === "browser") return "browser";
    if (ttsList.some((m) => m.name === speechModel.value)) return speechModel.value;
    return ttsList[0]?.name || "browser";
  };

  watch(
    [speechModel, availableVoiceNames],
    () => {
      if (speechModel.value === "browser") {
        if (
          availableVoiceNames.value.length &&
          !availableVoiceNames.value.includes(speechVoice.value)
        ) {
          speechVoice.value = availableVoiceNames.value[0] || speechVoice.value;
        }
      } else if (
        isGptTts.value &&
        !(GPT_TTS_VOICES as readonly string[]).includes(speechVoice.value)
      ) {
        speechVoice.value = "alloy";
      }
    },
    { immediate: true }
  );

  return {
    speechModel,
    speechVoice,
    speechSpeed,
    browserVoices,
    availableVoiceNames,
    ttsModels,
    isBrowserTts,
    isGptTts,
    resolveModel,
    GPT_TTS_VOICES: GPT_TTS_VOICES as readonly string[],
  };
}
