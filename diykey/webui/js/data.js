// SPDX-License-Identifier: AGPL-3.0-or-later
// What the page knows about the backend's data: feature names, flags, task names.
import {load} from "./main.js";
import {esc} from "./util.js";

// ---------- what the page knows about the backend's data ----------
// The setting each model kind goes into, for a backend that sends no model_slots or kinds.
export const KIND_USE = {"coco-detector": "DIYKEY_RAM_MODEL", "ram-plus": "DIYKEY_RAM_PLUS_MODEL", "ram-tags": "DIYKEY_RAM_TAGS", clip: "DIYKEY_CLIP_MODEL",
  reid: "DIYKEY_REID_MODEL", "face-pair": "DIYKEY_FACE_MODELS", gfpgan: "DIYKEY_FACE_ENHANCE_MODEL", owlv2: "DIYKEY_PACKAGE_MODEL",
  e5: "DIYKEY_E5_MODEL", reranker: "DIYKEY_RERANK_MODEL", "lpr-ocr": "DIYKEY_LPR_OCR_MODEL", vlm: "DIYKEY_VLM_MODEL", stt: "DIYKEY_STT_MODEL"};
export const KIND_BY_KEY_DEFAULT = Object.fromEntries(Object.entries(KIND_USE).map(([k, v]) => [v, k]));
export const EP = {vlm: {url: "DIYKEY_VLM_URL"}, stt: {url: "DIYKEY_STT_URL"}};
export const EP_PH = {DIYKEY_VLM_URL: "http://127.0.0.1:8000/v3/chat/completions", DIYKEY_STT_URL: "http://127.0.0.1:8001/v3/audio/transcriptions"};
export const FLAG_NAMES = {supportRecognizeAnything: "Object tags", supportRetroactiveProcessing: "Retroactive processing",
  supportPersonReId: "Person re-identification",
  supportStt: "Speech to text",
  supportImageSearch: "Find Anything", supportFaceRecognition: "Faces", supportFaceEnhancement: "Face Enhance",
  supportLicensePlateRecognition: "Licence plates", supportAiSummary: "AI Summary",
  supportDeepMode: "Deep Understanding", supportVlm: "Deep Understanding (older name)", supportPoseEstimation: "Pose estimation",
  supportAiProcessorInternalMtls: "Client certificate on internal calls", supportLocate: "Locate (LED blink)", aiMode: "AI mode",
  describeConfigHash: "Describe prompts"};
export const PSET_NAMES = {deepModeSupported: "Deep Understanding allowed", enableFaceEnhance: "Face Enhance", enableFaceRecognize: "Faces",
  enableLprRecognize: "Licence plates", enableRAM: "Object tags", enableSTT: "Speech to text", region: "Region"};
// A long code (a hash) is cut to its start; hovering shows all of it.
export function shortVal(v) {
  const t = String(v ?? "");
  return '<span class="mono"' + (t.length > 16 ? ' title="' + esc(t) + '"' : "") + '><b>' + esc(t.length > 16 ? t.slice(0, 12) + "…" : t) + '</b></span>';
}
// The names the key core gives each model's start-up load (runtime.json warmup).
export const WARMUP = {tags: ["detector", "RAM++"], clip: ["CLIP", "CLIP labels"], reid: ["re-ID"], face: ["face"],
  enhance: ["face enhance"], lpr: ["LPR"], package: ["package"], e5: ["e5"], rerank: ["rerank"], vlm: ["VLM"], stt: ["STT"]};
export const STAGES = {fetchwait: "Wait for prefetch", clip: "Download clip", frames: "Grab frames", load: "Load detector", scene: "Scene memory",
  tags: "Tags and vectors", face: "Faces and plates", post: "Post to Protect", summary: "Summary"};
export const TAKES = {recreate: "when the container is recreated", docker: "when the container is recreated", launchd: "when the key restarts",
  systemd: "when the service restarts", manual: "when the key restarts"};
export const FEED_GROUP = {tags: "tag", describe: "describe", faces: "face", search: "search", speech: "speech", model: "model"};
export const MODEL_TASKS = ["convertModel", "importModel", "deleteModel"];
export const TASK_NAMES = {recognizeKeyFrames: "Object tags", summary: "AI Summary", describe: "Description", generateDescription: "Description",
  enhanceImage: "Face Enhance",
  enhanceImageGroup: "Face Enhance", speechToText: "Speech to text", NL_PARSE: "Search words", IMAGE_SEARCH: "Search by picture",
  "segment-video": "Search vectors", generateEmbeddings: "Search vectors", convertModel: "Model conversion", importModel: "Model upload",
  deleteModel: "Model removed"};
