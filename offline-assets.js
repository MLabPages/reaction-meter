export const VISION = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";
export const WASM = VISION + "/wasm";
export const FACE_MODEL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task";
export const POSE_MODEL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task";

const base = new URL("./", import.meta.url);
export const cachePrefix = "reaction-meter:" + base.pathname + ":";
export const cacheName = cachePrefix + "1";
export const assets = [
  ...["index.html", "styles.css", "app.js", "offline.js", "offline-assets.js"].map(path => new URL(path, base).href),
  VISION, FACE_MODEL, POSE_MODEL,
  ...["vision_wasm_internal", "vision_wasm_nosimd_internal"].flatMap(name =>
    ["js", "wasm"].map(ext => WASM + "/" + name + "." + ext)),
  "https://cdn.jsdelivr.net/npm/qrcode-generator@1.4.4/qrcode.js",
];

export async function saveAssets() {
  const cache = await caches.open(cacheName);
  // addAll commits only when the whole set has downloaded successfully.
  await cache.addAll(assets.map(url => new Request(url, { cache: "reload", credentials: "omit" })));
}
