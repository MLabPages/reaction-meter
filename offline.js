import { assets, cacheName, saveAssets } from "./offline-assets.js";

const button = document.getElementById("btnOffline");
const status = document.getElementById("offlineStatus");
const workerURL = new URL("./offline-worker.js", import.meta.url).href;

async function isPrepared() {
  const registration = await navigator.serviceWorker.getRegistration();
  if (registration?.active?.scriptURL !== workerURL || !await caches.has(cacheName)) return false;
  const cache = await caches.open(cacheName);
  const saved = new Set((await cache.keys()).map(request => request.url));
  return assets.every(url => saved.has(url));
}

function showReady() {
  status.textContent = "準備完了。このブラウザでは通信がなくても計測できます。データの送信には通信が必要です。";
  button.disabled = true;
}

async function prepare() {
  button.disabled = true;
  status.textContent = "保存中です。このページを開いたままお待ちください。";
  try {
    const registration = await navigator.serviceWorker.register(workerURL, { type: "module", updateViaCache: "none" });
    const worker = registration.installing || registration.waiting || registration.active;
    if (!worker) throw new Error("登録に失敗しました");
    if (worker.state !== "activated") {
      await new Promise((resolve, reject) => {
        function check() {
          if (worker.state === "activated") resolve();
          else if (worker.state === "redundant") reject(new Error("保存できませんでした"));
          else return;
          worker.removeEventListener("statechange", check);
        }
        worker.addEventListener("statechange", check);
        check();
      });
    }
    if (!await isPrepared()) await saveAssets();
    showReady();
  } catch (error) {
    console.warn("Offline preparation failed", error);
    status.textContent = "準備できませんでした。通信と端末の空き容量を確認し、もう一度お試しください。";
    button.disabled = false;
  }
}

if ("serviceWorker" in navigator && "caches" in window) {
  isPrepared().then(ready => {
    if (ready) showReady();
    else button.disabled = false;
  }).catch(() => { button.disabled = false; });
  button.addEventListener("click", prepare);
} else {
  status.textContent = "このブラウザではオフライン準備を利用できません。";
}
