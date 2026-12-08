import { assets, cacheName, cachePrefix, saveAssets } from "./offline-assets.js";

self.addEventListener("install", event => {
  event.waitUntil(saveAssets().then(() => self.skipWaiting()));
});

self.addEventListener("activate", event => {
  event.waitUntil((async () => {
    for (const key of await caches.keys()) {
      if (key.startsWith(cachePrefix) && key !== cacheName) await caches.delete(key);
    }
    await self.clients.claim();
  })());
});

const home = self.registration.scope;
const index = new URL("index.html", home).href;
self.addEventListener("fetch", event => {
  const request = event.request;
  if (request.method !== "GET") return;
  const url = new URL(request.url);
  // Settings in navigation queries stay in the address bar, outside the cache.
  const path = url.origin + url.pathname;
  const key = request.mode === "navigate" && (path === home || path === index) ? index : request.url;
  if (!assets.includes(key)) return;
  event.respondWith((async () => {
    const cache = await caches.open(cacheName);
    return await cache.match(key, { ignoreVary: true }) || fetch(request);
  })());
});
