/* Service Worker for Urban Cadastral AI — offline scheme & app-shell caching */

const CACHE_VERSION = "v2";
const SHELL_CACHE = `cadastral-shell-${CACHE_VERSION}`;
const SCHEME_CACHE = `cadastral-schemes-${CACHE_VERSION}`;
const RUNTIME_CACHE = `cadastral-runtime-${CACHE_VERSION}`;

const SHELL_URLS = [
  "/",
  "/index.html",
  "/manifest.json",
  "/textures/earth-blue-marble.jpg",
  "/textures/earth-clouds.png",
  "/textures/earth-specular.jpg",
];

const SCHEME_URLS = ["/data/schemes-catalog.json"];

self.addEventListener("install", (event) => {
  event.waitUntil(
    Promise.all([
      caches.open(SHELL_CACHE).then((cache) => cache.addAll(SHELL_URLS)),
      caches.open(SCHEME_CACHE).then((cache) => cache.addAll(SCHEME_URLS)),
    ]).then(() => self.skipWaiting())
  );
});

self.addEventListener("activate", (event) => {
  const validCaches = new Set([SHELL_CACHE, SCHEME_CACHE, RUNTIME_CACHE]);
  event.waitUntil(
    caches
      .keys()
      .then((keys) =>
        Promise.all(
          keys.map((key) => {
            if (!validCaches.has(key)) {
              return caches.delete(key);
            }
            return Promise.resolve(false);
          })
        )
      )
      .then(() => self.clients.claim())
  );
});

self.addEventListener("message", (event) => {
  const data = event.data || {};
  if (data.type === "SKIP_WAITING") {
    self.skipWaiting();
  } else if (data.type === "REFRESH_SCHEMES_CACHE") {
    event.waitUntil(
      caches.open(SCHEME_CACHE).then((cache) => cache.addAll(SCHEME_URLS))
    );
  }
});

self.addEventListener("fetch", (event) => {
  const { request } = event;
  if (request.method !== "GET") return;

  const url = new URL(request.url);
  if (url.origin !== self.location.origin) return;

  // 1. Essential government scheme data: cache-first with background refresh (stale-while-revalidate)
  if (url.pathname === "/data/schemes-catalog.json") {
    event.respondWith(
      caches.open(SCHEME_CACHE).then(async (cache) => {
        const cached = await cache.match(request);
        const networkPromise = fetch(request)
          .then((res) => {
            if (res && res.ok) {
              cache.put(request, res.clone());
            }
            return res;
          })
          .catch(() => null);

        if (cached) {
          event.waitUntil(networkPromise);
          return cached;
        }
        const net = await networkPromise;
        return net || new Response("{}", { status: 503, headers: { "Content-Type": "application/json" } });
      })
    );
    return;
  }

  // 2. Navigation requests: network-first with cached index.html offline fallback
  if (request.mode === "navigate") {
    event.respondWith(
      fetch(request)
        .then((res) => {
          if (res && res.ok) {
            const copy = res.clone();
            caches.open(SHELL_CACHE).then((cache) => cache.put("/index.html", copy));
          }
          return res;
        })
        .catch(async () => {
          const cached = await caches.match("/index.html");
          return cached || Response.error();
        })
    );
    return;
  }

  // 3. Read-only API GET requests: never cache auth/session/token/export endpoints in SW cache
  if (url.pathname.startsWith("/api/")) {
    const isSensitiveOrBinary =
      url.pathname.startsWith("/api/auth/") ||
      url.pathname.includes("/exports/") ||
      url.pathname.includes("/reports/") ||
      url.searchParams.has("token") ||
      request.headers.has("Authorization");

    if (isSensitiveOrBinary) {
      return;
    }

    event.respondWith(
      caches.open(RUNTIME_CACHE).then(async (cache) => {
        try {
          const res = await fetch(request);
          if (res && res.ok) {
            cache.put(request, res.clone());
          }
          return res;
        } catch {
          const cached = await cache.match(request);
          if (cached) return cached;
          return new Response(
            JSON.stringify({ detail: "Offline: cached data unavailable for this endpoint." }),
            { status: 503, headers: { "Content-Type": "application/json" } }
          );
        }
      })
    );
    return;
  }

  // 4. Static assets (JS, CSS, textures): cache-first with network population and offline guard
  event.respondWith(
    caches.match(request).then((cached) => {
      if (cached) return cached;
      return fetch(request)
        .then((res) => {
          if (res && res.ok) {
            const copy = res.clone();
            caches.open(RUNTIME_CACHE).then((cache) => cache.put(request, copy));
          }
          return res;
        })
        .catch(() => Response.error());
    })
  );
});
