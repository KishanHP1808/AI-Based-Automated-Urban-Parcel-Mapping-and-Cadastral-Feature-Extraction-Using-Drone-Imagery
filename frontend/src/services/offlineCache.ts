export interface SchemeCatalogPayload {
  version: string;
  lastUpdated: string;
  intentProfiles: Array<{
    id: string;
    label: string;
    shortLabel: string;
    description: string;
    triggerTerms: string[];
  }>;
  schemeFaqs: Array<{
    id: string;
    intent: string;
    schemeName: string;
    authority: string;
    question: string;
    answer: string;
    keywords: string[];
    recommendedAction?: { label: string; tab: string };
  }>;
  defaultApplications: Array<{
    id: string;
    scheme: string;
    applicantOrWard: string;
    parcelRef: string;
    authority: string;
    status: string;
    updatedAt: string;
    remarks: string;
  }>;
}

const CATALOG_LOCAL_BACKUP_KEY = "cadastral_ai_schemes_catalog_backup_v1";
export const SCHEME_CACHE_NAME = "cadastral-schemes-v1";
export const SCHEME_CATALOG_URL = "/data/schemes-catalog.json";

export interface OfflineStatus {
  online: boolean;
  swSupported: boolean;
  swActive: boolean;
  schemesCached: boolean;
}

export async function registerOfflineServiceWorker(): Promise<boolean> {
  if (typeof window === "undefined" || !("serviceWorker" in navigator)) {
    return false;
  }
  try {
    const reg = await navigator.serviceWorker.register("/sw.js", { scope: "/" });
    if (reg.waiting) {
      reg.waiting.postMessage({ type: "SKIP_WAITING" });
    }
    return true;
  } catch {
    return false;
  }
}

export async function inspectOfflineStatus(): Promise<OfflineStatus> {
  const online = typeof navigator !== "undefined" ? navigator.onLine : true;
  const swSupported = typeof window !== "undefined" && "serviceWorker" in navigator;
  let swActive = false;
  let schemesCached = false;

  if (swSupported) {
    try {
      const reg = await navigator.serviceWorker.getRegistration("/");
      swActive = Boolean(reg && (reg.active || reg.waiting || reg.installing));
    } catch {
      swActive = false;
    }
  }

  if (typeof window !== "undefined" && "caches" in window) {
    try {
      const cache = await caches.open(SCHEME_CACHE_NAME);
      const match = await cache.match(SCHEME_CATALOG_URL);
      schemesCached = Boolean(match);
    } catch {
      schemesCached = false;
    }
  }

  if (!schemesCached && typeof localStorage !== "undefined") {
    schemesCached = Boolean(localStorage.getItem(CATALOG_LOCAL_BACKUP_KEY));
  }

  return { online, swSupported, swActive, schemesCached };
}

export async function refreshSchemesOfflineCache(): Promise<boolean> {
  try {
    const res = await fetch(SCHEME_CATALOG_URL, { cache: "no-store" });
    const ct = res.headers.get("content-type") || "";
    if (!res.ok || !ct.includes("json")) return false;
    const data = await res.clone().json();
    localStorage.setItem(CATALOG_LOCAL_BACKUP_KEY, JSON.stringify(data));
    if ("caches" in window) {
      const cache = await caches.open(SCHEME_CACHE_NAME);
      await cache.put(SCHEME_CATALOG_URL, res);
    }
    if ("serviceWorker" in navigator && navigator.serviceWorker.controller) {
      navigator.serviceWorker.controller.postMessage({ type: "REFRESH_SCHEMES_CACHE" });
    }
    return true;
  } catch {
    return false;
  }
}

export async function loadSchemeCatalog(): Promise<{
  catalog: SchemeCatalogPayload | null;
  source: "sw-or-network" | "local-backup" | "none";
}> {
  try {
    const res = await fetch(SCHEME_CATALOG_URL);
    const ct = res.headers.get("content-type") || "";
    if (res.ok && ct.includes("json")) {
      const data = (await res.json()) as SchemeCatalogPayload;
      try {
        localStorage.setItem(CATALOG_LOCAL_BACKUP_KEY, JSON.stringify(data));
      } catch {
        // ignore storage quota
      }
      return { catalog: data, source: "sw-or-network" };
    }
  } catch {
    // fall through to localStorage backup
  }

  try {
    const raw = localStorage.getItem(CATALOG_LOCAL_BACKUP_KEY);
    if (raw) {
      return { catalog: JSON.parse(raw) as SchemeCatalogPayload, source: "local-backup" };
    }
  } catch {
    // ignore parse error
  }

  return { catalog: null, source: "none" };
}
