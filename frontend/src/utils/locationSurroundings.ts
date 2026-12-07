import { api } from "../services/api";

export interface GeoPointLocation {
  lat: number;
  lon: number;
  accuracy_m?: number;
  source: "gps" | "cached" | "fallback";
  label?: string;
}

export interface SurroundingsStats {
  placeLabel: string;
  buildings: number;
  roads: number;
  greenAreas: number;
  landmarks: number;
  total: number;
  source: "google+overpass" | "google_places" | "overpass" | "offline-grid";
}

export interface SurroundingsBundle {
  center: GeoPointLocation;
  radiusMeters: number;
  geojson: GeoJSON.FeatureCollection;
  stats: SurroundingsStats;
}

// Neutral fallback (Karnataka / India study corridor — never hardcoded to Berlin)
export const FALLBACK_LOCATION: GeoPointLocation = {
  lat: 12.3051,
  lon: 76.6553,
  source: "fallback",
  label: "Default Survey Corridor",
};

const STORAGE_KEY = "cadastral_ai_current_location_v1";
const surroundingsCache = new Map<string, SurroundingsBundle>();

export function getInitialFastLocation(): GeoPointLocation {
  if (typeof window === "undefined") return FALLBACK_LOCATION;
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (raw) {
      const parsed = JSON.parse(raw);
      const lat = Number(parsed?.lat);
      const lon = Number(parsed?.lon);
      if (Number.isFinite(lat) && Number.isFinite(lon) && Math.abs(lat) <= 90 && Math.abs(lon) <= 180) {
        return {
          lat,
          lon,
          accuracy_m: typeof parsed.accuracy_m === "number" ? parsed.accuracy_m : undefined,
          source: "cached",
          label: typeof parsed.label === "string" ? parsed.label : undefined,
        };
      }
    }
  } catch {
    // ignore storage errors
  }
  return FALLBACK_LOCATION;
}

export function saveLastLocation(loc: GeoPointLocation): void {
  if (typeof window === "undefined") return;
  try {
    window.localStorage.setItem(
      STORAGE_KEY,
      JSON.stringify({
        lat: Number(loc.lat.toFixed(7)),
        lon: Number(loc.lon.toFixed(7)),
        accuracy_m: loc.accuracy_m,
        label: loc.label,
        ts: Date.now(),
      })
    );
  } catch {
    // ignore quota errors
  }
}

export function requestBrowserLocation(highAccuracy = true, timeoutMs = 10000): Promise<GeoPointLocation> {
  return new Promise((resolve, reject) => {
    if (typeof navigator === "undefined" || !navigator.geolocation) {
      reject(new Error("Browser geolocation is unavailable in this environment."));
      return;
    }
    navigator.geolocation.getCurrentPosition(
      (pos) => {
        const rawAcc = pos.coords.accuracy;
        const acc = typeof rawAcc === "number" && Number.isFinite(rawAcc) ? Number(rawAcc.toFixed(2)) : undefined;
        const loc: GeoPointLocation = {
          lat: Number(pos.coords.latitude.toFixed(7)),
          lon: Number(pos.coords.longitude.toFixed(7)),
          accuracy_m: acc,
          source: "gps",
        };
        saveLastLocation(loc);
        resolve(loc);
      },
      (err) => {
        reject(new Error(err?.message || "Location permission denied or unavailable."));
      },
      {
        enableHighAccuracy: highAccuracy,
        timeout: timeoutMs,
        maximumAge: highAccuracy ? 0 : 30000,
      }
    );
  });
}

export function buildSurveyRadiusCircle(lat: number, lon: number, radiusMeters = 400): GeoJSON.Feature {
  const coords: number[][] = [];
  const earthR = 6378137;
  const latRad = (lat * Math.PI) / 180;
  for (let deg = 0; deg <= 360; deg += 5) {
    const theta = (deg * Math.PI) / 180;
    const dLat = (radiusMeters * Math.sin(theta)) / earthR;
    const dLon = (radiusMeters * Math.cos(theta)) / (earthR * Math.cos(latRad));
    coords.push([
      lon + (dLon * 180) / Math.PI,
      lat + (dLat * 180) / Math.PI,
    ]);
  }
  return {
    type: "Feature",
    properties: {
      kind: "survey_radius",
      name: `${radiusMeters}m Local Survey Zone`,
    },
    geometry: {
      type: "Polygon",
      coordinates: [coords],
    },
  };
}

function classifyOsmTags(tags: Record<string, string> | undefined): {
  category: "building" | "road" | "green" | "landmark";
  label: string;
} {
  const t = tags || {};
  const name = t.name || t["name:en"] || t.ref || "";
  if (t.building) {
    return { category: "building", label: name || `Building (${t.building})` };
  }
  if (t.highway) {
    return { category: "road", label: name || `Road (${t.highway})` };
  }
  if (t.leisure || t.landuse === "park" || t.landuse === "grass" || t.landuse === "forest" || t.natural) {
    return { category: "green", label: name || t.leisure || t.landuse || t.natural || "Green Space" };
  }
  return {
    category: "landmark",
    label: name || t.amenity || t.shop || t.office || "Landmark",
  };
}

export async function reverseGeocodeLabel(
  lat: number,
  lon: number,
  signal?: AbortSignal
): Promise<string | null> {
  if (typeof navigator !== "undefined" && !navigator.onLine) return null;
  try {
    const rev = await api.reverseGeocode(lat, lon);
    if (rev?.label) {
      return rev.label;
    }
  } catch {
    // Fall back to OpenStreetMap Nominatim when unconfigured
  }
  try {
    const url = `https://nominatim.openstreetmap.org/reverse?format=jsonv2&lat=${encodeURIComponent(
      lat.toFixed(7)
    )}&lon=${encodeURIComponent(lon.toFixed(7))}&zoom=18`;
    const res = await fetch(url, {
      signal,
      headers: { Accept: "application/json" },
    });
    if (!res.ok) return null;
    const data = await res.json();
    const addr = data?.address || {};
    const parts = [
      addr.neighbourhood || addr.suburb || addr.quarter || addr.village || addr.road,
      addr.city || addr.town || addr.county || addr.state_district,
      addr.state,
    ].filter(Boolean);
    return parts.slice(0, 2).join(", ") || data?.display_name?.split(",").slice(0, 2).join(",") || null;
  } catch {
    return null;
  }
}

export async function searchPlaceCoordinates(
  query: string,
  signal?: AbortSignal
): Promise<GeoPointLocation | null> {
  const q = query.trim();
  if (!q) return null;

  // Prefer server-side Google Places Reference search when configured
  try {
    const gRes = await api.searchLocation(q, 1);
    const hit = gRes?.results?.[0];
    if (hit && Number.isFinite(hit.lat) && Number.isFinite(hit.lon)) {
      const loc: GeoPointLocation = {
        lat: hit.lat,
        lon: hit.lon,
        source: "gps",
        label: hit.label || hit.name || q,
      };
      saveLastLocation(loc);
      return loc;
    }
  } catch {
    // Fall back to OpenStreetMap Nominatim when unconfigured or offline
  }

  const url = `https://nominatim.openstreetmap.org/search?format=jsonv2&limit=1&q=${encodeURIComponent(q)}`;
  const res = await fetch(url, {
    signal,
    headers: { Accept: "application/json" },
  });
  if (!res.ok) return null;
  const rows = await res.json();
  const top = Array.isArray(rows) ? rows[0] : null;
  if (!top) return null;
  const lat = Number(top.lat);
  const lon = Number(top.lon);
  if (!Number.isFinite(lat) || !Number.isFinite(lon)) return null;
  const loc: GeoPointLocation = {
    lat,
    lon,
    source: "gps",
    label: String(top.display_name || q).split(",").slice(0, 3).join(", "),
  };
  saveLastLocation(loc);
  return loc;
}

export async function fetchLocalSurroundings(
  center: GeoPointLocation,
  radiusMeters = 380,
  externalSignal?: AbortSignal
): Promise<SurroundingsBundle> {
  const cacheKey = `${center.lat.toFixed(5)},${center.lon.toFixed(5)},${radiusMeters}`;
  const cached = surroundingsCache.get(cacheKey);
  if (cached) {
    return {
      ...cached,
      center: { ...center, label: center.label || cached.center.label },
    };
  }

  const fallbackBundle: SurroundingsBundle = {
    center,
    radiusMeters,
    geojson: {
      type: "FeatureCollection",
      features: [buildSurveyRadiusCircle(center.lat, center.lon, radiusMeters)],
    },
    stats: {
      placeLabel: center.label || `${center.lat.toFixed(4)}, ${center.lon.toFixed(4)}`,
      buildings: 0,
      roads: 0,
      greenAreas: 0,
      landmarks: 0,
      total: 0,
      source: "offline-grid",
    },
  };

  if (typeof navigator !== "undefined" && !navigator.onLine) {
    return fallbackBundle;
  }

  const controller = new AbortController();
  const onAbort = () => controller.abort();
  externalSignal?.addEventListener("abort", onAbort, { once: true });
  const timer = setTimeout(() => controller.abort(), 6500);

  const query = `[out:json][timeout:5];
(
  way["building"](around:${radiusMeters},${center.lat},${center.lon});
  way["highway"~"^(primary|secondary|tertiary|residential|unclassified|service|living_street)$"](around:${radiusMeters},${center.lat},${center.lon});
  way["leisure"~"^(park|garden|playground)$"](around:${radiusMeters},${center.lat},${center.lon});
  node["amenity"](around:${radiusMeters},${center.lat},${center.lon});
);
out geom 160;`;

  try {
    const [googleRes, overpassOutcome] = await Promise.all([
      api.getNearbyLocation(center.lat, center.lon, radiusMeters).catch(() => null),
      fetch("https://overpass-api.de/api/interpreter", {
        method: "POST",
        headers: { "Content-Type": "application/x-www-form-urlencoded;charset=UTF-8" },
        body: `data=${encodeURIComponent(query)}`,
        signal: controller.signal,
      }).catch(() => null),
    ]);

    const googleFeatures: GeoJSON.Feature[] = Array.isArray(googleRes?.features) ? googleRes.features : [];
    const googleAreaLabel = googleRes?.area_label || null;

    let placeLabel = center.label || googleAreaLabel;
    if (!placeLabel) {
      placeLabel = await reverseGeocodeLabel(center.lat, center.lon, controller.signal);
    }

    const features: GeoJSON.Feature[] = [buildSurveyRadiusCircle(center.lat, center.lon, radiusMeters)];
    let buildings = 0;
    let roads = 0;
    let greenAreas = 0;
    let landmarks = 0;

    if (googleFeatures.length > 0) {
      for (const gf of googleFeatures) {
        landmarks += 1;
        features.push(gf);
      }
    }

    let overpassOk = false;
    if (overpassOutcome && overpassOutcome.ok) {
      overpassOk = true;
      const payload = await overpassOutcome.json();
      const elements: any[] = Array.isArray(payload?.elements) ? payload.elements : [];

      for (const el of elements) {
        const { category, label } = classifyOsmTags(el.tags);
        if (el.type === "node" && typeof el.lon === "number" && typeof el.lat === "number") {
          if (googleFeatures.length === 0) {
            landmarks += 1;
            features.push({
              type: "Feature",
              properties: { kind: category, name: label, osm_id: el.id },
              geometry: { type: "Point", coordinates: [el.lon, el.lat] },
            });
          }
        } else if (el.type === "way" && Array.isArray(el.geometry) && el.geometry.length >= 2) {
          const ring: number[][] = el.geometry.map((pt: any) => [pt.lon, pt.lat]);
          const isClosed =
            ring.length >= 4 &&
            ring[0][0] === ring[ring.length - 1][0] &&
            ring[0][1] === ring[ring.length - 1][1];

          if ((category === "building" || category === "green") && isClosed) {
            if (category === "building") buildings += 1;
            else greenAreas += 1;
            features.push({
              type: "Feature",
              properties: { kind: category, name: label, osm_id: el.id },
              geometry: { type: "Polygon", coordinates: [ring] },
            });
          } else {
            roads += 1;
            features.push({
              type: "Feature",
              properties: { kind: category === "building" ? "building" : "road", name: label, osm_id: el.id },
              geometry: { type: "LineString", coordinates: ring },
            });
          }
        }
      }
    }

    const sourceMode: SurroundingsStats["source"] =
      googleFeatures.length > 0 && overpassOk
        ? "google+overpass"
        : googleFeatures.length > 0
        ? "google_places"
        : overpassOk
        ? "overpass"
        : "offline-grid";

    const resolvedLabel = placeLabel || `${center.lat.toFixed(4)}, ${center.lon.toFixed(4)}`;
    const bundle: SurroundingsBundle = {
      center: { ...center, label: resolvedLabel },
      radiusMeters,
      geojson: { type: "FeatureCollection", features },
      stats: {
        placeLabel: resolvedLabel,
        buildings,
        roads,
        greenAreas,
        landmarks,
        total: buildings + roads + greenAreas + landmarks,
        source: sourceMode,
      },
    };
    surroundingsCache.set(cacheKey, bundle);
    saveLastLocation(bundle.center);
    return bundle;
  } catch {
    return fallbackBundle;
  } finally {
    clearTimeout(timer);
    externalSignal?.removeEventListener("abort", onAbort);
  }
}
