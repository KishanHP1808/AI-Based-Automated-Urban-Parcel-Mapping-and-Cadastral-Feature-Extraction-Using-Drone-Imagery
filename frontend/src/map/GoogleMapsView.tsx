import React, { useEffect, useRef, useState } from "react";
import { AlertTriangle, Crosshair, Search } from "lucide-react";
import { api, getToken } from "../services/api";
import { GeoPointLocation, SurroundingsBundle, getInitialFastLocation } from "../utils/locationSurroundings";
import { LayerVisibility } from "./CadastralMap";

interface Props {
  mapBundle?: any;
  visibility?: LayerVisibility;
  userLocation?: GeoPointLocation | null;
  surroundings?: SurroundingsBundle | null;
  showSurroundings?: boolean;
  flyToLocationKey?: number;
  onLocateMe?: () => void;
  onPlacePicked?: (loc: GeoPointLocation) => void;
  onSelectParcel?: (parcelProps: any) => void;
  onFallbackFastMap?: () => void;
}

declare global {
  interface Window {
    google?: any;
    initMap?: () => void;
    gm_authFailure?: () => void;
  }
}

let googleSdkLoadPromise: Promise<any> | null = null;

function loadGoogleMapsSdk(scriptUrl: string): Promise<any> {
  if (typeof window === "undefined") {
    return Promise.reject(new Error("Browser window unavailable."));
  }
  if (window.google?.maps) {
    return Promise.resolve(window.google.maps);
  }
  if (googleSdkLoadPromise) {
    return googleSdkLoadPromise;
  }

  googleSdkLoadPromise = new Promise((resolve, reject) => {
    const existing = document.querySelector<HTMLScriptElement>("script[data-cadastral-gmaps='1']");
    if (existing && window.google?.maps) {
      resolve(window.google.maps);
      return;
    }

    const prevInit = window.initMap;
    window.initMap = () => {
      try {
        prevInit?.();
      } catch {
        // ignore prior callback errors
      }
      if (window.google?.maps) {
        resolve(window.google.maps);
      } else {
        googleSdkLoadPromise = null;
        reject(new Error("Google Maps callback fired without google.maps namespace."));
      }
    };

    const script = document.createElement("script");
    script.src = scriptUrl;
    script.async = true;
    script.defer = true;
    script.dataset.cadastralGmaps = "1";
    script.onerror = () => {
      googleSdkLoadPromise = null;
      reject(new Error("Failed to load Google Maps JavaScript SDK."));
    };
    document.head.appendChild(script);
  });

  return googleSdkLoadPromise;
}

export const GoogleMapsView: React.FC<Props> = ({
  mapBundle,
  visibility,
  userLocation,
  surroundings,
  showSurroundings = true,
  flyToLocationKey = 0,
  onLocateMe,
  onPlacePicked,
  onSelectParcel,
  onFallbackFastMap,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const searchInputRef = useRef<HTMLInputElement | null>(null);
  const coordsTextRef = useRef<HTMLSpanElement | null>(null);
  const mapRef = useRef<any>(null);
  const dataLayersRef = useRef<any[]>([]);
  const userMarkerRef = useRef<any>(null);
  const radiusCircleRef = useRef<any>(null);
  const onSelectRef = useRef(onSelectParcel);
  const onPlaceRef = useRef(onPlacePicked);
  onSelectRef.current = onSelectParcel;
  onPlaceRef.current = onPlacePicked;

  const [mapType, setMapType] = useState<"hybrid" | "satellite" | "roadmap">("hybrid");
  const [sdkReady, setSdkReady] = useState(false);
  const [mapError, setMapError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    const prevAuthFail = window.gm_authFailure;
    window.gm_authFailure = () => {
      if (!cancelled) {
        setMapError("Google Maps JS API authentication/billing warning; switch to Leaflet Fast if tiles are restricted.");
      }
      prevAuthFail?.();
    };

    const init = async () => {
      const cfg = await api.getGoogleMapsJsConfig();
      if (!cfg?.enabled || !cfg.script_url) {
        throw new Error(cfg?.message || "GOOGLE_MAPS_JS_API_KEY is not configured on backend.");
      }
      const apiBase = import.meta.env.VITE_API_BASE_URL || "/api";
      const token = getToken();
      const proxiedPath = cfg.script_url.startsWith("/api/")
        ? `${apiBase}${cfg.script_url.slice(4)}`
        : cfg.script_url;
      const resolvedUrl =
        token && proxiedPath.startsWith("/")
          ? `${proxiedPath}${proxiedPath.includes("?") ? "&" : "?"}token=${encodeURIComponent(token)}`
          : proxiedPath;
      const gmaps = await loadGoogleMapsSdk(resolvedUrl);
      if (cancelled || !containerRef.current || mapRef.current) return;

      const loc = userLocation || getInitialFastLocation();
      const map = new gmaps.Map(containerRef.current, {
        center: { lat: loc.lat, lng: loc.lon },
        zoom: loc.accuracy_m && loc.accuracy_m <= 50 ? 18 : 17,
        maxZoom: 22,
        mapTypeId: mapType,
        scaleControl: true,
        streetViewControl: false,
        mapTypeControl: false,
        fullscreenControl: false,
      });

      map.addListener("mousemove", (ev: any) => {
        if (coordsTextRef.current && ev?.latLng) {
          coordsTextRef.current.textContent = `Lat: ${ev.latLng.lat().toFixed(7)} | Lon: ${ev.latLng.lng().toFixed(7)} (WGS84) • z${map.getZoom() ?? 17}`;
        }
      });

      if (searchInputRef.current && gmaps.places?.Autocomplete) {
        const ac = new gmaps.places.Autocomplete(searchInputRef.current, {
          fields: ["geometry", "name", "formatted_address"],
        });
        ac.addListener("place_changed", () => {
          const place = ac.getPlace();
          const gLoc = place?.geometry?.location;
          if (!gLoc) return;
          const nextLat = gLoc.lat();
          const nextLon = gLoc.lng();
          map.panTo({ lat: nextLat, lng: nextLon });
          map.setZoom(17);
          onPlaceRef.current?.({
            lat: nextLat,
            lon: nextLon,
            source: "gps",
            label: place.formatted_address || place.name || "Selected Place",
          });
        });
      }

      mapRef.current = map;
      setSdkReady(true);
    };

    init().catch((err: any) => {
      if (!cancelled) {
        setMapError(err?.message || "Could not initialize Google Maps SDK.");
      }
    });

    return () => {
      cancelled = true;
      window.gm_authFailure = prevAuthFail;
      for (const dl of dataLayersRef.current) {
        dl.setMap(null);
      }
      dataLayersRef.current = [];
      userMarkerRef.current?.setMap(null);
      radiusCircleRef.current?.setMap(null);
      mapRef.current = null;
    };
  }, []);

  useEffect(() => {
    if (mapRef.current && sdkReady) {
      mapRef.current.setMapTypeId(mapType);
    }
  }, [mapType, sdkReady]);

  // Center on userLocation when no drone run bounds override it (or when requested explicitly)
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !sdkReady || !userLocation) return;
    if (!mapBundle?.wgs84_bounds || flyToLocationKey > 0) {
      map.panTo({ lat: userLocation.lat, lng: userLocation.lon });
      map.setZoom(16);
    }
  }, [sdkReady, userLocation?.lat, userLocation?.lon, flyToLocationKey, Boolean(mapBundle?.wgs84_bounds)]);

  // Fit bounds when pipeline run bundle loads
  useEffect(() => {
    const map = mapRef.current;
    const gmaps = window.google?.maps;
    if (!map || !sdkReady || !gmaps || !mapBundle?.wgs84_bounds) return;
    const [[south, west], [north, east]] = mapBundle.wgs84_bounds as [[number, number], [number, number]];
    const bounds = new gmaps.LatLngBounds({ lat: south, lng: west }, { lat: north, lng: east });
    map.fitBounds(bounds);
  }, [sdkReady, mapBundle?.wgs84_bounds]);

  // Sync Location Marker, Surroundings, and Cadastral Overlays
  useEffect(() => {
    const map = mapRef.current;
    const gmaps = window.google?.maps;
    if (!map || !sdkReady || !gmaps) return;

    for (const dl of dataLayersRef.current) dl.setMap(null);
    dataLayersRef.current = [];
    userMarkerRef.current?.setMap(null);
    radiusCircleRef.current?.setMap(null);

    if (userLocation) {
      userMarkerRef.current = new gmaps.Marker({
        position: { lat: userLocation.lat, lng: userLocation.lon },
        map,
        title: userLocation.label || "Current Location",
      });
      if (showSurroundings) {
        radiusCircleRef.current = new gmaps.Circle({
          map,
          center: { lat: userLocation.lat, lng: userLocation.lon },
          radius: surroundings?.radiusMeters ?? 380,
          strokeColor: "#8B45F7",
          strokeOpacity: 0.75,
          strokeWeight: 1.5,
          fillColor: "#8B45F7",
          fillOpacity: 0.06,
        });
      }
    }

    if (showSurroundings && surroundings?.geojson?.features?.length) {
      const surrData = new gmaps.Data({ map });
      surrData.addGeoJson(surroundings.geojson);
      surrData.setStyle((feat: any) => {
        const kind = feat.getProperty("kind");
        if (kind === "survey_radius") return { visible: false };
        if (kind === "road") return { strokeColor: "#f59e0b", strokeWeight: 2.2 };
        if (kind === "green") return { strokeColor: "#10b981", fillColor: "#10b981", fillOpacity: 0.22, strokeWeight: 1.2 };
        if (kind === "building") return { strokeColor: "#C49BFF", fillColor: "#8B45F7", fillOpacity: 0.2, strokeWeight: 1.2 };
        return { strokeColor: "#38bdf8", fillColor: "#38bdf8", strokeWeight: 1.5 };
      });
      dataLayersRef.current.push(surrData);
    }

    const gjLayers = mapBundle?.layers;
    if (gjLayers) {
      const specs = [
        { key: "parcels_existing_cadastral", vis: "legacyCadastral", stroke: "#9ca3af", fill: "#6b7280", opacity: 0.12 },
        { key: "parcels_final", vis: "parcelsFinal", stroke: "#8B45F7", fill: "#8B45F7", opacity: 0.25, selectable: true },
        { key: "boundaries", vis: "boundaries", stroke: "#dc2626", fill: "#dc2626", opacity: 0.05 },
        { key: "encroachments", vis: "encroachments", stroke: "#e11d48", fill: "#e11d48", opacity: 0.42 },
      ] as const;

      for (const s of specs) {
        const fc = gjLayers[s.key];
        const on = visibility ? Boolean((visibility as any)[s.vis]) : true;
        if (!fc || !on) continue;
        const dl = new gmaps.Data({ map });
        dl.addGeoJson(fc);
        dl.setStyle({
          strokeColor: s.stroke,
          strokeWeight: 2.2,
          fillColor: s.fill,
          fillOpacity: s.opacity,
        });
        if ((s as any).selectable) {
          dl.addListener("click", (ev: any) => {
            const props: Record<string, any> = {};
            ev.feature?.forEachProperty((v: any, k: string) => {
              props[k] = v;
            });
            onSelectRef.current?.(props);
          });
        }
        dataLayersRef.current.push(dl);
      }
    }
  }, [sdkReady, mapBundle, visibility, userLocation, surroundings, showSurroundings]);

  return (
    <div className="relative w-full rounded-2xl overflow-hidden border border-[#E9E2D3]/18 shadow-xl bg-[#15241E]">
      <div ref={containerRef} style={{ height: "540px" }} className="w-full" />

      {/* Top-left Google Places Autocomplete Search */}
      <div className="absolute top-3 left-3 z-10 flex items-center gap-1.5 rounded-xl bg-[#182922]/92 backdrop-blur-md px-2.5 py-1.5 text-xs border border-[#E9E2D3]/20 shadow-lg">
        <Search className="h-3.5 w-3.5 text-[#C49BFF] shrink-0" />
        <input
          ref={searchInputRef}
          type="text"
          placeholder="Google Places search..."
          className="bg-transparent text-[#F3EFE6] placeholder-[#B8AF9C] focus:outline-none w-44 sm:w-60 text-xs"
        />
      </div>

      {/* Top-right Map Type + Locate */}
      <div className="absolute top-3 right-3 z-10 flex flex-col items-end gap-1.5 max-w-[calc(100%-4rem)]">
        <div className="flex flex-wrap items-center justify-end gap-1.5 rounded-xl bg-[#182922]/90 backdrop-blur-md px-3 py-1.5 text-xs border border-[#E9E2D3]/20 shadow-lg">
          <span className="text-[#C9C1B1] text-[11px] mr-1">Google Maps:</span>
          {(["hybrid", "satellite", "roadmap"] as const).map((t) => (
            <button
              key={t}
              type="button"
              onClick={() => setMapType(t)}
              className={`px-2.5 py-0.5 rounded-md font-medium capitalize transition ${
                mapType === t ? "bg-[#8B45F7] text-[#FAF7F1] shadow-sm" : "bg-[#263F36] text-[#E9E2D3] hover:bg-[#314F44]"
              }`}
            >
              {t}
            </button>
          ))}
          <button
            type="button"
            onClick={() => {
              if (onLocateMe) onLocateMe();
              else if (mapRef.current) {
                const target = userLocation || getInitialFastLocation();
                mapRef.current.panTo({ lat: target.lat, lng: target.lon });
                mapRef.current.setZoom(16);
              }
            }}
            className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-md font-medium bg-[#263F36] text-[#E9E2D3] hover:bg-[#314F44] transition"
          >
            <Crosshair className="h-3 w-3 text-[#C49BFF]" /> My Location
          </button>
        </div>

        {mapError && (
          <div className="flex items-center gap-2 rounded-lg bg-amber-950/90 border border-amber-500/45 px-2.5 py-1.5 text-[11px] text-amber-200 shadow-lg backdrop-blur-md">
            <AlertTriangle className="h-3.5 w-3.5 text-amber-300 shrink-0" />
            <span>{mapError}</span>
            {onFallbackFastMap && (
              <button
                type="button"
                onClick={onFallbackFastMap}
                className="ml-1 rounded bg-[#8B45F7] px-2 py-0.5 text-[10px] font-semibold text-white"
              >
                Use Leaflet Fast
              </button>
            )}
          </div>
        )}
      </div>

      <div className="absolute bottom-3 left-3 z-10 rounded-lg bg-[#182922]/92 backdrop-blur-md px-3 py-1 text-[11px] font-mono text-[#E9E2D3] border border-[#E9E2D3]/20 shadow">
        <span ref={coordsTextRef}>Move cursor for 7-decimal (cm) coordinates</span>
      </div>
    </div>
  );
};
