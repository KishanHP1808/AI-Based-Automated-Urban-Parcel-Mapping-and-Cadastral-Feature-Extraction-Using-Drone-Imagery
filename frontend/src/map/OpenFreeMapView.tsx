import React, { useEffect, useRef, useState } from "react";
import { Map as MapLibreMap, NavigationControl, ScaleControl, StyleSpecification } from "maplibre-gl";
import "./maplibreSetup";
import { AlertTriangle, Crosshair } from "lucide-react";
import { LayerVisibility } from "./CadastralMap";
import { GeoPointLocation, SurroundingsBundle, getInitialFastLocation } from "../utils/locationSurroundings";

type OpenFreeMapStyleMode = "liberty" | "backup-json";

interface Props {
  mapBundle?: any;
  visibility?: LayerVisibility;
  selectedParcelCode?: string | null;
  userLocation?: GeoPointLocation | null;
  surroundings?: SurroundingsBundle | null;
  showSurroundings?: boolean;
  flyToLocationKey?: number;
  onLocateMe?: () => void;
  onSelectParcel?: (parcelProps: any) => void;
}

const LIBERTY_STYLE_URL = "https://tiles.openfreemap.org/styles/liberty";
const DEFAULT_ZOOM = 17;

const OVERLAY_SPECS: Array<{
  sourceId: string;
  bundleKey: string;
  visKey: keyof LayerVisibility;
  fillLayerId?: string;
  lineLayerId: string;
  fillColor?: string;
  fillOpacity?: number;
  lineColor: string;
  lineWidth: number;
  dashed?: boolean;
}> = [
  {
    sourceId: "cadastral-legacy",
    bundleKey: "parcels_existing_cadastral",
    visKey: "legacyCadastral",
    fillLayerId: "cadastral-legacy-fill",
    lineLayerId: "cadastral-legacy-line",
    fillColor: "#6b7280",
    fillOpacity: 0.1,
    lineColor: "#6b7280",
    lineWidth: 2,
  },
  {
    sourceId: "cadastral-adjusted",
    bundleKey: "parcels_auto_adjusted",
    visKey: "autoAdjusted",
    fillLayerId: "cadastral-adjusted-fill",
    lineLayerId: "cadastral-adjusted-line",
    fillColor: "#f97316",
    fillOpacity: 0.12,
    lineColor: "#f97316",
    lineWidth: 2,
  },
  {
    sourceId: "cadastral-final",
    bundleKey: "parcels_final",
    visKey: "parcelsFinal",
    fillLayerId: "cadastral-final-fill",
    lineLayerId: "cadastral-final-line",
    fillColor: "#8B45F7",
    fillOpacity: 0.24,
    lineColor: "#8B45F7",
    lineWidth: 2.5,
  },
  {
    sourceId: "cadastral-boundaries",
    bundleKey: "boundaries",
    visKey: "boundaries",
    lineLayerId: "cadastral-boundaries-line",
    lineColor: "#dc2626",
    lineWidth: 2.2,
    dashed: true,
  },
  {
    sourceId: "cadastral-encroachments",
    bundleKey: "encroachments",
    visKey: "encroachments",
    fillLayerId: "cadastral-encroachments-fill",
    lineLayerId: "cadastral-encroachments-line",
    fillColor: "#e11d48",
    fillOpacity: 0.45,
    lineColor: "#e11d48",
    lineWidth: 2.5,
    dashed: true,
  },
];

function syncOverlayLayers(
  map: MapLibreMap,
  mapBundle: any,
  visibility: LayerVisibility | undefined,
  onSelectParcel?: (parcelProps: any) => void
) {
  if (!mapBundle?.layers) return;

  for (const spec of OVERLAY_SPECS) {
    const fc = mapBundle.layers[spec.bundleKey];
    const isVisible = visibility ? Boolean(visibility[spec.visKey]) : true;
    if (!fc || !isVisible) {
      if (spec.fillLayerId && map.getLayer(spec.fillLayerId)) map.removeLayer(spec.fillLayerId);
      if (map.getLayer(spec.lineLayerId)) map.removeLayer(spec.lineLayerId);
      if (map.getSource(spec.sourceId)) map.removeSource(spec.sourceId);
      continue;
    }

    const existingSource = map.getSource(spec.sourceId) as any;
    if (existingSource) {
      existingSource.setData(fc);
    } else {
      map.addSource(spec.sourceId, { type: "geojson", data: fc });
      if (spec.fillLayerId) {
        map.addLayer({
          id: spec.fillLayerId,
          type: "fill",
          source: spec.sourceId,
          paint: {
            "fill-color": spec.fillColor || "#8B45F7",
            "fill-opacity": spec.fillOpacity ?? 0.2,
          },
        });
      }
      map.addLayer({
        id: spec.lineLayerId,
        type: "line",
        source: spec.sourceId,
        paint: {
          "line-color": spec.lineColor,
          "line-width": spec.lineWidth,
          ...(spec.dashed ? { "line-dasharray": [3, 2] } : {}),
        },
      });
      if (spec.fillLayerId === "cadastral-final-fill") {
        map.on("click", spec.fillLayerId, (e) => {
          const feat = e.features?.[0];
          if (feat?.properties && onSelectParcel) {
            onSelectParcel(feat.properties);
          }
        });
        map.on("mouseenter", spec.fillLayerId, () => {
          map.getCanvas().style.cursor = "pointer";
        });
        map.on("mouseleave", spec.fillLayerId, () => {
          map.getCanvas().style.cursor = "";
        });
      }
    }
  }
}

function syncSurroundingsAndLocation(
  map: MapLibreMap,
  userLocation?: GeoPointLocation | null,
  surroundings?: SurroundingsBundle | null,
  showSurroundings = true
) {
  const layerIds = [
    "local-surr-radius-line",
    "local-surr-buildings-fill",
    "local-surr-buildings-line",
    "local-surr-green-fill",
    "local-surr-roads-line",
    "local-surr-landmarks",
    "local-user-pulse",
  ];
  for (const id of layerIds) {
    if (map.getLayer(id)) map.removeLayer(id);
  }
  if (map.getSource("local-surroundings")) map.removeSource("local-surroundings");
  if (map.getSource("local-user-point")) map.removeSource("local-user-point");

  if (showSurroundings && surroundings?.geojson?.features?.length) {
    map.addSource("local-surroundings", { type: "geojson", data: surroundings.geojson as any });
    map.addLayer({
      id: "local-surr-radius-line",
      type: "line",
      source: "local-surroundings",
      filter: ["==", ["get", "kind"], "survey_radius"],
      paint: { "line-color": "#8B45F7", "line-width": 1.6, "line-dasharray": [4, 3] },
    });
    map.addLayer({
      id: "local-surr-green-fill",
      type: "fill",
      source: "local-surroundings",
      filter: ["==", ["get", "kind"], "green"],
      paint: { "fill-color": "#10b981", "fill-opacity": 0.25 },
    });
    map.addLayer({
      id: "local-surr-buildings-fill",
      type: "fill",
      source: "local-surroundings",
      filter: ["==", ["get", "kind"], "building"],
      paint: { "fill-color": "#8B45F7", "fill-opacity": 0.22 },
    });
    map.addLayer({
      id: "local-surr-buildings-line",
      type: "line",
      source: "local-surroundings",
      filter: ["==", ["get", "kind"], "building"],
      paint: { "line-color": "#C49BFF", "line-width": 1.2 },
    });
    map.addLayer({
      id: "local-surr-roads-line",
      type: "line",
      source: "local-surroundings",
      filter: ["==", ["get", "kind"], "road"],
      paint: { "line-color": "#f59e0b", "line-width": 2.2 },
    });
    map.addLayer({
      id: "local-surr-landmarks",
      type: "circle",
      source: "local-surroundings",
      filter: ["==", ["get", "kind"], "landmark"],
      paint: {
        "circle-radius": 5,
        "circle-color": "#38bdf8",
        "circle-stroke-width": 1.5,
        "circle-stroke-color": "#ffffff",
      },
    });
  }

  if (userLocation) {
    map.addSource("local-user-point", {
      type: "geojson",
      data: {
        type: "FeatureCollection",
        features: [
          {
            type: "Feature",
            properties: { label: userLocation.label || "Current Location" },
            geometry: { type: "Point", coordinates: [userLocation.lon, userLocation.lat] },
          },
        ],
      },
    });
    map.addLayer({
      id: "local-user-pulse",
      type: "circle",
      source: "local-user-point",
      paint: {
        "circle-radius": 8,
        "circle-color": "#8B45F7",
        "circle-stroke-width": 2.5,
        "circle-stroke-color": "#ffffff",
      },
    });
  }
}

export const OpenFreeMapView: React.FC<Props> = ({
  mapBundle,
  visibility,
  userLocation,
  surroundings,
  showSurroundings = true,
  flyToLocationKey = 0,
  onLocateMe,
  onSelectParcel,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const mapRef = useRef<MapLibreMap | null>(null);
  const coordsTextRef = useRef<HTMLSpanElement | null>(null);
  const didInitStyleRef = useRef(false);
  const latestBundleRef = useRef(mapBundle);
  const latestVisRef = useRef(visibility);
  const latestSelectRef = useRef(onSelectParcel);
  const latestUserLocRef = useRef(userLocation);
  const latestSurrRef = useRef(surroundings);
  const latestShowSurrRef = useRef(showSurroundings);
  latestBundleRef.current = mapBundle;
  latestVisRef.current = visibility;
  latestSelectRef.current = onSelectParcel;
  latestUserLocRef.current = userLocation;
  latestSurrRef.current = surroundings;
  latestShowSurrRef.current = showSurroundings;

  const [styleMode, setStyleMode] = useState<OpenFreeMapStyleMode>("liberty");
  const [pitch3d, setPitch3d] = useState(true);
  const [mapError, setMapError] = useState<string | null>(null);

  useEffect(() => {
    if (mapRef.current || !containerRef.current) return;
    const initialLoc = latestUserLocRef.current || getInitialFastLocation();
    const map = new MapLibreMap({
      container: containerRef.current,
      style: LIBERTY_STYLE_URL,
      center: [initialLoc.lon, initialLoc.lat],
      zoom: initialLoc.accuracy_m && initialLoc.accuracy_m <= 50 ? 18 : DEFAULT_ZOOM,
      maxZoom: 22,
      pitch: 45,
      bearing: -12,
    });

    map.addControl(new NavigationControl({ visualizePitch: true }), "top-left");
    map.addControl(new ScaleControl({ maxWidth: 150, unit: "metric" }), "bottom-right");
    map.on("mousemove", (e) => {
      if (coordsTextRef.current) {
        coordsTextRef.current.textContent = `Lat: ${e.lngLat.lat.toFixed(7)} | Lon: ${e.lngLat.lng.toFixed(7)} (WGS84) • z${map.getZoom().toFixed(1)}`;
      }
    });
    map.on("error", (ev) => {
      const msg = ev?.error?.message;
      if (msg && /Failed to fetch|NetworkError|404|403|50/i.test(msg)) {
        setMapError(`OpenFreeMap tile/style error: ${msg}`);
      }
    });

    map.on("load", () => {
      syncOverlayLayers(
        map,
        latestBundleRef.current,
        latestVisRef.current,
        (props) => latestSelectRef.current?.(props)
      );
      syncSurroundingsAndLocation(
        map,
        latestUserLocRef.current,
        latestSurrRef.current,
        latestShowSurrRef.current
      );
    });

    mapRef.current = map;
    return () => {
      map.remove();
      mapRef.current = null;
      didInitStyleRef.current = false;
    };
  }, []);

  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;
    if (!didInitStyleRef.current) {
      didInitStyleRef.current = true;
      return;
    }
    let cancelled = false;
    setMapError(null);
    const applyStyle = async () => {
      const targetStyle =
        styleMode === "liberty"
          ? LIBERTY_STYLE_URL
          : ((await import("./openfreemapLibertyStyle.json")).default as unknown as StyleSpecification);
      if (cancelled || !mapRef.current) return;
      map.setStyle(targetStyle);
      map.once("style.load", () => {
        syncOverlayLayers(
          map,
          latestBundleRef.current,
          latestVisRef.current,
          (props) => latestSelectRef.current?.(props)
        );
        syncSurroundingsAndLocation(
          map,
          latestUserLocRef.current,
          latestSurrRef.current,
          latestShowSurrRef.current
        );
      });
    };
    applyStyle().catch((e: any) => {
      if (!cancelled) setMapError(`Could not switch style: ${e?.message || "unknown error"}`);
    });
    return () => {
      cancelled = true;
    };
  }, [styleMode]);

  useEffect(() => {
    const map = mapRef.current;
    if (!map || !map.isStyleLoaded()) return;
    syncOverlayLayers(
      map,
      mapBundle,
      visibility,
      (props) => latestSelectRef.current?.(props)
    );
    syncSurroundingsAndLocation(map, userLocation, surroundings, showSurroundings);
  }, [mapBundle, visibility, userLocation, surroundings, showSurroundings]);

  useEffect(() => {
    const map = mapRef.current;
    if (!map || !userLocation) return;
    if (!mapBundle?.wgs84_bounds || flyToLocationKey > 0) {
      map.flyTo({
        center: [userLocation.lon, userLocation.lat],
        zoom: DEFAULT_ZOOM,
        pitch: pitch3d ? 48 : 0,
        duration: flyToLocationKey > 0 ? 700 : 300,
      });
    }
  }, [userLocation?.lat, userLocation?.lon, flyToLocationKey, Boolean(mapBundle?.wgs84_bounds)]);

  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapBundle?.wgs84_bounds) return;
    const [[south, west], [north, east]] = mapBundle.wgs84_bounds as [
      [number, number],
      [number, number],
    ];
    try {
      map.fitBounds(
        [
          [west, south],
          [east, north],
        ],
        { padding: 28, duration: 700 }
      );
    } catch {
      // ignore invalid bounds
    }
  }, [mapBundle?.wgs84_bounds]);

  const handleToggle3d = () => {
    const map = mapRef.current;
    if (!map) return;
    const next = !pitch3d;
    setPitch3d(next);
    map.easeTo({ pitch: next ? 52 : 0, bearing: next ? -18 : 0, duration: 500 });
  };

  const handleFlyCurrentLocation = () => {
    if (onLocateMe) {
      onLocateMe();
    } else {
      const target = userLocation || getInitialFastLocation();
      mapRef.current?.flyTo({
        center: [target.lon, target.lat],
        zoom: DEFAULT_ZOOM,
        pitch: pitch3d ? 48 : 0,
      });
    }
  };

  return (
    <div className="relative w-full rounded-2xl overflow-hidden border border-[#E9E2D3]/18 shadow-xl bg-[#15241E]">
      <div id="map" ref={containerRef} style={{ height: "500px" }} className="w-full" />

      <div className="absolute top-3 right-3 z-10 flex flex-col items-end gap-1.5 max-w-[calc(100%-4rem)]">
        <div className="flex flex-wrap items-center justify-end gap-1.5 rounded-xl bg-[#182922]/90 backdrop-blur-md px-3 py-1.5 text-xs border border-[#E9E2D3]/20 shadow-lg">
          <span className="text-[#C9C1B1] text-[11px] mr-1">OpenFreeMap:</span>
          <button
            type="button"
            onClick={() => setStyleMode("liberty")}
            className={`px-2.5 py-0.5 rounded-md font-medium transition ${
              styleMode === "liberty"
                ? "bg-[#8B45F7] text-[#FAF7F1] shadow-sm"
                : "bg-[#263F36] text-[#E9E2D3] hover:bg-[#314F44]"
            }`}
          >
            Liberty URL
          </button>
          <button
            type="button"
            onClick={() => setStyleMode("backup-json")}
            className={`px-2.5 py-0.5 rounded-md font-medium transition ${
              styleMode === "backup-json"
                ? "bg-[#8B45F7] text-[#FAF7F1] shadow-sm"
                : "bg-[#263F36] text-[#E9E2D3] hover:bg-[#314F44]"
            }`}
          >
            Backup Planet JSON
          </button>
          <button
            type="button"
            onClick={handleToggle3d}
            className={`px-2.5 py-0.5 rounded-md font-medium transition ${
              pitch3d
                ? "bg-emerald-600 text-white"
                : "bg-[#263F36] text-[#E9E2D3] hover:bg-[#314F44]"
            }`}
          >
            {pitch3d ? "3D Pitch ON" : "3D Pitch"}
          </button>
          <button
            type="button"
            onClick={handleFlyCurrentLocation}
            className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-md font-medium bg-[#263F36] text-[#E9E2D3] hover:bg-[#314F44] transition"
          >
            <Crosshair className="h-3 w-3 text-[#C49BFF]" /> My Location
          </button>
        </div>

        {mapError && (
          <div className="flex items-center gap-2 rounded-lg bg-amber-950/90 border border-amber-500/45 px-2.5 py-1.5 text-[11px] text-amber-200 shadow-lg backdrop-blur-md">
            <AlertTriangle className="h-3.5 w-3.5 text-amber-300 shrink-0" />
            <span>{mapError}</span>
          </div>
        )}
      </div>

      <div className="absolute bottom-3 left-3 z-10 rounded-lg bg-[#182922]/92 backdrop-blur-md px-3 py-1 text-[11px] font-mono text-[#E9E2D3] border border-[#E9E2D3]/20 shadow">
        <span ref={coordsTextRef}>Move cursor for 7-decimal (cm) coordinates</span>
      </div>
    </div>
  );
};
