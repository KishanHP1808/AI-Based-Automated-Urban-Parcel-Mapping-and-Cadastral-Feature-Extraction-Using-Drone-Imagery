import React, { useEffect, useRef, useState } from "react";
import { Map as MapLibreMap, NavigationControl, StyleSpecification } from "maplibre-gl";
import "./maplibreSetup";
import { AlertTriangle } from "lucide-react";
import { LayerVisibility } from "./CadastralMap";
import openFreeMapStyle from "./openfreemapLibertyStyle.json";

type OpenFreeMapStyleMode = "liberty" | "backup-json";

interface Props {
  mapBundle?: any;
  visibility?: LayerVisibility;
  selectedParcelCode?: string | null;
  onSelectParcel?: (parcelProps: any) => void;
}

const LIBERTY_STYLE_URL = "https://tiles.openfreemap.org/styles/liberty";
const DEFAULT_CENTER: [number, number] = [13.388, 52.517];
const DEFAULT_ZOOM = 9.5;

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

export const OpenFreeMapView: React.FC<Props> = ({
  mapBundle,
  visibility,
  onSelectParcel,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const mapRef = useRef<MapLibreMap | null>(null);
  const didInitStyleRef = useRef(false);
  const latestBundleRef = useRef(mapBundle);
  const latestVisRef = useRef(visibility);
  const latestSelectRef = useRef(onSelectParcel);
  latestBundleRef.current = mapBundle;
  latestVisRef.current = visibility;
  latestSelectRef.current = onSelectParcel;

  const [styleMode, setStyleMode] = useState<OpenFreeMapStyleMode>("liberty");
  const [pitch3d, setPitch3d] = useState(false);
  const [mapError, setMapError] = useState<string | null>(null);

  useEffect(() => {
    if (mapRef.current || !containerRef.current) return;
    const map = new MapLibreMap({
      container: containerRef.current,
      style: LIBERTY_STYLE_URL,
      center: DEFAULT_CENTER,
      zoom: DEFAULT_ZOOM,
    });

    map.addControl(new NavigationControl({ visualizePitch: true }), "top-left");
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
    setMapError(null);
    const targetStyle =
      styleMode === "liberty"
        ? LIBERTY_STYLE_URL
        : (openFreeMapStyle as unknown as StyleSpecification);
    map.setStyle(targetStyle);
    map.once("style.load", () => {
      syncOverlayLayers(
        map,
        latestBundleRef.current,
        latestVisRef.current,
        (props) => latestSelectRef.current?.(props)
      );
    });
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
  }, [mapBundle, visibility]);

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

  const handleFlyBerlin = () => {
    mapRef.current?.flyTo({ center: DEFAULT_CENTER, zoom: DEFAULT_ZOOM, pitch: 0, bearing: 0 });
    setPitch3d(false);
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
            onClick={handleFlyBerlin}
            className="px-2.5 py-0.5 rounded-md font-medium bg-[#263F36] text-[#E9E2D3] hover:bg-[#314F44] transition"
          >
            Berlin (9.5)
          </button>
        </div>

        {mapError && (
          <div className="flex items-center gap-2 rounded-lg bg-amber-950/90 border border-amber-500/45 px-2.5 py-1.5 text-[11px] text-amber-200 shadow-lg backdrop-blur-md">
            <AlertTriangle className="h-3.5 w-3.5 text-amber-300 shrink-0" />
            <span>{mapError}</span>
          </div>
        )}
      </div>
    </div>
  );
};
