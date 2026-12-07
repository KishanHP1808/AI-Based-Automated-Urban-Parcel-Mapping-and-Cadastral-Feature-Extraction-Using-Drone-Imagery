import React, { useEffect, useRef, useState } from "react";
import Map from "ol/Map.js";
import View from "ol/View.js";
import LayerGroup from "ol/layer/Group.js";
import VectorLayer from "ol/layer/Vector.js";
import VectorSource from "ol/source/Vector.js";
import GeoJSON from "ol/format/GeoJSON.js";
import { Fill, Stroke, Style, Circle as CircleStyle } from "ol/style.js";
import { fromLonLat, toLonLat, transformExtent } from "ol/proj.js";
import ScaleLine from "ol/control/ScaleLine.js";
import { defaults as defaultControls } from "ol/control/defaults.js";
import { apply } from "ol-mapbox-style";
import "ol/ol.css";
import { AlertTriangle, Crosshair } from "lucide-react";
import { LayerVisibility } from "./CadastralMap";
import { GeoPointLocation, SurroundingsBundle, getInitialFastLocation } from "../utils/locationSurroundings";

type OlStyleMode = "liberty" | "backup-json";

interface Props {
  mapBundle?: any;
  visibility?: LayerVisibility;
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
  bundleKey: string;
  visKey: keyof LayerVisibility;
  strokeColor: string;
  strokeWidth: number;
  fillColor?: string;
  lineDash?: number[];
  selectable?: boolean;
}> = [
  {
    bundleKey: "parcels_existing_cadastral",
    visKey: "legacyCadastral",
    strokeColor: "#6b7280",
    strokeWidth: 2,
    fillColor: "rgba(107, 114, 128, 0.1)",
  },
  {
    bundleKey: "parcels_auto_adjusted",
    visKey: "autoAdjusted",
    strokeColor: "#f97316",
    strokeWidth: 2,
    fillColor: "rgba(249, 115, 22, 0.12)",
  },
  {
    bundleKey: "parcels_final",
    visKey: "parcelsFinal",
    strokeColor: "#8B45F7",
    strokeWidth: 2.5,
    fillColor: "rgba(139, 69, 247, 0.24)",
    selectable: true,
  },
  {
    bundleKey: "boundaries",
    visKey: "boundaries",
    strokeColor: "#dc2626",
    strokeWidth: 2.2,
    lineDash: [6, 4],
  },
  {
    bundleKey: "encroachments",
    visKey: "encroachments",
    strokeColor: "#e11d48",
    strokeWidth: 2.5,
    fillColor: "rgba(225, 29, 72, 0.45)",
    lineDash: [4, 4],
  },
];

export const OpenLayersMapView: React.FC<Props> = ({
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
  const mapRef = useRef<Map | null>(null);
  const coordsTextRef = useRef<HTMLSpanElement | null>(null);
  const basemapGroupRef = useRef<LayerGroup | null>(null);
  const overlayGroupRef = useRef<LayerGroup | null>(null);
  const latestSelectRef = useRef(onSelectParcel);
  latestSelectRef.current = onSelectParcel;

  const [styleMode, setStyleMode] = useState<OlStyleMode>("liberty");
  const [mapError, setMapError] = useState<string | null>(null);

  useEffect(() => {
    if (!containerRef.current || mapRef.current) return;

    const initialLoc = userLocation || getInitialFastLocation();
    const openfreemap = new LayerGroup();
    const overlays = new LayerGroup();

    const olMap = new Map({
      target: containerRef.current,
      controls: defaultControls().extend([new ScaleLine({ units: "metric" })]),
      layers: [openfreemap, overlays],
      view: new View({
        center: fromLonLat([initialLoc.lon, initialLoc.lat]),
        zoom: initialLoc.accuracy_m && initialLoc.accuracy_m <= 50 ? 18 : DEFAULT_ZOOM,
        maxZoom: 22,
      }),
    });

    olMap.on("pointermove", (evt) => {
      if (evt.dragging || !coordsTextRef.current) return;
      const [lon, lat] = toLonLat(evt.coordinate);
      const z = olMap.getView().getZoom() ?? DEFAULT_ZOOM;
      coordsTextRef.current.textContent = `Lat: ${lat.toFixed(7)} | Lon: ${lon.toFixed(7)} (WGS84) • z${z.toFixed(1)}`;
    });

    olMap.on("singleclick", (evt) => {
      olMap.forEachFeatureAtPixel(evt.pixel, (feat, layer) => {
        if (layer?.get("cadastralSelectable")) {
          const props = { ...(feat.getProperties() || {}) };
          delete props.geometry;
          latestSelectRef.current?.(props);
          return true;
        }
        return false;
      });
    });

    basemapGroupRef.current = openfreemap;
    overlayGroupRef.current = overlays;
    mapRef.current = olMap;

    return () => {
      olMap.setTarget(undefined);
      mapRef.current = null;
      basemapGroupRef.current = null;
      overlayGroupRef.current = null;
    };
  }, []);

  // Apply OpenFreeMap Liberty URL or inline Style JSON to LayerGroup
  useEffect(() => {
    const group = basemapGroupRef.current;
    if (!group) return;
    let cancelled = false;
    setMapError(null);
    group.getLayers().clear();

    const applyOlStyle = async () => {
      const styleInput =
        styleMode === "liberty"
          ? LIBERTY_STYLE_URL
          : (await import("./openfreemapLibertyStyle.json")).default;
      if (cancelled) return;
      await apply(group, styleInput);
    };
    applyOlStyle().catch((err: any) => {
      if (!cancelled) {
        setMapError(`OpenLayers OpenFreeMap style error: ${err?.message || "network unavailable"}`);
      }
    });

    return () => {
      cancelled = true;
    };
  }, [styleMode]);

  // Sync GeoJSON vector overlays & local surroundings
  useEffect(() => {
    const group = overlayGroupRef.current;
    if (!group) return;
    const layers = group.getLayers();
    layers.clear();

    const format = new GeoJSON({
      dataProjection: "EPSG:4326",
      featureProjection: "EPSG:3857",
    });

    if (showSurroundings && surroundings?.geojson?.features?.length) {
      const surrSource = new VectorSource({
        features: format.readFeatures(surroundings.geojson),
      });
      const surrLayer = new VectorLayer({
        source: surrSource,
        style: (feat) => {
          const kind = feat.get("kind");
          if (kind === "road") {
            return new Style({ stroke: new Stroke({ color: "#f59e0b", width: 2.2 }) });
          }
          if (kind === "green") {
            return new Style({
              stroke: new Stroke({ color: "#10b981", width: 1.2 }),
              fill: new Fill({ color: "rgba(16, 185, 129, 0.22)" }),
            });
          }
          if (kind === "building") {
            return new Style({
              stroke: new Stroke({ color: "#C49BFF", width: 1.2 }),
              fill: new Fill({ color: "rgba(139, 69, 247, 0.22)" }),
            });
          }
          if (kind === "survey_radius") {
            return new Style({
              stroke: new Stroke({ color: "#8B45F7", width: 1.5, lineDash: [5, 5] }),
              fill: new Fill({ color: "rgba(139, 69, 247, 0.04)" }),
            });
          }
          return new Style({
            image: new CircleStyle({
              radius: 5,
              fill: new Fill({ color: "#38bdf8" }),
              stroke: new Stroke({ color: "#ffffff", width: 1.5 }),
            }),
          });
        },
      });
      layers.push(surrLayer);
    }

    if (userLocation) {
      const userSource = new VectorSource({
        features: format.readFeatures({
          type: "FeatureCollection",
          features: [
            {
              type: "Feature",
              properties: { name: "Current Location" },
              geometry: { type: "Point", coordinates: [userLocation.lon, userLocation.lat] },
            },
          ],
        }),
      });
      layers.push(
        new VectorLayer({
          source: userSource,
          style: new Style({
            image: new CircleStyle({
              radius: 8,
              fill: new Fill({ color: "#8B45F7" }),
              stroke: new Stroke({ color: "#ffffff", width: 2.5 }),
            }),
          }),
        })
      );
    }

    if (!mapBundle?.layers) return;

    for (const spec of OVERLAY_SPECS) {
      const fc = mapBundle.layers[spec.bundleKey];
      const isVisible = visibility ? Boolean(visibility[spec.visKey]) : true;
      if (!fc || !isVisible || !Array.isArray(fc.features) || fc.features.length === 0) continue;

      const source = new VectorSource({
        features: format.readFeatures(fc),
      });
      const vLayer = new VectorLayer({
        source,
        style: new Style({
          stroke: new Stroke({
            color: spec.strokeColor,
            width: spec.strokeWidth,
            lineDash: spec.lineDash,
          }),
          fill: spec.fillColor ? new Fill({ color: spec.fillColor }) : undefined,
        }),
      });
      if (spec.selectable) {
        vLayer.set("cadastralSelectable", true);
      }
      layers.push(vLayer);
    }
  }, [mapBundle, visibility, userLocation, surroundings, showSurroundings]);

  useEffect(() => {
    const view = mapRef.current?.getView();
    if (!view || !userLocation) return;
    if (!mapBundle?.wgs84_bounds || flyToLocationKey > 0) {
      view.animate({
        center: fromLonLat([userLocation.lon, userLocation.lat]),
        zoom: DEFAULT_ZOOM,
        duration: flyToLocationKey > 0 ? 500 : 200,
      });
    }
  }, [userLocation?.lat, userLocation?.lon, flyToLocationKey, Boolean(mapBundle?.wgs84_bounds)]);

  // Fit bounds when a run is loaded
  useEffect(() => {
    const olMap = mapRef.current;
    if (!olMap || !mapBundle?.wgs84_bounds) return;
    const [[south, west], [north, east]] = mapBundle.wgs84_bounds as [
      [number, number],
      [number, number],
    ];
    try {
      const extent = transformExtent([west, south, east, north], "EPSG:4326", "EPSG:3857");
      olMap.getView().fit(extent, { padding: [28, 28, 28, 28], duration: 600, maxZoom: 20 });
    } catch {
      // ignore invalid bounds
    }
  }, [mapBundle?.wgs84_bounds]);

  const handleResetCurrentLocation = () => {
    if (onLocateMe) {
      onLocateMe();
      return;
    }
    const target = userLocation || getInitialFastLocation();
    const view = mapRef.current?.getView();
    if (!view) return;
    view.animate({
      center: fromLonLat([target.lon, target.lat]),
      zoom: DEFAULT_ZOOM,
      duration: 500,
    });
  };

  return (
    <div className="relative w-full rounded-2xl overflow-hidden border border-[#E9E2D3]/18 shadow-xl bg-[#15241E]">
      <div id="map" ref={containerRef} style={{ height: "500px" }} className="w-full" />

      <div className="absolute top-3 right-3 z-10 flex flex-col items-end gap-1.5 max-w-[calc(100%-4rem)]">
        <div className="flex flex-wrap items-center justify-end gap-1.5 rounded-xl bg-[#182922]/90 backdrop-blur-md px-3 py-1.5 text-xs border border-[#E9E2D3]/20 shadow-lg">
          <span className="text-[#C9C1B1] text-[11px] mr-1">OpenLayers:</span>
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
            onClick={handleResetCurrentLocation}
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
