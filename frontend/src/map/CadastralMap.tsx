import React, { useEffect, useMemo, useRef, useState } from "react";
import L from "leaflet";
import "@geoman-io/leaflet-geoman-free";
import { AlertTriangle, X } from "lucide-react";
import { api, getToken } from "../services/api";
import { BOUNDARY_STATE_META, BoundaryState } from "../types";
import { GeoPointLocation, SurroundingsBundle, getInitialFastLocation } from "../utils/locationSurroundings";

export interface LayerVisibility {
  orthophoto: boolean;
  parcelsFinal: boolean;
  legacyCadastral: boolean;
  autoAdjusted: boolean;
  boundaries: boolean;
  inferredOnly: boolean;
  confidenceHeatmap: boolean;
  encroachments: boolean;
  landFeatures: boolean;
}

interface Props {
  mapBundle: any;
  orthophotoOpacity: number;
  visibility: LayerVisibility;
  selectedParcelCode: string | null;
  mergeSelection: string[];
  promptMode: boolean;
  splitMode: boolean;
  promptFeature?: any | null;
  userLocation?: GeoPointLocation | null;
  surroundings?: SurroundingsBundle | null;
  showSurroundings?: boolean;
  flyToLocationKey?: number;
  onSelectParcel: (parcelProps: any) => void;
  onToggleMergeParcel: (parcelCode: string) => void;
  onGeometryEdited: (parcelCode: string, geojsonGeom: any) => void;
  onPromptClick: (lat: number, lon: number) => void;
  onSplitLineDrawn: (lineGeoJson: any) => void;
}

type BasemapId =
  | "mt-hybrid"
  | "mt-satellite"
  | "mt-streets-v2"
  | "ofm-liberty"
  | "ofm-json"
  | "esri"
  | "osm"
  | "local";

interface BasemapOption {
  id: BasemapId;
  label: string;
  description: string;
  kind: "maptiler" | "maplibre-gl" | "tile" | "local";
  url?: string;
  options?: L.TileLayerOptions;
  glStyle?: string | "backup-json";
}

const API_BASE = import.meta.env.VITE_API_BASE_URL || "/api";
const OPENFREEMAP_LIBERTY_URL = "https://tiles.openfreemap.org/styles/liberty";
const MAPTILER_ATTRIBUTION =
  '&copy; <a href="https://www.maptiler.com/copyright/" target="_blank" rel="noopener noreferrer">MapTiler</a> &copy; <a href="https://www.openstreetmap.org/copyright" target="_blank" rel="noopener noreferrer">OpenStreetMap contributors</a>';

function createLocalGridLayer(): L.GridLayer {
  const LocalGrid = L.GridLayer.extend({
    createTile(coords: L.Coords) {
      const tile = document.createElement("canvas");
      const size = this.getTileSize();
      tile.width = size.x;
      tile.height = size.y;
      const ctx = tile.getContext("2d");
      if (ctx) {
        ctx.fillStyle = "#14221C";
        ctx.fillRect(0, 0, size.x, size.y);

        ctx.strokeStyle = "rgba(233, 226, 211, 0.08)";
        ctx.lineWidth = 1;
        for (let step = 64; step < size.x; step += 64) {
          ctx.beginPath();
          ctx.moveTo(step, 0);
          ctx.lineTo(step, size.y);
          ctx.moveTo(0, step);
          ctx.lineTo(size.x, step);
          ctx.stroke();
        }

        ctx.strokeStyle = "rgba(139, 69, 247, 0.22)";
        ctx.strokeRect(0.5, 0.5, size.x - 1, size.y - 1);

        ctx.fillStyle = "rgba(201, 193, 177, 0.35)";
        ctx.font = "10px monospace";
        ctx.fillText(`LOCAL GRID z${coords.z} (${coords.x}, ${coords.y})`, 8, 16);
      }
      return tile;
    },
  });
  return new (LocalGrid as any)({ maxZoom: 22, minZoom: 1 });
}

function buildBasemapOptions(maptilerAvailable: boolean, token: string | null): BasemapOption[] {
  const tokenQuery = token ? `?token=${encodeURIComponent(token)}` : "";
  const maptilerOptions: L.TileLayerOptions = {
    tileSize: 512,
    zoomOffset: -1,
    minZoom: 1,
    maxZoom: 22,
    attribution: MAPTILER_ATTRIBUTION,
  };

  const options: BasemapOption[] = [];
  if (maptilerAvailable) {
    options.push(
      {
        id: "mt-hybrid",
        label: "MT Hybrid",
        description: "MapTiler Satellite Imagery + Street & Place Labels (via secure backend proxy)",
        kind: "maptiler",
        url: `${API_BASE}/basemaps/maptiler/hybrid/{z}/{x}/{y}${tokenQuery}`,
        options: maptilerOptions,
      },
      {
        id: "mt-satellite",
        label: "MT Satellite",
        description: "MapTiler Satellite Imagery (via secure backend proxy)",
        kind: "maptiler",
        url: `${API_BASE}/basemaps/maptiler/satellite/{z}/{x}/{y}${tokenQuery}`,
        options: maptilerOptions,
      },
      {
        id: "mt-streets-v2",
        label: "MT Streets",
        description: "MapTiler Urban Streets Vector-Raster (via secure backend proxy)",
        kind: "maptiler",
        url: `${API_BASE}/basemaps/maptiler/streets-v2/{z}/{x}/{y}${tokenQuery}`,
        options: maptilerOptions,
      }
    );
  }

  options.push(
    {
      id: "ofm-liberty",
      label: "OFM Liberty",
      description: "OpenFreeMap Vector Tiles (MapLibre GL inside Leaflet)",
      kind: "maplibre-gl",
      glStyle: OPENFREEMAP_LIBERTY_URL,
    },
    {
      id: "ofm-json",
      label: "OFM Style JSON",
      description: "OpenFreeMap Backup Planet + 3D Style JSON (MapLibre GL inside Leaflet)",
      kind: "maplibre-gl",
      glStyle: "backup-json",
    },
    {
      id: "esri",
      label: "ESRI",
      description: "Fast Direct Satellite: Esri World Imagery",
      kind: "tile",
      url: "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
      options: { maxZoom: 22, maxNativeZoom: 18, keepBuffer: 2, updateWhenZooming: false, detectRetina: false, attribution: "Esri World Imagery" },
    },
    {
      id: "osm",
      label: "OSM",
      description: "Fast Streets & Surroundings: OpenStreetMap",
      kind: "tile",
      url: "https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png",
      options: { maxZoom: 22, maxNativeZoom: 19, keepBuffer: 2, updateWhenZooming: false, detectRetina: false, attribution: "OpenStreetMap" },
    },
    {
      id: "local",
      label: "LOCAL",
      description: "Offline Local Cadastral Coordinate Grid (no external map APIs)",
      kind: "local",
    }
  );
  return options;
}

function computeSphericalAreaSqm(latlngs: L.LatLng[]): number {
  if (latlngs.length < 3) return 0;
  const R = 6378137;
  let area = 0;
  for (let i = 0; i < latlngs.length; i++) {
    const p1 = latlngs[i];
    const p2 = latlngs[(i + 1) % latlngs.length];
    const lon1 = (p1.lng * Math.PI) / 180;
    const lat1 = (p1.lat * Math.PI) / 180;
    const lon2 = (p2.lng * Math.PI) / 180;
    const lat2 = (p2.lat * Math.PI) / 180;
    area += (lon2 - lon1) * (2 + Math.sin(lat1) + Math.sin(lat2));
  }
  return Math.abs((area * R * R) / 2);
}

function formatApproxGsd(latDeg: number, zoom: number): string {
  const mPerPx = (156543.03392 * Math.cos((latDeg * Math.PI) / 180)) / Math.pow(2, zoom);
  return mPerPx < 1 ? `${(mPerPx * 100).toFixed(1)} cm/px` : `${mPerPx.toFixed(2)} m/px`;
}

function confidenceColor(score: number): string {
  if (score >= 0.78) return "#16a34a";
  if (score >= 0.55) return "#eab308";
  return "#dc2626";
}

export const CadastralMap: React.FC<Props> = ({
  mapBundle,
  orthophotoOpacity,
  visibility,
  selectedParcelCode,
  mergeSelection,
  promptMode,
  splitMode,
  promptFeature,
  userLocation,
  surroundings,
  showSurroundings = true,
  flyToLocationKey = 0,
  onSelectParcel,
  onToggleMergeParcel,
  onGeometryEdited,
  onPromptClick,
  onSplitLineDrawn,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const mapRef = useRef<L.Map | null>(null);
  const layersRef = useRef<Record<string, L.Layer>>({});
  const orthoRef = useRef<L.ImageOverlay | null>(null);
  const promptLayerRef = useRef<L.Layer | null>(null);
  const surroundingsLayerRef = useRef<L.LayerGroup | null>(null);
  const baseLayerRef = useRef<L.Layer | null>(null);
  const lastFittedKeyRef = useRef<string | null>(null);
  const coordsTextRef = useRef<HTMLSpanElement | null>(null);
  const sourceCrsRef = useRef<string | undefined>(undefined);
  sourceCrsRef.current = mapBundle?.source_crs;
  const userLocationRef = useRef<GeoPointLocation | null | undefined>(userLocation);
  userLocationRef.current = userLocation;

  const callbacksRef = useRef({
    onSelectParcel,
    onToggleMergeParcel,
    onGeometryEdited,
  });
  callbacksRef.current = {
    onSelectParcel,
    onToggleMergeParcel,
    onGeometryEdited,
  };

  const selectionRef = useRef({ selectedParcelCode, mergeSelection });
  selectionRef.current = { selectedParcelCode, mergeSelection };

  const opacityRef = useRef(orthophotoOpacity);
  opacityRef.current = orthophotoOpacity;

  const styleParcelFeature = (feat: any) => {
    const state = (feat?.properties?.boundary_state || "ai_detected") as BoundaryState;
    const meta = BOUNDARY_STATE_META[state] || BOUNDARY_STATE_META.ai_detected;
    const pcode = feat?.properties?.parcel_code;
    const { selectedParcelCode: selCode, mergeSelection: mergeList } = selectionRef.current;
    const isSelected = pcode === selCode || mergeList.includes(pcode);
    return {
      color: isSelected ? "#facc15" : meta.color,
      weight: isSelected ? 3.5 : 2.2,
      dashArray: meta.dashed ? "6, 6" : undefined,
      fillColor: meta.color,
      fillOpacity: isSelected ? 0.35 : 0.18,
    };
  };

  const [maptilerAvailable, setMaptilerAvailable] = useState(false);
  // Start immediately on fast direct raster tiles (OSM) so opening MapWorkspace never waits on 1.8MB MapLibre or proxy cold-starts
  const [basemap, setBasemap] = useState<BasemapId>(
    typeof navigator !== "undefined" && !navigator.onLine ? "local" : "osm"
  );
  const [basemapNotice, setBasemapNotice] = useState<string | null>(null);
  const [measureReadout, setMeasureReadout] = useState<string | null>(null);
  const measureLayerRef = useRef<L.Layer | null>(null);

  const token = getToken();
  const availableBasemaps = useMemo(
    () => buildBasemapOptions(maptilerAvailable, token),
    [maptilerAvailable, token]
  );

  // Query backend basemap capability silently (keeps MT Hybrid/Satellite buttons available on click without slowing startup)
  useEffect(() => {
    let cancelled = false;
    api
      .getBasemapConfig()
      .then((cfg) => {
        if (cancelled) return;
        setMaptilerAvailable(Boolean(cfg?.maptiler_available));
      })
      .catch(() => {
        if (cancelled) return;
        setMaptilerAvailable(false);
      });
    return () => {
      cancelled = true;
    };
  }, []);

  // Initialize Leaflet map + Geoman once using current/cached location (never Berlin)
  useEffect(() => {
    if (!containerRef.current || mapRef.current) return;
    const initialLoc = userLocation || getInitialFastLocation();
    const map = L.map(containerRef.current, {
      center: [initialLoc.lat, initialLoc.lon],
      zoom: initialLoc.accuracy_m && initialLoc.accuracy_m <= 50 ? 18 : 16,
      minZoom: 1,
      maxZoom: 22,
      zoomSnap: 0.25,
      zoomDelta: 0.5,
      wheelPxPerZoomLevel: 90,
      preferCanvas: true,
    });

    L.control.scale({ metric: true, imperial: false, maxWidth: 160, position: "bottomright" }).addTo(map);

    map.pm.addControls({
      position: "topleft",
      drawMarker: false,
      drawCircleMarker: false,
      drawCircle: false,
      drawText: false,
      drawRectangle: false,
      drawPolyline: true,
      drawPolygon: true,
      editMode: true,
      dragMode: false,
      cutPolygon: false,
      removalMode: false,
      rotateMode: false,
    });

    let coordRaf = 0;
    let pendingLatLng: L.LatLng | null = null;
    const flushCoords = () => {
      coordRaf = 0;
      if (!pendingLatLng || !coordsTextRef.current) return;
      const z = map.getZoom();
      const gsd = formatApproxGsd(pendingLatLng.lat, z);
      const locAcc = userLocationRef.current?.accuracy_m;
      const accSuffix = locAcc && locAcc > 0 ? ` • GPS ±${locAcc}m` : "";
      const crsSuffix = sourceCrsRef.current ? ` • ${sourceCrsRef.current}` : "";
      coordsTextRef.current.textContent = `Lat: ${pendingLatLng.lat.toFixed(7)} | Lon: ${pendingLatLng.lng.toFixed(7)} (WGS84) • z${z.toFixed(1)} (~${gsd})${accSuffix}${crsSuffix}`;
    };
    map.on("mousemove", (e: L.LeafletMouseEvent) => {
      pendingLatLng = e.latlng;
      if (!coordRaf) {
        coordRaf = requestAnimationFrame(flushCoords);
      }
    });
    map.on("zoomend", () => {
      if (pendingLatLng && !coordRaf) {
        coordRaf = requestAnimationFrame(flushCoords);
      }
    });

    mapRef.current = map;
    return () => {
      if (coordRaf) cancelAnimationFrame(coordRaf);
      map.remove();
      mapRef.current = null;
    };
  }, []);

  // Basemap switcher supporting fast OSM/ESRI, MapTiler proxy, lazy-loaded MapLibre GL, and Local Grid
  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;
    let cancelled = false;

    if (baseLayerRef.current) {
      map.removeLayer(baseLayerRef.current);
      baseLayerRef.current = null;
    }

    const cfg = availableBasemaps.find((b) => b.id === basemap) || availableBasemaps[0];
    if (!cfg) return;

    const attachLayer = (layer: L.Layer) => {
      if (cancelled || !mapRef.current) return;
      if ("bringToBack" in layer && typeof (layer as any).bringToBack === "function") {
        (layer as any).bringToBack();
      }
      baseLayerRef.current = layer;
    };

    if (cfg.kind === "maplibre-gl" && cfg.glStyle) {
      Promise.all([
        import("./maplibreSetup"),
        import("@maplibre/maplibre-gl-leaflet"),
        cfg.glStyle === "backup-json"
          ? import("./openfreemapLibertyStyle.json").then((m) => m.default)
          : Promise.resolve(cfg.glStyle),
      ])
        .then(([, glLeafletMod, resolvedStyle]) => {
          if (cancelled || !mapRef.current) return;
          const glLayer = glLeafletMod.maplibreGL({ style: resolvedStyle as any });
          glLayer.addTo(map);
          try {
            const glMap = glLayer.getMaplibreMap();
            glMap?.on("error", (ev: any) => {
              const msg = ev?.error?.message;
              if (msg && /Failed to fetch|NetworkError|404|403|50/i.test(msg)) {
                setBasemapNotice(`OpenFreeMap GL error (${msg}); switched to fast fallback basemap.`);
                setBasemap(typeof navigator !== "undefined" && !navigator.onLine ? "local" : "osm");
              }
            });
          } catch {
            // ignore if GL context unavailable in headless env
          }
          attachLayer(glLayer);
        })
        .catch(() => {
          if (!cancelled) {
            setBasemapNotice("WebGL vector basemap unavailable; switched to fast OpenStreetMap tiles.");
            setBasemap("osm");
          }
        });
    } else if (cfg.kind === "local" || !cfg.url) {
      attachLayer(createLocalGridLayer().addTo(map));
    } else {
      let errorCount = 0;
      let switched = false;
      const tileLayer = L.tileLayer(cfg.url, cfg.options);
      tileLayer.on("tileerror", () => {
        errorCount += 1;
        if (switched || errorCount < 2) return;
        switched = true;
        if (cfg.kind === "maptiler") {
          const nextFallback: BasemapId =
            typeof navigator !== "undefined" && !navigator.onLine ? "local" : "osm";
          setBasemapNotice(
            "MapTiler tiles failed to load (missing/invalid API key or network error). Switched to fast OpenStreetMap."
          );
          setBasemap(nextFallback);
        } else if (cfg.id !== "local" && typeof navigator !== "undefined" && !navigator.onLine) {
          setBasemapNotice("Offline mode detected; switched to Local Cadastral Coordinate Grid.");
          setBasemap("local");
        }
      });
      attachLayer(tileLayer.addTo(map));
    }

    return () => {
      cancelled = true;
    };
  }, [basemap, availableBasemaps]);

  // Prompt click & split line handlers
  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;

    const handleClick = (e: L.LeafletMouseEvent) => {
      if (promptMode) {
        onPromptClick(e.latlng.lat, e.latlng.lng);
      }
    };
    const handleCreate = (e: any) => {
      if (e.shape === "Line" && splitMode) {
        const gj = e.layer.toGeoJSON();
        map.removeLayer(e.layer);
        onSplitLineDrawn(gj.geometry);
        return;
      }
      if (measureLayerRef.current && map.hasLayer(measureLayerRef.current)) {
        map.removeLayer(measureLayerRef.current);
      }
      measureLayerRef.current = e.layer;
      if (e.shape === "Line" && typeof e.layer.getLatLngs === "function") {
        const pts: L.LatLng[] = e.layer.getLatLngs().flat(Infinity);
        let dist = 0;
        for (let i = 1; i < pts.length; i++) {
          dist += map.distance(pts[i - 1], pts[i]);
        }
        setMeasureReadout(`Measured Line: ${dist.toFixed(2)} m (${pts.length} vertices)`);
      } else if (e.shape === "Polygon" && typeof e.layer.getLatLngs === "function") {
        const raw = e.layer.getLatLngs();
        const ring: L.LatLng[] = Array.isArray(raw[0]) ? raw[0] : raw;
        let perim = 0;
        for (let i = 0; i < ring.length; i++) {
          perim += map.distance(ring[i], ring[(i + 1) % ring.length]);
        }
        const area = computeSphericalAreaSqm(ring);
        setMeasureReadout(`Measured Polygon: ${area.toFixed(2)} m² • Perimeter: ${perim.toFixed(2)} m`);
      }
    };

    map.on("click", handleClick);
    map.on("pm:create", handleCreate);
    return () => {
      map.off("click", handleClick);
      map.off("pm:create", handleCreate);
    };
  }, [promptMode, splitMode, onPromptClick, onSplitLineDrawn]);

  // Center map smoothly on user's current location when no drone run bounds override it (or when requested explicitly)
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !userLocation) return;
    if (!mapBundle?.wgs84_bounds || flyToLocationKey > 0) {
      const targetZoom = userLocation.accuracy_m && userLocation.accuracy_m <= 50 ? 18 : 17;
      map.setView([userLocation.lat, userLocation.lon], targetZoom, { animate: flyToLocationKey > 0 });
    }
  }, [userLocation?.lat, userLocation?.lon, flyToLocationKey, Boolean(mapBundle?.wgs84_bounds)]);

  // Render Current Location pin + Local Surroundings (buildings, streets, parks, landmarks)
  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;

    if (surroundingsLayerRef.current && map.hasLayer(surroundingsLayerRef.current)) {
      map.removeLayer(surroundingsLayerRef.current);
      surroundingsLayerRef.current = null;
    }

    if (!showSurroundings && !userLocation) return;

    const grp = L.layerGroup();

    if (showSurroundings && surroundings?.geojson?.features?.length) {
      L.geoJSON(surroundings.geojson as any, {
        pmIgnore: true,
        style: (feat: any) => {
          const kind = feat?.properties?.kind;
          if (kind === "survey_radius") {
            return {
              color: "#8B45F7",
              weight: 1.5,
              dashArray: "5, 5",
              fillColor: "#8B45F7",
              fillOpacity: 0.04,
            };
          }
          if (kind === "building") {
            return {
              color: "#C49BFF",
              weight: 1.2,
              fillColor: "#8B45F7",
              fillOpacity: 0.22,
            };
          }
          if (kind === "road") {
            return {
              color: "#f59e0b",
              weight: 2.2,
              opacity: 0.8,
            };
          }
          if (kind === "green") {
            return {
              color: "#10b981",
              weight: 1.2,
              fillColor: "#10b981",
              fillOpacity: 0.22,
            };
          }
          return { color: "#38bdf8", weight: 1.5, fillOpacity: 0.2 };
        },
        pointToLayer: (_feat: any, latlng: L.LatLng) => {
          return L.circleMarker(latlng, {
            radius: 5,
            color: "#0ea5e9",
            weight: 1.5,
            fillColor: "#38bdf8",
            fillOpacity: 0.85,
            pmIgnore: true,
          } as any);
        },
        onEachFeature: (feat: any, lyr: L.Layer) => {
          const name = feat?.properties?.name;
          if (name) {
            lyr.bindTooltip(String(name), { sticky: true });
          }
        },
      } as any).addTo(grp);
    }

    if (userLocation) {
      if (userLocation.accuracy_m && userLocation.accuracy_m > 0) {
        L.circle([userLocation.lat, userLocation.lon], {
          radius: userLocation.accuracy_m,
          color: "#a855f7",
          weight: 1.2,
          dashArray: "4, 4",
          fillColor: "#a855f7",
          fillOpacity: 0.08,
          pmIgnore: true,
        } as any).addTo(grp);
      }
      L.circleMarker([userLocation.lat, userLocation.lon], {
        radius: 7,
        color: "#ffffff",
        weight: 2.5,
        fillColor: "#8B45F7",
        fillOpacity: 0.98,
        pmIgnore: true,
      } as any)
        .bindTooltip(
          `Current Location${userLocation.label ? `: ${userLocation.label}` : ""} (${userLocation.lat.toFixed(
            7
          )}, ${userLocation.lon.toFixed(7)})${userLocation.accuracy_m ? ` • ±${userLocation.accuracy_m}m` : ""}`,
          { sticky: true }
        )
        .addTo(grp);
    }

    grp.addTo(map);
    surroundingsLayerRef.current = grp;
  }, [userLocation, surroundings, showSurroundings]);

  // Render Orthophoto overlay + Vector Layers
  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;

    Object.values(layersRef.current).forEach((lyr) => {
      if (map.hasLayer(lyr)) map.removeLayer(lyr);
    });
    layersRef.current = {};

    if (orthoRef.current && map.hasLayer(orthoRef.current)) {
      map.removeLayer(orthoRef.current);
      orthoRef.current = null;
    }

    if (!mapBundle) {
      lastFittedKeyRef.current = null;
      return;
    }

    const bounds = mapBundle.wgs84_bounds as [[number, number], [number, number]] | null;
    if (visibility.orthophoto && bounds && mapBundle.orthophoto_preview_url) {
      const jwt = getToken();
      const url = `${API_BASE}${mapBundle.orthophoto_preview_url.replace(/^\/api/, "")}${
        jwt ? `?token=${encodeURIComponent(jwt)}` : ""
      }`;
      orthoRef.current = L.imageOverlay(url, bounds, {
        opacity: opacityRef.current,
        interactive: false,
        pmIgnore: true,
      } as any).addTo(map);
    }

    const gjLayers = mapBundle.layers || {};

    // 1. Legacy Existing Cadastral (Grey, non-editable overlay)
    if (visibility.legacyCadastral && gjLayers.parcels_existing_cadastral) {
      const opts: L.GeoJSONOptions & { pmIgnore?: boolean } = {
        pmIgnore: true,
        style: { color: "#6b7280", weight: 2, fillOpacity: 0.08 },
        onEachFeature: (feat, lyr) => {
          lyr.bindTooltip(`Legacy: ${feat.properties?.parcel_code}`, { sticky: true });
        },
      };
      layersRef.current.legacy = L.geoJSON(gjLayers.parcels_existing_cadastral, opts).addTo(map);
    }

    // 2. Auto-Adjusted (Orange, non-editable overlay)
    if (visibility.autoAdjusted && gjLayers.parcels_auto_adjusted) {
      const opts: L.GeoJSONOptions & { pmIgnore?: boolean } = {
        pmIgnore: true,
        style: { color: "#f97316", weight: 2, fillOpacity: 0.1 },
        onEachFeature: (feat, lyr) => {
          lyr.bindTooltip(
            `Adjusted: ${feat.properties?.parcel_code} (shift ${feat.properties?.displacement_m ?? "?"} m)`,
            { sticky: true }
          );
        },
      };
      layersRef.current.adjusted = L.geoJSON(gjLayers.parcels_auto_adjusted, opts).addTo(map);
    }

    // 3. Land Features (buildings, roads, trees — non-editable overlay)
    if (visibility.landFeatures && gjLayers.land_features) {
      const opts: L.GeoJSONOptions & { pmIgnore?: boolean } = {
        pmIgnore: true,
        style: (feat) => {
          const cls = feat?.properties?.land_class;
          const color =
            cls === "building"
              ? "#8B45F7"
              : cls === "tree_canopy"
              ? "#4E9F6E"
              : cls === "road"
              ? "#B8AF9C"
              : "#E9E2D3";
          return { color, weight: 1, fillOpacity: 0.18 };
        },
        onEachFeature: (feat, lyr) => {
          lyr.bindTooltip(`${feat.properties?.land_class} (${Math.round((feat.properties?.rf_confidence || 0) * 100)}%)`);
        },
      };
      layersRef.current.features = L.geoJSON(gjLayers.land_features, opts).addTo(map);
    }

    // 4. Parcels Final (Editable HITL layer with 5 Boundary States)
    if (visibility.parcelsFinal && gjLayers.parcels_final) {
      const pLayer = L.geoJSON(gjLayers.parcels_final, {
        style: (feat) => styleParcelFeature(feat),
        onEachFeature: (feat, lyr) => {
          const props = feat.properties || {};
          const areaStr = typeof props.area_sqm === "number" ? props.area_sqm.toFixed(2) : props.area_sqm;
          const perimStr = typeof props.perimeter_m === "number" ? `${props.perimeter_m.toFixed(2)} m` : "";
          lyr.bindTooltip(
            `${props.parcel_code} | ${props.boundary_state} | ${areaStr} m²${perimStr ? ` • ${perimStr}` : ""}`,
            { sticky: true }
          );
          lyr.on("click", (ev) => {
            L.DomEvent.stopPropagation(ev);
            if (ev.originalEvent.shiftKey) {
              callbacksRef.current.onToggleMergeParcel(props.parcel_code);
            } else {
              callbacksRef.current.onSelectParcel(props);
            }
          });
          lyr.on("pm:edit", (ev: any) => {
            const editedGj = ev.target.toGeoJSON();
            callbacksRef.current.onGeometryEdited(props.parcel_code, editedGj.geometry);
          });
        },
      }).addTo(map);
      layersRef.current.parcelsFinal = pLayer;
    }

    // 5. Scored Boundaries & Inferred Occluded Dashed Overlays
    if (visibility.boundaries && gjLayers.boundaries) {
      const filtered = {
        ...gjLayers.boundaries,
        features: (gjLayers.boundaries.features || []).filter((f: any) =>
          visibility.inferredOnly ? f.properties?.boundary_state === "inferred_occluded" : true
        ),
      };
      const opts: L.GeoJSONOptions & { pmIgnore?: boolean } = {
        pmIgnore: true,
        style: (feat) => {
          const props = feat?.properties || {};
          const isOcc = props.boundary_state === "inferred_occluded" || props.is_occluded;
          const color = visibility.confidenceHeatmap
            ? confidenceColor(Number(props.confidence_score ?? 0.5))
            : isOcc
            ? "#dc2626"
            : "#8B45F7";
          return {
            color,
            weight: isOcc ? 3 : 2,
            dashArray: isOcc ? "7, 5" : undefined,
          };
        },
        onEachFeature: (feat, lyr) => {
          const p = feat.properties || {};
          lyr.bindPopup(
            `<div style="font-size:12px"><b>${p.boundary_code}</b> (${p.parcel_code})<br/>` +
              `State: <b>${p.boundary_state}</b><br/>` +
              `Confidence: <b>${p.confidence_score}</b> (${p.confidence_status})<br/>` +
              `${p.is_occluded ? `<span style="color:#dc2626">Occlusion: ${p.occlusion_reason}</span>` : "Observed feature"}</div>`
          );
        },
      };
      layersRef.current.boundaries = L.geoJSON(filtered, opts).addTo(map);
    }

    // 6. Encroachment Alerts
    if (visibility.encroachments && gjLayers.encroachments) {
      const opts: L.GeoJSONOptions & { pmIgnore?: boolean } = {
        pmIgnore: true,
        style: { color: "#e11d48", weight: 2.5, fillColor: "#e11d48", fillOpacity: 0.45, dashArray: "4, 4" },
        onEachFeature: (feat, lyr) => {
          const p = feat.properties || {};
          lyr.bindPopup(
            `<div style="font-size:12px"><b style="color:#e11d48">ENCROACHMENT ALERT (${p.mismatch_code})</b><br/>` +
              `Overlap Area: <b>${p.encroachment_area_sqm} sq. m</b><br/>` +
              `Legacy Parcel: ${p.legacy_parcel_code}<br/>${p.suggested_action || ""}</div>`
          );
        },
      };
      layersRef.current.encroachments = L.geoJSON(gjLayers.encroachments, opts).addTo(map);
    }

    const fitKey = bounds ? `${mapBundle?.run_id ?? ""}:${JSON.stringify(bounds)}` : null;
    if (bounds && fitKey !== lastFittedKeyRef.current) {
      lastFittedKeyRef.current = fitKey;
      try {
        map.fitBounds(bounds, { padding: [18, 18] });
      } catch {
        // ignore invalid bounds
      }
    }
  }, [mapBundle, visibility]);

  // Update parcel selection / merge highlight styling in-place without resetting viewport
  useEffect(() => {
    const pLayer = layersRef.current.parcelsFinal as L.GeoJSON | undefined;
    if (pLayer && typeof pLayer.setStyle === "function") {
      pLayer.setStyle((feat) => styleParcelFeature(feat));
    }
  }, [selectedParcelCode, mergeSelection]);

  // Render interactive AI Click-Prompt result polygon on map when present
  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;
    if (promptLayerRef.current && map.hasLayer(promptLayerRef.current)) {
      map.removeLayer(promptLayerRef.current);
      promptLayerRef.current = null;
    }
    if (promptFeature) {
      const opts: L.GeoJSONOptions & { pmIgnore?: boolean } = {
        pmIgnore: true,
        style: {
          color: "#a855f7",
          weight: 3,
          dashArray: "5, 4",
          fillColor: "#a855f7",
          fillOpacity: 0.32,
        },
        onEachFeature: (feat, lyr) => {
          const area = feat?.properties?.area_sqm ?? "?";
          lyr.bindTooltip(`AI Prompt Segment: ${area} m²`, { sticky: true });
        },
      };
      promptLayerRef.current = L.geoJSON(promptFeature, opts).addTo(map);
    }
  }, [promptFeature]);

  // Update orthophoto opacity smoothly without rebuilding layers
  useEffect(() => {
    if (orthoRef.current) {
      orthoRef.current.setOpacity(orthophotoOpacity);
    }
  }, [orthophotoOpacity]);

  return (
    <div className="relative h-full w-full rounded-2xl overflow-hidden border border-[#E9E2D3]/18 shadow-xl">
      <div ref={containerRef} className="h-full w-full min-h-[540px]" />

      {/* Top-right basemap & mode HUD */}
      <div className="absolute top-3 right-3 z-[1000] flex flex-col items-end gap-1.5 max-w-[calc(100%-4rem)]">
        <div className="flex flex-wrap items-center justify-end gap-1.5 rounded-xl bg-[#182922]/90 backdrop-blur-md px-3 py-1.5 text-xs border border-[#E9E2D3]/20 shadow-lg">
          <span className="text-[#C9C1B1] text-[11px] mr-1">Basemap:</span>
          {availableBasemaps.map((b) => (
            <button
              key={b.id}
              type="button"
              title={b.description}
              onClick={() => setBasemap(b.id)}
              className={`px-2.5 py-0.5 rounded-md font-medium transition ${
                basemap === b.id
                  ? "bg-[#8B45F7] text-[#FAF7F1] shadow-sm"
                  : "bg-[#263F36] text-[#E9E2D3] hover:bg-[#314F44]"
              }`}
            >
              {b.label}
            </button>
          ))}
        </div>

        {basemapNotice && (
          <div className="flex items-center gap-2 rounded-lg bg-amber-950/90 border border-amber-500/45 px-2.5 py-1.5 text-[11px] text-amber-200 shadow-lg backdrop-blur-md">
            <AlertTriangle className="h-3.5 w-3.5 text-amber-300 shrink-0" />
            <span>{basemapNotice}</span>
            <button
              type="button"
              onClick={() => setBasemapNotice(null)}
              className="text-amber-300 hover:text-white"
              aria-label="Dismiss basemap notice"
            >
              <X className="h-3 w-3" />
            </button>
          </div>
        )}
      </div>

      {/* Bottom-left coordinate & measurement readout */}
      <div className="absolute bottom-3 left-3 z-[1000] flex flex-col gap-1.5 max-w-[calc(100%-8rem)]">
        {measureReadout && (
          <div className="inline-flex items-center gap-2 rounded-lg bg-[#2d1e4a]/95 border border-[#C49BFF]/60 px-2.5 py-1 text-[11px] font-mono text-[#FAF7F1] shadow-lg backdrop-blur-md">
            <span>{measureReadout}</span>
            <button
              type="button"
              onClick={() => {
                if (measureLayerRef.current && mapRef.current?.hasLayer(measureLayerRef.current)) {
                  mapRef.current.removeLayer(measureLayerRef.current);
                  measureLayerRef.current = null;
                }
                setMeasureReadout(null);
              }}
              className="text-[#C49BFF] hover:text-white"
              aria-label="Clear measurement"
            >
              <X className="h-3 w-3" />
            </button>
          </div>
        )}
        <div className="rounded-lg bg-[#182922]/92 backdrop-blur-md px-3 py-1.5 text-[11px] font-mono text-[#E9E2D3] border border-[#E9E2D3]/20 shadow">
          <span ref={coordsTextRef}>
            Move cursor for 7-decimal (cm) coordinates{mapBundle?.source_crs ? ` • CRS: ${mapBundle.source_crs}` : ""}
          </span>
        </div>
      </div>
    </div>
  );
};
