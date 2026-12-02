import { setWorkerUrl } from "maplibre-gl";
import workerUrl from "maplibre-gl/dist/maplibre-gl-worker.mjs?worker&url";
import "maplibre-gl/dist/maplibre-gl.css";

// Vite worker setup for MapLibre GL JS (shared by Leaflet GL layer and MapLibre 3D view)
setWorkerUrl(workerUrl);
