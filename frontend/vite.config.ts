import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

const backendTarget = process.env.APP_URL || process.env.BACKEND_URL || "http://localhost:8000";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/api": {
        target: backendTarget,
        changeOrigin: true,
      },
      "/health": {
        target: backendTarget,
        changeOrigin: true,
      },
    },
  },
  build: {
    chunkSizeWarningLimit: 1300,
    rollupOptions: {
      output: {
        manualChunks(id) {
          if (!id.includes("node_modules")) return;
          if (id.includes("maplibre-gl") && !id.includes("@maplibre/maplibre-gl-leaflet")) {
            return "vendor-maplibre";
          }
          if (
            id.includes("leaflet") ||
            id.includes("@geoman-io") ||
            id.includes("@maplibre/maplibre-gl-leaflet")
          ) {
            return "vendor-leaflet";
          }
          if (id.includes("/ol/") || id.includes("\\ol\\") || id.includes("ol-mapbox-style")) {
            return "vendor-openlayers";
          }
          if (id.includes("recharts") || id.includes("d3-")) {
            return "vendor-charts";
          }
          if (id.includes("lucide-react")) {
            return "vendor-icons";
          }
          if (id.includes("react-dom") || id.includes("/react/") || id.includes("\\react\\")) {
            return "vendor-react";
          }
        },
      },
    },
  },
});
