const API_BASE = import.meta.env.VITE_API_BASE_URL || "/api";

const TOKEN_KEY = "cadastral_ai_jwt";

interface ProjectContextMeta {
  id: number;
  name?: string;
  study_area?: string;
  location?: string;
  target_crs?: string;
  description?: string | null;
}

let activeProjectContext: ProjectContextMeta | null = null;

export function setActiveProjectContext(project: ProjectContextMeta | null): void {
  activeProjectContext = project
    ? {
        id: project.id,
        name: project.name,
        study_area: project.study_area,
        location: project.location,
        target_crs: project.target_crs,
        description: project.description,
      }
    : null;
}

function projectContextHeaders(projectId?: number): Record<string, string> {
  if (!projectId) return {};
  let meta = activeProjectContext && activeProjectContext.id === projectId ? activeProjectContext : null;
  if (!meta && typeof localStorage !== "undefined") {
    try {
      const cached = JSON.parse(localStorage.getItem("cadastral_ai_projects_cache") || "[]");
      if (Array.isArray(cached)) {
        meta = cached.find((p: any) => Number(p?.id) === projectId) || null;
      }
    } catch {
      // ignore corrupt cache
    }
  }
  if (!meta) return {};
  return {
    "X-Project-Context": encodeURIComponent(
      JSON.stringify({
        id: meta.id,
        name: meta.name,
        study_area: meta.study_area,
        location: meta.location,
        target_crs: meta.target_crs,
      })
    ),
  };
}

export function getToken(): string | null {
  return localStorage.getItem(TOKEN_KEY);
}

export function setToken(token: string | null): void {
  if (token) {
    localStorage.setItem(TOKEN_KEY, token);
  } else {
    localStorage.removeItem(TOKEN_KEY);
  }
}

export class HttpError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.name = "HttpError";
    this.status = status;
  }
}

const RETRYABLE_HTTP_STATUSES = new Set([429, 502, 503, 504]);

function extractApiErrorMessage(errBody: unknown, status: number): string {
  if (errBody && typeof errBody === "object") {
    const record = errBody as Record<string, any>;
    if (typeof record.detail === "string" && record.detail.trim()) {
      return record.detail.trim();
    }
    if (record.error && typeof record.error === "object" && typeof record.error.message === "string") {
      return record.error.message.trim();
    }
    if (typeof record.message === "string" && record.message.trim()) {
      return record.message.trim();
    }
    return JSON.stringify(record);
  }
  return `HTTP ${status}`;
}

async function apiFetch<T>(
  path: string,
  init: RequestInit = {},
  options: { retryTransient?: boolean; timeoutMs?: number } = {}
): Promise<T> {
  const { retryTransient = false, timeoutMs = 28000 } = options;
  const maxAttempts = retryTransient ? 3 : 1;

  for (let attempt = 1; attempt <= maxAttempts; attempt++) {
    const token = getToken();
    const headers = new Headers(init.headers || {});
    if (token) {
      headers.set("Authorization", `Bearer ${token}`);
    }
    if (!(init.body instanceof FormData) && !headers.has("Content-Type")) {
      headers.set("Content-Type", "application/json");
    }
    const url = path.startsWith("http") ? path : `${API_BASE}${path.startsWith("/") ? path : `/${path}`}`;

    let controller: AbortController | undefined;
    let timer: ReturnType<typeof setTimeout> | undefined;
    if (!init.signal && typeof AbortController !== "undefined") {
      controller = new AbortController();
      timer = setTimeout(() => controller?.abort(), timeoutMs);
    }

    try {
      const res = await fetch(url, { ...init, headers, signal: init.signal || controller?.signal });
      if (!res.ok) {
        let detail = `HTTP ${res.status}`;
        try {
          const errBody = await res.json();
          detail = extractApiErrorMessage(errBody, res.status);
        } catch {
          const rawText = (await res.text()).trim();
          if (rawText) detail = rawText;
        }
        if (attempt < maxAttempts && RETRYABLE_HTTP_STATUSES.has(res.status)) {
          const retryAfterSec = Number(res.headers.get("Retry-After"));
          const delayMs = Number.isFinite(retryAfterSec) && retryAfterSec > 0
            ? Math.min(retryAfterSec * 1000, 2500)
            : 550 * attempt;
          await new Promise((r) => setTimeout(r, delayMs));
          continue;
        }
        if (res.status === 401 && !path.startsWith("/auth/") && typeof window !== "undefined") {
          window.dispatchEvent(new CustomEvent("cadastral:auth-expired"));
        }
        const message =
          res.status === 503 && !detail.toLowerCase().includes("retry")
            ? `${detail} (HTTP 503 — please retry in a moment)`
            : detail || `Request failed (${res.status})`;
        throw new HttpError(res.status, message);
      }
      return (await res.json()) as Promise<T>;
    } catch (err: any) {
      const isRetryableNet = !(err instanceof HttpError) && attempt < maxAttempts;
      if (isRetryableNet) {
        await new Promise((r) => setTimeout(r, 550 * attempt));
        continue;
      }
      if (err?.name === "AbortError") {
        throw new Error("Request timed out waiting for server or external API. Please try again.");
      }
      throw err;
    } finally {
      if (timer) clearTimeout(timer);
    }
  }
  throw new Error("Request failed.");
}

export interface AuthResponse {
  access_token: string;
  token_type?: string;
  device_id?: string;
  device_token?: string | null;
  auto_login_enabled?: boolean;
  auth_backend?: string;
  firestore_synced?: boolean;
  user: any;
}

export interface DeviceContextPayload {
  device_id?: string;
  device_name?: string;
  platform?: string;
  browser?: string;
  remember_device?: boolean;
}

export const api = {
  authConfig: () =>
    apiFetch<{
      firebase_enabled: boolean;
      firebase_ready: boolean;
      auth_backend: string;
      device_session_expire_days: number;
      status_message: string;
    }>("/auth/config", {}, { retryTransient: true, timeoutMs: 12000 }),
  login: (email: string, password: string, device: DeviceContextPayload = {}) =>
    apiFetch<AuthResponse>(
      "/auth/login-json",
      {
        method: "POST",
        body: JSON.stringify({ email, password, ...device }),
      },
      { retryTransient: true, timeoutMs: 30000 }
    ),
  register: (email: string, full_name: string, password: string, device: DeviceContextPayload = {}) =>
    apiFetch<AuthResponse>(
      "/auth/register",
      {
        method: "POST",
        body: JSON.stringify({ email, full_name, password, ...device }),
      },
      { retryTransient: true, timeoutMs: 30000 }
    ),
  firebaseExchange: (id_token: string, device: DeviceContextPayload = {}) =>
    apiFetch<AuthResponse>(
      "/auth/firebase-exchange",
      {
        method: "POST",
        body: JSON.stringify({ id_token, ...device }),
      },
      { retryTransient: true, timeoutMs: 25000 }
    ),
  autoLogin: (payload: {
    device_id: string;
    device_token: string;
    device_name?: string;
    platform?: string;
    browser?: string;
  }) =>
    apiFetch<AuthResponse>(
      "/auth/auto-login",
      {
        method: "POST",
        body: JSON.stringify(payload),
      },
      { retryTransient: true, timeoutMs: 22000 }
    ),
  logout: (payload: DeviceContextPayload = {}) =>
    apiFetch<{ ok: boolean; device_id: string; event_type: string }>("/auth/logout", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  me: () => apiFetch<any>("/auth/me", {}, { retryTransient: true, timeoutMs: 18000 }),
  authHistory: (deviceId?: string, limit = 30) => {
    const qs = new URLSearchParams({ limit: String(limit) });
    if (deviceId) qs.set("device_id", deviceId);
    return apiFetch<any>(`/auth/history?${qs.toString()}`);
  },
  updateCurrentDeviceAutoLogin: (payload: {
    device_id: string;
    enabled: boolean;
    device_name?: string;
    platform?: string;
    browser?: string;
  }) =>
    apiFetch<{ device: any; device_token: string | null }>("/auth/devices/current", {
      method: "PATCH",
      body: JSON.stringify(payload),
    }),
  revokeDeviceSession: (deviceId: string) =>
    apiFetch<{ ok: boolean; device_id: string; event_type: string }>(
      `/auth/devices/${encodeURIComponent(deviceId)}/revoke`,
      { method: "POST" },
    ),
  systemHardware: () => apiFetch<any>("/system/hardware"),
  dashboardStats: () => apiFetch<any>("/dashboard/stats"),
  getIntegrationsStatus: () => apiFetch<any>("/integrations/status"),
  validateIntegrations: () =>
    apiFetch<any>("/integrations/validate", { method: "POST" }, { timeoutMs: 45000 }),
  getBasemapConfig: () => apiFetch<any>("/basemaps/config"),
  searchLocation: (q: string, limit = 5) =>
    apiFetch<{
      configured: boolean;
      source: string;
      results: Array<{
        name: string;
        label: string;
        formatted_address: string;
        primary_type: string;
        lat: number;
        lon: number;
      }>;
    }>(`/location/search?q=${encodeURIComponent(q)}&limit=${limit}`),
  getNearbyLocation: (lat: number, lon: number, radiusM = 450) =>
    apiFetch<{
      configured: boolean;
      source: string;
      area_label: string | null;
      count?: number;
      features: any[];
    }>(`/location/nearby?lat=${lat}&lon=${lon}&radius_m=${radiusM}`),
  getGoogleMapsJsConfig: () =>
    apiFetch<{
      enabled: boolean;
      libraries: string[];
      script_url: string | null;
      message?: string | null;
    }>("/location/maps-js-config"),
  reverseGeocode: (lat: number, lon: number) =>
    apiFetch<{
      configured: boolean;
      source: string;
      label: string | null;
      formatted: string | null;
    }>(`/location/reverse?lat=${lat}&lon=${lon}`),
  getIpLocation: () =>
    apiFetch<{
      configured: boolean;
      source: string;
      lat: number | null;
      lon: number | null;
      label: string | null;
    }>("/location/ip-locate"),
  downloadHfWeights: (payload: { repo_id?: string; filename?: string; revision?: string } = {}) =>
    apiFetch<any>("/integrations/huggingface/download-weights", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  importRoboflowDataset: (payload: {
    project_id: number;
    workspace?: string;
    rf_project?: string;
    version?: string;
    export_format?: string;
  }) =>
    apiFetch<any>("/integrations/roboflow/import-dataset", {
      method: "POST",
      headers: projectContextHeaders(payload.project_id),
      body: JSON.stringify(payload),
    }),
  healthReady: () =>
    apiFetch<{
      status: string;
      app: string;
      env: string;
      database_ok: boolean;
      database_backend: string;
      upload_dir_writable: boolean;
      serverless_ephemeral?: boolean;
    }>("/health/ready", {}, { retryTransient: true, timeoutMs: 12000 }),
  analyzeWithNvidia: (payload: { prompt: string; context?: Record<string, any>; model?: string }) =>
    apiFetch<{ model: string; reply: string; usage?: any; fallback_used?: boolean }>(
      "/integrations/nvidia/analyze",
      {
        method: "POST",
        body: JSON.stringify(payload),
      },
      { retryTransient: true, timeoutMs: 25000 }
    ),

  listProjects: () => apiFetch<any[]>("/projects", {}, { retryTransient: true, timeoutMs: 20000 }),
  createProject: (payload: any) =>
    apiFetch<any>("/projects", { method: "POST", body: JSON.stringify(payload) }),
  updateProject: (id: number, payload: any) =>
    apiFetch<any>(`/projects/${id}`, { method: "PATCH", body: JSON.stringify(payload) }),
  deleteProject: (id: number) =>
    apiFetch<any>(`/projects/${id}`, { method: "DELETE" }),

  listDatasets: (projectId: number) =>
    apiFetch<any[]>(`/projects/${projectId}/datasets`, { headers: projectContextHeaders(projectId) }),
  loadSynthetic: (projectId: number, seed = 42) =>
    apiFetch<any>(`/projects/${projectId}/load-synthetic?seed=${seed}`, {
      method: "POST",
      headers: projectContextHeaders(projectId),
    }),
  georeferenceDataset: (datasetId: number, payload: any) =>
    apiFetch<any>(`/datasets/${datasetId}/georeference`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  uploadDatasetWithProgress: async (
    projectId: number,
    file: File,
    datasetKind: string,
    name: string,
    datasetTag: string,
    onProgress: (pct: number) => void
  ): Promise<any> => {
    const attemptUpload = (): Promise<any> =>
      new Promise((resolve, reject) => {
        const xhr = new XMLHttpRequest();
        const form = new FormData();
        form.append("file", file);
        form.append("dataset_kind", datasetKind);
        form.append("name", name || file.name);
        form.append("dataset_tag", datasetTag);

        xhr.open("POST", `${API_BASE}/projects/${projectId}/datasets`);
        xhr.timeout = 90000;
        const token = getToken();
        if (token) xhr.setRequestHeader("Authorization", `Bearer ${token}`);
        const ctxHeaders = projectContextHeaders(projectId);
        Object.entries(ctxHeaders).forEach(([k, v]) => xhr.setRequestHeader(k, v));

        xhr.upload.onprogress = (ev) => {
          if (ev.lengthComputable) onProgress(Math.round((ev.loaded / ev.total) * 100));
        };
        xhr.onload = () => {
          if (xhr.status >= 200 && xhr.status < 300) {
            resolve(JSON.parse(xhr.responseText));
          } else if (xhr.status === 413) {
            reject(
              new HttpError(
                413,
                "Upload exceeds the 4.5 MB serverless request payload limit. Use a smaller image, JPG preview, or run locally / attach PostGIS+local storage for full-resolution GeoTIFFs."
              )
            );
          } else {
            let detail = xhr.statusText || `HTTP ${xhr.status}`;
            try {
              const parsed = JSON.parse(xhr.responseText);
              detail = extractApiErrorMessage(parsed, xhr.status);
            } catch {
              const text = (xhr.responseText || "").trim();
              if (text) detail = text.slice(0, 220);
            }
            reject(new HttpError(xhr.status, detail || "Upload failed"));
          }
        };
        xhr.ontimeout = () =>
          reject(new Error("Upload timed out waiting for server response. Try a smaller file or run locally."));
        xhr.onerror = () =>
          reject(
            new Error(
              "Network error during upload — check internet connection or confirm server is running (on Vercel, keep GeoTIFFs under 4.5 MB)."
            )
          );
        xhr.send(form);
      });

    try {
      return await attemptUpload();
    } catch (err: any) {
      const retryable = err instanceof HttpError ? RETRYABLE_HTTP_STATUSES.has(err.status) : true;
      if (retryable) {
        onProgress(0);
        await new Promise((r) => setTimeout(r, 700));
        return attemptUpload();
      }
      throw err;
    }
  },

  previewImageUrl: (datasetId: number, kind = "original") =>
    `${API_BASE}/datasets/${datasetId}/preview-image?kind=${encodeURIComponent(kind)}`,

  listRuns: (projectId: number) =>
    apiFetch<any[]>(`/projects/${projectId}/runs`, { headers: projectContextHeaders(projectId) }),
  startRun: (projectId: number, payload: any) =>
    apiFetch<any>(`/projects/${projectId}/runs`, {
      method: "POST",
      headers: projectContextHeaders(projectId),
      body: JSON.stringify(payload),
    }),
  getRun: (runId: number) => apiFetch<any>(`/runs/${runId}`),
  retryRun: (runId: number) => apiFetch<any>(`/runs/${runId}/retry`, { method: "POST" }),
  interactiveSegment: (runId: number, payload: any) =>
    apiFetch<any>(`/runs/${runId}/interactive-segment`, { method: "POST", body: JSON.stringify(payload) }),

  getMapBundle: (runId: number) => apiFetch<any>(`/runs/${runId}/map-bundle`),
  getDsmGrid: (runId: number, gridSize = 40) => apiFetch<any>(`/runs/${runId}/dsm-grid?grid_size=${gridSize}`),
  listMismatches: (runId: number) => apiFetch<any[]>(`/runs/${runId}/mismatches`),
  updateMismatchStatus: (runId: number, mismatchId: number, status: string) =>
    apiFetch<any>(`/runs/${runId}/mismatches/${mismatchId}`, { method: "PATCH", body: JSON.stringify({ status }) }),
  getAlignment: (runId: number) => apiFetch<any>(`/runs/${runId}/alignment`),
  listEditHistory: (runId: number) => apiFetch<any[]>(`/runs/${runId}/edit-history`),

  patchParcel: (runId: number, parcelCode: string, payload: any) =>
    apiFetch<any>(`/runs/${runId}/parcels/${encodeURIComponent(parcelCode)}`, {
      method: "PATCH",
      body: JSON.stringify(payload),
    }),
  undoParcelEdit: (runId: number, parcelCode: string) =>
    apiFetch<any>(`/runs/${runId}/parcels/${encodeURIComponent(parcelCode)}/undo`, { method: "POST" }),
  splitParcel: (runId: number, parcelCode: string, cutLineWgs84: any) =>
    apiFetch<any>(`/runs/${runId}/parcels/split`, {
      method: "POST",
      body: JSON.stringify({ parcel_code: parcelCode, cut_line_wgs84: cutLineWgs84 }),
    }),
  mergeParcels: (runId: number, parcelCodes: string[], notes?: string) =>
    apiFetch<any>(`/runs/${runId}/parcels/merge`, {
      method: "POST",
      body: JSON.stringify({ parcel_codes: parcelCodes, notes }),
    }),

  listExperiments: (projectId: number) =>
    apiFetch<any[]>(`/projects/${projectId}/experiments`, { headers: projectContextHeaders(projectId) }),
  runExperiment: (projectId: number, payload: any) =>
    apiFetch<any>(`/projects/${projectId}/experiments`, {
      method: "POST",
      headers: projectContextHeaders(projectId),
      body: JSON.stringify(payload),
    }),

  listModels: () => apiFetch<any[]>("/models"),
  trainRandomForest: (payload: any) =>
    apiFetch<any>("/training/random-forest", { method: "POST", body: JSON.stringify(payload) }),
  listTrainingDatasets: () => apiFetch<any>("/training/datasets"),
  listTrainingSamples: (datasetId: number, params: { split?: string; q?: string; offset?: number; limit?: number } = {}) => {
    const qs = new URLSearchParams();
    if (params.split) qs.set("split", params.split);
    if (params.q) qs.set("q", params.q);
    if (params.offset !== undefined) qs.set("offset", String(params.offset));
    if (params.limit !== undefined) qs.set("limit", String(params.limit));
    const suffix = qs.toString() ? `?${qs.toString()}` : "";
    return apiFetch<any>(`/training/datasets/${datasetId}/samples${suffix}`);
  },
  trainingSampleImageUrl: (sampleId: number, overlay = false, maxDim = 900) =>
    `${API_BASE}/training/samples/${sampleId}/image?overlay=${overlay}&max_dim=${maxDim}`,
  trainingSampleMaskUrl: (sampleId: number, maxDim = 900) =>
    `${API_BASE}/training/samples/${sampleId}/mask?max_dim=${maxDim}`,
  getTrainingSampleAnnotation: (sampleId: number) =>
    apiFetch<any>(`/training/samples/${sampleId}/annotation`),
  importTrainingSampleToProject: (
    sampleId: number,
    payload: { project_id: number; auto_georeference?: boolean; auto_run?: boolean }
  ) =>
    apiFetch<any>(`/training/samples/${sampleId}/import-to-project`, {
      method: "POST",
      headers: projectContextHeaders(payload.project_id),
      body: JSON.stringify(payload),
    }),

  downloadBlob: async (path: string, filename: string) => {
    const token = getToken();
    const res = await fetch(`${API_BASE}${path}`, {
      headers: token ? { Authorization: `Bearer ${token}` } : {},
    });
    if (!res.ok) throw new Error(`Download failed (${res.status})`);
    const blob = await res.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  },
};
