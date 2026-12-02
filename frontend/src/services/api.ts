const API_BASE = import.meta.env.VITE_API_BASE_URL || "/api";

const TOKEN_KEY = "cadastral_ai_jwt";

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

async function apiFetch<T>(path: string, init: RequestInit = {}): Promise<T> {
  const token = getToken();
  const headers = new Headers(init.headers || {});
  if (token) {
    headers.set("Authorization", `Bearer ${token}`);
  }
  if (!(init.body instanceof FormData) && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }
  const url = path.startsWith("http") ? path : `${API_BASE}${path.startsWith("/") ? path : `/${path}`}`;
  const res = await fetch(url, { ...init, headers });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const errBody = await res.json();
      detail = errBody.detail || JSON.stringify(errBody);
    } catch {
      detail = await res.text();
    }
    throw new Error(detail || `Request failed (${res.status})`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  login: (email: string, password: string) =>
    apiFetch<{ access_token: string; user: any }>("/auth/login-json", {
      method: "POST",
      body: JSON.stringify({ email, password }),
    }),
  register: (email: string, full_name: string, password: string) =>
    apiFetch<{ access_token: string; user: any }>("/auth/register", {
      method: "POST",
      body: JSON.stringify({ email, full_name, password }),
    }),
  me: () => apiFetch<any>("/auth/me"),
  systemHardware: () => apiFetch<any>("/system/hardware"),
  dashboardStats: () => apiFetch<any>("/dashboard/stats"),
  getIntegrationsStatus: () => apiFetch<any>("/integrations/status"),
  validateIntegrations: () => apiFetch<any>("/integrations/validate", { method: "POST" }),
  getBasemapConfig: () => apiFetch<any>("/basemaps/config"),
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
      body: JSON.stringify(payload),
    }),

  listProjects: () => apiFetch<any[]>("/projects"),
  createProject: (payload: any) =>
    apiFetch<any>("/projects", { method: "POST", body: JSON.stringify(payload) }),
  updateProject: (id: number, payload: any) =>
    apiFetch<any>(`/projects/${id}`, { method: "PATCH", body: JSON.stringify(payload) }),
  deleteProject: (id: number) =>
    apiFetch<any>(`/projects/${id}`, { method: "DELETE" }),

  listDatasets: (projectId: number) => apiFetch<any[]>(`/projects/${projectId}/datasets`),
  loadSynthetic: (projectId: number, seed = 42) =>
    apiFetch<any>(`/projects/${projectId}/load-synthetic?seed=${seed}`, { method: "POST" }),
  georeferenceDataset: (datasetId: number, payload: any) =>
    apiFetch<any>(`/datasets/${datasetId}/georeference`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  uploadDatasetWithProgress: (
    projectId: number,
    file: File,
    datasetKind: string,
    name: string,
    datasetTag: string,
    onProgress: (pct: number) => void
  ): Promise<any> =>
    new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      const form = new FormData();
      form.append("file", file);
      form.append("dataset_kind", datasetKind);
      form.append("name", name || file.name);
      form.append("dataset_tag", datasetTag);

      xhr.open("POST", `${API_BASE}/projects/${projectId}/datasets`);
      const token = getToken();
      if (token) xhr.setRequestHeader("Authorization", `Bearer ${token}`);
      xhr.upload.onprogress = (ev) => {
        if (ev.lengthComputable) onProgress(Math.round((ev.loaded / ev.total) * 100));
      };
      xhr.onload = () => {
        if (xhr.status >= 200 && xhr.status < 300) {
          resolve(JSON.parse(xhr.responseText));
        } else {
          try {
            reject(new Error(JSON.parse(xhr.responseText).detail || xhr.statusText));
          } catch {
            reject(new Error(xhr.statusText || "Upload failed"));
          }
        }
      };
      xhr.onerror = () => reject(new Error("Network error during upload"));
      xhr.send(form);
    }),

  previewImageUrl: (datasetId: number, kind = "original") => {
    const token = getToken();
    return `${API_BASE}/datasets/${datasetId}/preview-image?kind=${encodeURIComponent(kind)}${token ? `&token=${encodeURIComponent(token)}` : ""}`;
  },

  listRuns: (projectId: number) => apiFetch<any[]>(`/projects/${projectId}/runs`),
  startRun: (projectId: number, payload: any) =>
    apiFetch<any>(`/projects/${projectId}/runs`, { method: "POST", body: JSON.stringify(payload) }),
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

  listExperiments: (projectId: number) => apiFetch<any[]>(`/projects/${projectId}/experiments`),
  runExperiment: (projectId: number, payload: any) =>
    apiFetch<any>(`/projects/${projectId}/experiments`, { method: "POST", body: JSON.stringify(payload) }),

  listModels: () => apiFetch<any[]>("/models"),
  trainRandomForest: (payload: any) =>
    apiFetch<any>("/training/random-forest", { method: "POST", body: JSON.stringify(payload) }),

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
