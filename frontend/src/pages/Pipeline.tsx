import React, { useEffect, useState } from "react";
import { Activity, Play, RefreshCw, RotateCcw } from "lucide-react";
import { EmptyState, PageHeader } from "../components/CommandPrimitives";
import { api } from "../services/api";
import { DatasetDTO, ProjectDTO, RunDTO } from "../types";

interface Props {
  activeProject: ProjectDTO | null;
  activeRun: RunDTO | null;
  onSelectRun: (r: RunDTO) => void;
  onNavigate: (tab: string) => void;
  onRefreshProjects?: () => Promise<void>;
}

export const Pipeline: React.FC<Props> = ({
  activeProject,
  activeRun,
  onSelectRun,
  onNavigate,
  onRefreshProjects,
}) => {
  const [datasets, setDatasets] = useState<DatasetDTO[]>([]);
  const [runs, setRuns] = useState<RunDTO[]>([]);

  const [orthoId, setOrthoId] = useState<number | "">("");
  const [legacyId, setLegacyId] = useState<number | "">("");
  const [dsmId, setDsmId] = useState<number | "">("");
  const [gtId, setGtId] = useState<number | "">("");

  const [seed, setSeed] = useState(42);
  const [tileSize, setTileSize] = useState(1024);
  const [orthoTolDeg, setOrthoTolDeg] = useState(12.0);
  const [shiftThreshM, setShiftThreshM] = useState(0.6);
  const [alignmentMethod, setAlignmentMethod] = useState<"coarse_icp_lsa" | "icp_only" | "coarse_only">("coarse_icp_lsa");
  const [applyClahe, setApplyClahe] = useState(true);
  const [useOcclusionRecovery, setUseOcclusionRecovery] = useState(true);

  const [error, setError] = useState<string | null>(null);
  const [launching, setLaunching] = useState(false);

  const loadData = async (resetSelection = false) => {
    if (!activeProject) return;
    try {
      const [dsRows, runRows] = await Promise.all([
        api.listDatasets(activeProject.id),
        api.listRuns(activeProject.id),
      ]);
      setDatasets(dsRows);
      setRuns(runRows);

      const firstOrtho = dsRows.find((d) => d.dataset_kind === "orthophoto" && d.georeferenced);
      const firstLeg = dsRows.find((d) => d.dataset_kind === "legacy_cadastral");
      const firstDsm = dsRows.find((d) => d.dataset_kind === "dsm");
      const firstGt = dsRows.find((d) => d.dataset_kind === "ground_truth");
      if (resetSelection) {
        setOrthoId(firstOrtho ? firstOrtho.id : "");
        setLegacyId(firstLeg ? firstLeg.id : "");
        setDsmId(firstDsm ? firstDsm.id : "");
        setGtId(firstGt ? firstGt.id : "");
      } else {
        setOrthoId((prev) => (prev && dsRows.some((d) => d.id === prev) ? prev : firstOrtho?.id ?? ""));
        setLegacyId((prev) => (prev && dsRows.some((d) => d.id === prev) ? prev : firstLeg?.id ?? ""));
        setDsmId((prev) => (prev && dsRows.some((d) => d.id === prev) ? prev : firstDsm?.id ?? ""));
        setGtId((prev) => (prev && dsRows.some((d) => d.id === prev) ? prev : firstGt?.id ?? ""));
      }

      if (runRows.length > 0 && (!activeRun || activeRun.project_id !== activeProject.id)) {
        const detailed = await api.getRun(runRows[0].id);
        onSelectRun(detailed);
      }
    } catch (ex: any) {
      setError(ex?.message || "Failed to load pipeline datasets and runs.");
    }
  };

  useEffect(() => {
    setError(null);
    loadData(true);
  }, [activeProject?.id]);

  // Poll active run while queued or running
  useEffect(() => {
    if (!activeRun || (activeRun.status !== "queued" && activeRun.status !== "running")) return;
    const timer = setInterval(async () => {
      try {
        const updated = await api.getRun(activeRun.id);
        onSelectRun(updated);
        if (updated.status === "completed" || updated.status === "failed") {
          loadData();
        }
      } catch {
        // ignore transient poll errors
      }
    }, 1500);
    return () => clearInterval(timer);
  }, [activeRun?.id, activeRun?.status]);

  const handleStart = async () => {
    if (!activeProject || !orthoId) {
      setError("Select a georeferenced orthophoto dataset first.");
      return;
    }
    setError(null);
    setLaunching(true);
    try {
      const r = await api.startRun(activeProject.id, {
        orthophoto_dataset_id: Number(orthoId),
        legacy_dataset_id: legacyId ? Number(legacyId) : null,
        dsm_dataset_id: dsmId ? Number(dsmId) : null,
        ground_truth_dataset_id: gtId ? Number(gtId) : null,
        seed,
        config: {
          tile_size: tileSize,
          ortho_tolerance_deg: orthoTolDeg,
          shift_threshold_m: shiftThreshM,
          alignment_method: alignmentMethod,
          apply_clahe: applyClahe,
          use_occlusion_recovery: useOcclusionRecovery,
        },
      });
      onSelectRun(r);
      await loadData();
      await onRefreshProjects?.();
    } catch (ex: any) {
      setError(ex.message);
    } finally {
      setLaunching(false);
    }
  };

  const handleRetry = async (runId: number) => {
    const r = await api.retryRun(runId);
    onSelectRun(r);
  };

  if (!activeProject) {
    return (
      <EmptyState
        icon={Activity}
        title="No Project Selected"
        description="Select a study area project first to configure parameters and run the 6-module AI/GIS extraction pipeline."
      />
    );
  }

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="6-Module AI &amp; GIS Execution Engine"
        title="Pipeline Runner &amp; Live Stage Monitor"
        subtitle="Configure deterministic parameters, launch the 6-module AI/GIS engine, and monitor live stage logs."
        actions={
          activeRun?.status === "completed" ? (
            <button
              onClick={() => onNavigate("map")}
              className="geo-btn-primary rounded-lg px-3.5 py-2 text-xs font-semibold"
            >
              Inspect Results in Map Workspace
            </button>
          ) : undefined
        }
      />

      {/* Config Form */}
      <div className="geo-panel rounded-2xl p-4 space-y-4">
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-3 text-xs">
          <label className="space-y-1">
            <span className="text-[#C9C1B1]">Orthophoto (Required)</span>
            <select
              value={orthoId}
              onChange={(e) => setOrthoId(e.target.value ? Number(e.target.value) : "")}
              className="geo-input w-full rounded-lg px-2.5 py-2"
            >
              <option value="">-- Select Orthophoto --</option>
              {datasets
                .filter((d) => d.dataset_kind === "orthophoto")
                .map((d) => (
                  <option key={d.id} value={d.id}>
                    {d.name} {d.georeferencing_required ? "(Needs GCP!)" : `(${d.crs})`}
                  </option>
                ))}
            </select>
          </label>

          <label className="space-y-1">
            <span className="text-[#C9C1B1]">Legacy Cadastral (Optional)</span>
            <select
              value={legacyId}
              onChange={(e) => setLegacyId(e.target.value ? Number(e.target.value) : "")}
              className="geo-input w-full rounded-lg px-2.5 py-2"
            >
              <option value="">-- None --</option>
              {datasets
                .filter((d) => d.dataset_kind === "legacy_cadastral")
                .map((d) => (
                  <option key={d.id} value={d.id}>
                    {d.name}
                  </option>
                ))}
            </select>
          </label>

          <label className="space-y-1">
            <span className="text-[#C9C1B1]">DSM Elevation (Optional)</span>
            <select
              value={dsmId}
              onChange={(e) => setDsmId(e.target.value ? Number(e.target.value) : "")}
              className="geo-input w-full rounded-lg px-2.5 py-2"
            >
              <option value="">-- None --</option>
              {datasets
                .filter((d) => d.dataset_kind === "dsm")
                .map((d) => (
                  <option key={d.id} value={d.id}>
                    {d.name}
                  </option>
                ))}
            </select>
          </label>

          <label className="space-y-1">
            <span className="text-[#C9C1B1]">Ground Truth Polygons (Optional)</span>
            <select
              value={gtId}
              onChange={(e) => setGtId(e.target.value ? Number(e.target.value) : "")}
              className="geo-input w-full rounded-lg px-2.5 py-2"
            >
              <option value="">-- None (Metrics Unavailable) --</option>
              {datasets
                .filter((d) => d.dataset_kind === "ground_truth")
                .map((d) => (
                  <option key={d.id} value={d.id}>
                    {d.name}
                  </option>
                ))}
            </select>
          </label>
        </div>

        <div className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-6 gap-3 text-xs pt-3 border-t border-[#E9E2D3]/14">
          <label className="space-y-1">
            <span className="text-[#C9C1B1]">Deterministic Seed</span>
            <input
              type="number"
              value={seed}
              onChange={(e) => setSeed(Number(e.target.value))}
              className="geo-input w-full rounded-lg px-2 py-1.5"
            />
          </label>
          <label className="space-y-1">
            <span className="text-[#C9C1B1]">Tile Size (px)</span>
            <input
              type="number"
              value={tileSize}
              onChange={(e) => setTileSize(Number(e.target.value))}
              className="geo-input w-full rounded-lg px-2 py-1.5"
            />
          </label>
          <label className="space-y-1">
            <span className="text-[#C9C1B1]">Ortho Tol (°)</span>
            <input
              type="number"
              step="1"
              value={orthoTolDeg}
              onChange={(e) => setOrthoTolDeg(Number(e.target.value))}
              className="geo-input w-full rounded-lg px-2 py-1.5"
            />
          </label>
          <label className="space-y-1">
            <span className="text-[#C9C1B1]">Shift Thresh (m)</span>
            <input
              type="number"
              step="0.1"
              value={shiftThreshM}
              onChange={(e) => setShiftThreshM(Number(e.target.value))}
              className="geo-input w-full rounded-lg px-2 py-1.5"
            />
          </label>
          <label className="space-y-1">
            <span className="text-[#C9C1B1]">Alignment Method</span>
            <select
              value={alignmentMethod}
              onChange={(e) => setAlignmentMethod(e.target.value as any)}
              className="geo-input w-full rounded-lg px-2 py-1.5"
            >
              <option value="coarse_icp_lsa">Coarse + ICP + LSA</option>
              <option value="icp_only">ICP Only</option>
              <option value="coarse_only">Coarse Only</option>
            </select>
          </label>
          <div className="flex flex-col justify-end gap-1.5">
            <label className="flex items-center gap-1.5 text-[#E9E2D3]">
              <input
                type="checkbox"
                checked={applyClahe}
                onChange={(e) => setApplyClahe(e.target.checked)}
                className="accent-[#8B45F7]"
              />
              CLAHE Enhance
            </label>
            <label className="flex items-center gap-1.5 text-[#E9E2D3]">
              <input
                type="checkbox"
                checked={useOcclusionRecovery}
                onChange={(e) => setUseOcclusionRecovery(e.target.checked)}
                className="accent-[#8B45F7]"
              />
              Occlusion Recovery
            </label>
          </div>
        </div>

        <div className="flex items-center gap-3">
          <button
            onClick={handleStart}
            disabled={launching}
            className="geo-btn-primary inline-flex items-center gap-2 rounded-lg px-4 py-2 text-xs font-semibold"
          >
            <Play className="h-4 w-4" />
            {launching ? "Starting Job..." : "Run Automated Pipeline"}
          </button>
          {error && <span className="text-xs text-red-300">{error}</span>}
        </div>
      </div>

      {/* Live Monitor + Run History */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        <div className="lg:col-span-4 geo-panel rounded-2xl p-4 space-y-2.5">
          <div className="flex items-center justify-between text-sm font-semibold text-[#F3EFE6]">
            <span>Run History ({runs.length})</span>
            <button onClick={() => loadData(false)} className="text-[#C9C1B1] hover:text-[#F3EFE6]">
              <RefreshCw className="h-4 w-4" />
            </button>
          </div>
          <div className="space-y-2 max-h-96 overflow-y-auto">
            {runs.map((r) => {
              const selected = activeRun?.id === r.id;
              return (
                <div
                  key={r.id}
                  onClick={async () => onSelectRun(await api.getRun(r.id))}
                  className={`cursor-pointer rounded-xl p-3 text-xs transition ${
                    selected
                      ? "geo-panel-beige ring-2 ring-[#8B45F7]/70"
                      : "geo-inset hover:border-[#E9E2D3]/30"
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className={`font-mono font-semibold ${selected ? "text-[#13211C]" : "text-[#F3EFE6]"}`}>
                      RUN-{String(r.id).padStart(4, "0")}
                    </span>
                    <span
                      className={`rounded-full px-2 py-0.5 text-[10px] font-semibold border ${
                        r.status === "completed"
                          ? "bg-emerald-900/20 text-emerald-300 border-emerald-500/40"
                          : r.status === "failed"
                          ? "bg-red-900/30 text-red-300 border-red-500/40"
                          : "bg-[#8B45F7]/20 text-[#C49BFF] border-[#8B45F7]/40"
                      } ${selected && r.status === "completed" ? "!text-emerald-900 !bg-emerald-600/15" : ""} ${
                        selected && r.status !== "completed" && r.status !== "failed" ? "!text-[#5C1EC2]" : ""
                      }`}
                    >
                      {r.status.toUpperCase()} ({r.progress_pct}%)
                    </span>
                  </div>
                  <div className={`mt-1 text-[11px] ${selected ? "text-[#3B5248]" : "text-[#C9C1B1]"}`}>
                    Mode: {r.execution_mode || "pending"} • {r.duration_sec ? `${r.duration_sec}s` : "in progress"}
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        <div className="lg:col-span-8 geo-panel rounded-2xl p-4 space-y-4">
          {!activeRun ? (
            <div className="text-xs text-[#C9C1B1]">Select or start a processing run to view live stages &amp; logs.</div>
          ) : (
            <>
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h2 className="text-sm font-semibold text-[#F3EFE6]">
                    Run #{activeRun.id} — Stage:{" "}
                    <span className="font-mono text-[#C49BFF]">{activeRun.current_stage}</span>
                  </h2>
                  <div className="text-xs text-[#C9C1B1]">
                    Execution Mode: <span className="font-mono text-[#E9E2D3]">{activeRun.execution_mode || "detecting"}</span>{" "}
                    • SAM Active: <b className="text-[#F3EFE6]">{String(activeRun.sam_used)}</b>
                  </div>
                </div>
                <button
                  onClick={() => handleRetry(activeRun.id)}
                  className="geo-btn-secondary inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs"
                >
                  <RotateCcw className="h-3.5 w-3.5 text-[#C49BFF]" /> Retry Run
                </button>
              </div>

              <div className="w-full bg-[#15241E] rounded-full h-3 overflow-hidden border border-[#E9E2D3]/14">
                <div
                  className={`h-full transition-all ${activeRun.status === "failed" ? "bg-red-500" : "bg-[#8B45F7]"}`}
                  style={{ width: `${activeRun.progress_pct}%` }}
                />
              </div>

              {activeRun.error_message && (
                <div className="rounded-xl border border-red-500/45 bg-red-950/50 p-3 text-xs text-red-200">
                  <b>Pipeline Error:</b> {activeRun.error_message}
                </div>
              )}

              <div className="space-y-1.5 max-h-72 overflow-y-auto font-mono text-[11px]">
                {(activeRun.stages || []).map((st) => (
                  <div key={st.id} className="geo-inset rounded-lg p-2.5">
                    <div className="flex items-center justify-between text-[#C49BFF]">
                      <span>[{st.progress_pct}%] {st.stage_name}</span>
                      <span className="text-[#B8AF9C]">{st.status}</span>
                    </div>
                    {st.log_text && <div className="text-[#E9E2D3] mt-0.5">{st.log_text}</div>}
                    {st.error_trace && (
                      <pre className="mt-1 text-red-300 whitespace-pre-wrap text-[10px]">{st.error_trace}</pre>
                    )}
                  </div>
                ))}
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
};
