import React, { useEffect, useState } from "react";
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Clock,
  Cpu,
  FolderKanban,
  Globe2,
  Layers,
  Map as MapIcon,
  Play,
  Sparkles,
  XCircle,
} from "lucide-react";
import { ApplicationTracker } from "../components/ApplicationTracker";
import { MetricCard, PageHeader } from "../components/CommandPrimitives";
import { SchemeFaqSection } from "../components/SchemeFaqSection";
import { api } from "../services/api";
import { ProjectDTO } from "../types";

interface Props {
  projects?: ProjectDTO[];
  activeProject: ProjectDTO | null;
  onSelectProject: (p: ProjectDTO) => void;
  onProjectCreated?: (p: ProjectDTO) => void;
  onNavigate: (tab: string) => void;
  onRefreshProjects: () => void;
}

export const Dashboard: React.FC<Props> = ({
  projects = [],
  activeProject,
  onSelectProject,
  onProjectCreated,
  onNavigate,
  onRefreshProjects,
}) => {
  const [stats, setStats] = useState<any>(null);
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState<string | null>(null);

  const load = async () => {
    try {
      const s = await api.dashboardStats();
      setStats(s);
    } catch {
      // handled gracefully
    }
  };

  useEffect(() => {
    load();
  }, []);

  const handleQuickSyntheticDemo = async () => {
    setBusy(true);
    setMsg(null);
    try {
      const demoName = "Synthetic Urban Ward Test (SYNTHETIC_TEST_ONLY)";
      const existing = projects.find(
        (p) => p.name.trim().toLowerCase() === demoName.toLowerCase()
      );
      const proj =
        existing ||
        (await api.createProject({
          name: demoName,
          study_area: "Thandavapura Demo Block",
          location: "Mysuru, Karnataka (EPSG:32643)",
          target_crs: "EPSG:32643",
          description: "Auto-created synthetic benchmark project for end-to-end verification.",
        }));
      if (!existing && onProjectCreated) {
        onProjectCreated(proj);
      }
      const syn = await api.loadSynthetic(proj.id, 42);
      const byKind: Record<string, number> = {};
      for (const d of syn.datasets) byKind[d.dataset_kind] = d.id;
      const started = await api.startRun(proj.id, {
        orthophoto_dataset_id: byKind.orthophoto,
        legacy_dataset_id: byKind.legacy_cadastral,
        dsm_dataset_id: byKind.dsm,
        ground_truth_dataset_id: byKind.ground_truth,
        seed: 42,
      });
      await onRefreshProjects();
      onSelectProject(proj);
      await load();
      setMsg(
        started?.status === "completed"
          ? "Synthetic test bundle (SYNTHETIC_TEST_ONLY) completed! Open Map Workspace or Pipeline Runner."
          : "Synthetic test bundle (SYNTHETIC_TEST_ONLY) loaded and pipeline job queued! Open Pipeline or Map Workspace."
      );
    } catch (e: any) {
      setMsg(`Error: ${e.message}`);
    } finally {
      setBusy(false);
    }
  };

  const hw = stats?.hardware;

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Geospatial Intelligence Command Center"
        title="Urban Cadastral Operational Overview"
        subtitle="Live spatial database metrics, UAV processing telemetry, active project context, and scheme workflow tracking."
        actions={
          <>
            <button
              onClick={handleQuickSyntheticDemo}
              disabled={busy}
              className="geo-btn-primary inline-flex items-center gap-2 rounded-lg px-4 py-2 text-xs font-semibold"
            >
              <Sparkles className="h-3.5 w-3.5" />
              {busy ? "Preparing Synthetic Run..." : "Load SYNTHETIC_TEST_ONLY & Run Pipeline"}
            </button>
            <button
              onClick={() => onNavigate("map")}
              className="geo-btn-secondary inline-flex items-center gap-2 rounded-lg px-3.5 py-2 text-xs font-semibold"
            >
              <MapIcon className="h-3.5 w-3.5 text-[#C49BFF]" />
              Open Map Workspace
            </button>
          </>
        }
      />

      {msg && (
        <div className="rounded-xl border border-[#8B45F7]/50 bg-[#8B45F7]/15 px-4 py-2.5 text-xs text-[#F3EFE6]">
          {msg}
        </div>
      )}

      {/* Atmospheric Centerpiece Composition: Left Operational Panels + Right Open Viewport over Rotating Earth */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-stretch">
        <div className="lg:col-span-7 space-y-4">
          {/* Primary Warm Beige Analytical Metrics */}
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3.5">
            <MetricCard
              label="Total Projects"
              value={stats?.total_projects ?? "—"}
              context="Registered cadastral study areas"
              icon={FolderKanban}
              tone="beige"
              accent="purple"
            />
            <MetricCard
              label="Processed Orthophotos"
              value={stats?.processed_images ?? "—"}
              context="Georeferenced UAV raster tiles"
              icon={Layers}
              tone="beige"
              accent="olive"
            />
            <MetricCard
              label="Mapped Parcels"
              value={stats?.mapped_parcels ?? "—"}
              context="Extracted & vectorized polygons"
              icon={Sparkles}
              tone="olive"
              accent="purple"
            />
            <MetricCard
              label="Parcels Requiring Review"
              value={stats?.parcels_requiring_review ?? "—"}
              context="Occluded or low-confidence HITL queue"
              icon={AlertTriangle}
              tone="olive"
              accent="warning"
            />
          </div>

          {/* Pipeline Job Status & Average Runtime Strip */}
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
            <MetricCard
              label="Active Jobs"
              value={stats?.active_jobs ?? "—"}
              icon={Activity}
              tone="olive"
              accent="purple"
            />
            <MetricCard
              label="Completed Jobs"
              value={stats?.completed_jobs ?? "—"}
              icon={CheckCircle2}
              tone="olive"
              accent="success"
            />
            <MetricCard
              label="Failed Jobs"
              value={stats?.failed_jobs ?? "—"}
              icon={XCircle}
              tone="olive"
              accent="danger"
            />
            <MetricCard
              label="Avg Pipeline Runtime"
              value={stats?.avg_processing_time_sec != null ? `${stats.avg_processing_time_sec} s` : "No runs"}
              icon={Clock}
              tone="beige"
              accent="purple"
            />
          </div>
        </div>

        {/* Open Atmospheric Earth Centerpiece Frame */}
        <div className="lg:col-span-5 flex flex-col justify-between rounded-2xl border border-[#E9E2D3]/14 bg-[#192B24]/20 backdrop-blur-[1px] p-5 min-h-[260px]">
          <div className="flex items-center justify-between gap-2">
            <span className="inline-flex items-center gap-1.5 rounded-full border border-[#8B45F7]/45 bg-[#1B2E27]/75 px-3 py-1 text-[10px] font-mono uppercase tracking-widest text-[#C49BFF]">
              <span className="h-1.5 w-1.5 rounded-full bg-[#8B45F7] animate-pulse" />
              Live Earth Observation
            </span>
            <span className="font-mono text-[10px] text-[#E9E2D3]/80 bg-[#1B2E27]/70 border border-[#E9E2D3]/15 rounded px-2 py-0.5">
              WGS84 / {activeProject?.target_crs || "EPSG:32643"}
            </span>
          </div>

          <div className="my-auto py-8 flex items-center justify-center pointer-events-none">
            <div className="text-center space-y-1 opacity-70">
              <Globe2 className="h-5 w-5 mx-auto text-[#E9E2D3]/60" />
              <div className="text-[10px] font-mono uppercase tracking-[0.2em] text-[#E9E2D3]/70">
                Orbital Telemetry Viewport
              </div>
            </div>
          </div>

          <div className="rounded-xl border border-[#E9E2D3]/15 bg-[#1B2E27]/78 backdrop-blur-md px-3.5 py-2.5 flex flex-wrap items-center justify-between gap-2 text-[11px]">
            <div className="text-[#C9C1B1]">
              Engine:{" "}
              <span className="font-mono text-[#F3EFE6]">
                {hw?.recommended_execution_mode || "Detecting"}
              </span>
            </div>
            <button
              type="button"
              onClick={() => onNavigate("pipeline")}
              className="inline-flex items-center gap-1 text-[#C49BFF] hover:text-[#FAF7F1] font-medium transition"
            >
              <Play className="h-3 w-3" /> Launch Runner
            </button>
          </div>
        </div>
      </div>

      {/* Hardware Telemetry & Active Project Context */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div className="geo-panel rounded-xl p-5 space-y-3">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2 text-sm font-semibold text-[#F3EFE6]">
              <Cpu className="h-4 w-4 text-[#C49BFF]" />
              Hardware &amp; Segmentation Execution Mode
            </div>
            <span className="rounded-full border border-[#8B45F7]/40 bg-[#8B45F7]/15 px-2.5 py-0.5 font-mono text-[10px] text-[#C49BFF]">
              Real Detection
            </span>
          </div>
          {hw ? (
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5 text-xs text-[#D5CCB9]">
              <div className="geo-inset rounded-lg px-3 py-2">
                <div className="text-[10px] uppercase tracking-wider text-[#B8AF9C]">Platform</div>
                <div className="font-mono text-[#F3EFE6] mt-0.5 truncate">{hw.platform}</div>
              </div>
              <div className="geo-inset rounded-lg px-3 py-2">
                <div className="text-[10px] uppercase tracking-wider text-[#B8AF9C]">CPU / RAM</div>
                <div className="font-mono text-[#F3EFE6] mt-0.5">
                  {hw.cpu_count} cores / {hw.ram_total_gb ?? "?"} GB
                </div>
              </div>
              <div className="geo-inset rounded-lg px-3 py-2">
                <div className="text-[10px] uppercase tracking-wider text-[#B8AF9C]">Compute Device</div>
                <div className="font-mono text-[#C49BFF] mt-0.5 truncate">
                  {hw.device} ({hw.gpu_name || "No GPU"})
                </div>
              </div>
              <div className="geo-inset rounded-lg px-3 py-2">
                <div className="text-[10px] uppercase tracking-wider text-[#B8AF9C]">SAM Checkpoint</div>
                <div className="font-mono text-amber-300 mt-0.5">
                  {hw.sam_checkpoint_exists ? "Found" : "Not Found (Fallback Active)"}
                </div>
              </div>
              <div className="sm:col-span-2 flex items-center justify-between geo-inset rounded-lg px-3 py-2">
                <span className="text-[11px] text-[#C9C1B1]">Active Pipeline Mode</span>
                <span className="rounded bg-[#8B45F7]/20 border border-[#8B45F7]/40 px-2.5 py-0.5 font-mono text-[11px] text-[#F3EFE6]">
                  {hw.recommended_execution_mode}
                </span>
              </div>
            </div>
          ) : (
            <div className="text-xs text-[#C9C1B1]">Loading hardware diagnostics...</div>
          )}
        </div>

        <div className="geo-panel-beige rounded-xl p-5 space-y-3 flex flex-col justify-between">
          <div className="space-y-2.5">
            <div className="flex items-center justify-between gap-2 border-b border-[#263F36]/15 pb-2.5">
              <div className="text-sm font-semibold text-[#182922]">Active Project Context</div>
              {activeProject && (
                <span className="rounded-md bg-[#263F36] px-2 py-0.5 font-mono text-[10px] text-[#E9E2D3]">
                  {activeProject.target_crs}
                </span>
              )}
            </div>
            {activeProject ? (
              <div className="text-xs text-[#263F36] space-y-2">
                <div>
                  <div className="text-[10px] uppercase tracking-wider text-[#4D655B]">Project Name</div>
                  <div className="text-sm font-bold text-[#13211C]">{activeProject.name}</div>
                </div>
                <div className="grid grid-cols-2 gap-2">
                  <div className="rounded-lg bg-[#263F36]/8 border border-[#263F36]/15 p-2.5">
                    <div className="text-[10px] uppercase text-[#4D655B]">Study Area</div>
                    <div className="font-medium text-[#182922] truncate">{activeProject.study_area}</div>
                  </div>
                  <div className="rounded-lg bg-[#263F36]/8 border border-[#263F36]/15 p-2.5">
                    <div className="text-[10px] uppercase text-[#4D655B]">Location</div>
                    <div className="font-medium text-[#182922] truncate">{activeProject.location}</div>
                  </div>
                </div>
                <div className="flex flex-wrap gap-2 pt-1 text-[11px]">
                  <span className="rounded-md bg-[#263F36]/12 px-2.5 py-1 font-medium">
                    Datasets: <b>{activeProject.dataset_count}</b>
                  </span>
                  <span className="rounded-md bg-[#263F36]/12 px-2.5 py-1 font-medium">
                    Runs: <b>{activeProject.run_count}</b>
                  </span>
                  <span className="rounded-md bg-[#8B45F7]/15 border border-[#8B45F7]/30 text-[#5C1EC2] px-2.5 py-1 font-semibold">
                    Mapped Parcels: {activeProject.mapped_parcels}
                  </span>
                </div>
              </div>
            ) : (
              <div className="text-xs text-[#3B5248] leading-relaxed">
                No project selected yet. Create a project or click &ldquo;Load SYNTHETIC_TEST_ONLY &amp; Run Pipeline&rdquo; above to begin.
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Application Tracker with step-by-step progress indicators */}
      <ApplicationTracker activeProject={activeProject} />

      {/* Dynamic Intent-Driven Government Schemes FAQ Section */}
      <SchemeFaqSection activeProject={activeProject} onNavigate={onNavigate} />
    </div>
  );
};
