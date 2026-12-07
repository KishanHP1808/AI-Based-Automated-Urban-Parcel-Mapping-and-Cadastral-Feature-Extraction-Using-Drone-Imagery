import React, { useRef, useState } from "react";
import { CheckCircle2, Loader2, Plus, Trash2 } from "lucide-react";
import { PageHeader } from "../components/CommandPrimitives";
import { api } from "../services/api";
import { ProjectDTO } from "../types";

interface Props {
  projects: ProjectDTO[];
  activeProject: ProjectDTO | null;
  onSelectProject: (p: ProjectDTO | null) => void;
  onProjectCreated?: (p: ProjectDTO) => void;
  onProjectDeleted?: (id: number) => void;
  onRefreshProjects: () => Promise<void>;
}

export const Projects: React.FC<Props> = ({
  projects,
  activeProject,
  onSelectProject,
  onProjectCreated,
  onProjectDeleted,
  onRefreshProjects,
}) => {
  const [name, setName] = useState("");
  const [studyArea, setStudyArea] = useState("");
  const [location, setLocation] = useState("");
  const [targetCrs, setTargetCrs] = useState("EPSG:32643");
  const [description, setDescription] = useState("");
  const [creating, setCreating] = useState(false);
  const [deletingId, setDeletingId] = useState<number | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [successMsg, setSuccessMsg] = useState<string | null>(null);
  const submittingRef = useRef(false);

  const handleCreate = async (e: React.FormEvent) => {
    e.preventDefault();
    if (submittingRef.current || creating) return;

    const cleanName = name.trim();
    const cleanArea = studyArea.trim();
    const cleanLoc = location.trim();
    const cleanCrs = targetCrs.trim().toUpperCase() || "EPSG:32643";
    const cleanDesc = description.trim();

    setErr(null);
    setSuccessMsg(null);

    if (cleanName.length < 2 || cleanArea.length < 2 || cleanLoc.length < 2) {
      setErr("Project Name, Study Area, and Location must each be at least 2 characters.");
      return;
    }

    if (projects.some((item) => item.name.trim().toLowerCase() === cleanName.toLowerCase())) {
      setErr(`A project named "${cleanName}" already exists. Choose a distinct name or click it below.`);
      return;
    }

    submittingRef.current = true;
    setCreating(true);
    try {
      const p = await api.createProject({
        name: cleanName,
        study_area: cleanArea,
        location: cleanLoc,
        target_crs: cleanCrs,
        description: cleanDesc || undefined,
      });
      setName("");
      setStudyArea("");
      setLocation("");
      setDescription("");
      if (onProjectCreated) {
        onProjectCreated(p);
      } else {
        await onRefreshProjects();
        onSelectProject(p);
      }
      setSuccessMsg(`Created and activated "${p.name}" (${p.target_crs}).`);
    } catch (ex: any) {
      setErr(ex?.message || "Failed to create project.");
    } finally {
      submittingRef.current = false;
      setCreating(false);
    }
  };

  const handleDelete = async (id: number) => {
    if (deletingId === id) return;
    setErr(null);
    setSuccessMsg(null);
    setDeletingId(id);
    try {
      await api.deleteProject(id);
      if (onProjectDeleted) {
        onProjectDeleted(id);
      } else {
        if (activeProject?.id === id) {
          onSelectProject(null);
        }
        await onRefreshProjects();
      }
    } catch (ex: any) {
      setErr(ex?.message || "Failed to delete project.");
    } finally {
      setDeletingId(null);
    }
  };

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Study Area Registry"
        title="Projects &amp; Study Areas"
        subtitle="Manage urban cadastral study areas, target coordinate reference systems (e.g. EPSG:32643), and run history."
      />

      <form
        onSubmit={handleCreate}
        className="geo-panel rounded-2xl p-4 grid grid-cols-1 md:grid-cols-2 lg:grid-cols-5 gap-3"
      >
        <input
          required
          disabled={creating}
          placeholder="Project Name"
          value={name}
          onChange={(e) => setName(e.target.value)}
          className="geo-input rounded-lg px-3 py-2 text-xs disabled:opacity-60"
        />
        <input
          required
          disabled={creating}
          placeholder="Study Area (e.g. Ward-14)"
          value={studyArea}
          onChange={(e) => setStudyArea(e.target.value)}
          className="geo-input rounded-lg px-3 py-2 text-xs disabled:opacity-60"
        />
        <input
          required
          disabled={creating}
          placeholder="Location (e.g. Mysuru, KA)"
          value={location}
          onChange={(e) => setLocation(e.target.value)}
          className="geo-input rounded-lg px-3 py-2 text-xs disabled:opacity-60"
        />
        <input
          required
          disabled={creating}
          placeholder="Target CRS (e.g. EPSG:32643)"
          value={targetCrs}
          onChange={(e) => setTargetCrs(e.target.value)}
          className="geo-input rounded-lg px-3 py-2 text-xs font-mono text-[#C49BFF] disabled:opacity-60"
        />
        <button
          type="submit"
          disabled={creating}
          className="geo-btn-primary flex items-center justify-center gap-1.5 rounded-lg px-3 py-2 text-xs font-semibold disabled:opacity-60"
        >
          {creating ? (
            <>
              <Loader2 className="h-4 w-4 animate-spin" /> Creating...
            </>
          ) : (
            <>
              <Plus className="h-4 w-4" /> Create Project
            </>
          )}
        </button>
        <input
          disabled={creating}
          placeholder="Optional notes / UAV flight details"
          value={description}
          onChange={(e) => setDescription(e.target.value)}
          className="lg:col-span-5 geo-input rounded-lg px-3 py-2 text-xs disabled:opacity-60"
        />
      </form>

      {successMsg && (
        <div className="rounded-lg border border-emerald-500/40 bg-emerald-950/40 px-3 py-2 text-xs text-emerald-200">
          {successMsg}
        </div>
      )}

      {err && (
        <div className="rounded-lg border border-red-500/40 bg-red-950/40 px-3 py-2 text-xs text-red-200">
          {err}
        </div>
      )}

      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        {projects.map((p) => {
          const isActive = activeProject?.id === p.id;
          return (
            <div
              key={p.id}
              onClick={() => onSelectProject(p)}
              className={`cursor-pointer rounded-2xl p-4 transition ${
                isActive
                  ? "geo-panel-beige ring-2 ring-[#8B45F7]/70"
                  : "geo-panel hover:border-[#E9E2D3]/30"
              }`}
            >
              <div className="flex items-start justify-between gap-2">
                <div className="min-w-0">
                  <div className="flex items-center gap-2">
                    <span
                      className={`font-semibold text-sm truncate ${
                        isActive ? "text-[#13211C]" : "text-[#F3EFE6]"
                      }`}
                    >
                      {p.name}
                    </span>
                    {isActive && <CheckCircle2 className="h-4 w-4 text-[#8B45F7] shrink-0" />}
                  </div>
                  <div
                    className={`text-xs mt-0.5 ${
                      isActive ? "text-[#3B5248]" : "text-[#C9C1B1]"
                    }`}
                  >
                    {p.study_area} • {p.location} •{" "}
                    <span
                      className={`font-mono font-semibold ${
                        isActive ? "text-[#5C1EC2]" : "text-[#C49BFF]"
                      }`}
                    >
                      {p.target_crs}
                    </span>
                  </div>
                </div>
                <button
                  onClick={(e) => {
                    e.stopPropagation();
                    handleDelete(p.id);
                  }}
                  className={`p-1 transition ${
                    isActive
                      ? "text-[#4D655B] hover:text-red-700"
                      : "text-[#B8AF9C] hover:text-red-300"
                  }`}
                  title="Delete project"
                >
                  <Trash2 className="h-4 w-4" />
                </button>
              </div>
              <div className="mt-3 flex flex-wrap gap-2 text-[11px]">
                <span
                  className={`rounded-md px-2.5 py-0.5 ${
                    isActive
                      ? "bg-[#263F36]/12 text-[#182922]"
                      : "bg-[#182922] text-[#E9E2D3] border border-[#E9E2D3]/14"
                  }`}
                >
                  Datasets: <b>{p.dataset_count}</b>
                </span>
                <span
                  className={`rounded-md px-2.5 py-0.5 ${
                    isActive
                      ? "bg-[#263F36]/12 text-[#182922]"
                      : "bg-[#182922] text-[#E9E2D3] border border-[#E9E2D3]/14"
                  }`}
                >
                  Runs: <b>{p.run_count}</b>
                </span>
                <span
                  className={`rounded-md px-2.5 py-0.5 ${
                    isActive
                      ? "bg-[#8B45F7]/15 text-[#5C1EC2] font-semibold"
                      : "bg-[#8B45F7]/15 text-[#C49BFF] border border-[#8B45F7]/30"
                  }`}
                >
                  Mapped Parcels: <b>{p.mapped_parcels}</b>
                </span>
                {p.latest_run_status && (
                  <span
                    className={`rounded-md px-2.5 py-0.5 ${
                      isActive
                        ? "bg-[#263F36] text-[#E9E2D3]"
                        : "bg-[#182922] text-[#D5CCB9] border border-[#E9E2D3]/14"
                    }`}
                  >
                    Latest: <b>{p.latest_run_status}</b>
                  </span>
                )}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
};
