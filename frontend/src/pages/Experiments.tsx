import React, { useEffect, useState } from "react";
import { FlaskConical, Play } from "lucide-react";
import { PageHeader } from "../components/CommandPrimitives";
import { api } from "../services/api";
import { DatasetDTO, ProjectDTO, RunDTO } from "../types";

interface Props {
  activeProject: ProjectDTO | null;
  activeRun: RunDTO | null;
}

export const Experiments: React.FC<Props> = ({ activeProject, activeRun }) => {
  const [datasets, setDatasets] = useState<DatasetDTO[]>([]);
  const [experiments, setExperiments] = useState<any[]>([]);
  const [orthoId, setOrthoId] = useState<number | "">("");
  const [legId, setLegId] = useState<number | "">("");
  const [gtId, setGtId] = useState<number | "">("");
  const [areaBOrthoId, setAreaBOrthoId] = useState<number | "">("");
  const [running, setRunning] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  const load = async (resetSelection = false) => {
    if (!activeProject) return;
    try {
      const [ds, exps] = await Promise.all([
        api.listDatasets(activeProject.id),
        api.listExperiments(activeProject.id),
      ]);
      setDatasets(ds);
      setExperiments(exps);
      const o = ds.find((d) => d.dataset_kind === "orthophoto" && d.georeferenced);
      const l = ds.find((d) => d.dataset_kind === "legacy_cadastral");
      const g = ds.find((d) => d.dataset_kind === "ground_truth");
      if (resetSelection) {
        setOrthoId(o ? o.id : "");
        setLegId(l ? l.id : "");
        setGtId(g ? g.id : "");
        setAreaBOrthoId("");
      } else {
        if (!orthoId && o) setOrthoId(o.id);
        if (!legId && l) setLegId(l.id);
        if (!gtId && g) setGtId(g.id);
      }
    } catch (e: any) {
      setErr(e?.message || "Failed to load experiments.");
    }
  };

  useEffect(() => {
    setErr(null);
    load(true);
  }, [activeProject?.id]);

  const handleRunSuite = async () => {
    if (!activeProject || !orthoId) return;
    setRunning(true);
    setErr(null);
    try {
      await api.runExperiment(activeProject.id, {
        name: "Ablation & Baseline Benchmark",
        orthophoto_dataset_id: Number(orthoId),
        legacy_dataset_id: legId ? Number(legId) : null,
        ground_truth_dataset_id: gtId ? Number(gtId) : null,
        study_area_b_orthophoto_id: areaBOrthoId ? Number(areaBOrthoId) : null,
        seed: 42,
      });
      await load();
    } catch (e: any) {
      setErr(e.message);
    } finally {
      setRunning(false);
    }
  };

  const runEval = activeRun?.summary_json?.evaluation;

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Scientific Benchmarking"
        title="Research Evaluation, Baselines &amp; Ablation Suite"
        subtitle="Compare (a) Canny+Hough, (b) Segmentation Only, (c) Segmentation+RF, (d) Full System + Ablations, and Domain Adaptation."
      />

      {/* Latest Run Ground-Truth Evaluation Status */}
      <div className="geo-panel rounded-2xl p-5 space-y-3">
        <div className="text-sm font-semibold text-[#F3EFE6]">Active Run Ground-Truth Accuracy</div>
        {!runEval ? (
          <div className="text-xs text-[#C9C1B1]">No completed pipeline run selected.</div>
        ) : !runEval.available ? (
          <div className="rounded-xl border border-amber-500/40 bg-amber-950/35 p-3 text-xs text-amber-200">
            <b>{runEval.status}</b> — {runEval.required_file}
          </div>
        ) : (
          <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-7 gap-2.5 text-xs">
            {[
              ["IoU", runEval.metrics.area_iou],
              ["Precision", runEval.metrics.precision],
              ["Recall", runEval.metrics.recall],
              ["F1", runEval.metrics.f1],
              ["Boundary F1 @0.5m", runEval.metrics.boundary_f1_0_5m],
              ["Boundary F1 @1.0m", runEval.metrics.boundary_f1_1_0m],
              ["RMSE (m)", runEval.metrics.rmse_m ?? "N/A"],
            ].map(([k, v]) => (
              <div key={String(k)} className="geo-panel-beige rounded-xl p-3">
                <div className="text-[10px] uppercase text-[#4D655B]">{k}</div>
                <div className="mt-1 text-lg font-bold text-[#5C1EC2]">{v}</div>
              </div>
            ))}
          </div>
        )}
      </div>

      {/* Experiment Runner */}
      {activeProject && (
        <div className="geo-panel rounded-2xl p-5 space-y-3 text-xs">
          <div className="flex items-center gap-2 text-sm font-semibold text-[#F3EFE6]">
            <FlaskConical className="h-4 w-4 text-[#C49BFF]" /> Run Comparative &amp; Ablation Experiment
          </div>
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
            <select
              value={orthoId}
              onChange={(e) => setOrthoId(e.target.value ? Number(e.target.value) : "")}
              className="geo-input rounded-lg px-2.5 py-2"
            >
              <option value="">-- Primary Orthophoto --</option>
              {datasets.filter((d) => d.dataset_kind === "orthophoto" && d.georeferenced).map((d) => (
                <option key={d.id} value={d.id}>{d.name}</option>
              ))}
            </select>
            <select
              value={legId}
              onChange={(e) => setLegId(e.target.value ? Number(e.target.value) : "")}
              className="geo-input rounded-lg px-2.5 py-2"
            >
              <option value="">-- Legacy Map (Optional) --</option>
              {datasets.filter((d) => d.dataset_kind === "legacy_cadastral").map((d) => (
                <option key={d.id} value={d.id}>{d.name}</option>
              ))}
            </select>
            <select
              value={gtId}
              onChange={(e) => setGtId(e.target.value ? Number(e.target.value) : "")}
              className="geo-input rounded-lg px-2.5 py-2"
            >
              <option value="">-- Ground Truth (Optional) --</option>
              {datasets.filter((d) => d.dataset_kind === "ground_truth").map((d) => (
                <option key={d.id} value={d.id}>{d.name}</option>
              ))}
            </select>
            <select
              value={areaBOrthoId}
              onChange={(e) => setAreaBOrthoId(e.target.value ? Number(e.target.value) : "")}
              className="geo-input rounded-lg px-2.5 py-2"
            >
              <option value="">-- Study Area B (Domain Adaptation Optional) --</option>
              {datasets.filter((d) => d.dataset_kind === "orthophoto" && d.georeferenced).map((d) => (
                <option key={d.id} value={d.id}>{d.name}</option>
              ))}
            </select>
          </div>
          <button
            onClick={handleRunSuite}
            disabled={running || !orthoId}
            className="geo-btn-primary inline-flex items-center gap-2 rounded-lg px-4 py-2 font-semibold"
          >
            <Play className="h-4 w-4" /> {running ? "Running Experiments (may take ~15-30s)..." : "Execute Benchmark & Ablations"}
          </button>
          {err && <div className="text-red-300">{err}</div>}
        </div>
      )}

      {/* Experiment Results Tables */}
      {experiments.map((exp) => (
        <div key={exp.id} className="geo-panel rounded-2xl p-5 space-y-3">
          <div className="flex flex-wrap justify-between gap-2 text-xs">
            <span className="font-semibold text-[#F3EFE6] text-sm">{exp.name} (#{exp.id})</span>
            <span className="text-[#C9C1B1]">{exp.description}</span>
          </div>
          <div className="overflow-x-auto rounded-xl geo-inset p-2">
            <table className="w-full text-xs text-left text-[#E9E2D3]">
              <thead className="border-b border-[#E9E2D3]/14 text-[#C9C1B1]">
                <tr>
                  <th className="py-1.5 px-2">Method / Ablation</th>
                  <th className="px-2">Engine</th>
                  <th className="px-2">Runtime (s)</th>
                  <th className="px-2">Parcels</th>
                  <th className="px-2">Area IoU</th>
                  <th className="px-2">F1</th>
                  <th className="px-2">BF1 @0.5m</th>
                  <th className="px-2">BF1 @1.0m</th>
                  <th className="px-2">Post Disp (m)</th>
                </tr>
              </thead>
              <tbody>
                {(exp.results || []).map((r: any) => {
                  const ev = r.metrics?.evaluation;
                  const m = ev?.metrics;
                  const al = r.metrics?.alignment_summary;
                  return (
                    <tr key={r.id} className="border-b border-[#E9E2D3]/10">
                      <td className="py-1.5 px-2 font-medium text-[#F3EFE6]">{r.label}</td>
                      <td className="px-2 font-mono text-[11px] text-[#C49BFF]">{r.execution_mode}</td>
                      <td className="px-2">{r.runtime_sec}</td>
                      <td className="px-2">{r.metrics?.parcel_count ?? "—"}</td>
                      <td className="px-2">{ev?.available ? m?.area_iou : "Unavailable (GT required)"}</td>
                      <td className="px-2">{ev?.available ? m?.f1 : "—"}</td>
                      <td className="px-2">{ev?.available ? m?.boundary_f1_0_5m : "—"}</td>
                      <td className="px-2">{ev?.available ? m?.boundary_f1_1_0m : "—"}</td>
                      <td className="px-2">{al ? al.post_mean_displacement_m : "—"}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      ))}
    </div>
  );
};
