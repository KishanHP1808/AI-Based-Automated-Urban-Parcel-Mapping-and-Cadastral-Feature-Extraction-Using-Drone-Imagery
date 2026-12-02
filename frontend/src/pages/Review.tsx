import React, { useEffect, useState } from "react";
import { AlertTriangle, CheckCircle2, ShieldAlert } from "lucide-react";
import { EmptyState, MetricCard, PageHeader } from "../components/CommandPrimitives";
import { api } from "../services/api";
import { RunDTO } from "../types";

interface Props {
  activeRun: RunDTO | null;
  onNavigate: (tab: string) => void;
}

export const Review: React.FC<Props> = ({ activeRun, onNavigate }) => {
  const [mismatches, setMismatches] = useState<any[]>([]);
  const [filterType, setFilterType] = useState("ALL");
  const [err, setErr] = useState<string | null>(null);

  const load = async () => {
    if (!activeRun?.id) return;
    setErr(null);
    try {
      setMismatches(await api.listMismatches(activeRun.id));
    } catch (ex: any) {
      setErr(ex?.message || "Failed to load mismatch review queue.");
    }
  };

  useEffect(() => {
    load();
  }, [activeRun?.id]);

  if (!activeRun) {
    return (
      <EmptyState
        icon={AlertTriangle}
        title="No Completed Pipeline Run Selected"
        description="Complete a pipeline run to inspect mismatches, occluded segments, and encroachment alerts."
      />
    );
  }

  const filtered = mismatches.filter((m) => (filterType === "ALL" ? true : m.mismatch_type === filterType));
  const encroachments = mismatches.filter((m) => m.mismatch_type === "Encroachment");
  const occSummary = activeRun.summary_json?.occlusion || {};

  const markStatus = async (id: number, status: string) => {
    setErr(null);
    try {
      await api.updateMismatchStatus(activeRun.id, id, status);
      await load();
    } catch (ex: any) {
      setErr(ex?.message || "Failed to update mismatch status.");
    }
  };

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Human-in-the-Loop Verification"
        title="HITL Review Queue &amp; Encroachment Alerts"
        subtitle="Focus human verification on flagged encroachments, split/merged plots, and occluded boundaries."
        actions={
          <button
            onClick={() => onNavigate("map")}
            className="geo-btn-primary rounded-lg px-3.5 py-2 text-xs font-semibold"
          >
            Open Map Editor
          </button>
        }
      />

      {err && (
        <div className="rounded-lg border border-red-500/40 bg-red-950/40 px-3 py-2 text-xs text-red-200">
          {err}
        </div>
      )}

      <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
        <MetricCard
          label="Encroachment Alerts"
          value={encroachments.length}
          context={`Total Overlap: ${activeRun.summary_json?.error_detection?.total_encroachment_area_sqm ?? 0} sq. m`}
          icon={ShieldAlert}
          tone="olive"
          accent="danger"
        />
        <MetricCard
          label="Occluded / Low-Confidence"
          value={occSummary.occluded_segments ?? 0}
          context={`${occSummary.requires_human_review_segments ?? 0} total segments queued for review`}
          icon={AlertTriangle}
          tone="olive"
          accent="warning"
        />
        <MetricCard
          label="Total Mismatches Detected"
          value={mismatches.length}
          context={`Resolved: ${mismatches.filter((m) => m.status === "resolved").length}`}
          icon={CheckCircle2}
          tone="beige"
          accent="purple"
        />
      </div>

      <div className="geo-panel rounded-2xl p-4 space-y-3">
        <div className="flex flex-wrap gap-2 text-xs">
          {["ALL", "Encroachment", "Split", "Merged", "Shifted", "Resized", "Missing", "Matched"].map((t) => (
            <button
              key={t}
              onClick={() => setFilterType(t)}
              className={`px-3 py-1 rounded-full border font-medium transition ${
                filterType === t
                  ? "bg-[#8B45F7] border-[#A46CF9] text-[#FAF7F1]"
                  : "bg-[#192B24]/75 border-[#E9E2D3]/18 text-[#D5CCB9] hover:border-[#E9E2D3]/35"
              }`}
            >
              {t}
            </button>
          ))}
        </div>

        <div className="overflow-x-auto rounded-xl geo-inset p-2">
          <table className="w-full text-xs text-left text-[#E9E2D3]">
            <thead className="border-b border-[#E9E2D3]/14 text-[#C9C1B1]">
              <tr>
                <th className="py-2 px-2">Code</th>
                <th className="px-2">Type</th>
                <th className="px-2">Severity</th>
                <th className="px-2">Legacy ID</th>
                <th className="px-2">AI ID</th>
                <th className="px-2">IoU</th>
                <th className="px-2">Shift (m)</th>
                <th className="px-2">Area Δ (%)</th>
                <th className="px-2">Encroach (m²)</th>
                <th className="px-2">Status</th>
                <th className="px-2">Suggested Action</th>
              </tr>
            </thead>
            <tbody>
              {filtered.map((m) => (
                <tr key={m.id} className="border-b border-[#E9E2D3]/10">
                  <td className="py-2 px-2 font-mono text-[#F3EFE6]">{m.mismatch_code}</td>
                  <td className="px-2">
                    <span
                      className={`rounded-full px-2 py-0.5 text-[10px] font-semibold border ${
                        m.mismatch_type === "Encroachment"
                          ? "bg-red-950/70 text-red-200 border-red-500/40"
                          : m.mismatch_type === "Matched"
                          ? "bg-emerald-950/70 text-emerald-200 border-emerald-500/40"
                          : "bg-amber-950/70 text-amber-200 border-amber-500/40"
                      }`}
                    >
                      {m.mismatch_type}
                    </span>
                  </td>
                  <td className="px-2">{m.severity}</td>
                  <td className="px-2 font-mono">{m.legacy_parcel_code || "—"}</td>
                  <td className="px-2 font-mono text-[#C49BFF]">{m.ai_parcel_code || "—"}</td>
                  <td className="px-2">{m.iou ?? "—"}</td>
                  <td className="px-2">{m.displacement_m ?? "—"}</td>
                  <td className="px-2">{m.area_diff_pct ?? "—"}</td>
                  <td className="px-2 font-semibold text-red-300">{m.encroachment_area_sqm || 0}</td>
                  <td className="px-2">
                    <button
                      onClick={() => markStatus(m.id, m.status === "resolved" ? "open" : "resolved")}
                      className={`inline-flex items-center gap-1 rounded-md px-2 py-0.5 text-[11px] font-medium border transition ${
                        m.status === "resolved"
                          ? "bg-[#8B45F7]/20 border-[#8B45F7]/45 text-[#FAF7F1]"
                          : "geo-btn-secondary"
                      }`}
                    >
                      <CheckCircle2 className="h-3 w-3" /> {m.status}
                    </button>
                  </td>
                  <td className="px-2 max-w-xs text-[#C9C1B1]">{m.suggested_action}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
