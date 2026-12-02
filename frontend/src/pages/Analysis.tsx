import React from "react";
import { BarChart3 } from "lucide-react";
import { Bar, BarChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { EmptyState, MetricCard, PageHeader } from "../components/CommandPrimitives";
import { RunDTO } from "../types";

export const Analysis: React.FC<{ activeRun: RunDTO | null }> = ({ activeRun }) => {
  if (!activeRun || !activeRun.summary_json) {
    return (
      <EmptyState
        icon={BarChart3}
        title="No Completed Run Selected"
        description="Select or execute a pipeline run to inspect parcel geometric quality metrics and manual digitization time savings."
      />
    );
  }

  const qual = activeRun.summary_json.quality || {};
  const hitl = activeRun.summary_json.hitl || {};
  const clsCounts = activeRun.summary_json.classification?.class_counts || {};
  const classData = Object.entries(clsCounts).map(([name, count]) => ({ name, count }));

  const timeCompare = [
    { method: "Automated AI Pipeline", seconds: hitl.automated_runtime_sec ?? 0 },
    { method: "Manual Digitization Baseline (240s/parcel)", seconds: hitl.manual_baseline_sec ?? 0 },
  ];

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Geometric &amp; Operational Efficiency"
        title="Parcel Geometric Quality &amp; Efficiency Analysis"
        subtitle="Transparent geometric metrics (compactness, rectangularity, elongation) and documented manual-time baseline."
      />

      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <MetricCard
          label="Total Mapped Area"
          value={`${qual.total_area_sqm ?? 0} m²`}
          tone="beige"
          accent="olive"
        />
        <MetricCard
          label="Mean Compactness"
          value={qual.mean_compactness ?? 0}
          tone="beige"
          accent="purple"
        />
        <MetricCard
          label="Mean Rectangularity"
          value={qual.mean_rectangularity ?? 0}
          tone="olive"
          accent="purple"
        />
        <MetricCard
          label="Estimated Time Saved"
          value={`${hitl.time_saved_sec ?? 0} s`}
          context={`${hitl.time_saved_pct ?? 0}% vs manual baseline`}
          tone="olive"
          accent="warning"
        />
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div className="geo-panel rounded-2xl p-5 space-y-3">
          <div className="text-sm font-semibold text-[#F3EFE6]">Land-Cover Feature Classification Breakdown</div>
          <div className="h-56 w-full geo-inset rounded-xl p-2">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={classData}>
                <XAxis dataKey="name" tick={{ fill: "#B8AF9C", fontSize: 10 }} />
                <YAxis tick={{ fill: "#B8AF9C", fontSize: 10 }} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#1B2E27",
                    borderColor: "rgba(233,226,211,0.22)",
                    color: "#E9E2D3",
                    fontSize: 11,
                  }}
                />
                <Bar dataKey="count" fill="#8B45F7" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="geo-panel rounded-2xl p-5 space-y-3">
          <div className="text-sm font-semibold text-[#F3EFE6]">Automated Runtime vs. Manual Digitization Baseline</div>
          <div className="h-56 w-full geo-inset rounded-xl p-2">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={timeCompare}>
                <XAxis dataKey="method" tick={{ fill: "#B8AF9C", fontSize: 10 }} />
                <YAxis tick={{ fill: "#B8AF9C", fontSize: 10 }} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#1B2E27",
                    borderColor: "rgba(233,226,211,0.22)",
                    color: "#E9E2D3",
                    fontSize: 11,
                  }}
                />
                <Bar dataKey="seconds" fill="#E9E2D3" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      <div className="geo-panel rounded-2xl p-5 space-y-3">
        <div className="text-sm font-semibold text-[#F3EFE6]">Spatial Block Quality Summary</div>
        <div className="overflow-x-auto rounded-xl geo-inset p-2">
          <table className="w-full text-xs text-left text-[#E9E2D3]">
            <thead className="border-b border-[#E9E2D3]/14 text-[#C9C1B1]">
              <tr>
                <th className="py-1.5 px-2">Block ID</th>
                <th className="px-2">Parcels</th>
                <th className="px-2">Total Area (m²)</th>
                <th className="px-2">Mean Compactness</th>
                <th className="px-2">Mean Rectangularity</th>
                <th className="px-2">Mean Elongation</th>
              </tr>
            </thead>
            <tbody>
              {(qual.blocks || []).map((b: any) => (
                <tr key={b.block_id} className="border-b border-[#E9E2D3]/10">
                  <td className="py-1.5 px-2 font-mono text-[#C49BFF]">{b.block_id}</td>
                  <td className="px-2">{b.parcel_count}</td>
                  <td className="px-2">{b.total_area_sqm}</td>
                  <td className="px-2">{b.mean_compactness}</td>
                  <td className="px-2">{b.mean_rectangularity}</td>
                  <td className="px-2">{b.mean_elongation}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
