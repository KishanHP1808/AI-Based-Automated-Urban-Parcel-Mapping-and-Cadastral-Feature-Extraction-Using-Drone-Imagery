import React, { useEffect, useState } from "react";
import { Compass } from "lucide-react";
import { Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { EmptyState, MetricCard, PageHeader } from "../components/CommandPrimitives";
import { api } from "../services/api";
import { RunDTO } from "../types";

export const Alignment: React.FC<{ activeRun: RunDTO | null }> = ({ activeRun }) => {
  const [data, setData] = useState<any>(null);

  useEffect(() => {
    if (!activeRun?.id) return;
    api.getAlignment(activeRun.id).then(setData).catch(() => setData(null));
  }, [activeRun?.id]);

  if (!activeRun) {
    return (
      <EmptyState
        icon={Compass}
        title="No Alignment Run Available"
        description="Run the pipeline with a legacy cadastral dataset to inspect Coarse → ICP → Hierarchical LSA alignment telemetry."
      />
    );
  }

  const summary = data?.summary || activeRun.summary_json?.alignment || {};
  const history = summary.icp_convergence_history || [];
  const logs = data?.logs || [];

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Geometric Registration"
        title="Multi-Stage Cadastral Alignment (Coarse → ICP → Hierarchical LSA)"
        subtitle="Adapted from Suwardhi et al. (2025) & Mirzapour et al. (2026) residual and outlier suppression analysis."
      />

      <div className="grid grid-cols-2 lg:grid-cols-5 gap-3">
        <MetricCard
          label="Pre Mean Displacement"
          value={`${summary.pre_mean_displacement_m ?? "N/A"} m`}
          tone="olive"
          accent="warning"
        />
        <MetricCard
          label="Post Mean Displacement"
          value={`${summary.post_mean_displacement_m ?? "N/A"} m`}
          tone="beige"
          accent="purple"
        />
        <MetricCard
          label="Pre Boundary RMSE"
          value={`${summary.pre_rmse_m ?? "N/A"} m`}
          tone="olive"
          accent="olive"
        />
        <MetricCard
          label="Post Boundary RMSE"
          value={`${summary.post_rmse_m ?? "N/A"} m`}
          tone="beige"
          accent="purple"
        />
        <MetricCard
          label="LSA Outliers Suppressed"
          value={summary.outliers_suppressed ?? 0}
          tone="olive"
          accent="danger"
        />
      </div>

      {history.length > 0 && (
        <div className="geo-panel rounded-2xl p-5 space-y-3">
          <div className="text-sm font-semibold text-[#F3EFE6]">ICP Registration Convergence Curve</div>
          <div className="h-60 w-full geo-inset rounded-xl p-2">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={history}>
                <XAxis dataKey="iteration" tick={{ fill: "#B8AF9C", fontSize: 11 }} />
                <YAxis tick={{ fill: "#B8AF9C", fontSize: 11 }} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#1B2E27",
                    borderColor: "rgba(233,226,211,0.22)",
                    color: "#E9E2D3",
                    fontSize: 12,
                  }}
                />
                <Line type="monotone" dataKey="rmse_m" stroke="#8B45F7" strokeWidth={2.5} name="RMSE (m)" />
                <Line type="monotone" dataKey="mean_dist_m" stroke="#E9E2D3" strokeWidth={2} name="Mean Dist (m)" />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}

      <div className="geo-panel rounded-2xl p-5 space-y-3">
        <div className="text-sm font-semibold text-[#F3EFE6]">Stage-by-Stage Transformation &amp; LSA Logs</div>
        {logs.length === 0 ? (
          <div className="text-xs text-[#C9C1B1]">
            No alignment stages logged (legacy cadastral map may not have been supplied).
          </div>
        ) : (
          <div className="space-y-2.5">
            {logs.map((l: any) => (
              <div key={l.id} className="geo-inset rounded-xl p-3 text-xs space-y-1">
                <div className="flex flex-wrap justify-between gap-2 font-semibold text-[#C49BFF]">
                  <span>{l.stage}</span>
                  <span>
                    RMSE: {l.checkpoint_rmse_m} m | Mean Shift: {l.post_mean_displacement_m} m
                  </span>
                </div>
                <div className="text-[#E9E2D3]">{l.residuals?.notes}</div>
                <div className="font-mono text-[10px] text-[#B8AF9C] overflow-x-auto">
                  Matrix: {JSON.stringify(l.transform_matrix)}
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
};
