import React from "react";
import { Bar, BarChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";

interface Props {
  classification: Record<string, any> | undefined;
  segmentation: Record<string, any> | undefined;
}

export const ExplainabilityPanel: React.FC<Props> = ({ classification, segmentation }) => {
  if (!classification) {
    return <div className="text-xs text-slate-400">Run pipeline to inspect Random Forest feature importances.</div>;
  }

  const importances: Record<string, number> = classification.feature_importances || {};
  const topFeatures = Object.entries(importances)
    .sort((a, b) => b[1] - a[1])
    .slice(0, 10)
    .map(([name, value]) => ({ name, importance: Number((value * 100).toFixed(2)) }));

  const counts: Record<string, number> = classification.class_counts || {};

  return (
    <div className="space-y-4">
      <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 text-xs">
        <div className="geo-panel-beige rounded-xl p-3">
          <div className="text-[11px] font-medium text-[#3B5248]">Kept Parcel Candidates</div>
          <div className="mt-1 text-xl font-bold text-[#5C1EC2]">
            {classification.kept_parcel_related_count ?? 0}
          </div>
        </div>
        <div className="geo-panel-beige rounded-xl p-3">
          <div className="text-[11px] font-medium text-[#3B5248]">Rejected (Roads/Trees/Noise)</div>
          <div className="mt-1 text-xl font-bold text-amber-800">
            {classification.rejected_noise_or_occluder_count ?? 0}
          </div>
        </div>
      </div>

      <div className="geo-inset rounded-xl p-3 text-xs text-[#D5CCB9] space-y-1.5">
        <div>
          <span className="text-[#B8AF9C]">Segmentation Engine: </span>
          <span className="font-mono text-[#C49BFF]">{segmentation?.execution_mode || "unknown"}</span>
          {!segmentation?.sam_used && (
            <span className="ml-2 rounded bg-amber-950/70 px-1.5 py-0.5 text-[10px] text-amber-200 border border-amber-500/40">
              Fallback Active
            </span>
          )}
        </div>
        <div>
          <span className="text-[#B8AF9C]">RF Model: </span>
          <span className="font-mono text-[#F3EFE6]">{classification.model_version}</span>
        </div>
      </div>

      <div>
        <div className="text-xs font-semibold text-[#F3EFE6] mb-2">Top 10 Random Forest Feature Importances (%)</div>
        <div className="h-52 w-full geo-inset rounded-xl p-2">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={topFeatures} layout="vertical" margin={{ left: 20, right: 12 }}>
              <XAxis type="number" tick={{ fill: "#B8AF9C", fontSize: 10 }} />
              <YAxis dataKey="name" type="category" width={95} tick={{ fill: "#E9E2D3", fontSize: 10 }} />
              <Tooltip
                contentStyle={{
                  backgroundColor: "#1B2E27",
                  borderColor: "rgba(233,226,211,0.22)",
                  color: "#E9E2D3",
                  fontSize: 11,
                }}
              />
              <Bar dataKey="importance" fill="#8B45F7" radius={[0, 4, 4, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      <div>
        <div className="text-xs font-semibold text-[#F3EFE6] mb-1.5">Mask Classification Counts</div>
        <div className="flex flex-wrap gap-1.5">
          {Object.entries(counts).map(([cls, cnt]) => (
            <span
              key={cls}
              className="rounded-md bg-[#192B24] border border-[#E9E2D3]/18 px-2.5 py-1 text-[11px] text-[#E9E2D3]"
            >
              {cls}: <b className="text-[#C49BFF]">{cnt}</b>
            </span>
          ))}
        </div>
      </div>
    </div>
  );
};
