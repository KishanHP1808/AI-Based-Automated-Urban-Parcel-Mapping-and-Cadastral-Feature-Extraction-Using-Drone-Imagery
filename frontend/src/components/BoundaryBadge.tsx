import React from "react";
import { BOUNDARY_STATE_META, BoundaryState } from "../types";

export const BoundaryBadge: React.FC<{ state: string }> = ({ state }) => {
  const key = (state in BOUNDARY_STATE_META ? state : "ai_detected") as BoundaryState;
  const meta = BOUNDARY_STATE_META[key];
  return (
    <span
      className="inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 text-xs font-medium border"
      style={{
        borderColor: meta.color,
        backgroundColor: `${meta.color}22`,
        color: "#F3EFE6",
      }}
      title={meta.description}
    >
      <span
        className="h-2 w-4 rounded-sm"
        style={{
          backgroundColor: meta.dashed ? "transparent" : meta.color,
          borderBottom: meta.dashed ? `2px dashed ${meta.color}` : "none",
        }}
      />
      {meta.label}
    </span>
  );
};

export const BoundaryLegend: React.FC = () => (
  <div className="space-y-1.5 text-xs">
    {(Object.keys(BOUNDARY_STATE_META) as BoundaryState[]).map((k) => {
      const m = BOUNDARY_STATE_META[k];
      return (
        <div key={k} className="flex items-start gap-2">
          <span
            className="mt-1 inline-block h-2.5 w-5 shrink-0 rounded-sm"
            style={{
              backgroundColor: m.dashed ? "transparent" : m.color,
              border: `2px ${m.dashed ? "dashed" : "solid"} ${m.color}`,
            }}
          />
          <div>
            <div className="font-medium text-slate-200">{m.label}</div>
            <div className="text-[11px] text-slate-400">{m.description}</div>
          </div>
        </div>
      );
    })}
  </div>
);
