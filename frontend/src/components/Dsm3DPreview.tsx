import React, { useEffect, useRef, useState } from "react";

interface Props {
  dsmData: {
    available: boolean;
    grid_size?: number;
    min_elevation_m?: number;
    max_elevation_m?: number;
    max_relative_height_m?: number;
    heights?: number[][];
    message?: string;
  } | null;
}

export const Dsm3DPreview: React.FC<Props> = ({ dsmData }) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [yawDeg, setYawDeg] = useState(38);
  const [exaggeration, setExaggeration] = useState(2.2);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !dsmData?.available || !dsmData.heights) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const heights = dsmData.heights;
    const n = heights.length;
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = "#15241E";
    ctx.fillRect(0, 0, w, h);

    const rad = (yawDeg * Math.PI) / 180;
    const cosY = Math.cos(rad);
    const sinY = Math.sin(rad);
    const maxH = Math.max(dsmData.max_relative_height_m || 1, 1);
    const cell = 6.2;

    const project = (gx: number, gy: number, gz: number) => {
      const cx = gx - n / 2;
      const cy = gy - n / 2;
      const rx = cx * cosY - cy * sinY;
      const ry = cx * sinY + cy * cosY;
      const sx = w / 2 + rx * cell;
      const sy = h * 0.56 + ry * cell * 0.52 - gz * exaggeration * 3.5;
      return [sx, sy];
    };

    for (let y = 0; y < n - 1; y++) {
      for (let x = 0; x < n - 1; x++) {
        const z = heights[y][x];
        const [sx, sy] = project(x, y, z);
        const [sx1, sy1] = project(x + 1, y, heights[y][x + 1]);
        const [sx2, sy2] = project(x, y + 1, heights[y + 1][x]);

        const norm = Math.min(z / maxH, 1);
        const r = Math.round(70 + norm * 163);
        const g = Math.round(130 + norm * 96);
        const b = Math.round(115 + (1 - Math.abs(norm - 0.5) * 1.6) * 125);

        ctx.strokeStyle = `rgb(${r},${g},${b})`;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(sx, sy);
        ctx.lineTo(sx1, sy1);
        ctx.moveTo(sx, sy);
        ctx.lineTo(sx2, sy2);
        ctx.stroke();
      }
    }
  }, [dsmData, yawDeg, exaggeration]);

  if (!dsmData || !dsmData.available) {
    return (
      <div className="rounded-lg border border-slate-700 bg-slate-900/70 p-4 text-xs text-slate-400">
        {dsmData?.message || "Upload a DSM/nDSM raster to enable lightweight 3D elevation & building height preview."}
      </div>
    );
  }

  return (
    <div className="space-y-2">
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-300">
        <span>
          Elevation Range: <b>{dsmData.min_elevation_m} m</b> – <b>{dsmData.max_elevation_m} m</b> (nDSM max:{" "}
          <b>{dsmData.max_relative_height_m} m</b>)
        </span>
        <div className="flex items-center gap-3">
          <label className="flex items-center gap-1">
            Yaw
            <input type="range" min={10} max={80} value={yawDeg} onChange={(e) => setYawDeg(Number(e.target.value))} />
          </label>
          <label className="flex items-center gap-1">
            Z-Scale
            <input
              type="range"
              min={1}
              max={5}
              step={0.2}
              value={exaggeration}
              onChange={(e) => setExaggeration(Number(e.target.value))}
            />
          </label>
        </div>
      </div>
      <canvas ref={canvasRef} width={520} height={280} className="w-full rounded-lg border border-slate-700" />
    </div>
  );
};
