import React, { useState } from "react";
import { Download, FileSpreadsheet, FileText, Package } from "lucide-react";
import { EmptyState, PageHeader } from "../components/CommandPrimitives";
import { api } from "../services/api";
import { RunDTO } from "../types";

export const Reports: React.FC<{ activeRun: RunDTO | null }> = ({ activeRun }) => {
  const [err, setErr] = useState<string | null>(null);

  if (!activeRun || activeRun.status !== "completed") {
    return (
      <EmptyState
        icon={Package}
        title="No Completed Run Ready for Export"
        description="Complete a pipeline run to download QGIS-ready GIS export bundles and 20-section PDF/CSV audit reports."
      />
    );
  }

  const handleDownload = async (path: string, filename: string) => {
    setErr(null);
    try {
      await api.downloadBlob(path, filename);
    } catch (e: any) {
      setErr(e.message);
    }
  };

  const exportsManifest = activeRun.summary_json?.exports?.manifest;

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Deliverables &amp; Compliance Dossiers"
        title="GIS Exports &amp; Automated Cadastral Reports"
        subtitle="All exports preserve CRS, persistent parcel IDs, 5 boundary states, and the mandatory non-legal advisory disclaimer."
      />

      {err && (
        <div className="rounded-lg border border-red-500/40 bg-red-950/40 px-3 py-2 text-xs text-red-200">
          {err}
        </div>
      )}

      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        <div className="geo-panel rounded-2xl p-5 space-y-3 flex flex-col justify-between">
          <div className="space-y-2">
            <div className="flex items-center gap-2 text-sm font-semibold text-[#F3EFE6]">
              <Package className="h-5 w-5 text-[#C49BFF]" /> Full GIS Export Bundle (ZIP)
            </div>
            <p className="text-xs text-[#C9C1B1] leading-relaxed">
              Includes GeoJSON, ESRI Shapefile (.shp/.shx/.dbf/.prj/.cpg), GeoPackage (.gpkg), KML, CSV, GeoTIFF, and QGIS .qml styles.
            </p>
          </div>
          <button
            onClick={() => handleDownload(`/runs/${activeRun.id}/exports/zip`, `RUN-${activeRun.id}_cadastral_bundle.zip`)}
            className="geo-btn-primary w-full inline-flex items-center justify-center gap-2 rounded-lg py-2 text-xs font-semibold"
          >
            <Download className="h-4 w-4" /> Download ZIP Bundle
          </button>
        </div>

        <div className="geo-panel-beige rounded-2xl p-5 space-y-3 flex flex-col justify-between">
          <div className="space-y-2">
            <div className="flex items-center gap-2 text-sm font-semibold text-[#13211C]">
              <FileText className="h-5 w-5 text-[#8B45F7]" /> 20-Section Job Audit Report (PDF)
            </div>
            <p className="text-xs text-[#3B5248] leading-relaxed">
              Comprehensive land-record &amp; scientific audit covering CRS, SAM/fallback mode, ICP/LSA residuals, encroachments, uncertainty, and field checklist.
            </p>
          </div>
          <button
            onClick={() => handleDownload(`/runs/${activeRun.id}/reports/pdf`, `RUN-${activeRun.id}_report.pdf`)}
            className="geo-btn-primary w-full inline-flex items-center justify-center gap-2 rounded-lg py-2 text-xs font-semibold"
          >
            <Download className="h-4 w-4" /> Download PDF Report
          </button>
        </div>

        <div className="geo-panel rounded-2xl p-5 space-y-3 flex flex-col justify-between">
          <div className="space-y-2">
            <div className="flex items-center gap-2 text-sm font-semibold text-[#F3EFE6]">
              <FileSpreadsheet className="h-5 w-5 text-[#C49BFF]" /> Parcel Register Summary (CSV)
            </div>
            <p className="text-xs text-[#C9C1B1] leading-relaxed">
              Tabular parcel register with persistent IDs, blocks, boundary states, areas, perimeters, compactness, and rectangularity.
            </p>
          </div>
          <button
            onClick={() => handleDownload(`/runs/${activeRun.id}/reports/csv`, `RUN-${activeRun.id}_parcels.csv`)}
            className="geo-btn-secondary w-full inline-flex items-center justify-center gap-2 rounded-lg py-2 text-xs font-semibold"
          >
            <Download className="h-4 w-4 text-[#C49BFF]" /> Download CSV Summary
          </button>
        </div>
      </div>

      {exportsManifest && (
        <div className="geo-panel rounded-2xl p-5 space-y-2.5 text-xs">
          <div className="font-semibold text-[#F3EFE6]">Export Manifest ({exportsManifest.dataset_tag})</div>
          <div className="text-amber-300">{exportsManifest.legal_disclaimer}</div>
          <div className="flex flex-wrap gap-1.5 pt-1">
            {(exportsManifest.files || []).map((f: string) => (
              <span
                key={f}
                className="geo-inset rounded-md px-2.5 py-1 font-mono text-[11px] text-[#E9E2D3]"
              >
                {f}
              </span>
            ))}
          </div>
        </div>
      )}
    </div>
  );
};
