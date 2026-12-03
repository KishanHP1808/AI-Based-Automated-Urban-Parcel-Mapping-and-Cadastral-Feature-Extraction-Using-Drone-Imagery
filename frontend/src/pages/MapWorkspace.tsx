import React, { lazy, Suspense, useEffect, useMemo, useState } from "react";
import {
  CheckCircle,
  Eye,
  FileText,
  Layers,
  Maximize2,
  Minimize2,
  MousePointerClick,
  Scissors,
  Search,
  Undo2,
  GitMerge,
} from "lucide-react";
import { BoundaryBadge, BoundaryLegend } from "../components/BoundaryBadge";
import { EmptyState } from "../components/CommandPrimitives";
import { CadastralMap, LayerVisibility } from "../map/CadastralMap";
import { api } from "../services/api";
import { ProjectDTO, RunDTO } from "../types";

const Dsm3DPreview = lazy(() =>
  import("../components/Dsm3DPreview").then((m) => ({ default: m.Dsm3DPreview }))
);
const ExplainabilityPanel = lazy(() =>
  import("../components/ExplainabilityPanel").then((m) => ({ default: m.ExplainabilityPanel }))
);
const SwipeComparison = lazy(() =>
  import("../components/SwipeComparison").then((m) => ({ default: m.SwipeComparison }))
);
const OpenFreeMapView = lazy(() =>
  import("../map/OpenFreeMapView").then((m) => ({ default: m.OpenFreeMapView }))
);
const OpenLayersMapView = lazy(() =>
  import("../map/OpenLayersMapView").then((m) => ({ default: m.OpenLayersMapView }))
);

const LazyFallback: React.FC<{ label?: string }> = ({ label = "Loading view..." }) => (
  <div className="flex h-[500px] w-full items-center justify-center rounded-2xl border border-[#E9E2D3]/18 bg-[#15241E] text-xs text-[#C9C1B1]">
    {label}
  </div>
);

interface Props {
  activeProject: ProjectDTO | null;
  activeRun: RunDTO | null;
  onSelectRun: (r: RunDTO) => void;
}

export const MapWorkspace: React.FC<Props> = ({ activeProject, activeRun, onSelectRun }) => {
  const [mapBundle, setMapBundle] = useState<any>(null);
  const [dsmData, setDsmData] = useState<any>(null);
  const [editHistory, setEditHistory] = useState<any[]>([]);
  const [runs, setRuns] = useState<RunDTO[]>([]);

  const [opacity, setOpacity] = useState(0.85);
  const [visibility, setVisibility] = useState<LayerVisibility>({
    orthophoto: true,
    parcelsFinal: true,
    legacyCadastral: true,
    autoAdjusted: false,
    boundaries: true,
    inferredOnly: false,
    confidenceHeatmap: false,
    encroachments: true,
    landFeatures: false,
  });

  const [selectedParcel, setSelectedParcel] = useState<any>(null);
  const [notesDraft, setNotesDraft] = useState("");
  const [mergeSelection, setMergeSelection] = useState<string[]>([]);
  const [promptMode, setPromptMode] = useState(false);
  const [splitMode, setSplitMode] = useState(false);
  const [promptFeature, setPromptFeature] = useState<any>(null);
  const [searchTerm, setSearchTerm] = useState("");
  const [fullscreen, setFullscreen] = useState(false);
  const [bottomTab, setBottomTab] = useState<"attributes" | "explain" | "swipe" | "dsm3d" | "history">("attributes");
  const [mapEngine, setMapEngine] = useState<"leaflet" | "maplibre" | "openlayers">("leaflet");
  const [statusMsg, setStatusMsg] = useState<string | null>(null);

  const loadRunData = async (runId: number) => {
    try {
      const [bundle, hist, dsm] = await Promise.all([
        api.getMapBundle(runId),
        api.listEditHistory(runId),
        api.getDsmGrid(runId, 36).catch(() => null),
      ]);
      setMapBundle(bundle);
      setEditHistory(hist);
      setDsmData(dsm);
    } catch (e: any) {
      setStatusMsg(`Failed to load map layers: ${e?.message || "unknown error"}`);
    }
  };

  useEffect(() => {
    if (!activeProject) return;
    let cancelled = false;
    setMapBundle(null);
    setDsmData(null);
    setEditHistory([]);
    setSelectedParcel(null);
    setMergeSelection([]);
    setPromptFeature(null);
    setStatusMsg(null);
    api
      .listRuns(activeProject.id)
      .then(async (list) => {
        if (cancelled) return;
        setRuns(list);
        const completed = list.find((r) => r.status === "completed") || list[0];
        if (completed && (!activeRun || activeRun.project_id !== activeProject.id)) {
          const detailed = await api.getRun(completed.id);
          if (!cancelled) onSelectRun(detailed);
        }
      })
      .catch((e: any) => {
        if (!cancelled) setStatusMsg(`Could not load runs: ${e?.message || "error"}`);
      });
    return () => {
      cancelled = true;
    };
  }, [activeProject?.id]);

  useEffect(() => {
    if (activeRun?.id && activeRun.status === "completed") {
      loadRunData(activeRun.id);
    }
  }, [activeRun?.id, activeRun?.status]);

  const parcelsList: any[] = useMemo(() => {
    const feats = mapBundle?.layers?.parcels_final?.features || [];
    return feats
      .map((f: any) => f.properties)
      .filter((p: any) => {
        if (!searchTerm.trim()) return true;
        const q = searchTerm.toLowerCase();
        return (
          String(p.parcel_code || "").toLowerCase().includes(q) ||
          String(p.block_code || "").toLowerCase().includes(q) ||
          String(p.boundary_state || "").toLowerCase().includes(q)
        );
      });
  }, [mapBundle, searchTerm]);

  const handleSelectParcel = (props: any) => {
    setSelectedParcel(props);
    setNotesDraft(props?.notes || "");
  };

  const handleToggleMerge = (pcode: string) => {
    setMergeSelection((prev) =>
      prev.includes(pcode) ? prev.filter((x) => x !== pcode) : [...prev, pcode]
    );
  };

  const handleUpdateState = async (newState: string, extra: Record<string, any> = {}) => {
    if (!activeRun || !selectedParcel) return;
    setStatusMsg(null);
    try {
      const updated = await api.patchParcel(activeRun.id, selectedParcel.parcel_code, {
        boundary_state: newState,
        notes: notesDraft,
        action: `set_state_${newState}`,
        ...extra,
      });
      setSelectedParcel((prev: any) => ({ ...prev, ...updated }));
      await loadRunData(activeRun.id);
      setStatusMsg(`Updated ${selectedParcel.parcel_code} -> ${newState}`);
    } catch (e: any) {
      setStatusMsg(`Update error: ${e?.message || "request failed"}`);
    }
  };

  const handleGeometryEdited = async (pcode: string, geomWgs84: any) => {
    if (!activeRun) return;
    try {
      await api.patchParcel(activeRun.id, pcode, {
        geometry_wgs84: geomWgs84,
        boundary_state: "manually_verified",
        action: "vertex_edit",
      });
      await loadRunData(activeRun.id);
      setStatusMsg(`Saved vertex edit for ${pcode} (marked manually_verified).`);
    } catch (e: any) {
      setStatusMsg(`Vertex edit error: ${e?.message || "request failed"}`);
    }
  };

  const handleUndo = async () => {
    if (!activeRun || !selectedParcel) return;
    try {
      await api.undoParcelEdit(activeRun.id, selectedParcel.parcel_code);
      await loadRunData(activeRun.id);
      setStatusMsg(`Reverted last edit for ${selectedParcel.parcel_code}.`);
    } catch (e: any) {
      setStatusMsg(e.message);
    }
  };

  const handleMerge = async () => {
    if (!activeRun || mergeSelection.length < 2) return;
    try {
      const res = await api.mergeParcels(activeRun.id, mergeSelection, "HITL manual merge");
      setMergeSelection([]);
      await loadRunData(activeRun.id);
      setStatusMsg(`Merged parcels into ${res.parcel_code} (${res.area_sqm} sq.m).`);
    } catch (e: any) {
      setStatusMsg(`Merge error: ${e?.message || "request failed"}`);
    }
  };

  const handleSplitLineDrawn = async (lineGeom: any) => {
    if (!activeRun || !selectedParcel) {
      setStatusMsg("Select a parcel first before drawing a split cut line.");
      return;
    }
    try {
      const res = await api.splitParcel(activeRun.id, selectedParcel.parcel_code, lineGeom);
      setSplitMode(false);
      await loadRunData(activeRun.id);
      setStatusMsg(`Split parcel into ${res.parcels.join(" & ")}`);
    } catch (e: any) {
      setStatusMsg(`Split error: ${e.message}`);
    }
  };

  const handlePromptClick = async (lat: number, lon: number) => {
    if (!activeRun) return;
    try {
      const res = await api.interactiveSegment(activeRun.id, { lat, lon });
      setPromptFeature(res.feature || null);
      setStatusMsg(
        `AI Prompt Segment (${res.execution_mode}): extracted ${res.area_sqm} sq.m (score ${res.score.toFixed(2)})`
      );
      setPromptMode(false);
    } catch (e: any) {
      setStatusMsg(`Prompt error: ${e.message}`);
    }
  };

  if (!activeProject) {
    return (
      <div className="space-y-4">
        <EmptyState
          icon={Layers}
          title="No Active Study Area Selected"
          description="Select or create a cadastral project from the Projects module to overlay UAV orthophotos and HITL parcel layers, or explore the OpenFreeMap Vector/3D map below."
        />
        <div className="inline-flex rounded-lg border border-[#E9E2D3]/20 bg-[#182922] p-0.5 text-xs">
          <button
            type="button"
            onClick={() => setMapEngine("maplibre")}
            className={`rounded-md px-3 py-1 font-medium transition ${
              mapEngine !== "openlayers" ? "bg-[#8B45F7] text-[#FAF7F1]" : "text-[#C9C1B1] hover:text-[#F3EFE6]"
            }`}
          >
            MapLibre 3D (OpenFreeMap)
          </button>
          <button
            type="button"
            onClick={() => setMapEngine("openlayers")}
            className={`rounded-md px-3 py-1 font-medium transition ${
              mapEngine === "openlayers" ? "bg-[#8B45F7] text-[#FAF7F1]" : "text-[#C9C1B1] hover:text-[#F3EFE6]"
            }`}
          >
            OpenLayers (OpenFreeMap)
          </button>
        </div>
        <Suspense fallback={<LazyFallback label="Loading map engine..." />}>
          {mapEngine === "openlayers" ? <OpenLayersMapView /> : <OpenFreeMapView />}
        </Suspense>
      </div>
    );
  }

  return (
    <div className={`space-y-4 ${fullscreen ? "fixed inset-0 z-50 cadastral-bg p-4 overflow-y-auto" : ""}`}>
      {/* Top Toolbar */}
      <div className="geo-panel flex flex-wrap items-center justify-between gap-2.5 rounded-2xl px-4 py-2.5">
        <div className="flex flex-wrap items-center gap-2 text-xs">
          <span className="font-semibold text-[#F3EFE6] flex items-center gap-1.5 mr-1">
            <Layers className="h-4 w-4 text-[#C49BFF]" /> GIS Workspace
          </span>

          <div className="inline-flex rounded-lg border border-[#E9E2D3]/20 bg-[#182922] p-0.5">
            <button
              type="button"
              onClick={() => setMapEngine("leaflet")}
              className={`rounded-md px-2.5 py-0.5 font-medium transition ${
                mapEngine === "leaflet" ? "bg-[#8B45F7] text-[#FAF7F1]" : "text-[#C9C1B1] hover:text-[#F3EFE6]"
              }`}
            >
              Leaflet HITL
            </button>
            <button
              type="button"
              onClick={() => setMapEngine("maplibre")}
              className={`rounded-md px-2.5 py-0.5 font-medium transition ${
                mapEngine === "maplibre" ? "bg-[#8B45F7] text-[#FAF7F1]" : "text-[#C9C1B1] hover:text-[#F3EFE6]"
              }`}
            >
              MapLibre 3D
            </button>
            <button
              type="button"
              onClick={() => setMapEngine("openlayers")}
              className={`rounded-md px-2.5 py-0.5 font-medium transition ${
                mapEngine === "openlayers" ? "bg-[#8B45F7] text-[#FAF7F1]" : "text-[#C9C1B1] hover:text-[#F3EFE6]"
              }`}
            >
              OpenLayers
            </button>
          </div>
          <select
            value={activeRun?.id || ""}
            onChange={async (e) => {
              if (!e.target.value) return;
              try {
                const r = await api.getRun(Number(e.target.value));
                onSelectRun(r);
              } catch (ex: any) {
                setStatusMsg(`Could not switch run: ${ex?.message || "unknown error"}`);
              }
            }}
            className="geo-input rounded-lg px-2.5 py-1 font-mono text-xs"
          >
            {runs.map((r) => (
              <option key={r.id} value={r.id}>
                RUN-{String(r.id).padStart(4, "0")} ({r.status})
              </option>
            ))}
          </select>

          <button
            onClick={() => setVisibility((v) => ({ ...v, confidenceHeatmap: !v.confidenceHeatmap }))}
            className={`rounded-lg px-2.5 py-1 border font-medium transition ${
              visibility.confidenceHeatmap
                ? "bg-amber-500/25 border-amber-400/60 text-amber-200"
                : "geo-btn-secondary"
            }`}
          >
            Confidence Heatmap
          </button>

          <button
            onClick={() => setVisibility((v) => ({ ...v, inferredOnly: !v.inferredOnly }))}
            className={`rounded-lg px-2.5 py-1 border flex items-center gap-1 font-medium transition ${
              visibility.inferredOnly
                ? "bg-red-600/30 border-red-400/60 text-red-200"
                : "geo-btn-secondary"
            }`}
          >
            <Eye className="h-3.5 w-3.5" />
            {visibility.inferredOnly ? "Inferred Occluded Only" : "Observed + Inferred"}
          </button>

          <button
            onClick={() => {
              setPromptMode((p) => !p);
              setSplitMode(false);
            }}
            className={`rounded-lg px-2.5 py-1 border flex items-center gap-1 font-medium transition ${
              promptMode
                ? "geo-btn-primary"
                : "geo-btn-secondary"
            }`}
          >
            <MousePointerClick className="h-3.5 w-3.5" /> AI Click-Prompt
          </button>

          <button
            onClick={() => {
              setSplitMode((s) => !s);
              setPromptMode(false);
            }}
            className={`rounded-lg px-2.5 py-1 border flex items-center gap-1 font-medium transition ${
              splitMode
                ? "geo-btn-primary"
                : "geo-btn-secondary"
            }`}
          >
            <Scissors className="h-3.5 w-3.5" /> Split Mode
          </button>

          {mergeSelection.length >= 2 && (
            <button
              onClick={handleMerge}
              className="geo-btn-primary rounded-lg px-2.5 py-1 font-semibold flex items-center gap-1"
            >
              <GitMerge className="h-3.5 w-3.5" /> Merge ({mergeSelection.length})
            </button>
          )}
        </div>

        <button
          onClick={() => setFullscreen((f) => !f)}
          className="geo-btn-secondary rounded-lg p-1.5"
          title="Toggle Fullscreen"
        >
          {fullscreen ? <Minimize2 className="h-4 w-4" /> : <Maximize2 className="h-4 w-4" />}
        </button>
      </div>

      {statusMsg && (
        <div className="rounded-xl border border-[#8B45F7]/50 bg-[#8B45F7]/15 px-3.5 py-2 text-xs text-[#F3EFE6]">
          {statusMsg}
        </div>
      )}

      {/* Main GIS Grid: Map Left/Center + Layers & HITL Inspector Right */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        <div className="lg:col-span-8 xl:col-span-9 min-h-[560px]">
          {mapEngine === "leaflet" ? (
            <CadastralMap
              mapBundle={mapBundle}
              orthophotoOpacity={opacity}
              visibility={visibility}
              selectedParcelCode={selectedParcel?.parcel_code || null}
              mergeSelection={mergeSelection}
              promptMode={promptMode}
              splitMode={splitMode}
              promptFeature={promptFeature}
              onSelectParcel={handleSelectParcel}
              onToggleMergeParcel={handleToggleMerge}
              onGeometryEdited={handleGeometryEdited}
              onPromptClick={handlePromptClick}
              onSplitLineDrawn={handleSplitLineDrawn}
            />
          ) : mapEngine === "maplibre" ? (
            <Suspense fallback={<LazyFallback label="Loading MapLibre 3D vector map..." />}>
              <OpenFreeMapView
                mapBundle={mapBundle}
                visibility={visibility}
                selectedParcelCode={selectedParcel?.parcel_code || null}
                onSelectParcel={handleSelectParcel}
              />
            </Suspense>
          ) : (
            <Suspense fallback={<LazyFallback label="Loading OpenLayers map..." />}>
              <OpenLayersMapView
                mapBundle={mapBundle}
                visibility={visibility}
                onSelectParcel={handleSelectParcel}
              />
            </Suspense>
          )}
        </div>

        {/* Right Sidebar: Layers + Legend + HITL Inspector */}
        <div className="lg:col-span-4 xl:col-span-3 space-y-4">
          <div className="geo-panel rounded-2xl p-4 space-y-3 text-xs">
            <div className="font-semibold text-[#F3EFE6]">Layers &amp; Opacity</div>
            <label className="flex items-center justify-between text-[#D5CCB9]">
              <span>Orthophoto Opacity</span>
              <input
                type="range"
                min={0}
                max={1}
                step={0.05}
                value={opacity}
                onChange={(e) => setOpacity(Number(e.target.value))}
                className="w-28 accent-[#8B45F7]"
              />
            </label>
            <div className="grid grid-cols-2 gap-1.5 text-[11px]">
              {[
                ["orthophoto", "Orthophoto"],
                ["parcelsFinal", "Final / AI Parcels"],
                ["legacyCadastral", "Legacy (Existing)"],
                ["autoAdjusted", "Auto-Adjusted"],
                ["boundaries", "Boundary Scores"],
                ["encroachments", "Encroachments"],
                ["landFeatures", "Land Features"],
              ].map(([key, lbl]) => (
                <label key={key} className="flex items-center gap-1.5 text-[#D5CCB9] cursor-pointer">
                  <input
                    type="checkbox"
                    checked={(visibility as any)[key]}
                    onChange={(e) => setVisibility((v) => ({ ...v, [key]: e.target.checked }))}
                    className="accent-[#8B45F7]"
                  />
                  {lbl}
                </label>
              ))}
            </div>
            <div className="pt-2 border-t border-[#E9E2D3]/14">
              <div className="font-semibold text-[#F3EFE6] mb-1.5">5 Boundary States Legend</div>
              <BoundaryLegend />
            </div>
          </div>

          {/* HITL Parcel Inspector */}
          <div className="geo-panel rounded-2xl p-4 space-y-3 text-xs">
            <div className="flex items-center justify-between">
              <span className="font-semibold text-[#F3EFE6]">HITL Parcel Inspector</span>
              {selectedParcel && (
                <button
                  onClick={handleUndo}
                  className="inline-flex items-center gap-1 text-[11px] text-amber-300 hover:underline"
                >
                  <Undo2 className="h-3 w-3" /> Undo
                </button>
              )}
            </div>
            {!selectedParcel ? (
              <div className="text-[#C9C1B1] leading-relaxed">
                Click any parcel polygon on the map to inspect attributes, edit vertices, or verify boundaries. Hold{" "}
                <b className="text-[#F3EFE6]">Shift+Click</b> on 2+ parcels to merge.
              </div>
            ) : (
              <div className="space-y-2.5">
                <div className="flex items-center justify-between">
                  <span className="font-mono font-bold text-sm text-[#F3EFE6]">{selectedParcel.parcel_code}</span>
                  <span className="text-[#C9C1B1]">{selectedParcel.block_code}</span>
                </div>
                <BoundaryBadge state={selectedParcel.boundary_state} />
                <div className="geo-panel-beige grid grid-cols-2 gap-1.5 text-[11px] p-2.5 rounded-lg">
                  <div>Area: <b>{selectedParcel.area_sqm} m²</b></div>
                  <div>Perim: <b>{selectedParcel.perimeter_m} m</b></div>
                  <div>Class: <b>{selectedParcel.land_class}</b></div>
                  <div>Confidence: <b className="text-[#5C1EC2]">{selectedParcel.confidence_score ?? "N/A"}</b></div>
                </div>
                <textarea
                  rows={2}
                  placeholder="Field verification / occlusion notes..."
                  value={notesDraft}
                  onChange={(e) => setNotesDraft(e.target.value)}
                  className="geo-input w-full rounded-lg p-2 text-xs"
                />
                <div className="grid grid-cols-2 gap-1.5">
                  <button
                    onClick={() => handleUpdateState("manually_verified")}
                    className="geo-btn-primary flex items-center justify-center gap-1 rounded-lg py-1.5 font-semibold"
                  >
                    <CheckCircle className="h-3.5 w-3.5" /> Verify
                  </button>
                  <button
                    onClick={() =>
                      handleUpdateState("inferred_occluded", {
                        is_occluded: true,
                        requires_field_verification: true,
                      })
                    }
                    className="rounded-lg bg-red-700/85 hover:bg-red-600 py-1.5 font-semibold text-white transition"
                  >
                    Mark Occluded
                  </button>
                </div>
                {activeRun && (
                  <button
                    onClick={() =>
                      api.downloadBlob(
                        `/runs/${activeRun.id}/parcels/${encodeURIComponent(selectedParcel.parcel_code)}/report-pdf`,
                        `${selectedParcel.parcel_code}_record.pdf`
                      )
                    }
                    className="geo-btn-secondary w-full flex items-center justify-center gap-1.5 rounded-lg py-1.5"
                  >
                    <FileText className="h-3.5 w-3.5 text-[#C49BFF]" /> Export Parcel Land-Record PDF
                  </button>
                )}
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Bottom Research & Inspection Tabs */}
      <div className="geo-panel rounded-2xl p-4 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#E9E2D3]/14 pb-2.5">
          <div className="flex flex-wrap gap-2 text-xs">
            {[
              ["attributes", `Attribute Table (${parcelsList.length})`],
              ["explain", "RF & SAM Explainability"],
              ["swipe", "Before / After Swipe"],
              ["dsm3d", "3D DSM Preview"],
              ["history", `Edit History (${editHistory.length})`],
            ].map(([k, lbl]) => (
              <button
                key={k}
                onClick={() => setBottomTab(k as any)}
                className={`px-3 py-1.5 rounded-lg font-medium transition ${
                  bottomTab === k
                    ? "geo-btn-primary"
                    : "geo-btn-secondary"
                }`}
              >
                {lbl}
              </button>
            ))}
          </div>

          {bottomTab === "attributes" && (
            <div className="relative">
              <Search className="h-3.5 w-3.5 text-[#B8AF9C] absolute left-2.5 top-2" />
              <input
                placeholder="Search parcel, block, state..."
                value={searchTerm}
                onChange={(e) => setSearchTerm(e.target.value)}
                className="geo-input rounded-lg pl-8 pr-3 py-1 text-xs"
              />
            </div>
          )}
        </div>

        {bottomTab === "attributes" && (
          <div className="overflow-x-auto max-h-60 rounded-xl geo-inset p-2">
            <table className="w-full text-xs text-left text-[#E9E2D3]">
              <thead className="text-[#C9C1B1] border-b border-[#E9E2D3]/14">
                <tr>
                  <th className="py-1.5 px-2">Parcel ID</th>
                  <th className="px-2">Block</th>
                  <th className="px-2">Boundary State</th>
                  <th className="px-2">Class</th>
                  <th className="px-2">Area (m²)</th>
                  <th className="px-2">Perimeter (m)</th>
                  <th className="px-2">Confidence</th>
                  <th className="px-2">Review Flag</th>
                </tr>
              </thead>
              <tbody>
                {parcelsList.map((p) => (
                  <tr
                    key={p.parcel_code}
                    onClick={() => handleSelectParcel(p)}
                    className="border-b border-[#E9E2D3]/10 hover:bg-[#8B45F7]/12 cursor-pointer transition"
                  >
                    <td className="py-1.5 px-2 font-mono text-[#F3EFE6] font-medium">{p.parcel_code}</td>
                    <td className="px-2">{p.block_code}</td>
                    <td className="px-2"><BoundaryBadge state={p.boundary_state} /></td>
                    <td className="px-2">{p.land_class}</td>
                    <td className="px-2">{p.area_sqm}</td>
                    <td className="px-2">{p.perimeter_m}</td>
                    <td className="px-2 font-mono text-[#C49BFF]">{p.confidence_score ?? "—"}</td>
                    <td className="px-2">{p.requires_field_verification ? "YES" : "No"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        {bottomTab === "explain" && (
          <Suspense fallback={<div className="p-4 text-xs text-[#C9C1B1]">Loading explainability metrics...</div>}>
            <ExplainabilityPanel
              classification={activeRun?.summary_json?.classification}
              segmentation={activeRun?.summary_json?.segmentation}
            />
          </Suspense>
        )}

        {bottomTab === "swipe" && activeRun?.orthophoto_dataset_id && (
          <Suspense fallback={<div className="p-4 text-xs text-[#C9C1B1]">Loading swipe viewer...</div>}>
            <SwipeComparison
              leftImageUrl={api.previewImageUrl(activeRun.orthophoto_dataset_id, "original")}
              rightImageUrl={api.previewImageUrl(activeRun.orthophoto_dataset_id, "enhanced")}
              leftLabel="Original UAV Orthophoto"
              rightLabel="CLAHE + Edge Enhanced"
            />
          </Suspense>
        )}

        {bottomTab === "dsm3d" && (
          <Suspense fallback={<div className="p-4 text-xs text-[#C9C1B1]">Loading 3D DSM canvas...</div>}>
            <Dsm3DPreview dsmData={dsmData} />
          </Suspense>
        )}

        {bottomTab === "history" && (
          <div className="space-y-1.5 max-h-56 overflow-y-auto text-xs">
            {editHistory.length === 0 ? (
              <div className="text-[#C9C1B1]">No manual HITL edits recorded yet for this run.</div>
            ) : (
              editHistory.map((h) => (
                <div key={h.id} className="geo-inset rounded-lg px-3 py-2 flex flex-wrap justify-between gap-2">
                  <span>
                    <b className="font-mono text-[#F3EFE6]">{h.parcel_code}</b> — {h.action} ({h.previous_state} →{" "}
                    <b className="text-[#C49BFF]">{h.new_state}</b>) {h.notes ? `• "${h.notes}"` : ""}
                  </span>
                  <span className="text-[#B8AF9C] font-mono text-[10px]">{new Date(h.created_at).toLocaleString()}</span>
                </div>
              ))
            )}
          </div>
        )}
      </div>
    </div>
  );
};
