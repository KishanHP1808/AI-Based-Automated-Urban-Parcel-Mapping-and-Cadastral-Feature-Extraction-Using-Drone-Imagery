import React, { useEffect, useState } from "react";
import { BrainCircuit, CheckCircle2, Database, Eye, Layers, Play, Search } from "lucide-react";
import { AuthorizedImage } from "../components/AuthorizedImage";
import { PageHeader } from "../components/CommandPrimitives";
import { api } from "../services/api";
import { ProjectDTO, RunDTO } from "../types";

interface Props {
  activeProject?: ProjectDTO | null;
  onSelectRun?: (r: RunDTO) => void;
  onNavigate?: (tab: string) => void;
  onRefreshProjects?: () => Promise<void>;
}

export const Training: React.FC<Props> = ({
  activeProject,
  onSelectRun,
  onNavigate,
  onRefreshProjects,
}) => {
  const [datasets, setDatasets] = useState<any[]>([]);
  const [models, setModels] = useState<any[]>([]);
  const [selectedDsId, setSelectedDsId] = useState<number | null>(null);
  const [samples, setSamples] = useState<any[]>([]);
  const [totalSamples, setTotalSamples] = useState(0);
  const [splitFilter, setSplitFilter] = useState<string>("");
  const [searchTerm, setSearchTerm] = useState("");
  const [offset, setOffset] = useState(0);
  const [loadingSamples, setLoadingSamples] = useState(false);

  const [selectedSample, setSelectedSample] = useState<any | null>(null);
  const [sampleAnn, setSampleAnn] = useState<any | null>(null);
  const [showOverlay, setShowOverlay] = useState(true);
  const [importBusyId, setImportBusyId] = useState<number | null>(null);
  const [actionMsg, setActionMsg] = useState<string | null>(null);

  // Custom RF trainer state
  const [showRfTrainer, setShowRfTrainer] = useState(false);
  const [versionName, setVersionName] = useState("rf_urban_ward_v1");
  const [nEstimators, setNEstimators] = useState(180);
  const [samplesJson, setSamplesJson] = useState("");
  const [trainOut, setTrainOut] = useState<any>(null);
  const [err, setErr] = useState<string | null>(null);

  const loadHub = async () => {
    try {
      const res = await api.listTrainingDatasets();
      const dsList = res.datasets || [];
      setDatasets(dsList);
      setModels(res.models || []);
      if (dsList.length > 0 && selectedDsId === null) {
        setSelectedDsId(dsList[0].id);
      }
    } catch (ex: any) {
      setErr(ex?.message || "Could not load database training datasets and models.");
    }
  };

  useEffect(() => {
    loadHub();
  }, []);

  const loadSamples = async (dsId: number, nextOffset = 0) => {
    setLoadingSamples(true);
    try {
      const res = await api.listTrainingSamples(dsId, {
        split: splitFilter || undefined,
        q: searchTerm.trim() || undefined,
        offset: nextOffset,
        limit: 12,
      });
      setSamples(res.items || []);
      setTotalSamples(res.total || 0);
      setOffset(nextOffset);
    } catch (ex: any) {
      setErr(ex?.message || "Failed to query database training samples.");
    } finally {
      setLoadingSamples(false);
    }
  };

  useEffect(() => {
    if (selectedDsId !== null) {
      loadSamples(selectedDsId, 0);
    }
  }, [selectedDsId, splitFilter]);

  const handleInspectSample = async (sample: any) => {
    setSelectedSample(sample);
    setSampleAnn(null);
    try {
      const ann = await api.getTrainingSampleAnnotation(sample.id);
      setSampleAnn(ann);
    } catch {
      // ignore
    }
  };

  const handleImportAndRun = async (sample: any, autoRun: boolean) => {
    if (!activeProject) {
      setErr("Select or create an active project first (Projects tab) before importing a DB image.");
      return;
    }
    setErr(null);
    setActionMsg(null);
    setImportBusyId(sample.id);
    try {
      const res = await api.importTrainingSampleToProject(sample.id, {
        project_id: activeProject.id,
        auto_georeference: true,
        auto_run: autoRun,
      });
      if (onRefreshProjects) await onRefreshProjects();
      if (autoRun && res.run && onSelectRun && onNavigate) {
        onSelectRun(res.run);
        setActionMsg(
          `Imported ${sample.filename} from DB into "${activeProject.name}" and launched Pipeline Run #${res.run.id}.`
        );
        onNavigate("pipeline");
      } else {
        setActionMsg(
          `Imported & georeferenced ${sample.filename} from DB into "${activeProject.name}". Ready in Upload & Pipeline!`
        );
      }
    } catch (ex: any) {
      setErr(ex?.message || "Failed to import database photo into project.");
    } finally {
      setImportBusyId(null);
    }
  };

  const handleLoadSampleTemplate = () => {
    const rows = [];
    for (let i = 0; i < 12; i++) {
      rows.push({
        label: "building",
        features: [0.62, 0.58, 0.55, 0.08, 0.08, 0.08, -0.02, -0.03, 0.16, 0.62, 1.2, 0.72, 0.35, 0.65, 6.2, 2.1, 0.14, 130 + i * 3, 48, 0.9, 0.88, 1.4, 0.72, 5.5, 7.0, 0.9],
      });
      rows.push({
        label: "tree_canopy",
        features: [0.19, 0.39, 0.17, 0.09, 0.11, 0.07, 0.42, 0.38, 0.58, 0.39, 2.4, 0.52, 0.22, 0.42, 7.2, 2.5, 0.24, 52 + i * 2, 32, 0.7, 0.58, 1.3, 0.56, 4.5, 7.5, 1.6],
      });
    }
    setSamplesJson(JSON.stringify(rows, null, 2));
  };

  const handleTrain = async () => {
    setErr(null);
    try {
      const parsed = JSON.parse(samplesJson);
      const res = await api.trainRandomForest({
        version_name: versionName,
        n_estimators: nEstimators,
        samples: parsed,
        seed: 42,
      });
      setTrainOut(res);
      await loadHub();
    } catch (e: any) {
      setErr(e.message);
    }
  };

  const activeDs = datasets.find((d) => d.id === selectedDsId) || null;

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Database-Backed GeoAI Repository"
        title="Trained Datasets, Photos, Annotations &amp; Model Registry"
        subtitle="All trained drone photos, XML/TXT building annotations, UDD semantic masks, and active models stored directly in the project database."
        actions={
          <button
            type="button"
            onClick={() => setShowRfTrainer((v) => !v)}
            className="geo-btn-secondary rounded-lg px-3.5 py-2 text-xs font-medium"
          >
            {showRfTrainer ? "Hide Custom RF Trainer" : "Custom RF Trainer"}
          </button>
        }
      />

      {err && (
        <div className="rounded-lg border border-red-500/40 bg-red-950/50 px-3 py-2 text-xs text-red-200">
          {err}
        </div>
      )}
      {actionMsg && (
        <div className="rounded-lg border border-emerald-500/40 bg-emerald-950/50 px-3 py-2 text-xs text-emerald-200 flex items-center gap-2">
          <CheckCircle2 className="h-4 w-4 shrink-0" />
          <span>{actionMsg}</span>
        </div>
      )}

      {/* Active Trained Model Versions stored in Database */}
      <div className="geo-panel rounded-2xl p-5 space-y-3">
        <div className="flex items-center gap-2 text-sm font-semibold text-[#F3EFE6]">
          <BrainCircuit className="h-4 w-4 text-[#C49BFF]" /> Database Registered Model Versions ({models.length})
        </div>
        {models.length === 0 ? (
          <div className="text-xs text-[#C9C1B1]">
            No custom model artifacts registered in DB yet (bootstrap fallback active).
          </div>
        ) : (
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-3 text-xs">
            {models.map((m) => {
              const detVal = m.metrics?.val_metrics;
              const detFull = m.metrics?.full_dataset_metrics;
              return (
                <div
                  key={m.id}
                  className={`rounded-xl p-4 space-y-2 border ${
                    m.is_active
                      ? "geo-panel-beige border-[#8B45F7]/60"
                      : "geo-inset border-[#E9E2D3]/15"
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <div className={`font-semibold text-sm ${m.is_active ? "text-[#13211C]" : "text-[#F3EFE6]"}`}>
                      {m.name}
                    </div>
                    <span className="rounded-full bg-[#8B45F7]/20 border border-[#8B45F7]/40 px-2 py-0.5 font-mono text-[10px] text-[#5C1EC2]">
                      {m.is_active ? "ACTIVE IN DB" : m.version_tag}
                    </span>
                  </div>
                  <div className={`font-mono text-[11px] ${m.is_active ? "text-[#3B5248]" : "text-[#C9C1B1]"}`}>
                    Type: {m.model_type} • Tag: {m.version_tag}
                  </div>
                  {detVal && (
                    <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 pt-1 text-[11px]">
                      <div className="rounded-lg bg-[#15241E]/90 px-2.5 py-1.5 text-[#E9E2D3]">
                        <div className="text-[9px] text-[#B8AF9C] uppercase">Val F1</div>
                        <div className="font-bold text-[#C49BFF]">{detVal.f1}</div>
                      </div>
                      <div className="rounded-lg bg-[#15241E]/90 px-2.5 py-1.5 text-[#E9E2D3]">
                        <div className="text-[9px] text-[#B8AF9C] uppercase">Val IoU</div>
                        <div className="font-bold text-[#C49BFF]">{detVal.mean_iou}</div>
                      </div>
                      {detFull && (
                        <>
                          <div className="rounded-lg bg-[#15241E]/90 px-2.5 py-1.5 text-[#E9E2D3]">
                            <div className="text-[9px] text-[#B8AF9C] uppercase">All Images F1</div>
                            <div className="font-bold text-emerald-300">{detFull.f1}</div>
                          </div>
                          <div className="rounded-lg bg-[#15241E]/90 px-2.5 py-1.5 text-[#E9E2D3]">
                            <div className="text-[9px] text-[#B8AF9C] uppercase">GPU Speed</div>
                            <div className="font-bold text-emerald-300">{detFull.mean_latency_ms} ms</div>
                          </div>
                        </>
                      )}
                    </div>
                  )}
                  {m.metrics?.test_accuracy !== undefined && (
                    <div className="grid grid-cols-3 gap-2 pt-1 text-[11px]">
                      <div className="rounded-lg bg-[#15241E]/90 px-2.5 py-1.5 text-[#E9E2D3]">
                        <div className="text-[9px] text-[#B8AF9C] uppercase">Test Acc</div>
                        <div className="font-bold text-emerald-300">{m.metrics.test_accuracy}</div>
                      </div>
                      <div className="rounded-lg bg-[#15241E]/90 px-2.5 py-1.5 text-[#E9E2D3]">
                        <div className="text-[9px] text-[#B8AF9C] uppercase">Macro F1</div>
                        <div className="font-bold text-[#C49BFF]">{m.metrics.test_macro_f1}</div>
                      </div>
                      <div className="rounded-lg bg-[#15241E]/90 px-2.5 py-1.5 text-[#E9E2D3]">
                        <div className="text-[9px] text-[#B8AF9C] uppercase">Segments</div>
                        <div className="font-bold text-[#F3EFE6]">
                          {(m.metrics.train_samples || 0) + (m.metrics.val_samples || 0) + (m.metrics.test_samples || 0)}
                        </div>
                      </div>
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        )}
      </div>

      {/* Stored Datasets Selector (Custom Drone + UDD) */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        {datasets.map((d) => {
          const isSelected = d.id === selectedDsId;
          return (
            <button
              key={d.id}
              type="button"
              onClick={() => setSelectedDsId(d.id)}
              className={`text-left rounded-2xl p-4 transition border ${
                isSelected
                  ? "geo-panel-beige ring-2 ring-[#8B45F7]/80"
                  : "geo-panel border-[#E9E2D3]/15 hover:border-[#8B45F7]/50"
              }`}
            >
              <div className="flex items-center justify-between gap-2">
                <div className={`flex items-center gap-2 text-sm font-semibold ${isSelected ? "text-[#13211C]" : "text-[#F3EFE6]"}`}>
                  <Database className="h-4 w-4 text-[#8B45F7]" />
                  <span>{d.name}</span>
                </div>
                <span className="rounded bg-[#263F36] px-2 py-0.5 font-mono text-[10px] text-[#C49BFF]">
                  {d.dataset_type}
                </span>
              </div>
              <p className={`mt-1.5 text-xs ${isSelected ? "text-[#3B5248]" : "text-[#C9C1B1]"}`}>
                {d.description}
              </p>
              <div className={`mt-3 flex flex-wrap gap-3 text-[11px] font-mono ${isSelected ? "text-[#182922]" : "text-[#E9E2D3]"}`}>
                <span>Photos: <b>{d.total_samples}</b></span>
                <span>Train/Val: <b>{d.train_count}/{d.val_count}</b></span>
                <span>Boxes: <b>{d.total_annotations}</b></span>
                {d.summary_json?.val_metrics?.f1 !== undefined && (
                  <span>Val F1: <b className="text-[#8B45F7]">{d.summary_json.val_metrics.f1}</b></span>
                )}
              </div>
            </button>
          );
        })}
      </div>

      {/* Stored Photos, Annotations & UDD Mask Browser */}
      {activeDs && (
        <div className="geo-panel rounded-2xl p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <div className="text-sm font-semibold text-[#F3EFE6]">
                {activeDs.name} — Database Sample Explorer ({totalSamples} matching)
              </div>
              <div className="text-[11px] text-[#C9C1B1]">
                Photos, annotations, and UDD masks load directly from database storage. Import any photo into your active project in 1 click.
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-2 text-xs">
              <select
                value={splitFilter}
                onChange={(e) => setSplitFilter(e.target.value)}
                className="geo-input rounded-lg px-2.5 py-1.5"
              >
                <option value="">All Splits</option>
                <option value="train">Train Split</option>
                <option value="val">Val Split</option>
              </select>
              <div className="relative">
                <input
                  value={searchTerm}
                  onChange={(e) => setSearchTerm(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" && selectedDsId !== null) loadSamples(selectedDsId, 0);
                  }}
                  placeholder="Search filename or code..."
                  className="geo-input rounded-lg pl-8 pr-3 py-1.5 w-48"
                />
                <Search className="h-3.5 w-3.5 text-[#B8AF9C] absolute left-2.5 top-1/2 -translate-y-1/2" />
              </div>
              <button
                type="button"
                onClick={() => selectedDsId !== null && loadSamples(selectedDsId, 0)}
                className="geo-btn-secondary rounded-lg px-3 py-1.5"
              >
                Search
              </button>
              <label className="flex items-center gap-1.5 text-[11px] text-[#E9E2D3] cursor-pointer ml-1">
                <input
                  type="checkbox"
                  checked={showOverlay}
                  onChange={(e) => setShowOverlay(e.target.checked)}
                  className="accent-[#8B45F7]"
                />
                <span>Annotation Overlay</span>
              </label>
            </div>
          </div>

          {loadingSamples ? (
            <div className="py-8 text-center text-xs text-[#C9C1B1]">Loading samples from database...</div>
          ) : (
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-3">
              {samples.map((s) => (
                <div key={s.id} className="geo-inset rounded-xl overflow-hidden flex flex-col justify-between">
                  <div
                    onClick={() => handleInspectSample(s)}
                    className="cursor-pointer relative bg-[#0E1A15] h-40 overflow-hidden group"
                  >
                    <AuthorizedImage
                      src={api.trainingSampleImageUrl(s.id, showOverlay, 640)}
                      alt={s.filename}
                      className="h-full w-full object-cover group-hover:scale-105 transition duration-300"
                    />
                    <span className="absolute top-2 left-2 rounded bg-[#15241E]/85 border border-[#E9E2D3]/20 px-1.5 py-0.5 font-mono text-[10px] text-[#F3EFE6]">
                      {s.sample_code} • {s.split}
                    </span>
                    <span className="absolute top-2 right-2 rounded bg-[#8B45F7]/85 px-1.5 py-0.5 font-mono text-[10px] text-white">
                      {s.box_count} boxes
                    </span>
                  </div>

                  <div className="p-3 space-y-2 text-xs">
                    <div className="font-medium text-[#F3EFE6] truncate" title={s.filename}>
                      {s.filename}
                    </div>
                    <div className="text-[10px] font-mono text-[#B8AF9C] flex flex-wrap justify-between gap-1">
                      <span>{s.width_px}×{s.height_px}</span>
                      <span>{s.annotation_format}</span>
                    </div>
                    <div className="flex items-center gap-1.5 pt-1">
                      <button
                        type="button"
                        onClick={() => handleInspectSample(s)}
                        className="geo-btn-secondary flex-1 rounded-lg py-1.5 text-[11px] inline-flex items-center justify-center gap-1"
                      >
                        <Eye className="h-3 w-3" /> Inspect
                      </button>
                      <button
                        type="button"
                        disabled={importBusyId === s.id}
                        onClick={() => handleImportAndRun(s, true)}
                        className="geo-btn-primary flex-1 rounded-lg py-1.5 text-[11px] font-semibold inline-flex items-center justify-center gap-1 disabled:opacity-60"
                      >
                        <Play className="h-3 w-3" /> {importBusyId === s.id ? "Running..." : "Load & Run"}
                      </button>
                    </div>
                  </div>
                </div>
              ))}
            </div>
          )}

          {/* Pagination */}
          {totalSamples > 12 && (
            <div className="flex items-center justify-between text-xs pt-2">
              <span className="text-[#C9C1B1]">
                Showing {offset + 1}–{Math.min(offset + samples.length, totalSamples)} of {totalSamples}
              </span>
              <div className="flex gap-2">
                <button
                  type="button"
                  disabled={offset === 0}
                  onClick={() => selectedDsId !== null && loadSamples(selectedDsId, Math.max(0, offset - 12))}
                  className="geo-btn-secondary rounded-lg px-3 py-1 disabled:opacity-40"
                >
                  Previous
                </button>
                <button
                  type="button"
                  disabled={offset + 12 >= totalSamples}
                  onClick={() => selectedDsId !== null && loadSamples(selectedDsId, offset + 12)}
                  className="geo-btn-secondary rounded-lg px-3 py-1 disabled:opacity-40"
                >
                  Next
                </button>
              </div>
            </div>
          )}
        </div>
      )}

      {/* Selected Sample Inspector (Photo + Mask + Stored XML/TXT/JSON Annotation) */}
      {selectedSample && (
        <div className="geo-panel rounded-2xl p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <div className="text-sm font-semibold text-[#F3EFE6]">
                DB Inspector: {selectedSample.sample_code} — {selectedSample.filename}
              </div>
              <div className="text-[11px] text-[#C9C1B1]">
                Format: {selectedSample.annotation_format} ({selectedSample.annotation_filename}) • Boxes: {selectedSample.box_count}
              </div>
            </div>
            <div className="flex gap-2">
              <button
                type="button"
                disabled={importBusyId === selectedSample.id}
                onClick={() => handleImportAndRun(selectedSample, false)}
                className="geo-btn-secondary rounded-lg px-3 py-1.5 text-xs"
              >
                Import Only (Georeferenced)
              </button>
              <button
                type="button"
                disabled={importBusyId === selectedSample.id}
                onClick={() => handleImportAndRun(selectedSample, true)}
                className="geo-btn-primary rounded-lg px-3 py-1.5 text-xs font-semibold"
              >
                Import &amp; Run Pipeline
              </button>
            </div>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            <div className="space-y-1.5">
              <div className="text-[11px] font-mono text-[#C9C1B1]">Stored Photo + Annotation Overlay</div>
              <div className="rounded-xl overflow-hidden border border-[#E9E2D3]/15 bg-[#0E1A15]">
                <AuthorizedImage
                  src={api.trainingSampleImageUrl(selectedSample.id, true, 1200)}
                  alt="Annotated sample"
                  className="w-full max-h-[360px] object-contain"
                />
              </div>
            </div>
            <div className="space-y-1.5">
              <div className="text-[11px] font-mono text-[#C9C1B1] flex items-center gap-1.5">
                <Layers className="h-3.5 w-3.5 text-[#C49BFF]" />
                {selectedSample.has_mask ? "Stored UDD Semantic Segmentation Mask (DB)" : "Rendered Building Mask from DB Boxes"}
              </div>
              <div className="rounded-xl overflow-hidden border border-[#E9E2D3]/15 bg-[#0E1A15]">
                <AuthorizedImage
                  src={api.trainingSampleMaskUrl(selectedSample.id, 1200)}
                  alt="Sample mask"
                  className="w-full max-h-[360px] object-contain"
                />
              </div>
            </div>
          </div>

          {sampleAnn && (
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-4 text-xs">
              <div className="geo-inset rounded-xl p-3 space-y-1.5">
                <div className="font-semibold text-[#F3EFE6]">Label Summary &amp; Parsed Annotations</div>
                <pre className="text-[11px] font-mono text-[#C9C1B1] max-h-40 overflow-auto">
                  {JSON.stringify({ label_summary: sampleAnn.label_summary_json, boxes: sampleAnn.annotations_json?.slice(0, 12) }, null, 2)}
                </pre>
              </div>
              <div className="geo-inset rounded-xl p-3 space-y-1.5">
                <div className="font-semibold text-[#F3EFE6]">Raw Stored Annotation ({sampleAnn.annotation_filename})</div>
                <pre className="text-[11px] font-mono text-[#C9C1B1] max-h-40 overflow-auto whitespace-pre-wrap">
                  {(sampleAnn.annotation_raw || "").slice(0, 2500)}
                </pre>
              </div>
            </div>
          )}
        </div>
      )}

      {/* Optional Custom Random Forest Trainer */}
      {showRfTrainer && (
        <div className="geo-panel rounded-2xl p-5 space-y-3.5 text-xs">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2 font-semibold text-[#F3EFE6] text-sm">
              <BrainCircuit className="h-4 w-4 text-[#C49BFF]" /> Train Versioned Random Forest Classifier
            </div>
            <button onClick={handleLoadSampleTemplate} className="geo-btn-secondary rounded-lg px-3 py-1.5 text-xs">
              Load 26-Feature JSON Template
            </button>
          </div>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            <label className="space-y-1">
              <span className="text-[#C9C1B1]">Model Version Tag</span>
              <input
                value={versionName}
                onChange={(e) => setVersionName(e.target.value)}
                className="geo-input w-full rounded-lg px-2.5 py-2 font-mono"
              />
            </label>
            <label className="space-y-1">
              <span className="text-[#C9C1B1]">Trees (n_estimators)</span>
              <input
                type="number"
                value={nEstimators}
                onChange={(e) => setNEstimators(Number(e.target.value))}
                className="geo-input w-full rounded-lg px-2.5 py-2"
              />
            </label>
          </div>
          <textarea
            rows={5}
            placeholder='[{"label": "building", "features": [...26 values...]}, ...]'
            value={samplesJson}
            onChange={(e) => setSamplesJson(e.target.value)}
            className="geo-input w-full rounded-lg p-2.5 font-mono text-[11px]"
          />
          <button onClick={handleTrain} className="geo-btn-primary rounded-lg px-4 py-2 font-semibold">
            Train &amp; Register RF Model
          </button>
          {trainOut && (
            <div className="geo-panel-beige rounded-xl p-3.5 space-y-1.5 text-[#182922]">
              <div className="font-semibold text-[#5C1EC2]">
                Trained {trainOut.version} — Test Accuracy: {trainOut.test_accuracy} | Macro F1: {trainOut.test_macro_f1}
              </div>
              <div>
                Split: Train={trainOut.train_samples}, Val={trainOut.val_samples}, Test={trainOut.test_samples}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
};
