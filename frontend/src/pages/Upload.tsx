import React, { useEffect, useState } from "react";
import { AlertCircle, ArrowRight, CheckCircle2, Compass, Crosshair, Loader2, Trash2, UploadCloud } from "lucide-react";
import { AuthorizedImage } from "../components/AuthorizedImage";
import { EmptyState, PageHeader } from "../components/CommandPrimitives";
import { SwipeComparison } from "../components/SwipeComparison";
import { api } from "../services/api";
import { DatasetDTO, ProjectDTO } from "../types";

interface Props {
  activeProject: ProjectDTO | null;
  onNavigate?: (tab: string) => void;
  onRefreshProjects?: () => Promise<void>;
}

const VERCEL_SAFE_MAX_BYTES = 4.2 * 1024 * 1024;
const LOCAL_SOFT_LIMIT_BYTES = 8 * 1024 * 1024;

function isCloudServerlessHost(): boolean {
  return (
    typeof window !== "undefined" &&
    !["localhost", "127.0.0.1", "0.0.0.0"].includes(window.location.hostname)
  );
}

async function optimizePlainImageIfOversized(
  file: File
): Promise<{ file: File; optimizedNote: string | null }> {
  const serverless = isCloudServerlessHost();
  const softLimit = serverless ? 600 * 1024 : LOCAL_SOFT_LIMIT_BYTES;
  const lower = file.name.toLowerCase();
  const isPlainImage = lower.endsWith(".jpg") || lower.endsWith(".jpeg") || lower.endsWith(".png");

  if (!isPlainImage) {
    if (serverless && file.size > VERCEL_SAFE_MAX_BYTES) {
      throw new Error(
        `File '${file.name}' (${(file.size / 1048576).toFixed(1)} MB) exceeds Vercel's 4.5 MB serverless limit. Run locally on http://127.0.0.1:8000 for GeoTIFF/vector uploads up to 500 MB.`
      );
    }
    return { file, optimizedNote: null };
  }

  if (file.size <= softLimit || typeof document === "undefined") {
    return { file, optimizedNote: null };
  }

  const bitmapUrl = URL.createObjectURL(file);
  try {
    const img = await new Promise<HTMLImageElement>((resolve, reject) => {
      const el = new Image();
      el.onload = () => resolve(el);
      el.onerror = () => reject(new Error("Could not decode image preview."));
      el.src = bitmapUrl;
    });
    const maxDim = serverless ? 1280 : 2048;
    const scale = Math.min(1, maxDim / Math.max(img.width || 1, img.height || 1));
    const canvas = document.createElement("canvas");
    canvas.width = Math.max(1, Math.round((img.width || 1) * scale));
    canvas.height = Math.max(1, Math.round((img.height || 1) * scale));
    const ctx = canvas.getContext("2d");
    if (!ctx) return { file, optimizedNote: null };
    ctx.drawImage(img, 0, 0, canvas.width, canvas.height);

    let blob: Blob | null = null;
    for (const q of [0.8, 0.68]) {
      blob = await new Promise<Blob | null>((resolve) => canvas.toBlob((b) => resolve(b), "image/jpeg", q));
      if (blob && (!serverless || blob.size <= 900 * 1024)) break;
    }
    if (!blob || blob.size >= file.size) return { file, optimizedNote: null };
    const cleanBase = file.name.replace(/\.(png|jpe?g)$/i, "");
    const resizedFile = new File([blob], `${cleanBase}_opt.jpg`, { type: "image/jpeg" });
    return {
      file: resizedFile,
      optimizedNote: `Optimized ${file.name} (${(file.size / 1048576).toFixed(1)} MB -> ${(
        resizedFile.size / 1048576
      ).toFixed(1)} MB) for fast upload.`,
    };
  } catch {
    return { file, optimizedNote: null };
  } finally {
    URL.revokeObjectURL(bitmapUrl);
  }
}

export const Upload: React.FC<Props> = ({ activeProject, onNavigate, onRefreshProjects }) => {
  const [datasets, setDatasets] = useState<DatasetDTO[]>([]);
  const [datasetKind, setDatasetKind] = useState("orthophoto");
  const [datasetTag, setDatasetTag] = useState("USER_DATASET");
  const [uploadPct, setUploadPct] = useState<number | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [syntheticBusy, setSyntheticBusy] = useState(false);
  const [uploadNote, setUploadNote] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [selectedDs, setSelectedDs] = useState<DatasetDTO | null>(null);

  // Interactive GCP Georeferencing state
  const [gcps, setGcps] = useState<
    Array<{ label: string; pixel_x: number; pixel_y: number; world_x: number; world_y: number; is_checkpoint: boolean }>
  >([]);
  const [targetCrs, setTargetCrs] = useState("EPSG:32643");
  const [originX, setOriginX] = useState(678000);
  const [originY, setOriginY] = useState(1360120);
  const [gsdM, setGsdM] = useState(0.15);
  const [georefBusy, setGeorefBusy] = useState(false);
  const [georefResult, setGeorefResult] = useState<any>(null);

  // Optional Roboflow dataset import state
  const [rfWorkspace, setRfWorkspace] = useState("");
  const [rfProject, setRfProject] = useState("");
  const [rfVersion, setRfVersion] = useState("1");
  const [rfBusy, setRfBusy] = useState(false);
  const [rfMsg, setRfMsg] = useState<string | null>(null);
  const [rfErr, setRfErr] = useState<string | null>(null);

  const loadDatasets = async (resetSelection = false) => {
    if (!activeProject) return;
    try {
      const rows = await api.listDatasets(activeProject.id);
      setDatasets(rows);
      setSelectedDs((prev) => {
        if (!resetSelection && prev && rows.some((r) => r.id === prev.id)) {
          return rows.find((r) => r.id === prev.id) || rows[0] || null;
        }
        return rows[0] || null;
      });
    } catch (ex: any) {
      setError(ex?.message || "Could not load project datasets.");
    }
  };

  useEffect(() => {
    setError(null);
    setGcps([]);
    setGeorefResult(null);
    setSelectedDs(null);
    setDatasets([]);
    if (activeProject) {
      setTargetCrs(activeProject.target_crs);
      loadDatasets(true);
    }
  }, [activeProject?.id]);

  const handleFile = async (rawFile: File) => {
    if (!activeProject) return;
    setError(null);
    setUploadNote(null);
    setUploadPct(0);
    try {
      const { file, optimizedNote } = await optimizePlainImageIfOversized(rawFile);
      if (optimizedNote) setUploadNote(optimizedNote);
      const ds = await api.uploadDatasetWithProgress(
        activeProject.id,
        file,
        datasetKind,
        rawFile.name,
        datasetTag,
        (pct) => setUploadPct(pct)
      );
      setUploadPct(null);
      await loadDatasets();
      await onRefreshProjects?.();
      setSelectedDs(ds);
    } catch (ex: any) {
      setUploadPct(null);
      setError(ex?.message || "Dataset upload failed.");
    }
  };

  const handleLoadSynthetic = async () => {
    if (!activeProject || syntheticBusy) return;
    setError(null);
    setUploadNote(null);
    setSyntheticBusy(true);
    try {
      await api.loadSynthetic(activeProject.id, 42);
      await loadDatasets();
      await onRefreshProjects?.();
      setUploadNote("Attached SYNTHETIC_TEST_ONLY test bundle (Orthophoto + DSM + Legacy Cadastral + Ground Truth).");
    } catch (ex: any) {
      setError(ex?.message || "Could not load synthetic bundle.");
    } finally {
      setSyntheticBusy(false);
    }
  };

  const handleImageClickForGcp = (e: React.MouseEvent<HTMLImageElement>) => {
    if (!selectedDs) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const relX = Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(rect.width, 1)));
    const relY = Math.max(0, Math.min(1, (e.clientY - rect.top) / Math.max(rect.height, 1)));
    const imgW = selectedDs.width_px || e.currentTarget.naturalWidth || 800;
    const imgH = selectedDs.height_px || e.currentTarget.naturalHeight || 800;
    const px = Math.round(relX * imgW);
    const py = Math.round(relY * imgH);
    const stepGsd = Number.isFinite(gsdM) && gsdM > 0 ? gsdM : 0.15;
    setGcps((prev) => [
      ...prev,
      {
        label: `GCP-${prev.length + 1}`,
        pixel_x: px,
        pixel_y: py,
        world_x: Number((originX + px * stepGsd).toFixed(2)),
        world_y: Number((originY - py * stepGsd).toFixed(2)),
        is_checkpoint: prev.filter((item) => !item.is_checkpoint).length >= 4,
      },
    ]);
  };

  const handlePlaceCornerGcps = () => {
    if (!selectedDs) return;
    setError(null);
    const w = selectedDs.width_px || 800;
    const h = selectedDs.height_px || 800;
    const stepGsd = Number.isFinite(gsdM) && gsdM > 0 ? gsdM : 0.15;
    const coords: Array<[string, number, number, boolean]> = [
      ["GCP-NW", Math.round(w * 0.12), Math.round(h * 0.12), false],
      ["GCP-NE", Math.round(w * 0.88), Math.round(h * 0.12), false],
      ["GCP-SE", Math.round(w * 0.88), Math.round(h * 0.88), false],
      ["GCP-SW", Math.round(w * 0.12), Math.round(h * 0.88), false],
      ["CHK-C", Math.round(w * 0.5), Math.round(h * 0.5), true],
    ];
    setGcps(
      coords.map(([label, px, py, isCp]) => ({
        label,
        pixel_x: px,
        pixel_y: py,
        world_x: Number((originX + px * stepGsd).toFixed(2)),
        world_y: Number((originY - py * stepGsd).toFixed(2)),
        is_checkpoint: isCp,
      }))
    );
  };

  const handleRunGeoref = async () => {
    if (!selectedDs || georefBusy) return;
    const nonCheckpoint = gcps.filter((g) => !g.is_checkpoint);
    if (nonCheckpoint.length < 3) {
      setError("Add at least 3 non-checkpoint GCPs (or click 'Place 4 Corner GCPs') before georeferencing.");
      return;
    }
    setError(null);
    setGeorefBusy(true);
    try {
      const res = await api.georeferenceDataset(selectedDs.id, { target_crs: targetCrs, gcps });
      setGeorefResult(res.georeference_result);
      setGcps([]);
      await loadDatasets();
      await onRefreshProjects?.();
      setSelectedDs(res.dataset);
    } catch (ex: any) {
      setError(ex?.message || "GCP georeferencing failed.");
    } finally {
      setGeorefBusy(false);
    }
  };

  const handleImportRoboflow = async () => {
    if (!activeProject) return;
    setRfBusy(true);
    setRfErr(null);
    setRfMsg(null);
    try {
      const res = await api.importRoboflowDataset({
        project_id: activeProject.id,
        workspace: rfWorkspace || undefined,
        rf_project: rfProject || undefined,
        version: rfVersion || undefined,
      });
      setRfMsg(
        `Imported ${res.extracted_files} files (${res.registered_datasets} datasets registered) from Roboflow ${res.workspace}/${res.project} v${res.version}.`
      );
      await loadDatasets();
    } catch (ex: any) {
      setRfErr(ex.message);
    } finally {
      setRfBusy(false);
    }
  };

  if (!activeProject) {
    return (
      <EmptyState
        icon={UploadCloud}
        title="No Project Selected"
        description="Select or create a study area project first before uploading UAV orthophotos, DSM rasters, or legacy cadastral vectors."
      />
    );
  }

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Spatial Ingestion &amp; Validation"
        title="Dataset Upload, CRS Validation &amp; GCP Georeferencing"
        subtitle="Supports GeoTIFF/TIFF/PNG/JPG, Shapefile (.zip with .shp/.shx/.dbf/.prj), GeoJSON, GeoPackage, KML, and CSV."
        actions={
          <button
            onClick={handleLoadSynthetic}
            disabled={syntheticBusy}
            className="geo-btn-primary rounded-lg px-3.5 py-2 text-xs font-semibold disabled:opacity-60"
          >
            {syntheticBusy ? "Loading Bundle..." : "Attach SYNTHETIC_TEST_ONLY Bundle"}
          </button>
        }
      />

      {/* Upload Dropzone */}
      <div
        onDragOver={(e) => {
          e.preventDefault();
          setIsDragging(true);
        }}
        onDragLeave={() => setIsDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setIsDragging(false);
          const f = e.dataTransfer.files?.[0];
          if (f) handleFile(f);
        }}
        className={`geo-panel rounded-2xl border-2 border-dashed p-6 space-y-4 transition ${
          isDragging ? "border-[#8B45F7] bg-[#8B45F7]/10" : "border-[#E9E2D3]/25"
        }`}
      >
        <div className="flex flex-wrap items-center gap-4 text-xs">
          <label className="flex items-center gap-2 text-[#E9E2D3]">
            Dataset Type:
            <select
              value={datasetKind}
              onChange={(e) => setDatasetKind(e.target.value)}
              className="geo-input rounded-lg px-2.5 py-1.5"
            >
              <option value="orthophoto">UAV Orthophoto (GeoTIFF / PNG / JPG)</option>
              <option value="dsm">DSM / Elevation Raster (GeoTIFF)</option>
              <option value="legacy_cadastral">Legacy Cadastral Map (GeoJSON / GPKG / SHP ZIP / KML / CSV)</option>
              <option value="ground_truth">Ground-Truth Reference Polygons (Optional)</option>
            </select>
          </label>
          <label className="flex items-center gap-2 text-[#E9E2D3]">
            Tag:
            <select
              value={datasetTag}
              onChange={(e) => setDatasetTag(e.target.value)}
              className="geo-input rounded-lg px-2.5 py-1.5"
            >
              <option value="USER_DATASET">USER_DATASET (Real UAV / Survey)</option>
              <option value="SYNTHETIC_TEST_ONLY">SYNTHETIC_TEST_ONLY</option>
            </select>
          </label>
        </div>

        <label className="flex flex-col items-center justify-center py-6 cursor-pointer hover:bg-[#263F36]/45 rounded-xl transition">
          <UploadCloud className="h-9 w-9 text-[#C49BFF] mb-2" />
          <span className="text-sm font-medium text-[#F3EFE6]">Click to select file or drag &amp; drop</span>
          <span className="text-xs text-[#C9C1B1] mt-1">
            Ungeoreferenced rasters are automatically detected and routed to the GCP workflow below.
          </span>
          <input
            type="file"
            className="hidden"
            onChange={(e) => {
              const f = e.target.files?.[0];
              e.target.value = "";
              if (f) handleFile(f);
            }}
          />
        </label>

        {uploadPct !== null && (
          <div className="w-full bg-[#15241E] rounded-full h-2.5 overflow-hidden border border-[#E9E2D3]/15">
            <div className="bg-[#8B45F7] h-full transition-all" style={{ width: `${uploadPct}%` }} />
          </div>
        )}
        {uploadNote && (
          <div className="rounded-lg bg-emerald-950/50 border border-emerald-500/40 p-2.5 text-xs text-emerald-200">
            {uploadNote}
          </div>
        )}
        {error && <div className="rounded-lg bg-red-950/60 border border-red-500/40 p-2.5 text-xs text-red-200">{error}</div>}
      </div>

      {/* Dataset List + Inspector */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        <div className="lg:col-span-5 geo-panel rounded-2xl p-4 space-y-2">
          <div className="text-sm font-semibold text-[#F3EFE6] mb-2">Uploaded Project Datasets ({datasets.length})</div>
          <div className="space-y-2 max-h-[420px] overflow-y-auto">
            {datasets.map((d) => {
              const active = selectedDs?.id === d.id;
              return (
                <div
                  key={d.id}
                  onClick={() => {
                    setSelectedDs(d);
                    setGcps([]);
                    setGeorefResult(null);
                  }}
                  className={`cursor-pointer rounded-xl p-3 text-xs transition ${
                    active
                      ? "geo-panel-beige ring-2 ring-[#8B45F7]/70"
                      : "geo-inset hover:border-[#E9E2D3]/30"
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className={`font-semibold truncate ${active ? "text-[#13211C]" : "text-[#F3EFE6]"}`}>
                      {d.name}
                    </span>
                    <span
                      className={`rounded px-1.5 py-0.5 text-[10px] font-mono ${
                        active ? "bg-[#263F36] text-[#E9E2D3]" : "bg-[#263F36] text-[#C49BFF]"
                      }`}
                    >
                      {d.dataset_kind}
                    </span>
                  </div>
                  <div className={`mt-1 flex flex-wrap items-center gap-2 text-[11px] ${active ? "text-[#3B5248]" : "text-[#C9C1B1]"}`}>
                    <span>
                      CRS: <b className={active ? "text-[#182922]" : "text-[#F3EFE6]"}>{d.crs || "MISSING"}</b>
                    </span>
                    {d.georeferencing_required ? (
                      <span className={`inline-flex items-center gap-1 ${active ? "text-amber-800" : "text-amber-300"}`}>
                        <AlertCircle className="h-3 w-3" /> Needs GCP Georeferencing
                      </span>
                    ) : (
                      <span className={`inline-flex items-center gap-1 ${active ? "text-emerald-800" : "text-emerald-300"}`}>
                        <CheckCircle2 className="h-3 w-3" /> Georeferenced
                      </span>
                    )}
                    {d.dataset_tag === "SYNTHETIC_TEST_ONLY" && (
                      <span className="rounded bg-[#8B45F7]/20 border border-[#8B45F7]/40 px-1.5 py-0.2 text-[10px] text-[#5C1EC2] font-semibold">
                        SYNTHETIC_TEST_ONLY
                      </span>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        <div className="lg:col-span-7 geo-panel rounded-2xl p-4 space-y-4">
          {!selectedDs ? (
            <div className="text-xs text-[#C9C1B1]">Select a dataset to inspect CRS, quality metrics, and previews.</div>
          ) : (
            <>
              <div className="flex items-center justify-between">
                <h2 className="text-sm font-semibold text-[#F3EFE6]">{selectedDs.name}</h2>
                <span className="text-xs font-mono text-[#C9C1B1]">Format: {selectedDs.file_format.toUpperCase()}</span>
              </div>

              <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-xs">
                <div className="geo-panel-beige rounded-xl p-2.5">
                  <div className="text-[10px] uppercase text-[#4D655B]">CRS</div>
                  <div className="font-mono font-bold text-[#5C1EC2]">{selectedDs.crs || "NONE"}</div>
                </div>
                <div className="geo-inset rounded-xl p-2.5">
                  <div className="text-[10px] uppercase text-[#B8AF9C]">Dimensions / Features</div>
                  <div className="font-mono text-[#F3EFE6]">
                    {selectedDs.width_px ? `${selectedDs.width_px}x${selectedDs.height_px}` : `${selectedDs.feature_count ?? 0} features`}
                  </div>
                </div>
                <div className="geo-inset rounded-xl p-2.5">
                  <div className="text-[10px] uppercase text-[#B8AF9C]">GSD / Resolution</div>
                  <div className="font-mono text-[#F3EFE6]">
                    {selectedDs.resolution_m ? `${selectedDs.resolution_m.toFixed(3)} m/px` : "Vector"}
                  </div>
                </div>
                <div className="geo-inset rounded-xl p-2.5">
                  <div className="text-[10px] uppercase text-[#B8AF9C]">Quality / Blur</div>
                  <div className="font-mono text-[#C49BFF]">
                    {selectedDs.quality_metrics_json?.overall_quality || "N/A"}
                    {selectedDs.quality_metrics_json?.blur_laplacian_var
                      ? ` (${selectedDs.quality_metrics_json.blur_laplacian_var})`
                      : ""}
                  </div>
                </div>
              </div>

              {selectedDs.dataset_kind === "orthophoto" && !selectedDs.georeferencing_required && (
                <SwipeComparison
                  leftImageUrl={api.previewImageUrl(selectedDs.id, "original")}
                  rightImageUrl={api.previewImageUrl(selectedDs.id, "edge_map")}
                  leftLabel="Original Orthophoto"
                  rightLabel="Scharr Edge Map (Preprocessed)"
                />
              )}

              {/* Interactive GCP Georeferencing Workflow */}
              {selectedDs.georeferencing_required && (
                <div className="rounded-xl border border-amber-500/45 bg-amber-950/25 p-4 space-y-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2 text-sm font-semibold text-amber-200">
                      <Compass className="h-4 w-4" />
                      Missing Spatial Reference — GCP Georeferencing Procedure
                    </div>
                    <span className="rounded-full border border-amber-400/40 bg-amber-950/60 px-2.5 py-0.5 text-[10px] font-mono text-amber-200">
                      Plain JPG/PNG detected (no GeoTIFF CRS)
                    </span>
                  </div>
                  <p className="text-xs text-[#D5CCB9] leading-relaxed">
                    Raw drone photos lack embedded map coordinates. <b>1)</b> Click 3+ separated landmarks directly on the
                    image (or click <b>Place 4 Corner GCPs</b> below for local/demo calibration),{" "}
                    <b>2)</b> enter or verify their ground Easting/Northing in {targetCrs}, and{" "}
                    <b>3)</b> click <b>Georeference &amp; Compute RMSE</b> to convert into a mapped GeoTIFF for the 6-stage pipeline.
                  </p>

                  <div className="flex flex-wrap items-center gap-3 text-[11px] bg-[#15241E]/80 border border-[#E9E2D3]/15 rounded-xl p-2.5">
                    <label className="text-[#D5CCB9]">
                      Origin Easting (m):
                      <input
                        type="number"
                        step="1"
                        value={originX}
                        onChange={(e) => setOriginX(Number(e.target.value))}
                        className="geo-input ml-1.5 w-24 rounded px-1.5 py-0.5 font-mono"
                      />
                    </label>
                    <label className="text-[#D5CCB9]">
                      Origin Northing (m):
                      <input
                        type="number"
                        step="1"
                        value={originY}
                        onChange={(e) => setOriginY(Number(e.target.value))}
                        className="geo-input ml-1.5 w-24 rounded px-1.5 py-0.5 font-mono"
                      />
                    </label>
                    <label className="text-[#D5CCB9]">
                      GSD (m/px):
                      <input
                        type="number"
                        step="0.01"
                        min="0.01"
                        value={gsdM}
                        onChange={(e) => setGsdM(Number(e.target.value))}
                        className="geo-input ml-1.5 w-16 rounded px-1.5 py-0.5 font-mono"
                      />
                    </label>
                    <button
                      type="button"
                      onClick={handlePlaceCornerGcps}
                      className="geo-btn-secondary inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1 font-semibold text-[#C49BFF]"
                    >
                      <Crosshair className="h-3.5 w-3.5" />
                      Place 4 Corner GCPs
                    </button>
                  </div>

                  <div className="flex justify-center rounded-lg border border-[#E9E2D3]/20 bg-[#15241E] p-2 overflow-hidden">
                    <div className="relative inline-block">
                      <AuthorizedImage
                        src={api.previewImageUrl(selectedDs.id, "original")}
                        alt="Click image landmarks to place GCP pins"
                        onClick={handleImageClickForGcp}
                        className="block max-w-full max-h-72 w-auto h-auto select-none cursor-crosshair rounded"
                      />
                      {gcps.map((g, idx) => {
                        const leftPct = Math.max(0, Math.min(100, (g.pixel_x / Math.max(selectedDs.width_px || 800, 1)) * 100));
                        const topPct = Math.max(0, Math.min(100, (g.pixel_y / Math.max(selectedDs.height_px || 800, 1)) * 100));
                        return (
                          <div
                            key={`${g.label}-${idx}`}
                            title={`${g.label} (${g.pixel_x}, ${g.pixel_y})`}
                            style={{ left: `${leftPct}%`, top: `${topPct}%` }}
                            className={`pointer-events-none absolute -translate-x-1/2 -translate-y-1/2 flex h-5 min-w-5 items-center justify-center rounded-full border border-white px-1 text-[9px] font-bold shadow ${
                              g.is_checkpoint ? "bg-amber-500 text-[#13211C]" : "bg-[#8B45F7] text-white"
                            }`}
                          >
                            {idx + 1}
                          </div>
                        );
                      })}
                    </div>
                  </div>

                  <div className="flex flex-wrap items-center gap-3 text-xs">
                    <label className="text-[#E9E2D3]">
                      Target CRS:
                      <input
                        value={targetCrs}
                        onChange={(e) => setTargetCrs(e.target.value)}
                        className="geo-input ml-2 rounded px-2 py-1 font-mono text-[#C49BFF]"
                      />
                    </label>
                    <button
                      type="button"
                      onClick={handleRunGeoref}
                      disabled={georefBusy || gcps.filter((g) => !g.is_checkpoint).length < 3}
                      className="geo-btn-primary inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 font-semibold disabled:opacity-55"
                    >
                      {georefBusy ? (
                        <>
                          <Loader2 className="h-3.5 w-3.5 animate-spin" /> Georeferencing...
                        </>
                      ) : (
                        <>Georeference &amp; Compute RMSE ({gcps.length} pts)</>
                      )}
                    </button>
                    {gcps.length > 0 && (
                      <button
                        type="button"
                        onClick={() => setGcps([])}
                        className="geo-btn-secondary rounded-lg px-2.5 py-1.5"
                      >
                        Clear GCPs
                      </button>
                    )}
                  </div>

                  {gcps.length > 0 && (
                    <div className="overflow-x-auto">
                      <table className="w-full text-[11px] text-left text-[#E9E2D3]">
                        <thead>
                          <tr className="border-b border-[#E9E2D3]/18 text-[#C9C1B1]">
                            <th className="py-1">Label</th>
                            <th>Px X</th>
                            <th>Px Y</th>
                            <th>World X (Easting)</th>
                            <th>World Y (Northing)</th>
                            <th>Checkpoint?</th>
                            <th />
                          </tr>
                        </thead>
                        <tbody>
                          {gcps.map((g, idx) => (
                            <tr key={idx} className="border-b border-[#E9E2D3]/10">
                              <td className="py-1 font-mono">{g.label}</td>
                              <td>{g.pixel_x}</td>
                              <td>{g.pixel_y}</td>
                              <td>
                                <input
                                  type="number"
                                  step="0.01"
                                  value={g.world_x}
                                  onChange={(e) => {
                                    const copy = [...gcps];
                                    copy[idx].world_x = Number(e.target.value);
                                    setGcps(copy);
                                  }}
                                  className="geo-input w-28 rounded px-1.5 py-0.5"
                                />
                              </td>
                              <td>
                                <input
                                  type="number"
                                  step="0.01"
                                  value={g.world_y}
                                  onChange={(e) => {
                                    const copy = [...gcps];
                                    copy[idx].world_y = Number(e.target.value);
                                    setGcps(copy);
                                  }}
                                  className="geo-input w-28 rounded px-1.5 py-0.5"
                                />
                              </td>
                              <td>
                                <input
                                  type="checkbox"
                                  checked={g.is_checkpoint}
                                  onChange={(e) => {
                                    const copy = [...gcps];
                                    copy[idx].is_checkpoint = e.target.checked;
                                    setGcps(copy);
                                  }}
                                  className="accent-[#8B45F7]"
                                />
                              </td>
                              <td>
                                <button
                                  type="button"
                                  onClick={() => setGcps((prev) => prev.filter((_, i) => i !== idx))}
                                  className="rounded p-1 text-[#C9C1B1] hover:text-red-300"
                                  title="Remove GCP"
                                >
                                  <Trash2 className="h-3.5 w-3.5" />
                                </button>
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </div>
              )}

              {georefResult && (
                <div className="rounded-xl bg-emerald-950/50 border border-emerald-500/45 p-3 text-xs text-emerald-200 flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <span className="font-semibold text-emerald-100">Georeferencing Complete ({selectedDs.crs})</span>
                    {" — "}GCP RMSE: <b>{georefResult.gcp_rmse_m} m</b> | Held-out Checkpoint RMSE:{" "}
                    <b>{georefResult.checkpoint_rmse_xy_m ?? "N/A (no checkpoints)"} m</b>
                  </div>
                  {onNavigate && (
                    <button
                      type="button"
                      onClick={() => onNavigate("pipeline")}
                      className="geo-btn-primary inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold"
                    >
                      Proceed to 6-Stage Pipeline <ArrowRight className="h-3.5 w-3.5" />
                    </button>
                  )}
                </div>
              )}
            </>
          )}
        </div>
      </div>

      {/* Optional Roboflow Dataset Import */}
      <div className="geo-panel rounded-2xl p-4 space-y-3 text-xs">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="font-semibold text-[#F3EFE6]">
            Optional: Import Training Tiles from Roboflow (Uses Server ROBOFLOW_API_KEY)
          </div>
          <span className="text-[11px] text-[#C9C1B1]">Not required for local UAV GeoTIFF processing</span>
        </div>
        <div className="grid grid-cols-1 sm:grid-cols-4 gap-2">
          <input
            value={rfWorkspace}
            onChange={(e) => setRfWorkspace(e.target.value)}
            placeholder="Workspace (or .env default)"
            className="geo-input rounded-lg px-2.5 py-1.5"
          />
          <input
            value={rfProject}
            onChange={(e) => setRfProject(e.target.value)}
            placeholder="Project slug (or .env default)"
            className="geo-input rounded-lg px-2.5 py-1.5"
          />
          <input
            value={rfVersion}
            onChange={(e) => setRfVersion(e.target.value)}
            placeholder="Version (e.g. 1)"
            className="geo-input rounded-lg px-2.5 py-1.5 font-mono"
          />
          <button
            type="button"
            onClick={handleImportRoboflow}
            disabled={rfBusy}
            className="geo-btn-secondary rounded-lg px-3 py-1.5 font-semibold"
          >
            {rfBusy ? "Importing..." : "Import from Roboflow"}
          </button>
        </div>
        {rfMsg && (
          <div className="rounded-lg bg-emerald-950/50 border border-emerald-500/40 p-2 text-emerald-200">{rfMsg}</div>
        )}
        {rfErr && (
          <div className="rounded-lg bg-red-950/50 border border-red-500/40 p-2 text-red-200">{rfErr}</div>
        )}
      </div>
    </div>
  );
};
