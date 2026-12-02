import React, { useEffect, useState } from "react";
import { AlertTriangle, CheckCircle2, Cpu, Download, RefreshCw, ShieldCheck } from "lucide-react";
import { BoundaryLegend } from "../components/BoundaryBadge";
import { PageHeader } from "../components/CommandPrimitives";
import { api } from "../services/api";

function statusPillClasses(status: string, valid: boolean | null): string {
  if (valid === false) return "border-red-500/45 bg-red-950/60 text-red-200";
  if (status === "active" || status === "ready") return "border-emerald-500/40 bg-emerald-950/60 text-emerald-300";
  if (status === "sqlite_fallback" || status === "configured" || status === "configured_disabled") {
    return "border-[#8B45F7]/45 bg-[#8B45F7]/20 text-[#C49BFF]";
  }
  return "border-[#E9E2D3]/20 bg-[#263F36]/75 text-[#C9C1B1]";
}

export const Settings: React.FC<{ user: any; onLogout: () => void }> = ({ user, onLogout }) => {
  const [sysInfo, setSysInfo] = useState<any>(null);
  const [integrations, setIntegrations] = useState<any>(null);
  const [validating, setValidating] = useState(false);
  const [integrationErr, setIntegrationErr] = useState<string | null>(null);

  const [hfRepo, setHfRepo] = useState("ybelkada/segment-anything");
  const [hfFile, setHfFile] = useState("checkpoints/sam_vit_b_01ec64.pth");
  const [hfBusy, setHfBusy] = useState(false);
  const [hfResult, setHfResult] = useState<string | null>(null);
  const [hfErr, setHfErr] = useState<string | null>(null);

  useEffect(() => {
    api.systemHardware().then(setSysInfo).catch(() => {});
    api
      .getIntegrationsStatus()
      .then((res) => {
        setIntegrations(res);
        setIntegrationErr(null);
      })
      .catch((ex: any) => setIntegrationErr(ex?.message || "Could not load integration status."));
  }, []);

  const handleValidateLive = async () => {
    setValidating(true);
    setIntegrationErr(null);
    try {
      const res = await api.validateIntegrations();
      setIntegrations(res);
    } catch (ex: any) {
      setIntegrationErr(ex?.message || "Validation request failed.");
    } finally {
      setValidating(false);
    }
  };

  const handleDownloadWeights = async () => {
    setHfBusy(true);
    setHfErr(null);
    setHfResult(null);
    try {
      const res = await api.downloadHfWeights({ repo_id: hfRepo, filename: hfFile });
      const mb = (res.size_bytes / (1024 * 1024)).toFixed(1);
      setHfResult(
        `Downloaded ${res.filename} (${mb} MB, ${res.authenticated ? "authenticated" : "public"}) -> ${res.path}`
      );
      api.systemHardware().then(setSysInfo).catch(() => {});
      api.getIntegrationsStatus().then(setIntegrations).catch(() => {});
    } catch (ex: any) {
      setHfErr(ex?.message || "Model download failed.");
    } finally {
      setHfBusy(false);
    }
  };

  const localLibs = sysInfo?.hardware?.local_libraries || {};

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="System Governance &amp; Telemetry"
        title="System Settings, API Integrations &amp; Validation"
        subtitle="Server-side API key configuration, PostgreSQL/PostGIS diagnostics, local Python AI/GIS stack, and optional external integrations."
        actions={
          <button
            type="button"
            onClick={handleValidateLive}
            disabled={validating}
            className="geo-btn-primary inline-flex items-center gap-1.5 rounded-lg px-3.5 py-2 text-xs font-semibold"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${validating ? "animate-spin" : ""}`} />
            {validating ? "Validating..." : "Validate Live Connections"}
          </button>
        }
      />

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div className="geo-panel-beige rounded-2xl p-5 space-y-2.5 text-xs">
          <div className="text-sm font-semibold text-[#13211C] border-b border-[#263F36]/15 pb-2">
            Authenticated Analyst Session
          </div>
          <div className="text-[#263F36]">
            Name: <b className="text-[#13211C]">{user?.full_name}</b>
          </div>
          <div className="text-[#263F36]">
            Email: <span className="font-mono font-semibold text-[#5C1EC2]">{user?.email}</span>
          </div>
          <div className="text-[#263F36]">
            Role: <span className="font-mono font-semibold text-[#182922]">{user?.role}</span>
          </div>
          <button
            onClick={onLogout}
            className="mt-2 rounded-lg bg-red-700 hover:bg-red-600 px-3.5 py-2 font-semibold text-white transition"
          >
            Sign Out
          </button>
        </div>

        <div className="geo-panel rounded-2xl p-5 space-y-2.5 text-xs">
          <div className="text-sm font-semibold text-[#F3EFE6] flex items-center gap-2">
            <Cpu className="h-4 w-4 text-[#C49BFF]" /> Runtime Hardware &amp; Local AI/GIS Stack
          </div>
          <pre className="geo-inset rounded-xl p-3 text-[11px] text-[#E9E2D3] overflow-x-auto max-h-48">
            {JSON.stringify(
              {
                device: sysInfo?.hardware?.device,
                recommended_execution_mode: sysInfo?.hardware?.recommended_execution_mode,
                sam_checkpoint_exists: sysInfo?.hardware?.sam_checkpoint_exists,
                database_backend: sysInfo?.database_backend,
                local_libraries: localLibs,
              },
              null,
              2
            )}
          </pre>
        </div>
      </div>

      {/* API Integrations & Configuration Validation */}
      <div className="geo-panel rounded-2xl p-5 space-y-4 text-xs">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2 text-sm font-semibold text-[#F3EFE6]">
            <ShieldCheck className="h-4 w-4 text-[#C49BFF]" />
            Environment &amp; External API Integrations (All External APIs Optional)
          </div>
          <span className="rounded-full border border-emerald-500/35 bg-emerald-950/50 px-2.5 py-0.5 text-[10px] font-mono text-emerald-300">
            Core Pipeline Runs 100% Locally
          </span>
        </div>

        {integrationErr && (
          <div className="rounded-xl border border-amber-500/45 bg-amber-950/50 p-3 text-amber-200 flex items-center gap-2">
            <AlertTriangle className="h-4 w-4 shrink-0" />
            <span>{integrationErr}</span>
          </div>
        )}

        {integrations?.errors?.length > 0 && (
          <div className="rounded-xl border border-red-500/45 bg-red-950/50 p-3 space-y-1 text-red-200">
            <div className="font-semibold">Configuration Validation Errors:</div>
            {integrations.errors.map((e: string, idx: number) => (
              <div key={idx}>• {e}</div>
            ))}
          </div>
        )}

        {integrations?.warnings?.length > 0 && (
          <div className="rounded-xl border border-amber-500/40 bg-amber-950/40 p-3 space-y-1 text-amber-200">
            {integrations.warnings.map((w: string, idx: number) => (
              <div key={idx}>• {w}</div>
            ))}
          </div>
        )}

        <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
          {(integrations?.integrations || []).map((item: any) => (
            <div key={item.key} className="geo-inset rounded-xl p-3.5 space-y-1.5">
              <div className="flex items-center justify-between gap-2">
                <span className="font-semibold text-[#F3EFE6]">{item.name}</span>
                <span
                  className={`rounded-full border px-2 py-0.5 font-mono text-[10px] ${statusPillClasses(
                    item.status,
                    item.valid
                  )}`}
                >
                  {item.status}
                </span>
              </div>
              <div className="text-[#C9C1B1] leading-relaxed">{item.message}</div>
              {item.masked_key && (
                <div className="font-mono text-[10px] text-[#C49BFF]">
                  Configured Key: {item.masked_key} (server-side only)
                </div>
              )}
            </div>
          ))}
        </div>

        {/* Optional Hugging Face SAM Weight Downloader */}
        <div className="border-t border-[#E9E2D3]/12 pt-4 space-y-2.5">
          <div className="font-semibold text-[#F3EFE6]">
            Optional: Download SAM ViT-B Weights via Hugging Face (Public or HF_TOKEN Auth)
          </div>
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-2">
            <input
              value={hfRepo}
              onChange={(e) => setHfRepo(e.target.value)}
              placeholder="Hugging Face repo_id (owner/repo)"
              className="geo-input rounded-lg px-2.5 py-1.5 font-mono"
            />
            <input
              value={hfFile}
              onChange={(e) => setHfFile(e.target.value)}
              placeholder="Weight filename"
              className="geo-input rounded-lg px-2.5 py-1.5 font-mono"
            />
            <button
              type="button"
              onClick={handleDownloadWeights}
              disabled={hfBusy}
              className="geo-btn-secondary inline-flex items-center justify-center gap-1.5 rounded-lg px-3 py-1.5 font-semibold"
            >
              <Download className="h-3.5 w-3.5 text-[#C49BFF]" />
              {hfBusy ? "Downloading..." : "Download Weights"}
            </button>
          </div>
          {hfResult && (
            <div className="rounded-lg bg-emerald-950/50 border border-emerald-500/40 p-2 text-emerald-200 flex items-center gap-1.5">
              <CheckCircle2 className="h-3.5 w-3.5 shrink-0" />
              <span>{hfResult}</span>
            </div>
          )}
          {hfErr && (
            <div className="rounded-lg bg-red-950/50 border border-red-500/40 p-2 text-red-200">{hfErr}</div>
          )}
        </div>
      </div>

      <div className="geo-panel rounded-2xl p-5 space-y-3">
        <div className="text-sm font-semibold text-[#F3EFE6]">Strictly Enforced Five Boundary States</div>
        <BoundaryLegend />
      </div>
    </div>
  );
};
