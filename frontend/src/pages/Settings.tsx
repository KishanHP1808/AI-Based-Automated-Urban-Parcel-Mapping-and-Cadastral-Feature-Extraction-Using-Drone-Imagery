import React, { useEffect, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Cpu,
  Download,
  History,
  Laptop,
  RefreshCw,
  ShieldCheck,
} from "lucide-react";
import { BoundaryLegend } from "../components/BoundaryBadge";
import { PageHeader } from "../components/CommandPrimitives";
import { api } from "../services/api";
import { getDeviceMetadata, setDeviceToken } from "../services/deviceSession";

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
  const [healthInfo, setHealthInfo] = useState<any>(null);
  const [integrations, setIntegrations] = useState<any>(null);
  const [validating, setValidating] = useState(false);
  const [integrationErr, setIntegrationErr] = useState<string | null>(null);

  const [hfRepo, setHfRepo] = useState("ybelkada/segment-anything");
  const [hfFile, setHfFile] = useState("checkpoints/sam_vit_b_01ec64.pth");
  const [hfBusy, setHfBusy] = useState(false);
  const [hfResult, setHfResult] = useState<string | null>(null);
  const [hfErr, setHfErr] = useState<string | null>(null);

  const [nvPrompt, setNvPrompt] = useState(
    "Summarize best practices for verifying occluded urban parcel boundaries after drone orthophoto extraction."
  );
  const [nvBusy, setNvBusy] = useState(false);
  const [nvReply, setNvReply] = useState<string | null>(null);
  const [nvErr, setNvErr] = useState<string | null>(null);

  const [historyData, setHistoryData] = useState<any>(null);
  const [historyBusy, setHistoryBusy] = useState(false);
  const [historyErr, setHistoryErr] = useState<string | null>(null);
  const deviceMeta = getDeviceMetadata();

  const loadHistory = async () => {
    setHistoryBusy(true);
    setHistoryErr(null);
    try {
      const res = await api.authHistory(deviceMeta.device_id, 30);
      setHistoryData(res);
    } catch (ex: any) {
      setHistoryErr(ex?.message || "Could not load device & login history.");
    } finally {
      setHistoryBusy(false);
    }
  };

  useEffect(() => {
    api.systemHardware().then(setSysInfo).catch(() => {});
    api.healthReady().then(setHealthInfo).catch(() => {});
    api
      .getIntegrationsStatus()
      .then((res) => {
        setIntegrations(res);
        setIntegrationErr(null);
      })
      .catch((ex: any) => setIntegrationErr(ex?.message || "Could not load integration status."));
    loadHistory();
  }, []);

  const handleToggleAutoLogin = async (nextEnabled: boolean) => {
    setHistoryErr(null);
    try {
      const res = await api.updateCurrentDeviceAutoLogin({
        device_id: deviceMeta.device_id,
        enabled: nextEnabled,
        device_name: deviceMeta.device_name,
        platform: deviceMeta.platform,
        browser: deviceMeta.browser,
      });
      if (nextEnabled && res.device_token) {
        setDeviceToken(res.device_token);
      } else {
        setDeviceToken(null);
      }
      await loadHistory();
    } catch (ex: any) {
      setHistoryErr(ex?.message || "Failed to update automatic login setting.");
    }
  };

  const handleRevokeDevice = async (deviceId: string) => {
    setHistoryErr(null);
    try {
      await api.revokeDeviceSession(deviceId);
      if (deviceId === deviceMeta.device_id) {
        setDeviceToken(null);
      }
      await loadHistory();
    } catch (ex: any) {
      setHistoryErr(ex?.message || "Failed to revoke device session.");
    }
  };

  const handleValidateLive = async () => {
    setValidating(true);
    setIntegrationErr(null);
    try {
      const [res, hr] = await Promise.all([
        api.validateIntegrations(),
        api.healthReady().catch(() => null),
      ]);
      setIntegrations(res);
      if (hr) setHealthInfo(hr);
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

  const handleAskNvidia = async () => {
    if (!nvPrompt.trim()) return;
    setNvBusy(true);
    setNvErr(null);
    setNvReply(null);
    try {
      const res = await api.analyzeWithNvidia({ prompt: nvPrompt.trim() });
      setNvReply(`[${res.model}] ${res.reply}`);
    } catch (ex: any) {
      setNvErr(ex?.message || "NVIDIA NIM request failed.");
    } finally {
      setNvBusy(false);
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

      {/* Account & Device Login History */}
      <div className="geo-panel rounded-2xl p-5 space-y-4 text-xs">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2 text-sm font-semibold text-[#F3EFE6]">
            <History className="h-4 w-4 text-[#C49BFF]" />
            Account &amp; Device Login History
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <span className="rounded-full border border-[#8B45F7]/45 bg-[#8B45F7]/20 px-2.5 py-0.5 text-[10px] font-mono text-[#C49BFF]">
              {historyData?.auth_backend === "firebase"
                ? `Firebase Auth + Firestore (${historyData?.firestore_events_count ?? 0} cloud events)`
                : "Local Auth DB (Firebase Optional)"}
            </span>
            <button
              type="button"
              onClick={loadHistory}
              disabled={historyBusy}
              className="geo-btn-secondary inline-flex items-center gap-1 rounded-lg px-2.5 py-1 text-[11px]"
            >
              <RefreshCw className={`h-3 w-3 ${historyBusy ? "animate-spin" : ""}`} />
              Refresh
            </button>
          </div>
        </div>

        {historyErr && (
          <div className="rounded-lg border border-red-500/40 bg-red-950/50 p-2.5 text-red-200">
            {historyErr}
          </div>
        )}

        {(() => {
          const currentDev = (historyData?.devices || []).find((d: any) => d.is_current);
          const autoEnabled = Boolean(currentDev?.auto_login_enabled);
          return (
            <div className="geo-inset rounded-xl p-3 flex flex-wrap items-center justify-between gap-3">
              <div className="flex items-center gap-2.5">
                <Laptop className="h-4 w-4 text-[#C49BFF]" />
                <div>
                  <div className="font-semibold text-[#F3EFE6]">
                    This Device: {deviceMeta.device_name}
                  </div>
                  <div className="font-mono text-[10px] text-[#B8AF9C]">
                    ID: {deviceMeta.device_id} • Automatic Login:{" "}
                    <span className={autoEnabled ? "text-emerald-300" : "text-amber-300"}>
                      {autoEnabled ? "ENABLED" : "DISABLED"}
                    </span>
                  </div>
                </div>
              </div>
              <button
                type="button"
                onClick={() => handleToggleAutoLogin(!autoEnabled)}
                className={
                  autoEnabled
                    ? "rounded-lg border border-amber-500/45 bg-amber-950/50 px-3 py-1.5 font-semibold text-amber-200 hover:bg-amber-900/50"
                    : "geo-btn-primary rounded-lg px-3 py-1.5 font-semibold"
                }
              >
                {autoEnabled ? "Disable Auto-Login" : "Enable Auto-Login"}
              </button>
            </div>
          );
        })()}

        {/* Trusted / Seen Devices */}
        <div className="space-y-2">
          <div className="font-semibold text-[#E9E2D3]">Recognized Devices for {user?.email}</div>
          {(historyData?.devices || []).length === 0 ? (
            <div className="text-[#B8AF9C]">No device sessions recorded yet.</div>
          ) : (
            <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5">
              {(historyData?.devices || []).map((dev: any) => (
                <div key={dev.id} className="geo-inset rounded-xl p-3 flex items-start justify-between gap-2">
                  <div className="space-y-1 min-w-0">
                    <div className="flex flex-wrap items-center gap-1.5">
                      <span className="font-semibold text-[#F3EFE6] truncate">{dev.device_name}</span>
                      {dev.is_current && (
                        <span className="rounded-full border border-[#8B45F7]/50 bg-[#8B45F7]/20 px-1.5 py-0.5 text-[9px] font-mono text-[#C49BFF]">
                          CURRENT
                        </span>
                      )}
                      <span
                        className={`rounded-full border px-1.5 py-0.5 text-[9px] font-mono ${
                          dev.auto_login_enabled
                            ? "border-emerald-500/40 bg-emerald-950/55 text-emerald-300"
                            : "border-red-500/40 bg-red-950/55 text-red-200"
                        }`}
                      >
                        {dev.auto_login_enabled ? "AUTO-LOGIN" : dev.revoked ? "REVOKED" : "MANUAL"}
                      </span>
                    </div>
                    <div className="font-mono text-[10px] text-[#B8AF9C] truncate">
                      {dev.device_id} • IP {dev.ip_address || "unknown"} • {dev.auth_provider}
                    </div>
                    <div className="text-[10px] text-[#C9C1B1]">
                      Last active: {dev.last_seen_at ? new Date(dev.last_seen_at).toLocaleString() : "-"}
                    </div>
                  </div>
                  {!dev.revoked && (
                    <button
                      type="button"
                      onClick={() => handleRevokeDevice(dev.device_id)}
                      className="rounded border border-red-500/40 bg-red-950/40 px-2 py-1 text-[10px] text-red-200 hover:bg-red-900/50 shrink-0"
                    >
                      Revoke
                    </button>
                  )}
                </div>
              ))}
            </div>
          )}
        </div>

        {/* Chronological Sign-in / Auto-login / Sign-out Events */}
        <div className="space-y-2">
          <div className="font-semibold text-[#E9E2D3]">Recent Sign-In &amp; Auto-Login Activity</div>
          <div className="overflow-x-auto geo-inset rounded-xl">
            <table className="w-full text-left border-collapse text-[11px]">
              <thead>
                <tr className="border-b border-[#E9E2D3]/15 text-[#B8AF9C]">
                  <th className="py-2 px-3">Timestamp</th>
                  <th className="py-2 px-3">Event</th>
                  <th className="py-2 px-3">Device</th>
                  <th className="py-2 px-3">IP Address</th>
                  <th className="py-2 px-3">Auth DB</th>
                </tr>
              </thead>
              <tbody>
                {(historyData?.history || []).length === 0 ? (
                  <tr>
                    <td colSpan={5} className="py-3 px-3 text-[#B8AF9C]">
                      No authentication events logged yet.
                    </td>
                  </tr>
                ) : (
                  (historyData?.history || []).map((ev: any) => (
                    <tr key={ev.id} className="border-b border-[#E9E2D3]/8 last:border-none">
                      <td className="py-2 px-3 text-[#C9C1B1] whitespace-nowrap">
                        {ev.created_at ? new Date(ev.created_at).toLocaleString() : "-"}
                      </td>
                      <td className="py-2 px-3">
                        <span
                          className={`rounded-full border px-2 py-0.5 font-mono text-[10px] ${
                            ev.success
                              ? "border-emerald-500/35 bg-emerald-950/50 text-emerald-300"
                              : "border-red-500/40 bg-red-950/50 text-red-200"
                          }`}
                        >
                          {ev.event_type}
                        </span>
                      </td>
                      <td className="py-2 px-3 text-[#E9E2D3]">{ev.device_name}</td>
                      <td className="py-2 px-3 font-mono text-[#B8AF9C]">{ev.ip_address || "-"}</td>
                      <td className="py-2 px-3 font-mono text-[#C49BFF]">{ev.auth_backend}</td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </div>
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

        {healthInfo && (
          <div className="geo-inset rounded-xl p-3 flex flex-wrap items-center justify-between gap-2 text-[11px]">
            <div className="flex flex-wrap items-center gap-3">
              <span className="text-[#E9E2D3]">
                API Health: <b className="text-emerald-300">{healthInfo.status}</b>
              </span>
              <span className="text-[#E9E2D3]">
                Database:{" "}
                <b className={healthInfo.database_ok ? "text-emerald-300" : "text-red-300"}>
                  {healthInfo.database_backend}
                </b>
              </span>
              <span className="text-[#E9E2D3]">
                Upload Storage:{" "}
                <b className={healthInfo.upload_dir_writable ? "text-emerald-300" : "text-amber-300"}>
                  {healthInfo.upload_dir_writable ? "writable" : "read-only"}
                </b>
              </span>
            </div>
            {healthInfo.serverless_ephemeral && (
              <span className="rounded-full border border-amber-500/40 bg-amber-950/50 px-2.5 py-0.5 text-[10px] text-amber-200">
                Serverless Ephemeral SQLite (Auto-Recovery Active)
              </span>
            )}
          </div>
        )}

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

        {/* Optional NVIDIA NIM Advisory Assistant */}
        <div className="border-t border-[#E9E2D3]/12 pt-4 space-y-2.5">
          <div className="font-semibold text-[#F3EFE6]">
            Optional: NVIDIA NIM Advisory Cadastral Assistant (Server-Side Key)
          </div>
          <div className="flex flex-col sm:flex-row gap-2">
            <input
              value={nvPrompt}
              onChange={(e) => setNvPrompt(e.target.value)}
              placeholder="Ask NVIDIA NIM an advisory GIS / cadastral question..."
              className="geo-input flex-1 rounded-lg px-2.5 py-1.5 text-xs"
            />
            <button
              type="button"
              onClick={handleAskNvidia}
              disabled={nvBusy}
              className="geo-btn-secondary inline-flex items-center justify-center gap-1.5 rounded-lg px-3 py-1.5 font-semibold shrink-0"
            >
              <Cpu className="h-3.5 w-3.5 text-[#C49BFF]" />
              {nvBusy ? "Querying NIM..." : "Ask NVIDIA NIM"}
            </button>
          </div>
          {nvReply && (
            <div className="geo-inset rounded-lg p-3 text-xs text-[#E9E2D3] whitespace-pre-wrap leading-relaxed">
              {nvReply}
            </div>
          )}
          {nvErr && (
            <div className="rounded-lg bg-red-950/50 border border-red-500/40 p-2 text-red-200">{nvErr}</div>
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
