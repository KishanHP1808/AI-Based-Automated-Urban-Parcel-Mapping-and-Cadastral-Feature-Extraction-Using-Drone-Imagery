import React, { useEffect, useMemo, useState } from "react";
import {
  AlertCircle,
  Check,
  ClipboardList,
  Clock,
  FileText,
  Plus,
  Search,
  XCircle,
} from "lucide-react";
import { loadSchemeCatalog } from "../services/offlineCache";
import { ProjectDTO } from "../types";

export type ApplicationStatus =
  | "submitted"
  | "verification"
  | "field_survey"
  | "officer_review"
  | "action_required"
  | "approved"
  | "rejected";

export interface TrackedApplication {
  id: string;
  scheme: string;
  applicantOrWard: string;
  parcelRef: string;
  authority: string;
  status: ApplicationStatus;
  updatedAt: string;
  remarks: string;
}

interface StepDef {
  key: string;
  label: string;
  shortDesc: string;
}

const APPLICATION_STEPS: StepDef[] = [
  { key: "submitted", label: "Submitted", shortDesc: "Application & docs logged" },
  { key: "verification", label: "GIS & Doc Check", shortDesc: "CRS & legacy verification" },
  { key: "field_survey", label: "Field Survey", shortDesc: "Drone / ground-truthing" },
  { key: "officer_review", label: "Officer Review", shortDesc: "HITL & statutory review" },
  { key: "approved", label: "Approved / Issued", shortDesc: "Record / card issued" },
];

export const STATUS_META: Record<
  ApplicationStatus,
  {
    label: string;
    stepIndex: number;
    progressPct: number;
    badgeClass: string;
    barClass: string;
    isBlocked?: boolean;
    isRejected?: boolean;
  }
> = {
  submitted: {
    label: "Submitted",
    stepIndex: 0,
    progressPct: 20,
    badgeClass: "bg-[#263F36]/15 text-[#263F36] border-[#263F36]/30",
    barClass: "bg-[#8B45F7]",
  },
  verification: {
    label: "GIS & Doc Verification",
    stepIndex: 1,
    progressPct: 40,
    badgeClass: "bg-[#8B45F7]/15 text-[#5C1EC2] border-[#8B45F7]/35",
    barClass: "bg-[#8B45F7]",
  },
  field_survey: {
    label: "Field Survey In Progress",
    stepIndex: 2,
    progressPct: 60,
    badgeClass: "bg-[#8B45F7]/15 text-[#5C1EC2] border-[#8B45F7]/40",
    barClass: "bg-[#8B45F7]",
  },
  officer_review: {
    label: "Officer Review (HITL)",
    stepIndex: 3,
    progressPct: 80,
    badgeClass: "bg-[#8B45F7]/20 text-[#4B16A6] border-[#8B45F7]/45",
    barClass: "bg-[#8B45F7]",
  },
  action_required: {
    label: "Action Required (Occlusion / Query)",
    stepIndex: 2,
    progressPct: 55,
    badgeClass: "bg-amber-500/20 text-amber-900 border-amber-700/35",
    barClass: "bg-amber-600",
    isBlocked: true,
  },
  approved: {
    label: "Approved & Issued",
    stepIndex: 4,
    progressPct: 100,
    badgeClass: "bg-emerald-700/15 text-emerald-900 border-emerald-700/35",
    barClass: "bg-[#263F36]",
  },
  rejected: {
    label: "Rejected / Returned",
    stepIndex: 3,
    progressPct: 70,
    badgeClass: "bg-red-600/15 text-red-900 border-red-700/35",
    barClass: "bg-red-600",
    isRejected: true,
  },
};

const STORAGE_KEY = "cadastral_ai_tracked_applications_v1";

const DEFAULT_APPLICATIONS: TrackedApplication[] = [
  {
    id: "APP-NAKSHA-2026-0104",
    scheme: "NAKSHA Urban Drone Survey",
    applicantOrWard: "Thandavapura Ward-14 (ULB)",
    parcelRef: "BLOCK-01 / PARCEL-0001..0018",
    authority: "Municipal GIS & Dept. of Land Resources",
    status: "officer_review",
    updatedAt: "2026-11-30",
    remarks: "ICP + LSA alignment completed; awaiting final HITL sign-off on 2 boundary splits.",
  },
  {
    id: "APP-SVAM-2026-0089",
    scheme: "SVAMITVA Property Card (Sanad)",
    applicantOrWard: "Nanjangud Abadi Cluster-B",
    parcelRef: "PARCEL-0011 (Abadi Plot #42)",
    authority: "Ministry of Panchayati Raj & Survey Dept.",
    status: "action_required",
    updatedAt: "2026-11-29",
    remarks: "Canopy occlusion detected along East wall; field ground-truthing measurement requested.",
  },
  {
    id: "APP-MOJ-2026-0312",
    scheme: "Karnataka Mojini / e-Swathu Linkage",
    applicantOrWard: "Mysuru South Revenue Circle",
    parcelRef: "SY-114/2A (EPSG:32643)",
    authority: "Karnataka Revenue & RDPR",
    status: "field_survey",
    updatedAt: "2026-11-28",
    remarks: "GCP checkpoints verified (RMSE < 0.35 m); rover survey team scheduled.",
  },
  {
    id: "APP-ULPIN-2026-0471",
    scheme: "DILRMP ULPIN (Bhu-Aadhaar) Issuance",
    applicantOrWard: "MIT Institutional Layout Zone",
    parcelRef: "PARCEL-0004 (14-Digit ID Pending)",
    authority: "State Survey Settlement & DoLR",
    status: "approved",
    updatedAt: "2026-11-26",
    remarks: "Spatial geometry reconciled and ULPIN draft dossier exported.",
  },
  {
    id: "APP-PMAY-2026-0219",
    scheme: "PMAY-U / AMRUT 2.0 GIS Screening",
    applicantOrWard: "Ward-09 Civic Housing Pocket",
    parcelRef: "PARCEL-0023",
    authority: "Urban Local Body / MoHUA",
    status: "verification",
    updatedAt: "2026-11-25",
    remarks: "Orthophoto uploaded; checking road setback and non-encroachment buffers.",
  },
];

interface Props {
  activeProject: ProjectDTO | null;
}

export const ApplicationTracker: React.FC<Props> = ({ activeProject }) => {
  const [applications, setApplications] = useState<TrackedApplication[]>(() => {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (raw) {
        const parsed = JSON.parse(raw);
        if (Array.isArray(parsed) && parsed.length > 0) return parsed;
      }
    } catch {
      // ignore storage errors
    }
    return DEFAULT_APPLICATIONS;
  });

  useEffect(() => {
    try {
      if (localStorage.getItem(STORAGE_KEY)) return;
    } catch {
      // continue
    }
    loadSchemeCatalog().then(({ catalog }) => {
      if (catalog?.defaultApplications?.length) {
        setApplications(catalog.defaultApplications as TrackedApplication[]);
      }
    });
  }, []);

  const [search, setSearch] = useState("");
  const [statusFilter, setStatusFilter] = useState<"all" | ApplicationStatus>("all");
  const [showAdd, setShowAdd] = useState(false);

  const [newScheme, setNewScheme] = useState("NAKSHA Urban Drone Survey");
  const [newWard, setNewWard] = useState("");
  const [newParcel, setNewParcel] = useState("");
  const [newStatus, setNewStatus] = useState<ApplicationStatus>("submitted");

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(applications));
    } catch {
      // ignore quota errors
    }
  }, [applications]);

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase();
    return applications.filter((app) => {
      if (statusFilter !== "all" && app.status !== statusFilter) return false;
      if (!q) return true;
      return (
        app.id.toLowerCase().includes(q) ||
        app.scheme.toLowerCase().includes(q) ||
        app.applicantOrWard.toLowerCase().includes(q) ||
        app.parcelRef.toLowerCase().includes(q)
      );
    });
  }, [applications, search, statusFilter]);

  const handleStatusChange = (appId: string, nextStatus: ApplicationStatus) => {
    const today = new Date().toISOString().slice(0, 10);
    setApplications((prev) =>
      prev.map((a) =>
        a.id === appId
          ? {
              ...a,
              status: nextStatus,
              updatedAt: today,
              remarks: `Status updated to "${STATUS_META[nextStatus].label}".`,
            }
          : a
      )
    );
  };

  const handleAddApplication = (e: React.FormEvent) => {
    e.preventDefault();
    if (!newWard.trim() || !newParcel.trim()) return;
    const num = String(applications.length + 101).padStart(4, "0");
    const today = new Date().toISOString().slice(0, 10);
    const created: TrackedApplication = {
      id: `APP-CAD-2026-${num}`,
      scheme: newScheme,
      applicantOrWard: newWard.trim(),
      parcelRef: newParcel.trim(),
      authority: activeProject ? `${activeProject.location} Survey Desk` : "Revenue / Municipal GIS Desk",
      status: newStatus,
      updatedAt: today,
      remarks: "Added to Application Tracker for lifecycle monitoring.",
    };
    setApplications((prev) => [created, ...prev]);
    setNewWard("");
    setNewParcel("");
    setNewStatus("submitted");
    setShowAdd(false);
  };

  return (
    <section
      aria-labelledby="application-tracker-heading"
      className="geo-panel rounded-2xl p-5 space-y-4"
    >
      {/* Header */}
      <div className="flex flex-wrap items-start justify-between gap-3 border-b border-[#E9E2D3]/14 pb-3.5">
        <div className="space-y-1">
          <div className="flex flex-wrap items-center gap-2">
            <ClipboardList className="h-4 w-4 text-[#C49BFF] shrink-0" />
            <h2 id="application-tracker-heading" className="text-base font-semibold text-[#F3EFE6]">
              Application Tracker
            </h2>
            <span className="rounded-full bg-[#8B45F7]/20 border border-[#8B45F7]/40 px-2.5 py-0.5 font-mono text-[10px] text-[#FAF7F1]">
              {applications.length} Tracked
            </span>
          </div>
          <p className="text-xs text-[#C9C1B1]">
            Monitor cadastral survey, property card, and land-record applications with status-mapped step-by-step workflow timelines.
          </p>
        </div>

        <button
          type="button"
          onClick={() => setShowAdd((v) => !v)}
          className="geo-btn-primary inline-flex items-center gap-1.5 rounded-lg px-3.5 py-1.5 text-xs font-semibold"
        >
          <Plus className="h-3.5 w-3.5" />
          {showAdd ? "Cancel" : "Track Application"}
        </button>
      </div>

      {/* Add Application Form */}
      {showAdd && (
        <form
          onSubmit={handleAddApplication}
          className="geo-inset rounded-xl p-3.5 grid grid-cols-1 md:grid-cols-4 gap-2.5 text-xs"
        >
          <select
            value={newScheme}
            onChange={(e) => setNewScheme(e.target.value)}
            className="geo-input rounded-lg px-2.5 py-2"
          >
            <option>NAKSHA Urban Drone Survey</option>
            <option>SVAMITVA Property Card (Sanad)</option>
            <option>Karnataka Mojini / e-Swathu Linkage</option>
            <option>DILRMP ULPIN (Bhu-Aadhaar) Issuance</option>
            <option>PMAY-U / AMRUT 2.0 GIS Screening</option>
          </select>
          <input
            required
            placeholder="Ward / Applicant Area (e.g. Ward-14)"
            value={newWard}
            onChange={(e) => setNewWard(e.target.value)}
            className="geo-input rounded-lg px-2.5 py-2"
          />
          <input
            required
            placeholder="Parcel Ref (e.g. PARCEL-0005)"
            value={newParcel}
            onChange={(e) => setNewParcel(e.target.value)}
            className="geo-input rounded-lg px-2.5 py-2"
          />
          <div className="flex gap-2">
            <select
              value={newStatus}
              onChange={(e) => setNewStatus(e.target.value as ApplicationStatus)}
              className="geo-input flex-1 rounded-lg px-2 py-2"
            >
              {(Object.keys(STATUS_META) as ApplicationStatus[]).map((k) => (
                <option key={k} value={k}>
                  {STATUS_META[k].label}
                </option>
              ))}
            </select>
            <button
              type="submit"
              className="geo-btn-primary rounded-lg px-3.5 py-2 font-semibold shrink-0"
            >
              Add
            </button>
          </div>
        </form>
      )}

      {/* Search & Status Filters */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="relative flex-1 min-w-[220px]">
          <Search className="pointer-events-none absolute left-3 top-1/2 -translate-y-1/2 h-3.5 w-3.5 text-[#B8AF9C]" />
          <input
            type="text"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Filter by Application ID, scheme, ward, or parcel..."
            className="geo-input w-full rounded-lg pl-8 pr-3 py-2 text-xs"
          />
        </div>

        <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
          {(
            [
              ["all", "All"],
              ["submitted", "Submitted"],
              ["verification", "Verification"],
              ["field_survey", "Field Survey"],
              ["officer_review", "Officer Review"],
              ["action_required", "Action Required"],
              ["approved", "Approved"],
            ] as const
          ).map(([id, label]) => (
            <button
              key={id}
              type="button"
              onClick={() => setStatusFilter(id)}
              className={`rounded-full px-3 py-1 border font-medium transition ${
                statusFilter === id
                  ? "bg-[#8B45F7] border-[#A46CF9] text-[#FAF7F1] shadow-sm"
                  : "bg-[#192B24]/75 border-[#E9E2D3]/18 text-[#D5CCB9] hover:border-[#E9E2D3]/35 hover:text-[#FAF7F1]"
              }`}
            >
              {label}
            </button>
          ))}
        </div>
      </div>

      {/* Warm Beige Application Cards with Electric Purple Step-by-Step Progress Bars */}
      <div className="space-y-3">
        {filtered.length === 0 ? (
          <div className="geo-inset rounded-xl p-5 text-center text-xs text-[#C9C1B1]">
            No applications match the current filter.
          </div>
        ) : (
          filtered.map((app) => {
            const meta = STATUS_META[app.status];
            const activeStepIdx = meta.stepIndex;

            return (
              <div
                key={app.id}
                className="geo-panel-beige rounded-xl p-4 space-y-3.5 transition hover:border-[#8B45F7]/45"
              >
                {/* Application Metadata Row */}
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div className="space-y-0.5 min-w-0">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="font-mono text-xs font-bold text-[#5C1EC2]">
                        {app.id}
                      </span>
                      <span className="text-xs font-bold text-[#13211C]">{app.scheme}</span>
                      <span
                        className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[10px] font-semibold ${meta.badgeClass}`}
                      >
                        {meta.isBlocked && <AlertCircle className="h-3 w-3" />}
                        {meta.isRejected && <XCircle className="h-3 w-3" />}
                        {!meta.isBlocked && !meta.isRejected && app.status !== "approved" && (
                          <Clock className="h-3 w-3" />
                        )}
                        {app.status === "approved" && <Check className="h-3 w-3" />}
                        {meta.label}
                      </span>
                    </div>
                    <div className="text-[11px] text-[#3B5248]">
                      {app.applicantOrWard} • Parcel:{" "}
                      <span className="font-mono font-medium text-[#182922]">{app.parcelRef}</span> •{" "}
                      {app.authority}
                    </div>
                  </div>

                  <div className="flex flex-wrap items-center gap-2">
                    <span className="font-mono text-[11px] text-[#5C1EC2] font-bold">
                      Step {activeStepIdx + 1}/{APPLICATION_STEPS.length} ({meta.progressPct}%)
                    </span>
                    <select
                      aria-label={`Update status for ${app.id}`}
                      value={app.status}
                      onChange={(e) => handleStatusChange(app.id, e.target.value as ApplicationStatus)}
                      className="rounded-md border border-[#263F36]/25 bg-[#FAF7F1] px-2 py-1 text-[11px] font-medium text-[#182922] focus:outline-none focus:border-[#8B45F7]"
                    >
                      {(Object.keys(STATUS_META) as ApplicationStatus[]).map((k) => (
                        <option key={k} value={k} className="bg-[#FAF7F1] text-[#182922]">
                          {STATUS_META[k].label}
                        </option>
                      ))}
                    </select>
                  </div>
                </div>

                {/* Continuous Visual Progress Bar */}
                <div className="space-y-3">
                  <div
                    role="progressbar"
                    aria-valuenow={meta.progressPct}
                    aria-valuemin={0}
                    aria-valuemax={100}
                    aria-label={`${app.id} progress ${meta.progressPct}%`}
                    className="w-full h-2 rounded-full bg-[#263F36]/15 border border-[#263F36]/15 overflow-hidden"
                  >
                    <div
                      className={`h-full rounded-full transition-all duration-500 ${meta.barClass}`}
                      style={{ width: `${meta.progressPct}%` }}
                    />
                  </div>

                  {/* Step-by-Step Progress Indicator */}
                  <div className="grid grid-cols-5 gap-1.5 pt-0.5">
                    {APPLICATION_STEPS.map((step, idx) => {
                      const isApprovedAll = app.status === "approved";
                      const isCompleted = isApprovedAll ? true : idx < activeStepIdx;
                      const isCurrent = !isApprovedAll && idx === activeStepIdx;

                      const nodeClass = isCompleted
                        ? "bg-[#263F36] border-[#263F36] text-[#E9E2D3]"
                        : isCurrent && meta.isRejected
                        ? "bg-red-600 border-red-700 text-white ring-4 ring-red-500/20"
                        : isCurrent && meta.isBlocked
                        ? "bg-amber-600 border-amber-700 text-white ring-4 ring-amber-500/25"
                        : isCurrent
                        ? "bg-[#8B45F7] border-[#742EE3] text-[#FAF7F1] ring-4 ring-[#8B45F7]/25"
                        : "bg-[#F3EFE6] border-[#263F36]/25 text-[#6D7D75]";

                      const connectorClass =
                        idx < activeStepIdx || isApprovedAll
                          ? "bg-[#8B45F7]/80"
                          : "bg-[#263F36]/18";

                      return (
                        <div key={step.key} className="relative flex flex-col items-center text-center">
                          {idx < APPLICATION_STEPS.length - 1 && (
                            <div
                              className={`hidden sm:block absolute top-3 left-1/2 w-[calc(100%+0.375rem)] h-0.5 z-0 ${connectorClass}`}
                            />
                          )}

                          <div
                            className={`relative z-10 flex h-6 w-6 items-center justify-center rounded-full border text-[10px] font-bold transition-all ${nodeClass}`}
                          >
                            {isCompleted ? (
                              <Check className="h-3.5 w-3.5 stroke-[2.5]" />
                            ) : isCurrent && meta.isRejected ? (
                              <XCircle className="h-3.5 w-3.5" />
                            ) : isCurrent && meta.isBlocked ? (
                              <AlertCircle className="h-3.5 w-3.5" />
                            ) : (
                              idx + 1
                            )}
                          </div>

                          <div
                            className={`mt-1.5 text-[11px] font-semibold leading-tight ${
                              isCompleted || isCurrent ? "text-[#182922]" : "text-[#6D7D75]"
                            }`}
                          >
                            {step.label}
                          </div>
                          <div className="hidden md:block text-[10px] text-[#4D655B] leading-tight mt-0.5">
                            {step.shortDesc}
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>

                {/* Remarks & Last Updated */}
                <div className="flex flex-wrap items-center justify-between gap-2 border-t border-[#263F36]/12 pt-2 text-[11px] text-[#3B5248]">
                  <span className="inline-flex items-center gap-1.5">
                    <FileText className="h-3.5 w-3.5 text-[#8B45F7] shrink-0" />
                    {app.remarks}
                  </span>
                  <span className="font-mono text-[10px] text-[#4D655B]">
                    Updated: {app.updatedAt}
                  </span>
                </div>
              </div>
            );
          })
        )}
      </div>
    </section>
  );
};
