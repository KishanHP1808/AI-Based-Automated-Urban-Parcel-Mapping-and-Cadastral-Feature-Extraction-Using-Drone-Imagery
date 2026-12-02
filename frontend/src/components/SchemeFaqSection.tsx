import React, { useEffect, useMemo, useState } from "react";
import {
  ChevronDown,
  ChevronUp,
  Compass,
  Database,
  FileCheck2,
  HelpCircle,
  Search,
  Sparkles,
  X,
} from "lucide-react";
import { inspectOfflineStatus, loadSchemeCatalog } from "../services/offlineCache";
import { ProjectDTO } from "../types";

export type IntentCategoryId =
  | "all"
  | "urban_drone_survey"
  | "rural_property_card"
  | "land_digitization"
  | "karnataka_portals"
  | "urban_planning"
  | "legal_compliance";

interface IntentProfile {
  id: IntentCategoryId;
  label: string;
  shortLabel: string;
  description: string;
  triggerTerms: string[];
}

interface SchemeFaqItem {
  id: string;
  intent: Exclude<IntentCategoryId, "all">;
  schemeName: string;
  authority: string;
  question: string;
  answer: string;
  keywords: string[];
  recommendedAction?: { label: string; tab: string };
}

const INTENT_PROFILES: IntentProfile[] = [
  {
    id: "all",
    label: "All Government Schemes",
    shortLabel: "All Schemes",
    description: "Browse all central & state cadastral, drone-survey, and urban land-record schemes.",
    triggerTerms: [],
  },
  {
    id: "urban_drone_survey",
    label: "Urban Drone Mapping (NAKSHA)",
    shortLabel: "Urban Survey (NAKSHA)",
    description: "Urban aerial cadastral surveys, property tax GIS, and municipal parcel mapping.",
    triggerTerms: [
      "urban", "city", "town", "ward", "municipal", "naksha", "drone", "uav",
      "orthophoto", "aerial", "parcel", "mapping", "building", "footprint",
    ],
  },
  {
    id: "rural_property_card",
    label: "Rural & Abadi Property Cards (SVAMITVA)",
    shortLabel: "Property Cards (SVAMITVA)",
    description: "Abadi area drone mapping, legal property cards (Sanad), and village boundary clarity.",
    triggerTerms: [
      "svamitva", "village", "rural", "abadi", "gram", "panchayat", "property card",
      "sanad", "loan", "mortgage", "bank", "ownership", "homeowner",
    ],
  },
  {
    id: "land_digitization",
    label: "Land Record Modernization (DILRMP & ULPIN)",
    shortLabel: "Digitization (DILRMP / ULPIN)",
    description: "14-digit Bhu-Aadhaar (ULPIN), cadastral map digitization, and spatial-textual linkage.",
    triggerTerms: [
      "dilrmp", "ulpin", "bhu-aadhaar", "bhuaadhaar", "aadhaar", "digitize",
      "digitization", "ror", "record of rights", "mutation", "geo-reference",
      "georeference", "shapefile", "legacy", "alignment",
    ],
  },
  {
    id: "karnataka_portals",
    label: "Karnataka Land & Civic Portals (Bhoomi / e-Swathu / Dishank)",
    shortLabel: "Karnataka (Bhoomi / e-Swathu)",
    description: "State-level land records, RTC/Pahani, Mojini survey, e-Swathu, and Dishank.",
    triggerTerms: [
      "karnataka", "mysuru", "mysore", "thandavapura", "bhoomi", "rtc", "pahani",
      "e-swathu", "eswathu", "dishank", "mojini", "khata", "e-khata", "ekhata",
      "state", "revenue",
    ],
  },
  {
    id: "urban_planning",
    label: "Urban Planning & Housing (AMRUT 2.0 / PMAY-U)",
    shortLabel: "Urban Civic (AMRUT / PMAY-U)",
    description: "GIS-based master plans, civic infrastructure, and urban housing verification.",
    triggerTerms: [
      "amrut", "pmay", "housing", "subsidy", "master plan", "gis", "zoning",
      "infrastructure", "civic", "planning", "smart city", "encroachment", "road",
    ],
  },
  {
    id: "legal_compliance",
    label: "Disputes, Guardrails & Legal Validity",
    shortLabel: "Legal & Compliance",
    description: "Statutory approval boundaries, encroachment alerts, and HITL survey rules.",
    triggerTerms: [
      "legal", "law", "valid", "binding", "court", "dispute", "encroachment",
      "boundary", "advisory", "surveyor", "hitl", "verify", "official", "accuracy",
    ],
  },
];

const SCHEME_FAQS: SchemeFaqItem[] = [
  {
    id: "naksha-overview",
    intent: "urban_drone_survey",
    schemeName: "NAKSHA (DLR / MoRD)",
    authority: "Dept. of Land Resources & Survey of India",
    question: "How does the NAKSHA urban drone-survey programme relate to this Urban Cadastral AI workbench?",
    answer:
      "NAKSHA (National Geospatial Knowledge-based Land Survey of Urban Habitations) uses UAV orthophotos, LiDAR/DSM, and GIS workflows to modernize urban land records. This workbench mirrors that technical pipeline—performing tiling, SAM/watershed segmentation, Random Forest land-cover classification, occlusion recovery, and ICP + Hierarchical LSA alignment against legacy cadastral vectors.",
    keywords: [
      "naksha", "urban", "drone", "uav", "survey", "orthophoto", "municipal", "city",
      "ward", "cadastral", "mapping", "pipeline",
    ],
    recommendedAction: { label: "Open Pipeline Runner", tab: "pipeline" },
  },
  {
    id: "naksha-outputs",
    intent: "urban_drone_survey",
    schemeName: "NAKSHA Urban GIS",
    authority: "Urban Local Bodies (ULBs) & Revenue Dept.",
    question: "Which export formats from this tool align with municipal GIS and urban survey workflows?",
    answer:
      "From Exports & Reports, you can download a QGIS-ready ZIP bundle containing CRS-preserving GeoJSON, Shapefile, GeoPackage (.gpkg), KML, CSV parcel registers, GeoTIFF overlays, and .qml layer styles—suitable for inspection in municipal GIS desks alongside projected UTM coordinates.",
    keywords: [
      "export", "qgis", "shapefile", "geojson", "geopackage", "kml", "ulb", "municipal",
      "urban", "gis", "crs", "utm", "naksha",
    ],
    recommendedAction: { label: "Go to Exports & Reports", tab: "reports" },
  },
  {
    id: "svamitva-purpose",
    intent: "rural_property_card",
    schemeName: "SVAMITVA Scheme",
    authority: "Ministry of Panchayati Raj & Survey of India",
    question: "What is the SVAMITVA scheme and how are drone orthophotos used to issue Property Cards?",
    answer:
      "SVAMITVA maps inhabited rural (Abadi) areas using high-resolution drone orthophotos to demarcate household parcels and issue official Property Cards (Sanads). Accurate parcel boundary extraction helps homeowners access institutional credit, reduce property disputes, and support Gram Panchayat development planning.",
    keywords: [
      "svamitva", "property card", "sanad", "rural", "village", "abadi", "panchayat",
      "drone", "loan", "bank", "credit", "ownership", "home",
    ],
  },
  {
    id: "svamitva-occlusion",
    intent: "rural_property_card",
    schemeName: "SVAMITVA / Field Verification",
    authority: "Survey Teams & Gram Sabha",
    question: "How should tree canopy or roof overhang occlusions in drone imagery be handled before issuing property records?",
    answer:
      "Boundaries hidden under trees, shadows, or roof overhangs cannot be treated as finalized ground truth from aerial imagery alone. This system flags such segments as dashed red 'Inferred Occluded' boundaries with heuristic confidence scores so field surveyors can prioritize them for ground-truthing and HITL verification.",
    keywords: [
      "occlusion", "tree", "canopy", "shadow", "overhang", "svamitva", "field",
      "verify", "ground", "red", "dashed", "uncertain",
    ],
    recommendedAction: { label: "Inspect Review & Alerts", tab: "review" },
  },
  {
    id: "dilrmp-ulpin",
    intent: "land_digitization",
    schemeName: "DILRMP & ULPIN (Bhu-Aadhaar)",
    authority: "Department of Land Resources (DoLR)",
    question: "What is ULPIN (Bhu-Aadhaar) under DILRMP, and why does accurate georeferencing matter?",
    answer:
      "ULPIN (Unique Land Parcel Identification Number) assigns a 14-digit geo-referenced ID based on the latitude/longitude coordinates of each parcel under DILRMP. Because ULPIN ties ownership records directly to spatial geometry, ungeoreferenced scans must first pass GCP georeferencing and ICP + LSA alignment to avoid coordinate shifts.",
    keywords: [
      "ulpin", "bhu-aadhaar", "bhuaadhaar", "dilrmp", "14-digit", "id", "georeference",
      "gcp", "coordinate", "digitization", "ror", "alignment",
    ],
    recommendedAction: { label: "Open Upload & GCP", tab: "upload" },
  },
  {
    id: "dilrmp-mismatch",
    intent: "land_digitization",
    schemeName: "DILRMP Spatial Reconciliation",
    authority: "State Revenue & Survey Settlement Depts.",
    question: "How does automated mismatch detection help reconcile legacy cadastral maps with current ground reality?",
    answer:
      "Legacy paper-digitized village/ward maps often exhibit global shifts, rotation, or parcel splits/merges over decades. Module 4 & 5 align legacy vectors to UAV features via Coarse → ICP → Hierarchical LSA and classify differences into Matched, Shifted, Resized, Merged, Split, Missing, or Encroachment with exact overlap area in sq. m.",
    keywords: [
      "legacy", "mismatch", "shift", "split", "merge", "dilrmp", "reconcile",
      "old map", "digitize", "icp", "lsa", "alignment", "area",
    ],
    recommendedAction: { label: "View Alignment (ICP/LSA)", tab: "alignment" },
  },
  {
    id: "karnataka-bhoomi-eswathu",
    intent: "karnataka_portals",
    schemeName: "Bhoomi, Mojini & e-Swathu (Karnataka)",
    authority: "Govt. of Karnataka (Revenue & RDPR / Municipal)",
    question: "How do Karnataka's Bhoomi, Mojini, e-Swathu, and Dishank portals fit into cadastral mapping projects?",
    answer:
      "In Karnataka, Bhoomi manages rural agricultural RTC/Pahani records, Mojini tracks phodi/survey applications, e-Swathu/e-Khata handles non-agricultural rural & urban property registers, and Dishank lets citizens view survey boundaries via GPS. Exported parcel polygons and CRS reports (e.g., EPSG:32643 for Mysuru) serve as analytical decision-support inputs alongside these portals.",
    keywords: [
      "karnataka", "bhoomi", "mojini", "e-swathu", "eswathu", "dishank", "rtc",
      "pahani", "khata", "e-khata", "ekhata", "mysuru", "mysore", "thandavapura", "32643",
    ],
  },
  {
    id: "urban-amrut-pmay",
    intent: "urban_planning",
    schemeName: "AMRUT 2.0 & PMAY-U GIS",
    authority: "Ministry of Housing & Urban Affairs (MoHUA)",
    question: "Can extracted urban parcel and land-cover layers support AMRUT 2.0 GIS master plans or PMAY-U assessments?",
    answer:
      "Yes, as analytical planning inputs. The Random Forest classifier separates buildings, roads, open plots, water bodies, and tree canopy across urban blocks, helping planners assess built-up density, road encroachment buffers, and green cover for AMRUT 2.0 GIS-based master plans or PMAY-U beneficiary site screening.",
    keywords: [
      "amrut", "pmay", "pmay-u", "housing", "subsidy", "master plan", "mohua",
      "urban", "road", "building", "planning", "civic", "infrastructure", "land cover",
    ],
    recommendedAction: { label: "Open Quality & Analysis", tab: "analysis" },
  },
  {
    id: "legal-advisory-guardrail",
    intent: "legal_compliance",
    schemeName: "Statutory Survey Compliance",
    authority: "Survey Settlement & Municipal Authorities",
    question: "Are AI-detected or auto-adjusted parcel boundaries legally valid for property registration or court disputes?",
    answer:
      "No. Every AI-detected, inferred-occluded, and auto-adjusted boundary produced by this platform is strictly an advisory analytical draft—NOT a legally surveyed or survey-grade property boundary. Legal title, mutation, or dispute resolution requires statutory field measurement and sign-off by licensed government surveyors under applicable Revenue/Municipal Acts.",
    keywords: [
      "legal", "valid", "binding", "court", "dispute", "registration", "sale deed",
      "advisory", "surveyor", "statutory", "official", "title", "proof",
    ],
  },
  {
    id: "legal-encroachment-hitl",
    intent: "legal_compliance",
    schemeName: "HITL Audit & Encroachment Review",
    authority: "Municipal / Revenue GIS Analysts",
    question: "What is the recommended workflow when the system flags an encroachment or boundary shift?",
    answer:
      "Open Review & Alerts or Map Workspace to inspect the overlay against the orthophoto, check the confidence score and occlusion reason, adjust or split/merge polygons via Human-in-the-Loop (HITL) tools, and record verification notes. All edits remain logged in the audit trail before generating a PDF/CSV inspection dossier.",
    keywords: [
      "encroachment", "dispute", "alert", "hitl", "review", "audit", "edit",
      "split", "merge", "verify", "manually", "history",
    ],
    recommendedAction: { label: "Open Map Workspace", tab: "map" },
  },
];

interface Props {
  activeProject: ProjectDTO | null;
  onNavigate?: (tab: string) => void;
}

function tokenize(text: string): string[] {
  return text
    .toLowerCase()
    .replace(/[^a-z0-9\s-]/g, " ")
    .split(/\s+/)
    .filter((w) => w.length >= 2);
}

export const SchemeFaqSection: React.FC<Props> = ({ activeProject, onNavigate }) => {
  const [intentProfiles, setIntentProfiles] = useState<IntentProfile[]>(INTENT_PROFILES);
  const [schemeFaqs, setSchemeFaqs] = useState<SchemeFaqItem[]>(SCHEME_FAQS);
  const [offlineReady, setOfflineReady] = useState(false);
  const [query, setQuery] = useState("");
  const [selectedIntent, setSelectedIntent] = useState<IntentCategoryId>("all");
  const [openIds, setOpenIds] = useState<Record<string, boolean>>({
    "naksha-overview": true,
  });

  useEffect(() => {
    let active = true;
    loadSchemeCatalog().then(({ catalog, source }) => {
      if (!active) return;
      if (catalog?.intentProfiles?.length) {
        setIntentProfiles(catalog.intentProfiles as IntentProfile[]);
      }
      if (catalog?.schemeFaqs?.length) {
        setSchemeFaqs(catalog.schemeFaqs as SchemeFaqItem[]);
      }
      if (source !== "none") {
        setOfflineReady(true);
      }
    });
    inspectOfflineStatus().then((st) => {
      if (active && (st.schemesCached || st.swActive)) {
        setOfflineReady(true);
      }
    });
    return () => {
      active = false;
    };
  }, []);

  const contextualIntentHint = useMemo<IntentCategoryId | null>(() => {
    if (!activeProject) return null;
    const blob = `${activeProject.name} ${activeProject.study_area} ${activeProject.location} ${activeProject.target_crs}`.toLowerCase();
    if (/karnataka|mysuru|mysore|thandavapura|bengaluru|32643/.test(blob)) {
      return "karnataka_portals";
    }
    if (/urban|ward|city|municipal/.test(blob)) {
      return "urban_drone_survey";
    }
    return null;
  }, [activeProject]);

  const { detectedIntent, rankedFaqs } = useMemo(() => {
    const trimmed = query.trim().toLowerCase();
    const tokens = tokenize(trimmed);

    let inferred: IntentCategoryId | null = null;
    if (tokens.length > 0) {
      let bestScore = 0;
      for (const profile of intentProfiles) {
        if (profile.id === "all") continue;
        let score = 0;
        for (const term of profile.triggerTerms) {
          if (trimmed.includes(term)) {
            score += term.includes(" ") ? 3 : 2;
          } else {
            for (const tok of tokens) {
              if (term.startsWith(tok) || tok.startsWith(term)) score += 1;
            }
          }
        }
        if (score > bestScore) {
          bestScore = score;
          inferred = profile.id;
        }
      }
    }

    const effectiveIntent =
      selectedIntent !== "all"
        ? selectedIntent
        : inferred || "all";

    const scored = schemeFaqs
      .map((item) => {
        let score = 0;
        const qLow = item.question.toLowerCase();
        const aLow = item.answer.toLowerCase();
        const sLow = item.schemeName.toLowerCase();

        if (tokens.length > 0) {
          for (const kw of item.keywords) {
            if (trimmed.includes(kw)) score += kw.includes(" ") ? 5 : 4;
          }
          for (const tok of tokens) {
            if (sLow.includes(tok)) score += 4;
            if (qLow.includes(tok)) score += 3;
            if (aLow.includes(tok)) score += 1.5;
            for (const kw of item.keywords) {
              if (kw.includes(tok) || tok.includes(kw)) score += 2;
            }
          }
        } else {
          score = 1;
        }

        if (selectedIntent !== "all") {
          if (item.intent === selectedIntent) score += 6;
          else if (tokens.length === 0) score = -1;
        } else if (inferred && item.intent === inferred) {
          score += 3;
        } else if (!trimmed && contextualIntentHint && item.intent === contextualIntentHint) {
          score += 1.5;
        }

        return { item, score };
      })
      .filter((entry) => {
        if (selectedIntent !== "all" && tokens.length === 0) {
          return entry.item.intent === selectedIntent;
        }
        if (tokens.length > 0) {
          return entry.score > 0;
        }
        return entry.score > 0;
      })
      .sort((a, b) => b.score - a.score);

    return {
      detectedIntent: effectiveIntent,
      rankedFaqs: scored,
    };
  }, [query, selectedIntent, contextualIntentHint, intentProfiles, schemeFaqs]);

  const activeProfile =
    intentProfiles.find((p) => p.id === detectedIntent) || intentProfiles[0];

  const toggleItem = (id: string) => {
    setOpenIds((prev) => ({ ...prev, [id]: !prev[id] }));
  };

  const handleQuickPrompt = (sampleQuery: string, intentId: IntentCategoryId) => {
    setQuery(sampleQuery);
    setSelectedIntent(intentId);
  };

  return (
    <section
      aria-labelledby="faq-schemes-heading"
      className="geo-panel rounded-2xl p-5 space-y-4"
    >
      {/* Section Header */}
      <div className="flex flex-wrap items-start justify-between gap-3 border-b border-[#E9E2D3]/14 pb-3.5">
        <div className="space-y-1">
          <div className="flex items-center gap-2">
            <HelpCircle className="h-4 w-4 text-[#C49BFF] shrink-0" />
            <h2 id="faq-schemes-heading" className="text-base font-semibold text-[#F3EFE6]">
              Frequently Asked Questions — Government Land &amp; Drone Survey Schemes
            </h2>
          </div>
          <p className="text-xs text-[#C9C1B1]">
            Describe your objective (e.g., property card, urban drone survey, ULPIN, Karnataka Bhoomi, legal validity) or pick an intent chip to surface scheme guidance dynamically.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {offlineReady && (
            <span className="inline-flex items-center gap-1 rounded-lg border border-[#E9E2D3]/20 bg-[#192B24]/80 px-2.5 py-1 text-[11px] text-[#E9E2D3]">
              <Database className="h-3 w-3 text-[#C49BFF] shrink-0" />
              Cached Offline
            </span>
          )}
          <div className="flex items-center gap-1.5 rounded-lg border border-[#8B45F7]/45 bg-[#8B45F7]/15 px-2.5 py-1 text-[11px] text-[#FAF7F1]">
            <Sparkles className="h-3.5 w-3.5 text-[#C49BFF] shrink-0" />
            <span>
              Active Intent:{" "}
              <strong className="font-semibold text-[#E9E2D3]">
                {activeProfile.shortLabel}
              </strong>
            </span>
          </div>
        </div>
      </div>

      {/* Intent Search Input & Quick Prompts */}
      <div className="space-y-2.5">
        <div className="relative">
          <Search className="pointer-events-none absolute left-3 top-1/2 -translate-y-1/2 h-4 w-4 text-[#B8AF9C]" />
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Ask or type your intent (e.g. 'How to get rural property card?', 'NAKSHA urban drone survey', 'Are AI boundaries legally valid?')..."
            className="geo-input w-full rounded-lg pl-9 pr-9 py-2.5 text-xs"
          />
          {query && (
            <button
              type="button"
              onClick={() => setQuery("")}
              aria-label="Clear FAQ search"
              className="absolute right-2.5 top-1/2 -translate-y-1/2 rounded p-1 text-[#C9C1B1] hover:text-[#FAF7F1] hover:bg-[#263F36]"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          )}
        </div>

        {/* Intent Filter Chips */}
        <div className="flex flex-wrap items-center gap-1.5">
          {intentProfiles.map((p) => {
            const active = selectedIntent === p.id;
            const autoHighlighted = selectedIntent === "all" && detectedIntent === p.id && query.trim().length > 0;
            return (
              <button
                key={p.id}
                type="button"
                onClick={() => setSelectedIntent(p.id)}
                className={`rounded-full px-3 py-1 text-[11px] font-medium border transition ${
                  active
                    ? "bg-[#8B45F7] border-[#A46CF9] text-[#FAF7F1] shadow-sm"
                    : autoHighlighted
                    ? "bg-[#8B45F7]/20 border-[#8B45F7]/60 text-[#E9E2D3]"
                    : "bg-[#192B24]/75 border-[#E9E2D3]/18 text-[#D5CCB9] hover:border-[#E9E2D3]/35 hover:text-[#FAF7F1]"
                }`}
              >
                {p.shortLabel}
              </button>
            );
          })}
        </div>

        {/* Quick Sample Intent Prompts */}
        <div className="flex flex-wrap items-center gap-2 text-[11px] text-[#C9C1B1]">
          <span className="inline-flex items-center gap-1">
            <Compass className="h-3 w-3 text-[#C49BFF]" /> Try intent:
          </span>
          <button
            type="button"
            onClick={() => handleQuickPrompt("urban drone survey NAKSHA", "all")}
            className="underline decoration-[#8B45F7]/70 hover:text-[#FAF7F1]"
          >
            &ldquo;Urban drone survey&rdquo;
          </button>
          <span>•</span>
          <button
            type="button"
            onClick={() => handleQuickPrompt("rural property card loan SVAMITVA", "all")}
            className="underline decoration-[#8B45F7]/70 hover:text-[#FAF7F1]"
          >
            &ldquo;Property card for loan&rdquo;
          </button>
          <span>•</span>
          <button
            type="button"
            onClick={() => handleQuickPrompt("Karnataka Bhoomi e-Swathu Dishank", "all")}
            className="underline decoration-[#8B45F7]/70 hover:text-[#FAF7F1]"
          >
            &ldquo;Karnataka portals&rdquo;
          </button>
          <span>•</span>
          <button
            type="button"
            onClick={() => handleQuickPrompt("legal validity dispute encroachment", "all")}
            className="underline decoration-[#8B45F7]/70 hover:text-[#FAF7F1]"
          >
            &ldquo;Legal validity &amp; disputes&rdquo;
          </button>
        </div>
      </div>

      {/* Context Banner explaining matched intent */}
      <div className="geo-inset rounded-lg px-3.5 py-2 text-[11px] text-[#D5CCB9] flex flex-wrap items-center justify-between gap-2">
        <span>
          <strong className="text-[#C49BFF]">{activeProfile.label}:</strong>{" "}
          {activeProfile.description}
        </span>
        <span className="font-mono text-[10px] text-[#B8AF9C]">
          Showing {rankedFaqs.length} of {schemeFaqs.length} FAQs
        </span>
      </div>

      {/* Dynamic FAQ Accordion List */}
      {rankedFaqs.length === 0 ? (
        <div className="geo-inset rounded-xl p-5 text-center space-y-2">
          <div className="text-xs font-medium text-[#F3EFE6]">
            No exact scheme FAQs matched &ldquo;{query}&rdquo;.
          </div>
          <div className="text-[11px] text-[#C9C1B1]">
            Try keywords like <span className="text-[#C49BFF]">NAKSHA</span>,{" "}
            <span className="text-[#C49BFF]">SVAMITVA</span>,{" "}
            <span className="text-[#C49BFF]">ULPIN</span>,{" "}
            <span className="text-[#C49BFF]">Bhoomi</span>,{" "}
            <span className="text-[#C49BFF]">AMRUT</span>, or{" "}
            <span className="text-[#C49BFF]">legal</span>, or reset filters.
          </div>
          <button
            type="button"
            onClick={() => {
              setQuery("");
              setSelectedIntent("all");
            }}
            className="geo-btn-primary mt-1 rounded-lg px-3 py-1.5 text-[11px] font-semibold"
          >
            Show All Scheme FAQs
          </button>
        </div>
      ) : (
        <div className="space-y-2.5">
          {rankedFaqs.map(({ item }, idx) => {
            const isOpen =
              query.trim().length > 0 && idx === 0
                ? openIds[item.id] ?? true
                : Boolean(openIds[item.id]);

            return (
              <div
                key={item.id}
                className={`rounded-xl border transition ${
                  isOpen
                    ? "geo-panel-beige border-[#8B45F7]/50"
                    : "border-[#E9E2D3]/14 bg-[#192B24]/70 hover:border-[#E9E2D3]/30"
                }`}
              >
                <button
                  type="button"
                  onClick={() => toggleItem(item.id)}
                  aria-expanded={isOpen}
                  className="w-full flex items-start justify-between gap-3 px-4 py-3 text-left"
                >
                  <div className="space-y-1">
                    <div className="flex flex-wrap items-center gap-2">
                      <span
                        className={`rounded px-2 py-0.5 font-mono text-[10px] font-semibold border ${
                          isOpen
                            ? "bg-[#263F36] border-[#263F36] text-[#E9E2D3]"
                            : "bg-[#8B45F7]/15 border-[#8B45F7]/35 text-[#C49BFF]"
                        }`}
                      >
                        {item.schemeName}
                      </span>
                      <span
                        className={`text-[10px] ${
                          isOpen ? "text-[#3B5248]" : "text-[#B8AF9C]"
                        }`}
                      >
                        {item.authority}
                      </span>
                    </div>
                    <div
                      className={`text-xs font-semibold leading-snug ${
                        isOpen ? "text-[#13211C]" : "text-[#F3EFE6]"
                      }`}
                    >
                      {item.question}
                    </div>
                  </div>
                  {isOpen ? (
                    <ChevronUp className="h-4 w-4 text-[#8B45F7] shrink-0 mt-1" />
                  ) : (
                    <ChevronDown className="h-4 w-4 text-[#C9C1B1] shrink-0 mt-1" />
                  )}
                </button>

                {isOpen && (
                  <div className="border-t border-[#263F36]/15 px-4 py-3 text-xs leading-relaxed text-[#263F36] space-y-2.5">
                    <p>{item.answer}</p>
                    <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
                      <span className="inline-flex items-center gap-1.5 text-[10px] text-amber-800 font-medium">
                        <FileCheck2 className="h-3 w-3 shrink-0" />
                        Advisory reference only; verify statutory rules with the concerned Revenue/Municipal department.
                      </span>
                      {item.recommendedAction && onNavigate && (
                        <button
                          type="button"
                          onClick={() => onNavigate(item.recommendedAction!.tab)}
                          className="geo-btn-primary rounded-md px-2.5 py-1 text-[11px] font-medium"
                        >
                          {item.recommendedAction.label} →
                        </button>
                      )}
                    </div>
                  </div>
                )}
              </div>
            );
          })}
        </div>
      )}
    </section>
  );
};
