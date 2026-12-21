import React, { Component, lazy, Suspense, useEffect, useRef, useState } from "react";
import {
  Activity,
  BarChart3,
  BrainCircuit,
  ChevronLeft,
  ChevronRight,
  ClipboardList,
  Eye,
  EyeOff,
  FileText,
  FlaskConical,
  FolderKanban,
  Globe2,
  LayoutDashboard,
  Loader2,
  Map as MapIcon,
  Menu,
  Settings as SettingsIcon,
  ShieldAlert,
  Sparkles,
  UploadCloud,
  Wifi,
  WifiOff,
  X,
} from "lucide-react";
import { PageHeader } from "./components/CommandPrimitives";
import { RotatingEarthBackground } from "./components/RotatingEarthBackground";

const Analysis = lazy(() => import("./pages/Analysis").then((m) => ({ default: m.Analysis })));
const Dashboard = lazy(() => import("./pages/Dashboard").then((m) => ({ default: m.Dashboard })));
const Experiments = lazy(() => import("./pages/Experiments").then((m) => ({ default: m.Experiments })));
const MapWorkspace = lazy(() => import("./pages/MapWorkspace").then((m) => ({ default: m.MapWorkspace })));
const Pipeline = lazy(() => import("./pages/Pipeline").then((m) => ({ default: m.Pipeline })));
const Projects = lazy(() => import("./pages/Projects").then((m) => ({ default: m.Projects })));
const Reports = lazy(() => import("./pages/Reports").then((m) => ({ default: m.Reports })));
const Settings = lazy(() => import("./pages/Settings").then((m) => ({ default: m.Settings })));
const Training = lazy(() => import("./pages/Training").then((m) => ({ default: m.Training })));
const Upload = lazy(() => import("./pages/Upload").then((m) => ({ default: m.Upload })));
const ApplicationTracker = lazy(() =>
  import("./components/ApplicationTracker").then((m) => ({ default: m.ApplicationTracker }))
);
const SchemeFaqSection = lazy(() =>
  import("./components/SchemeFaqSection").then((m) => ({ default: m.SchemeFaqSection }))
);

class AppErrorBoundary extends Component<
  { children: React.ReactNode },
  { hasError: boolean; message: string }
> {
  constructor(props: { children: React.ReactNode }) {
    super(props);
    this.state = { hasError: false, message: "" };
  }

  static getDerivedStateFromError(error: Error) {
    return { hasError: true, message: error?.message || "Unexpected rendering error" };
  }

  render() {
    if (this.state.hasError) {
      return (
        <div className="geo-panel rounded-2xl p-6 text-center space-y-3 my-6">
          <div className="text-sm font-semibold text-[#F3EFE6]">Module Load Interrupted</div>
          <p className="text-xs text-[#C9C1B1]">
            {this.state.message} (If a new version was just deployed, reloading clears cached modules.)
          </p>
          <button
            type="button"
            onClick={() => window.location.reload()}
            className="geo-btn-primary rounded-lg px-4 py-2 text-xs font-semibold"
          >
            Reload Application
          </button>
        </div>
      );
    }
    return this.props.children;
  }
}

const ModuleLoader: React.FC<{ label?: string }> = ({ label = "Loading module..." }) => (
  <div className="geo-panel rounded-2xl p-6 flex items-center justify-center text-xs text-[#C9C1B1] gap-2.5 my-4">
    <span className="h-3.5 w-3.5 rounded-full border-2 border-[#8B45F7] border-t-transparent animate-spin" />
    <span>{label}</span>
  </div>
);
import { api, AuthResponse, getToken, HttpError, setActiveProjectContext, setToken } from "./services/api";
import {
  forgetRememberedAccount,
  getDeviceMetadata,
  getDeviceToken,
  getRememberedAccounts,
  RememberedAccount,
  rememberAccountOnDevice,
  setDeviceToken,
} from "./services/deviceSession";
import {
  inspectOfflineStatus,
  OfflineStatus,
  refreshSchemesOfflineCache,
} from "./services/offlineCache";
import { ProjectDTO, RunDTO } from "./types";

const NAV_ITEMS = [
  { id: "dashboard", label: "Dashboard", icon: LayoutDashboard },
  { id: "map", label: "Map Workspace", icon: MapIcon },
  { id: "projects", label: "Projects", icon: FolderKanban },
  { id: "upload", label: "Upload & GCP", icon: UploadCloud },
  { id: "pipeline", label: "Pipeline Runner", icon: Activity },
  { id: "analysis", label: "Quality & Time Saved", icon: BarChart3 },
  { id: "experiments", label: "Evaluation & Ablation", icon: FlaskConical },
  { id: "training", label: "Trained DB & Models", icon: BrainCircuit },
  { id: "reports", label: "Exports & Reports", icon: FileText },
  { id: "tracker", label: "Application Tracker", icon: ClipboardList },
  { id: "settings", label: "Settings", icon: SettingsIcon },
];

export function App() {
  const [user, setUser] = useState<any>(null);
  const [authChecking, setAuthChecking] = useState<boolean>(() =>
    Boolean(getToken() || getDeviceToken())
  );
  const [authMode, setAuthMode] = useState<"login" | "register">("login");
  const [email, setEmail] = useState("analyst@mitvtu.edu.in");
  const [password, setPassword] = useState("cadastral2026");
  const [fullName, setFullName] = useState("");
  const [rememberDevice, setRememberDevice] = useState(true);
  const [rememberedAccounts, setRememberedAccounts] = useState<RememberedAccount[]>(() =>
    getRememberedAccounts()
  );
  const [authConfig, setAuthConfig] = useState<{
    firebase_enabled: boolean;
    firebase_ready: boolean;
    auth_backend: string;
    device_session_expire_days: number;
    status_message: string;
  } | null>(null);
  const [authErr, setAuthErr] = useState<string | null>(null);
  const [authSubmitting, setAuthSubmitting] = useState(false);
  const [showPassword, setShowPassword] = useState(false);
  const authSubmittingRef = useRef(false);

  const [tab, setTab] = useState("dashboard");
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [projects, setProjects] = useState<ProjectDTO[]>([]);
  const [activeProject, setActiveProject] = useState<ProjectDTO | null>(null);
  const [activeRun, setActiveRun] = useState<RunDTO | null>(null);
  const [offlineGuideOpen, setOfflineGuideOpen] = useState(false);
  const [offlineStatus, setOfflineStatus] = useState<OfflineStatus>({
    online: typeof navigator !== "undefined" ? navigator.onLine : true,
    swSupported: typeof navigator !== "undefined" && "serviceWorker" in navigator,
    swActive: false,
    schemesCached: false,
  });

  useEffect(() => {
    const syncStatus = async () => {
      const st = await inspectOfflineStatus();
      setOfflineStatus(st);
    };
    syncStatus();
    const timer = window.setTimeout(syncStatus, 1500);
    const onNetChange = () => {
      syncStatus();
      if (navigator.onLine) {
        refreshSchemesOfflineCache().then(() => syncStatus());
      }
    };
    window.addEventListener("online", onNetChange);
    window.addEventListener("offline", onNetChange);
    const onAuthExpired = () => {
      setToken(null);
      localStorage.removeItem("cadastral_ai_user_cache");
      setUser(null);
      setProjects([]);
      setActiveProject(null);
      setActiveProjectContext(null);
      setActiveRun(null);
    };
    window.addEventListener("cadastral:auth-expired", onAuthExpired);
    return () => {
      window.clearTimeout(timer);
      window.removeEventListener("online", onNetChange);
      window.removeEventListener("offline", onNetChange);
      window.removeEventListener("cadastral:auth-expired", onAuthExpired);
    };
  }, []);

  const handleSelectProject = (p: ProjectDTO | null) => {
    setActiveProject(p);
    setActiveProjectContext(p);
    if (!p || (activeRun && activeRun.project_id !== p.id)) {
      setActiveRun(null);
    }
  };

  const handleProjectCreated = (p: ProjectDTO) => {
    setProjects((prev) => {
      const next = [p, ...prev.filter((item) => item.id !== p.id)];
      try {
        localStorage.setItem("cadastral_ai_projects_cache", JSON.stringify(next));
      } catch {
        // ignore storage quota
      }
      return next;
    });
    handleSelectProject(p);
  };

  const handleProjectDeleted = (id: number) => {
    setProjects((prev) => {
      const next = prev.filter((item) => item.id !== id);
      try {
        localStorage.setItem("cadastral_ai_projects_cache", JSON.stringify(next));
      } catch {
        // ignore storage quota
      }
      if (activeProject?.id === id) {
        handleSelectProject(next[0] || null);
      }
      return next;
    });
  };

  const refreshProjects = async () => {
    try {
      const list = await api.listProjects();
      setProjects(list);
      try {
        localStorage.setItem("cadastral_ai_projects_cache", JSON.stringify(list));
      } catch {
        // ignore storage quota
      }
      setActiveProject((prev) => {
        const next = prev
          ? list.find((item) => item.id === prev.id) || list[0] || null
          : list[0] || null;
        setActiveProjectContext(next);
        if (!next || (activeRun && activeRun.project_id !== next.id)) {
          setActiveRun(null);
        }
        return next;
      });
    } catch {
      const cachedRaw = localStorage.getItem("cadastral_ai_projects_cache");
      if (cachedRaw) {
        const list = JSON.parse(cachedRaw) as ProjectDTO[];
        setProjects(list);
        if (list.length > 0 && !activeProject) {
          handleSelectProject(list[0]);
        }
      }
    }
  };

  const completeSessionLogin = async (res: AuthResponse) => {
    setToken(res.access_token);
    if (res.device_token && res.auto_login_enabled !== false) {
      setDeviceToken(res.device_token);
    } else if (res.auto_login_enabled === false) {
      setDeviceToken(null);
    }
    const enrichedUser = {
      ...res.user,
      auth_backend: res.auth_backend || "local_db",
    };
    setUser(enrichedUser);
    try {
      localStorage.setItem("cadastral_ai_user_cache", JSON.stringify(enrichedUser));
    } catch {
      // ignore
    }
    setRememberedAccounts(
      rememberAccountOnDevice({
        email: res.user.email,
        full_name: res.user.full_name,
        auth_backend: res.auth_backend,
      })
    );
    await refreshProjects();
  };

  useEffect(() => {
    let cancelled = false;
    api.authConfig().then(setAuthConfig).catch(() => {});

    const restoreSession = async () => {
      const existingToken = getToken();
      const deviceToken = getDeviceToken();
      const deviceMeta = getDeviceMetadata();

      if (existingToken) {
        // Hydrate cached user immediately so page refreshes never stall on cold serverless starts
        const cachedUserRaw = localStorage.getItem("cadastral_ai_user_cache");
        let hydratedOptimistically = false;
        if (cachedUserRaw) {
          try {
            const parsedUser = JSON.parse(cachedUserRaw);
            if (parsedUser?.email) {
              setUser(parsedUser);
              setAuthChecking(false);
              hydratedOptimistically = true;
              const cachedProjectsRaw = localStorage.getItem("cadastral_ai_projects_cache");
              if (cachedProjectsRaw) {
                try {
                  const list = JSON.parse(cachedProjectsRaw) as ProjectDTO[];
                  setProjects(list);
                  if (list.length > 0) {
                    setActiveProject((prev) => {
                      const next = prev || list[0];
                      setActiveProjectContext(next);
                      return next;
                    });
                  }
                } catch {
                  // ignore corrupt project cache
                }
              }
            }
          } catch {
            // ignore corrupt user cache
          }
        }

        try {
          const u = await api.me();
          if (cancelled) return;
          setUser(u);
          try {
            localStorage.setItem("cadastral_ai_user_cache", JSON.stringify(u));
          } catch {
            // ignore
          }
          setRememberedAccounts(
            rememberAccountOnDevice({
              email: u.email,
              full_name: u.full_name,
            })
          );
          await refreshProjects();
          setAuthChecking(false);
          return;
        } catch (err: any) {
          if (cancelled) return;
          const isExplicitUnauth = err instanceof HttpError && (err.status === 401 || err.status === 403);
          if (!isExplicitUnauth && hydratedOptimistically) {
            setAuthChecking(false);
            return;
          }
          setToken(null);
          if (isExplicitUnauth && hydratedOptimistically) {
            localStorage.removeItem("cadastral_ai_user_cache");
            setUser(null);
          }
        }
      }

      if (deviceToken) {
        try {
          const autoRes = await api.autoLogin({
            device_id: deviceMeta.device_id,
            device_token: deviceToken,
            device_name: deviceMeta.device_name,
            platform: deviceMeta.platform,
            browser: deviceMeta.browser,
          });
          if (!cancelled) {
            await completeSessionLogin(autoRes);
          }
        } catch (err: any) {
          const isExplicitUnauth = err instanceof HttpError && (err.status === 401 || err.status === 403);
          if (isExplicitUnauth) {
            setDeviceToken(null);
          }
        }
      }
      if (!cancelled) {
        setAuthChecking(false);
      }
    };

    restoreSession();
    return () => {
      cancelled = true;
    };
  }, []);

  const submitCredentials = async (targetEmail: string, targetPassword: string, mode: "login" | "register") => {
    if (authSubmittingRef.current) return;
    const cleanEmail = targetEmail.trim();
    if (!cleanEmail || !targetPassword) {
      setAuthErr("Please enter both email and password.");
      return;
    }
    authSubmittingRef.current = true;
    setAuthSubmitting(true);
    setAuthErr(null);

    const deviceMeta = getDeviceMetadata();
    const devicePayload = {
      ...deviceMeta,
      remember_device: rememberDevice,
    };
    try {
      const res =
        mode === "login"
          ? await api.login(cleanEmail, targetPassword, devicePayload)
          : await api.register(cleanEmail, fullName.trim() || "Cadastral Analyst", targetPassword, devicePayload);
      await completeSessionLogin(res);
    } catch (ex: any) {
      setAuthErr(ex?.message || "Authentication failed. Please verify your credentials and try again.");
    } finally {
      authSubmittingRef.current = false;
      setAuthSubmitting(false);
    }
  };

  const handleAuth = async (e: React.FormEvent) => {
    e.preventDefault();
    await submitCredentials(email, password, authMode);
  };

  const handleQuickDemoLogin = async () => {
    setEmail("analyst@mitvtu.edu.in");
    setPassword("cadastral2026");
    setAuthMode("login");
    await submitCredentials("analyst@mitvtu.edu.in", "cadastral2026", "login");
  };

  const handleLogout = async () => {
    const deviceMeta = getDeviceMetadata();
    if (getToken()) {
      await api
        .logout({
          device_id: deviceMeta.device_id,
          device_name: deviceMeta.device_name,
          platform: deviceMeta.platform,
          browser: deviceMeta.browser,
        })
        .catch(() => {});
    }
    setToken(null);
    setDeviceToken(null);
    localStorage.removeItem("cadastral_ai_user_cache");
    localStorage.removeItem("cadastral_ai_projects_cache");
    setUser(null);
    setProjects([]);
    setActiveProject(null);
    setActiveProjectContext(null);
    setActiveRun(null);
  };

  const handleSelectNav = (id: string) => {
    setTab(id);
    setMobileMenuOpen(false);
  };

  const activeNavLabel = NAV_ITEMS.find((n) => n.id === tab)?.label || "Dashboard";

  if (!user && offlineGuideOpen) {
    return (
      <div className="relative min-h-screen cadastral-bg text-[#E9E2D3] flex flex-col">
        <RotatingEarthBackground variant="workspace" />
        <header className="relative z-10 bg-[#182922]/90 backdrop-blur-md border-b border-[#E9E2D3]/15 px-5 py-3 text-xs flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <div className="flex h-7 w-7 items-center justify-center rounded-lg bg-[#8B45F7]/20 border border-[#8B45F7]/40 text-[#C49BFF]">
              <Globe2 className="h-4 w-4" />
            </div>
            <div>
              <div className="font-semibold text-[#F3EFE6]">
                Offline-Capable Government Schemes &amp; Application Guide
              </div>
              <div className="text-[11px] text-[#C9C1B1] flex items-center gap-1.5">
                {offlineStatus.online ? (
                  <Wifi className="h-3 w-3 text-emerald-300" />
                ) : (
                  <WifiOff className="h-3 w-3 text-amber-300" />
                )}
                <span>
                  {offlineStatus.schemesCached
                    ? "Cached via Service Worker for low-connectivity field access"
                    : "Local fallback active"}
                </span>
              </div>
            </div>
          </div>
          <button
            type="button"
            onClick={() => setOfflineGuideOpen(false)}
            className="geo-btn-primary rounded-lg px-3.5 py-1.5 text-xs font-semibold"
          >
            Back to Sign In
          </button>
        </header>
        <main className="relative z-10 flex-1 overflow-y-auto p-5 sm:p-6 max-w-6xl w-full mx-auto space-y-6">
          <AppErrorBoundary>
            <Suspense fallback={<ModuleLoader label="Loading cached schemes & tracker..." />}>
              <ApplicationTracker activeProject={null} />
              <SchemeFaqSection activeProject={null} />
            </Suspense>
          </AppErrorBoundary>
        </main>
      </div>
    );
  }

  if (!user && authChecking) {
    return (
      <div className="relative min-h-screen cadastral-bg flex items-center justify-center p-5 sm:p-8 overflow-hidden">
        <RotatingEarthBackground variant="auth" />
        <div className="relative z-10 w-full max-w-md rounded-2xl geo-panel p-7 space-y-3 text-center">
          <div className="text-[11px] font-mono uppercase tracking-[0.16em] text-[#C49BFF]">
            Automatic Device Sign-In
          </div>
          <h1 className="text-lg font-semibold text-[#F3EFE6]">
            Restoring Recognized Session...
          </h1>
          <p className="text-xs text-[#C9C1B1]">
            Verifying saved device token ({getDeviceMetadata().device_name}).
          </p>
        </div>
      </div>
    );
  }

  if (!user) {
    const currentDeviceMeta = getDeviceMetadata();
    return (
      <div className="relative min-h-screen cadastral-bg flex items-center justify-center p-5 sm:p-8 overflow-hidden">
        <RotatingEarthBackground variant="auth" />
        <div className="relative z-10 w-full max-w-md rounded-2xl geo-panel p-7 space-y-5">
          <div className="border-b border-[#E9E2D3]/15 pb-4">
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-2 text-[10px] font-mono text-[#C49BFF] uppercase tracking-[0.16em]">
                <Globe2 className="h-3.5 w-3.5 text-[#8B45F7]" />
                <span>MIT Thandavapura • VTU</span>
              </div>
              <span
                className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 text-[10px] font-medium ${
                  offlineStatus.online
                    ? "border-[#E9E2D3]/20 bg-[#263F36]/80 text-[#E9E2D3]"
                    : "border-amber-500/40 bg-amber-950/60 text-amber-200"
                }`}
              >
                {offlineStatus.online ? <Wifi className="h-3 w-3 text-emerald-300" /> : <WifiOff className="h-3 w-3" />}
                {offlineStatus.online
                  ? offlineStatus.schemesCached
                    ? "Offline Cache Ready"
                    : "Online"
                  : "Offline Mode"}
              </span>
            </div>
            <h1 className="mt-2.5 text-xl font-semibold tracking-tight text-[#F3EFE6]">
              Urban Cadastral AI Command Center
            </h1>
            <p className="mt-1.5 text-xs leading-relaxed text-[#C9C1B1]">
              Geospatial Intelligence Platform for Automated Urban Parcel Mapping &amp; Cadastral Feature Extraction Using UAV Orthophotos.
            </p>
            <div className="mt-2.5 flex flex-wrap items-center gap-1.5 text-[10px] font-mono">
              <span
                className={`rounded-full border px-2 py-0.5 ${
                  authConfig?.auth_backend === "firebase"
                    ? "border-emerald-500/40 bg-emerald-950/55 text-emerald-300"
                    : "border-[#8B45F7]/40 bg-[#8B45F7]/20 text-[#C49BFF]"
                }`}
              >
                {authConfig?.auth_backend === "firebase"
                  ? "Auth DB: Firebase Auth + Firestore"
                  : "Auth DB: Local DB (Firebase Optional)"}
              </span>
              <span className="rounded-full border border-[#E9E2D3]/20 bg-[#263F36]/75 px-2 py-0.5 text-[#E9E2D3]">
                Device: {currentDeviceMeta.device_name}
              </span>
            </div>
          </div>

          {authConfig?.firebase_enabled && !authConfig?.firebase_ready && (
            <div className="rounded-lg border border-amber-500/45 bg-amber-950/50 px-3 py-2 text-[11px] text-amber-200">
              {authConfig.status_message}
            </div>
          )}

          {rememberedAccounts.length > 0 && authMode === "login" && (
            <div className="space-y-1.5">
              <div className="text-[10px] font-mono uppercase tracking-[0.14em] text-[#B8AF9C]">
                Recent Accounts on This Device
              </div>
              <div className="grid grid-cols-1 gap-1.5 max-h-28 overflow-y-auto">
                {rememberedAccounts.map((acc) => (
                  <div
                    key={acc.email}
                    className={`flex items-center justify-between gap-2 rounded-lg border px-2.5 py-1.5 text-[11px] transition ${
                      email.toLowerCase() === acc.email.toLowerCase()
                        ? "border-[#8B45F7]/70 bg-[#8B45F7]/15 text-[#F3EFE6]"
                        : "border-[#E9E2D3]/15 bg-[#182922]/75 text-[#E9E2D3] hover:border-[#E9E2D3]/35"
                    }`}
                  >
                    <button
                      type="button"
                      onClick={() => {
                        setEmail(acc.email);
                        setPassword(acc.email === "analyst@mitvtu.edu.in" ? "cadastral2026" : "");
                      }}
                      className="flex-1 text-left min-w-0"
                    >
                      <div className="font-medium truncate">{acc.full_name}</div>
                      <div className="font-mono text-[10px] text-[#C9C1B1] truncate">
                        {acc.email} • {acc.auth_backend === "firebase" ? "Firebase" : "Local"}
                      </div>
                    </button>
                    <button
                      type="button"
                      title="Remove from device quick-list"
                      onClick={() => setRememberedAccounts(forgetRememberedAccount(acc.email))}
                      className="rounded px-1.5 py-0.5 text-[10px] text-[#B8AF9C] hover:text-red-300"
                    >
                      ×
                    </button>
                  </div>
                ))}
              </div>
            </div>
          )}

          <form onSubmit={handleAuth} className="space-y-3.5 text-xs">
            {authMode === "register" && (
              <div className="space-y-1">
                <label htmlFor="auth-full-name" className="block text-[11px] font-medium text-[#E9E2D3]">Full Name</label>
                <input
                  id="auth-full-name"
                  name="fullName"
                  autoComplete="name"
                  required
                  placeholder="Full Name"
                  value={fullName}
                  onChange={(e) => setFullName(e.target.value)}
                  className="geo-input w-full rounded-lg px-3 py-2.5"
                />
              </div>
            )}
            <div className="space-y-1">
              <label htmlFor="auth-email" className="block text-[11px] font-medium text-[#E9E2D3]">Institutional Email</label>
              <input
                id="auth-email"
                name="email"
                autoComplete="email"
                required
                disabled={authSubmitting}
                type="email"
                placeholder="Email"
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                className="geo-input w-full rounded-lg px-3 py-2.5 disabled:opacity-60"
              />
            </div>
            <div className="space-y-1">
              <label htmlFor="auth-password" className="block text-[11px] font-medium text-[#E9E2D3]">Password</label>
              <div className="relative">
                <input
                  id="auth-password"
                  name="password"
                  autoComplete={authMode === "login" ? "current-password" : "new-password"}
                  required
                  disabled={authSubmitting}
                  type={showPassword ? "text" : "password"}
                  placeholder="Password"
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  className="geo-input w-full rounded-lg px-3 py-2.5 pr-9 disabled:opacity-60"
                />
                <button
                  type="button"
                  onClick={() => setShowPassword((v) => !v)}
                  className="absolute right-2.5 top-1/2 -translate-y-1/2 text-[#C9C1B1] hover:text-[#F3EFE6]"
                  aria-label={showPassword ? "Hide password" : "Show password"}
                >
                  {showPassword ? <EyeOff className="h-4 w-4" /> : <Eye className="h-4 w-4" />}
                </button>
              </div>
            </div>
            <label htmlFor="auth-remember-device" className="flex items-center gap-2 text-[11px] text-[#E9E2D3] cursor-pointer select-none">
              <input
                id="auth-remember-device"
                name="rememberDevice"
                type="checkbox"
                disabled={authSubmitting}
                checked={rememberDevice}
                onChange={(e) => setRememberDevice(e.target.checked)}
                className="rounded border-[#E9E2D3]/30 bg-[#182922] accent-[#8B45F7]"
              />
              <span>Keep me logged in automatically on this device ({currentDeviceMeta.browser})</span>
            </label>
            {authErr && (
              <div className="rounded-lg border border-red-500/40 bg-red-950/50 px-3 py-2 text-red-200">
                {authErr}
              </div>
            )}
            <div className="space-y-2">
              <button
                type="submit"
                disabled={authSubmitting}
                className="geo-btn-primary w-full rounded-lg py-2.5 font-semibold inline-flex items-center justify-center gap-2 disabled:opacity-65"
              >
                {authSubmitting ? (
                  <>
                    <Loader2 className="h-4 w-4 animate-spin" />
                    {authMode === "login" ? "Signing In..." : "Creating Account..."}
                  </>
                ) : authMode === "login" ? (
                  "Sign In to Command Center"
                ) : (
                  "Create Analyst Account"
                )}
              </button>
              {authMode === "login" && (
                <button
                  type="button"
                  disabled={authSubmitting}
                  onClick={handleQuickDemoLogin}
                  className="geo-btn-secondary w-full rounded-lg py-2 text-[11px] font-medium inline-flex items-center justify-center gap-1.5 disabled:opacity-60"
                >
                  <Sparkles className="h-3.5 w-3.5 text-[#C49BFF]" />
                  Quick-Sign In as Demo Analyst
                </button>
              )}
            </div>
          </form>

          <div className="space-y-2.5 pt-3 border-t border-[#E9E2D3]/15">
            <button
              type="button"
              onClick={() => setOfflineGuideOpen(true)}
              className="geo-btn-secondary w-full rounded-lg py-2 text-[11px] font-medium"
            >
              Open Cached Schemes FAQ &amp; Application Tracker (Works Offline)
            </button>
            <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-[#B8AF9C]">
              <span>Seeded: analyst@mitvtu.edu.in / cadastral2026</span>
              <button
                type="button"
                onClick={() => {
                  setAuthErr(null);
                  setAuthMode(authMode === "login" ? "register" : "login");
                }}
                className="text-[#C49BFF] hover:text-[#E9E2D3] hover:underline font-medium"
              >
                {authMode === "login" ? "Register" : "Back to Login"}
              </button>
            </div>
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="relative min-h-screen cadastral-bg text-[#E9E2D3] flex flex-col">
      <RotatingEarthBackground variant="workspace" paused={tab === "map"} />

      {/* Compact Command Header */}
      <header className="relative z-20 bg-[#172822]/90 backdrop-blur-md border-b border-[#E9E2D3]/14 px-4 sm:px-5 py-2 flex items-center justify-between gap-3">
        <div className="flex items-center gap-3 min-w-0">
          <button
            type="button"
            onClick={() => setMobileMenuOpen((v) => !v)}
            aria-label="Toggle navigation menu"
            className="lg:hidden rounded-lg border border-[#E9E2D3]/20 bg-[#263F36]/75 p-1.5 text-[#E9E2D3] hover:border-[#8B45F7]"
          >
            {mobileMenuOpen ? <X className="h-4 w-4" /> : <Menu className="h-4 w-4" />}
          </button>

          <div className="flex items-center gap-2 min-w-0">
            <div className="hidden sm:flex h-7 w-7 items-center justify-center rounded-lg bg-[#8B45F7]/20 border border-[#8B45F7]/40 text-[#C49BFF] shrink-0">
              <Globe2 className="h-4 w-4" />
            </div>
            <div className="min-w-0">
              <div className="flex items-center gap-2">
                <span className="text-xs font-semibold tracking-tight text-[#F3EFE6] truncate">
                  Urban Cadastral AI
                </span>
                <span className="hidden md:inline text-[#E9E2D3]/30">/</span>
                <span className="hidden md:inline text-xs font-medium text-[#C49BFF] truncate">
                  {activeNavLabel}
                </span>
              </div>
            </div>
          </div>
        </div>

        {/* Advisory Notice + Live Project / Dataset / System Telemetry */}
        <div className="flex flex-wrap items-center justify-end gap-2 text-[11px]">
          <div
            className="hidden xl:flex items-center gap-1.5 rounded-md border border-amber-500/30 bg-amber-950/40 px-2.5 py-1 text-amber-200/95"
            title="AI-detected, inferred-occluded, and auto-adjusted boundaries are advisory analytical drafts ONLY — NOT legally surveyed property boundaries."
          >
            <ShieldAlert className="h-3.5 w-3.5 text-amber-300 shrink-0" />
            <span>
              <b className="text-amber-200">Advisory Drafts Only</b> — Not survey-grade legal boundaries
            </span>
          </div>

          {activeProject && (
            <div className="flex items-center gap-1.5 rounded-md border border-[#E9E2D3]/18 bg-[#263F36]/80 px-2.5 py-1 text-[#E9E2D3]">
              <span className="h-1.5 w-1.5 rounded-full bg-[#8B45F7]" />
              <span className="truncate max-w-[160px] sm:max-w-[220px] font-medium">
                {activeProject.name}
              </span>
              <span className="hidden sm:inline font-mono text-[10px] text-[#C49BFF]">
                {activeProject.target_crs}
              </span>
              <span className="hidden md:inline text-[#C9C1B1]">
                • {activeProject.dataset_count} DS
              </span>
              {activeProject.latest_run_status && (
                <span className="hidden md:inline rounded bg-[#182922] px-1.5 py-0.2 font-mono text-[10px] text-[#E9E2D3]">
                  {activeProject.latest_run_status}
                </span>
              )}
            </div>
          )}

          <span
            className={`inline-flex items-center gap-1 rounded-md border px-2 py-1 text-[10px] font-medium ${
              offlineStatus.online
                ? "border-[#E9E2D3]/18 bg-[#263F36]/75 text-[#E9E2D3]"
                : "border-amber-500/40 bg-amber-950/70 text-amber-200"
            }`}
            title="Service Worker caches scheme FAQs and application defaults for limited-connectivity field use"
          >
            {offlineStatus.online ? (
              <Wifi className="h-3 w-3 text-emerald-300" />
            ) : (
              <WifiOff className="h-3 w-3" />
            )}
            <span className="hidden sm:inline">
              {offlineStatus.online
                ? offlineStatus.schemesCached
                  ? "Online • Schemes Cached"
                  : "Online"
                : "Offline • Cached"}
            </span>
          </span>

          <button
            type="button"
            onClick={() => handleSelectNav("settings")}
            className="hidden sm:flex items-center gap-1.5 rounded-md border border-[#E9E2D3]/15 bg-[#263F36]/60 hover:border-[#8B45F7]/60 px-2.5 py-1 text-[11px] text-[#E9E2D3] transition"
            title={user.email}
          >
            <span className="flex h-4 w-4 items-center justify-center rounded-full bg-[#8B45F7] text-[9px] font-bold text-[#FAF7F1]">
              {String(user.full_name || user.email || "A").charAt(0).toUpperCase()}
            </span>
            <span className="hidden lg:inline max-w-[110px] truncate">{user.full_name}</span>
          </button>
        </div>
      </header>

      {/* Sub-header compact legal guardrail on smaller viewports where xl inline pill is hidden */}
      <div className="xl:hidden relative z-10 bg-amber-950/45 border-b border-amber-500/25 px-4 py-1 text-[10px] text-amber-100/90 flex items-center gap-1.5">
        <ShieldAlert className="h-3 w-3 text-amber-300 shrink-0" />
        <span>
          <b>Advisory Non-Legal Drafts Only:</b> AI-detected, inferred-occluded, and auto-adjusted boundaries are NOT survey-grade legal property boundaries.
        </span>
      </div>

      <div className="relative z-10 flex flex-1 overflow-hidden">
        {/* Mobile Slide-over Backdrop */}
        {mobileMenuOpen && (
          <div
            onClick={() => setMobileMenuOpen(false)}
            className="lg:hidden fixed inset-0 z-30 bg-[#0E1A15]/70 backdrop-blur-sm"
          />
        )}

        {/* Sidebar Navigation */}
        <aside
          className={`${
            mobileMenuOpen ? "translate-x-0" : "-translate-x-full lg:translate-x-0"
          } ${
            sidebarCollapsed ? "lg:w-[72px]" : "lg:w-64"
          } fixed lg:static inset-y-0 left-0 z-40 w-64 shrink-0 border-r border-[#E9E2D3]/14 bg-[#192B24]/92 backdrop-blur-md flex flex-col justify-between p-3 transition-all duration-200`}
        >
          <div className="space-y-1 overflow-y-auto pr-0.5">
            <div className="flex items-center justify-between px-2 py-2 mb-2 border-b border-[#E9E2D3]/12">
              {!sidebarCollapsed ? (
                <div className="min-w-0">
                  <div className="text-[11px] font-semibold text-[#F3EFE6] tracking-wide uppercase">
                    Command Modules
                  </div>
                  <div className="text-[10px] font-mono text-[#B8AF9C] mt-0.5 truncate">
                    SAM + RF + ICP/LSA + HITL
                  </div>
                </div>
              ) : (
                <div className="mx-auto text-[10px] font-mono text-[#C49BFF]">GIS</div>
              )}
              <button
                type="button"
                onClick={() => setSidebarCollapsed((c) => !c)}
                aria-label={sidebarCollapsed ? "Expand sidebar" : "Collapse sidebar"}
                className="hidden lg:inline-flex rounded-md border border-[#E9E2D3]/15 bg-[#263F36]/70 p-1 text-[#C9C1B1] hover:text-[#F3EFE6] hover:border-[#8B45F7]/60 transition"
              >
                {sidebarCollapsed ? (
                  <ChevronRight className="h-3.5 w-3.5" />
                ) : (
                  <ChevronLeft className="h-3.5 w-3.5" />
                )}
              </button>
            </div>

            {NAV_ITEMS.map((item) => {
              const active = tab === item.id;
              return (
                <button
                  key={item.id}
                  onClick={() => handleSelectNav(item.id)}
                  onMouseEnter={() => {
                    if (item.id === "map") {
                      void import("./pages/MapWorkspace");
                    }
                  }}
                  onFocus={() => {
                    if (item.id === "map") {
                      void import("./pages/MapWorkspace");
                    }
                  }}
                  title={sidebarCollapsed ? item.label : undefined}
                  className={`group relative w-full flex items-center ${
                    sidebarCollapsed ? "lg:justify-center lg:px-2" : "gap-2.5 px-2.5"
                  } rounded-lg py-2 text-xs font-medium transition ${
                    active
                      ? "bg-[#8B45F7]/20 text-[#FAF7F1] border border-[#8B45F7]/50 shadow-sm"
                      : "text-[#D5CCB9] border border-transparent hover:bg-[#263F36]/80 hover:text-[#FAF7F1]"
                  }`}
                >
                  {active && (
                    <span className="absolute left-0 top-1.5 bottom-1.5 w-[3px] rounded-r bg-[#8B45F7]" />
                  )}
                  <item.icon
                    className={`h-4 w-4 shrink-0 transition ${
                      active
                        ? "text-[#C49BFF]"
                        : "text-[#B8AF9C] group-hover:text-[#E9E2D3]"
                    }`}
                  />
                  <span className={`truncate ${sidebarCollapsed ? "lg:hidden" : ""}`}>
                    {item.label}
                  </span>
                </button>
              );
            })}
          </div>

          <div className="border-t border-[#E9E2D3]/12 pt-3 px-2 text-[11px] text-[#C9C1B1]">
            {!sidebarCollapsed ? (
              <>
                <div className="truncate font-medium text-[#F3EFE6]">{user.full_name}</div>
                <div className="truncate text-[#B8AF9C] text-[10px]">{user.email}</div>
              </>
            ) : (
              <div className="flex justify-center">
                <span
                  className="flex h-7 w-7 items-center justify-center rounded-full bg-[#8B45F7]/25 border border-[#8B45F7]/40 text-xs font-semibold text-[#F3EFE6]"
                  title={`${user.full_name} (${user.email})`}
                >
                  {String(user.full_name || "A").charAt(0).toUpperCase()}
                </span>
              </div>
            )}
          </div>
        </aside>

        {/* Main Workspace Content */}
        <main className="flex-1 overflow-y-auto p-4 sm:p-6">
          <div className="mx-auto max-w-[1440px]">
            <AppErrorBoundary>
              <Suspense fallback={<ModuleLoader label={`Loading ${activeNavLabel}...`} />}>
                {tab === "dashboard" && (
                  <Dashboard
                    projects={projects}
                    activeProject={activeProject}
                    onSelectProject={handleSelectProject}
                    onProjectCreated={handleProjectCreated}
                    onNavigate={handleSelectNav}
                    onRefreshProjects={refreshProjects}
                  />
                )}
                {tab === "projects" && (
                  <Projects
                    projects={projects}
                    activeProject={activeProject}
                    onSelectProject={handleSelectProject}
                    onProjectCreated={handleProjectCreated}
                    onProjectDeleted={handleProjectDeleted}
                    onRefreshProjects={refreshProjects}
                  />
                )}
                {tab === "upload" && (
                  <Upload
                    activeProject={activeProject}
                    onNavigate={handleSelectNav}
                    onRefreshProjects={refreshProjects}
                  />
                )}
                {tab === "pipeline" && (
                  <Pipeline
                    activeProject={activeProject}
                    activeRun={activeRun}
                    onSelectRun={setActiveRun}
                    onNavigate={handleSelectNav}
                    onRefreshProjects={refreshProjects}
                  />
                )}
                {tab === "map" && (
                  <MapWorkspace
                    activeProject={activeProject}
                    activeRun={activeRun}
                    onSelectRun={setActiveRun}
                  />
                )}
                {tab === "analysis" && <Analysis activeRun={activeRun} />}
                {tab === "experiments" && (
                  <Experiments activeProject={activeProject} activeRun={activeRun} />
                )}
                {tab === "training" && (
                  <Training
                    activeProject={activeProject}
                    onSelectRun={setActiveRun}
                    onNavigate={handleSelectNav}
                    onRefreshProjects={refreshProjects}
                  />
                )}
                {tab === "reports" && <Reports activeRun={activeRun} />}
                {tab === "tracker" && (
                  <div className="space-y-6">
                    <PageHeader
                      eyebrow="Lifecycle Tracking • Land & Civic Schemes"
                      title="Application Tracker"
                      subtitle="Monitor cadastral survey, property card, and ULPIN applications across each statutory verification stage."
                    />
                    <ApplicationTracker activeProject={activeProject} />
                  </div>
                )}
                {tab === "settings" && <Settings user={user} onLogout={handleLogout} />}
              </Suspense>
            </AppErrorBoundary>
          </div>
        </main>
      </div>
    </div>
  );
}

export default App;
