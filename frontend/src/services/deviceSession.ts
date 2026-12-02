export interface RememberedAccount {
  email: string;
  full_name: string;
  auth_backend: string;
  last_login_at: string;
}

export interface DeviceMetadata {
  device_id: string;
  device_name: string;
  platform: string;
  browser: string;
}

const DEVICE_ID_KEY = "cadastral_ai_device_id";
const DEVICE_TOKEN_KEY = "cadastral_ai_device_token";
const REMEMBERED_ACCOUNTS_KEY = "cadastral_ai_remembered_accounts";
const MAX_REMEMBERED_ACCOUNTS = 6;

export function getOrCreateDeviceId(): string {
  try {
    const existing = localStorage.getItem(DEVICE_ID_KEY);
    if (existing && existing.trim()) {
      return existing;
    }
    const generated =
      typeof crypto !== "undefined" && typeof crypto.randomUUID === "function"
        ? `dev_${crypto.randomUUID()}`
        : `dev_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 10)}`;
    localStorage.setItem(DEVICE_ID_KEY, generated);
    return generated;
  } catch {
    return `dev_${Date.now().toString(36)}`;
  }
}

function detectPlatform(): string {
  const nav = typeof navigator !== "undefined" ? (navigator as any) : null;
  const ua = nav?.userAgent || "";
  const hint = nav?.userAgentData?.platform || nav?.platform || "";
  const source = `${hint} ${ua}`;
  if (/Windows/i.test(source)) return "Windows";
  if (/Mac/i.test(source)) return /iPhone|iPad|iOS/i.test(ua) ? "iOS" : "macOS";
  if (/Android/i.test(source)) return "Android";
  if (/iPhone|iPad|iOS/i.test(source)) return "iOS";
  if (/Linux/i.test(source)) return "Linux";
  return "Unknown OS";
}

function detectBrowser(): string {
  const ua = typeof navigator !== "undefined" ? navigator.userAgent || "" : "";
  if (/Edg\//i.test(ua)) return "Edge";
  if (/OPR\//i.test(ua)) return "Opera";
  if (/Chrome\//i.test(ua)) return "Chrome";
  if (/Firefox\//i.test(ua)) return "Firefox";
  if (/Safari\//i.test(ua)) return "Safari";
  return "Browser";
}

export function getDeviceMetadata(): DeviceMetadata {
  const device_id = getOrCreateDeviceId();
  const platform = detectPlatform();
  const browser = detectBrowser();
  return {
    device_id,
    platform,
    browser,
    device_name: `${browser} on ${platform}`,
  };
}

export function getDeviceToken(): string | null {
  try {
    return localStorage.getItem(DEVICE_TOKEN_KEY);
  } catch {
    return null;
  }
}

export function setDeviceToken(token: string | null): void {
  try {
    if (token) {
      localStorage.setItem(DEVICE_TOKEN_KEY, token);
    } else {
      localStorage.removeItem(DEVICE_TOKEN_KEY);
    }
  } catch {
    // Ignore storage quota / private mode restrictions
  }
}

export function getRememberedAccounts(): RememberedAccount[] {
  try {
    const raw = localStorage.getItem(REMEMBERED_ACCOUNTS_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

export function rememberAccountOnDevice(account: {
  email: string;
  full_name?: string;
  auth_backend?: string;
}): RememberedAccount[] {
  const email = (account.email || "").trim().toLowerCase();
  if (!email) return getRememberedAccounts();

  const updated: RememberedAccount = {
    email,
    full_name: account.full_name || email.split("@")[0],
    auth_backend: account.auth_backend || "local_db",
    last_login_at: new Date().toISOString(),
  };
  const next = [
    updated,
    ...getRememberedAccounts().filter((a) => a.email.toLowerCase() !== email),
  ].slice(0, MAX_REMEMBERED_ACCOUNTS);

  try {
    localStorage.setItem(REMEMBERED_ACCOUNTS_KEY, JSON.stringify(next));
  } catch {
    // Ignore storage errors
  }
  return next;
}

export function forgetRememberedAccount(email: string): RememberedAccount[] {
  const emailNorm = email.trim().toLowerCase();
  const next = getRememberedAccounts().filter((a) => a.email.toLowerCase() !== emailNorm);
  try {
    localStorage.setItem(REMEMBERED_ACCOUNTS_KEY, JSON.stringify(next));
  } catch {
    // Ignore storage errors
  }
  return next;
}
