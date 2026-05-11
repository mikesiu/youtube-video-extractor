import type { ApiCredentialProfile, CredentialsVaultFile } from "./types";

const STORAGE_KEY = "yve_credentials_v1";

function emptyVault(): CredentialsVaultFile {
  return { version: 1, profiles: [], defaultOpenAiProfileId: null };
}

function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

function parseProfile(raw: unknown): ApiCredentialProfile | null {
  if (!isRecord(raw)) return null;
  const id = typeof raw.id === "string" ? raw.id.trim() : "";
  const name = typeof raw.name === "string" ? raw.name.trim() : "";
  const providerType =
    typeof raw.providerType === "string" ? raw.providerType.trim() : "";
  const apiKey = typeof raw.apiKey === "string" ? raw.apiKey : "";
  if (!id || !name) return null;
  const baseUrl =
    typeof raw.baseUrl === "string" && raw.baseUrl.trim()
      ? raw.baseUrl.trim()
      : null;
  return { id, name, providerType: providerType || "custom", apiKey, baseUrl };
}

export function loadCredentialsVault(): CredentialsVaultFile {
  if (typeof window === "undefined") return emptyVault();
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return emptyVault();
    const data = JSON.parse(raw) as unknown;
    if (!isRecord(data)) return emptyVault();
    if (data.version !== 1) return emptyVault();
    const profilesIn = Array.isArray(data.profiles) ? data.profiles : [];
    const profiles: ApiCredentialProfile[] = [];
    for (const p of profilesIn) {
      const parsed = parseProfile(p);
      if (parsed) profiles.push(parsed);
    }
    const def =
      typeof data.defaultOpenAiProfileId === "string"
        ? data.defaultOpenAiProfileId.trim()
        : null;
    const defaultOpenAiProfileId =
      def && profiles.some((x) => x.id === def) ? def : null;
    return { version: 1, profiles, defaultOpenAiProfileId };
  } catch {
    return emptyVault();
  }
}

export function saveCredentialsVault(vault: CredentialsVaultFile): void {
  if (typeof window === "undefined") return;
  window.localStorage.setItem(STORAGE_KEY, JSON.stringify(vault));
}

export function exportCredentialsJson(): string {
  return JSON.stringify(loadCredentialsVault(), null, 2);
}

export function importCredentialsJson(
  text: string,
  mode: "replace" | "merge"
): { ok: true } | { ok: false; error: string } {
  let parsed: unknown;
  try {
    parsed = JSON.parse(text) as unknown;
  } catch {
    return { ok: false, error: "Invalid JSON" };
  }
  if (!isRecord(parsed) || parsed.version !== 1) {
    return { ok: false, error: "Expected { version: 1, profiles: [...] }" };
  }
  const incoming = Array.isArray(parsed.profiles) ? parsed.profiles : [];
  const profiles: ApiCredentialProfile[] = [];
  for (const p of incoming) {
    const pr = parseProfile(p);
    if (pr) profiles.push(pr);
  }
  const def =
    typeof parsed.defaultOpenAiProfileId === "string"
      ? parsed.defaultOpenAiProfileId.trim()
      : null;
  const defaultOpenAiProfileId =
    def && profiles.some((x) => x.id === def) ? def : null;
  const next: CredentialsVaultFile = {
    version: 1,
    profiles,
    defaultOpenAiProfileId,
  };
  if (mode === "replace") {
    saveCredentialsVault(next);
    return { ok: true };
  }
  const cur = loadCredentialsVault();
  const seen = new Set(cur.profiles.map((p) => p.id));
  const merged = [...cur.profiles];
  for (const p of profiles) {
    if (seen.has(p.id)) {
      const idx = merged.findIndex((x) => x.id === p.id);
      if (idx >= 0) merged[idx] = p;
    } else {
      merged.push(p);
      seen.add(p.id);
    }
  }
  const defOut =
    defaultOpenAiProfileId ??
    cur.defaultOpenAiProfileId ??
    (merged[0]?.id ?? null);
  saveCredentialsVault({
    version: 1,
    profiles: merged,
    defaultOpenAiProfileId:
      defOut && merged.some((x) => x.id === defOut) ? defOut : null,
  });
  return { ok: true };
}

export function upsertProfile(profile: ApiCredentialProfile): void {
  const v = loadCredentialsVault();
  const idx = v.profiles.findIndex((p) => p.id === profile.id);
  if (idx >= 0) v.profiles[idx] = profile;
  else v.profiles.push(profile);
  if (!v.defaultOpenAiProfileId && v.profiles.length === 1) {
    v.defaultOpenAiProfileId = profile.id;
  }
  saveCredentialsVault(v);
}

export function deleteProfile(id: string): void {
  const v = loadCredentialsVault();
  v.profiles = v.profiles.filter((p) => p.id !== id);
  if (v.defaultOpenAiProfileId === id) {
    v.defaultOpenAiProfileId = v.profiles[0]?.id ?? null;
  }
  saveCredentialsVault(v);
}

export function setDefaultOpenAiProfileId(id: string | null): void {
  const v = loadCredentialsVault();
  if (id && !v.profiles.some((p) => p.id === id)) return;
  v.defaultOpenAiProfileId = id;
  saveCredentialsVault(v);
}

export function newProfileId(): string {
  if (typeof crypto !== "undefined" && crypto.randomUUID) {
    return crypto.randomUUID();
  }
  return `p_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 9)}`;
}
