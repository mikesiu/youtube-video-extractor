import type {
  CredentialsVaultFile,
  KnowledgeResponsePayload,
  ModelListPayload,
  QaResponsePayload,
  SummarizeResponsePayload,
  SummaryLanguage,
  TranscriptionJobStatus,
  TranscriptResponse,
} from "./types";

const BASE_URL =
  process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

const DEFAULT_POLL_INTERVAL_MS = 1500;

function formatApiDetail(detail: unknown): string {
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) {
    return detail
      .map((item) =>
        typeof item === "object" && item !== null
          ? JSON.stringify(item)
          : String(item)
      )
      .join("; ");
  }
  if (detail && typeof detail === "object") {
    return JSON.stringify(detail);
  }
  return String(detail);
}

async function apiFetch<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${BASE_URL}${path}`, init);
  } catch (err) {
    throw new Error(
      err instanceof Error ? err.message : "Network error — is the backend running?"
    );
  }

  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const text = await res.text();
      if (text) {
        try {
          const json = JSON.parse(text) as unknown;
          if (
            typeof json === "object" &&
            json !== null &&
            "detail" in json
          ) {
            detail = formatApiDetail((json as Record<string, unknown>).detail);
          } else {
            detail = text;
          }
        } catch {
          detail = text;
        }
      }
    } catch {
      /* keep status line */
    }
    throw new Error(detail);
  }

  return res.json() as Promise<T>;
}

export interface TranscriptQueuedPayload {
  transcript_job_id: string;
  status: string;
}

export async function submitTranscription(payload: {
  youtube_url: string;
  asr_engine?: "whisperx" | "sensevoice";
}): Promise<TranscriptQueuedPayload> {
  return apiFetch<TranscriptQueuedPayload>("/api/transcripts", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export async function submitTranscriptionUpload(
  file: File,
  asr_engine?: "whisperx" | "sensevoice"
): Promise<TranscriptQueuedPayload> {
  const body = new FormData();
  body.append("file", file);
  body.append("asr_engine", asr_engine ?? "whisperx");
  return apiFetch<TranscriptQueuedPayload>("/api/transcripts/upload", {
    method: "POST",
    body,
  });
}

export async function pollTranscriptionStatus(
  jobId: string
): Promise<TranscriptionJobStatus> {
  return apiFetch<TranscriptionJobStatus>(
    `/api/transcripts/${jobId}/status`
  );
}

export async function fetchTranscript(
  jobId: string
): Promise<TranscriptResponse> {
  return apiFetch<TranscriptResponse>(`/api/transcripts/${jobId}`);
}

export async function fetchModels(): Promise<ModelListPayload> {
  return apiFetch<ModelListPayload>("/api/models");
}

export async function requestQa(payload: {
  transcriptId: string;
  question: string;
  modelId: string;
  openaiApiKey?: string | null;
  openaiApiBase?: string | null;
}): Promise<QaResponsePayload> {
  const body: {
    question: string;
    model_id: string;
    openai_api_key?: string | null;
    openai_api_base?: string | null;
  } = {
    question: payload.question,
    model_id: payload.modelId,
  };
  if (payload.openaiApiKey?.trim()) {
    body.openai_api_key = payload.openaiApiKey.trim();
  }
  if (payload.openaiApiBase?.trim()) {
    body.openai_api_base = payload.openaiApiBase.trim();
  }
  return apiFetch<QaResponsePayload>(
    `/api/transcripts/${encodeURIComponent(payload.transcriptId)}/qa`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }
  );
}

export async function requestSummary(payload: {
  transcriptId: string;
  modelId: string;
  language?: SummaryLanguage;
  openaiApiKey?: string | null;
  openaiApiBase?: string | null;
}): Promise<SummarizeResponsePayload> {
  const body: {
    model_id: string;
    language?: SummaryLanguage;
    openai_api_key?: string | null;
    openai_api_base?: string | null;
  } = {
    model_id: payload.modelId,
    language: payload.language ?? "en",
  };
  if (payload.openaiApiKey?.trim()) {
    body.openai_api_key = payload.openaiApiKey.trim();
  }
  if (payload.openaiApiBase?.trim()) {
    body.openai_api_base = payload.openaiApiBase.trim();
  }
  return apiFetch<SummarizeResponsePayload>(
    `/api/transcripts/${encodeURIComponent(payload.transcriptId)}/summarize`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }
  );
}

export async function requestKnowledge(payload: {
  transcriptId: string;
  modelId: string;
  language?: SummaryLanguage;
  openaiApiKey?: string | null;
  openaiApiBase?: string | null;
}): Promise<KnowledgeResponsePayload> {
  const body: {
    model_id: string;
    language?: SummaryLanguage;
    openai_api_key?: string | null;
    openai_api_base?: string | null;
  } = {
    model_id: payload.modelId,
    language: payload.language ?? "en",
  };
  if (payload.openaiApiKey?.trim()) {
    body.openai_api_key = payload.openaiApiKey.trim();
  }
  if (payload.openaiApiBase?.trim()) {
    body.openai_api_base = payload.openaiApiBase.trim();
  }
  return apiFetch<KnowledgeResponsePayload>(
    `/api/transcripts/${encodeURIComponent(payload.transcriptId)}/knowledge`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }
  );
}

/**
 * Polls until `ready` or `failed`, or until `shouldStop()` returns true.
 * Uses recursive `setTimeout` between polls (M2 contract).
 */
export function startTranscriptionPoll(options: {
  jobId: string;
  onStatus: (status: TranscriptionJobStatus) => void;
  onReady: () => void;
  onFailed: (message: string) => void;
  onPollError: (err: Error) => void;
  intervalMs?: number;
  shouldStop?: () => boolean;
}): { cancel: () => void } {
  const {
    jobId,
    onStatus,
    onReady,
    onFailed,
    onPollError,
    intervalMs = DEFAULT_POLL_INTERVAL_MS,
    shouldStop,
  } = options;

  let timeoutId: ReturnType<typeof setTimeout> | null = null;
  let cancelled = false;

  const cancel = () => {
    cancelled = true;
    if (timeoutId !== null) clearTimeout(timeoutId);
  };

  const scheduleNext = () => {
    if (cancelled || shouldStop?.()) return;
    timeoutId = setTimeout(tick, intervalMs);
  };

  const tick = async () => {
    if (cancelled || shouldStop?.()) return;
    try {
      const status = await pollTranscriptionStatus(jobId);
      onStatus(status);
      if (status.status === "ready") {
        onReady();
        return;
      }
      if (status.status === "failed") {
        onFailed(status.error_message ?? "Transcription failed");
        return;
      }
    } catch (err) {
      onPollError(err instanceof Error ? err : new Error(String(err)));
      return;
    }
    scheduleNext();
  };

  tick();
  return { cancel };
}

export type UserCredentialsPullResult =
  | { ok: true; data: CredentialsVaultFile }
  | { ok: false; reason: "disabled" | "error"; message?: string };

/** GET /api/user-credentials — disabled returns 503. */
export async function pullUserCredentialsFromServer(): Promise<UserCredentialsPullResult> {
  let res: Response;
  try {
    res = await fetch(`${BASE_URL}/api/user-credentials`);
  } catch (err) {
    return {
      ok: false,
      reason: "error",
      message: err instanceof Error ? err.message : String(err),
    };
  }
  if (res.status === 503) return { ok: false, reason: "disabled" };
  if (!res.ok) {
    return {
      ok: false,
      reason: "error",
      message: `HTTP ${res.status}`,
    };
  }
  const data = (await res.json()) as CredentialsVaultFile;
  return { ok: true, data };
}

export type UserCredentialsPushResult =
  | { ok: true }
  | { ok: false; reason: "disabled" | "error"; message?: string };

export async function pushUserCredentialsToServer(
  vault: CredentialsVaultFile
): Promise<UserCredentialsPushResult> {
  let res: Response;
  try {
    res = await fetch(`${BASE_URL}/api/user-credentials`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(vault),
    });
  } catch (err) {
    return {
      ok: false,
      reason: "error",
      message: err instanceof Error ? err.message : String(err),
    };
  }
  if (res.status === 503) return { ok: false, reason: "disabled" };
  if (!res.ok) {
    return {
      ok: false,
      reason: "error",
      message: `HTTP ${res.status}`,
    };
  }
  return { ok: true };
}
