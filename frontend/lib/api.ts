import type {
  ModelListPayload,
  QaResponsePayload,
  SummarizeResponsePayload,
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
    const d = detail as Record<string, unknown>;
    if (d.code === "transcript_too_long") {
      return (
        "This transcript is too long for the selected model's context window " +
        "(including your question). Try another model with a larger context, " +
        "or wait for a retrieval-based update."
      );
    }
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
}): Promise<TranscriptQueuedPayload> {
  return apiFetch<TranscriptQueuedPayload>("/api/transcripts", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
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
}): Promise<QaResponsePayload> {
  const body: {
    question: string;
    model_id: string;
    openai_api_key?: string | null;
  } = {
    question: payload.question,
    model_id: payload.modelId,
  };
  if (payload.openaiApiKey?.trim()) {
    body.openai_api_key = payload.openaiApiKey.trim();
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
  openaiApiKey?: string | null;
}): Promise<SummarizeResponsePayload> {
  const body: { model_id: string; openai_api_key?: string | null } = {
    model_id: payload.modelId,
  };
  if (payload.openaiApiKey?.trim()) {
    body.openai_api_key = payload.openaiApiKey.trim();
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
