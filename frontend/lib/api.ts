import type {
  ExtractionRequest,
  ExtractionResponse,
  JobStatusResponse,
  ResultResponse,
} from "./types";

const BASE_URL =
  process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

/**
 * Central fetch wrapper.
 *
 * On non-2xx responses it reads the body once, tries to parse it as JSON so it
 * can extract FastAPI's standard `{ "detail": "..." }` shape, and falls back
 * to the raw text (or the HTTP status line) when the body is not JSON or is
 * empty.  This prevents UnhandledRejection errors from HTML error pages or
 * empty 502/503 responses.
 */
async function apiFetch<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${BASE_URL}${path}`, init);
  } catch (err) {
    // Network-level failure (offline, refused connection, etc.)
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
            detail = String((json as Record<string, unknown>).detail);
          } else {
            detail = text;
          }
        } catch {
          // Body is not JSON — use raw text
          detail = text;
        }
      }
    } catch {
      // Body unreadable — stick with HTTP status line
    }
    throw new Error(detail);
  }

  return res.json() as Promise<T>;
}

// ---------------------------------------------------------------------------
// Public API functions
// ---------------------------------------------------------------------------

/** Submit a new extraction job. Returns job_id and initial status. */
export async function submitExtraction(
  req: ExtractionRequest
): Promise<ExtractionResponse> {
  return apiFetch<ExtractionResponse>("/api/videos/extract", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(req),
  });
}

/** Poll current status of a job. Call repeatedly until status is completed or failed. */
export async function pollJob(jobId: string): Promise<JobStatusResponse> {
  return apiFetch<JobStatusResponse>(`/api/jobs/${jobId}`);
}

/** Fetch the final result for a completed job. */
export async function fetchResult(jobId: string): Promise<ResultResponse> {
  return apiFetch<ResultResponse>(`/api/results/${jobId}`);
}
