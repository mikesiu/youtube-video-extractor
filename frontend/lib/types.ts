/** One row from GET /api/transcripts/{job_id}. */
export interface TranscriptSegment {
  timestamp: string;
  text: string;
  start: number;
  end: number;
}

/** GET /api/transcripts/{job_id}/status */
export interface TranscriptionJobStatus {
  /** `queued` | `running` | `ready` | `failed` from the API */
  status: string;
  stage: string | null;
  progress_pct: number | null;
  error_message: string | null;
  warning: string | null;
}

export interface TranscriptVideo {
  video_id: string;
  title: string | null;
  channel: string | null;
  duration_seconds: number | null;
  thumbnail_url: string | null;
}

/** GET /api/transcripts/{job_id} when ready */
export type TranscriptSource =
  | "youtube_captions"
  | "whisperx"
  | "sensevoice";

export interface TranscriptResponse {
  transcript_id: string;
  video: TranscriptVideo;
  source: TranscriptSource;
  language: string | null;
  segments: TranscriptSegment[];
}

/** Props for {@link VideoMetadataCard}. */
export interface VideoMeta {
  video_id: string;
  title: string | null;
  channel: string | null;
  duration_seconds?: number | null;
  thumbnail_url?: string | null;
}

export interface LlmModelInfo {
  id: string;
  display_name: string;
  purpose: string;
  temperature: number;
  context: number;
}

export interface ModelListPayload {
  asr: string[];
  llm: string[];
  llm_models: LlmModelInfo[];
}

/** Output language for summarize / knowledge Markdown endpoints. */
export type SummaryLanguage = "en" | "zh-Hant";

export interface SummarizeResponsePayload {
  summary_id: string;
  content: string;
  model_id: string;
  cached: boolean;
  is_truncated: boolean;
  language?: SummaryLanguage;
}

export interface KnowledgeResponsePayload {
  knowledge_id: string;
  content: string;
  model_id: string;
  cached: boolean;
  is_truncated: boolean;
  language?: SummaryLanguage;
}

export interface QaTokenUsagePayload {
  input: number;
  output: number;
}

export interface QaResponsePayload {
  answer: string;
  model_id: string;
  token_usage: QaTokenUsagePayload | null;
  refused: boolean;
  retrieval_used: boolean;
}

/** One Q&A turn shown in {@link QaPanel} and export builders. */
export interface QaHistoryEntry {
  id: string;
  question: string;
  answer: string;
  refused: boolean;
  retrievalUsed: boolean;
  model_id: string;
}

/** Browser + optional server-sync credential vault (OpenAI-compatible BYOK today). */
export interface ApiCredentialProfile {
  id: string;
  name: string;
  providerType: string;
  apiKey: string;
  baseUrl?: string | null;
}

export interface CredentialsVaultFile {
  version: 1;
  profiles: ApiCredentialProfile[];
  defaultOpenAiProfileId: string | null;
}
