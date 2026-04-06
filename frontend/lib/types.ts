// ---------------------------------------------------------------------------
// Request
// ---------------------------------------------------------------------------

export interface ExtractionRequest {
  youtube_url: string;
  prompt: string;
  /** "auto" | "youtube_captions" | "stt" */
  transcript_source: string;
  /** "faster_whisper" | "dolphin" */
  asr_engine: string;
  /** "qwen2.5-7b-instruct" | "llama3.1-8b-instruct" */
  llm_model: string;
  /** BCP-47 code, e.g. "en", "fr", or null for no translation */
  translation_target: string | null;
  /** "highlights_first" | "full_detail" */
  output_mode: string;
  /** "low" | "medium" | "aggressive" */
  noise_filter_level: string;
  show_evidence: boolean;
  preserve_original_transcript: boolean;
}

// ---------------------------------------------------------------------------
// Job / extraction responses
// ---------------------------------------------------------------------------

export interface ExtractionResponse {
  job_id: string;
  status: string;
}

export interface JobStatusResponse {
  job_id: string;
  /** "pending" | "processing" | "completed" | "failed" */
  status: string;
  /** Current pipeline stage name, e.g. "classifying_chunks" */
  stage: string | null;
  /** 0–100 */
  progress_pct: number | null;
  video_id: string | null;
  error_message: string | null;
  warning_message: string | null;
  created_at: string | null;
  updated_at: string | null;
}

// ---------------------------------------------------------------------------
// Result response
// ---------------------------------------------------------------------------

export interface VideoMeta {
  video_id: string;
  title: string | null;
  channel: string | null;
}

export interface RequestMeta {
  prompt: string;
  asr_engine: string;
  llm_model: string;
  translation_target: string | null;
}

export interface HighlightItem {
  title: string;
  timestamp: string;
  summary: string;
  chunk_ids: string[];
}

export interface SectionPoint {
  timestamp: string;
  detail: string;
}

export interface SupportingSnippet {
  timestamp_start: string;
  timestamp_end: string;
  text: string;
}

export interface SectionItem {
  title: string;
  points: SectionPoint[];
  supporting_script: SupportingSnippet[];
}

export interface ResultResponse {
  job_id: string;
  video: VideoMeta | null;
  request: RequestMeta | null;
  highlights: HighlightItem[];
  sections: SectionItem[];
}
