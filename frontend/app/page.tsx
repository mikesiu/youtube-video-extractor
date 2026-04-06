"use client";

import { useEffect, useState } from "react";
import { fetchResult, pollJob, submitExtraction } from "@/lib/api";
import type { JobStatusResponse, ResultResponse } from "@/lib/types";
import HighlightSummaryCard from "@/components/HighlightSummaryCard";
import JobProgressPanel from "@/components/JobProgressPanel";
import SectionResults from "@/components/SectionResults";
import VideoMetadataCard from "@/components/VideoMetadataCard";

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

type PageState = "idle" | "submitting" | "polling" | "completed" | "failed";

/** Local form state — translation_target is a plain string so empty = no translation. */
interface FormValues {
  youtube_url: string;
  prompt: string;
  transcript_source: string;
  asr_engine: string;
  translation_target: string;
  llm_model: string;
  output_mode: string;
  noise_filter_level: string;
  show_evidence: boolean;
  preserve_original_transcript: boolean;
}

const DEFAULT_FORM: FormValues = {
  youtube_url: "",
  prompt: "",
  transcript_source: "auto",
  asr_engine: "faster_whisper",
  translation_target: "",
  llm_model: "qwen2.5-7b-instruct",
  output_mode: "highlights_first",
  noise_filter_level: "medium",
  show_evidence: true,
  preserve_original_transcript: true,
};

// ---------------------------------------------------------------------------
// Page component
// ---------------------------------------------------------------------------

export default function Home() {
  const [form, setForm] = useState<FormValues>(DEFAULT_FORM);
  const [pageState, setPageState] = useState<PageState>("idle");
  const [jobId, setJobId] = useState<string | null>(null);
  const [jobStatus, setJobStatus] = useState<JobStatusResponse | null>(null);
  const [result, setResult] = useState<ResultResponse | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  // -------------------------------------------------------------------------
  // Polling effect
  //
  // Starts when pageState === "polling".  Stops immediately on:
  //   - job completing (sets pageState to "completed")
  //   - job failing   (sets pageState to "failed")
  //   - component unmounting (effect cleanup)
  // -------------------------------------------------------------------------
  useEffect(() => {
    if (pageState !== "polling" || jobId === null) return;

    // Guard so callbacks from in-flight requests after unmount are ignored.
    let active = true;

    const id = setInterval(async () => {
      try {
        const status = await pollJob(jobId);
        if (!active) return;

        setJobStatus(status);

        if (status.status === "completed") {
          clearInterval(id);
          try {
            const res = await fetchResult(jobId);
            // Fetch result before transitioning state so both setResult and
            // setPageState("completed") are batched into the same render.
            // Calling setPageState first would trigger the effect cleanup
            // (active = false) before fetchResult resolves, silently
            // dropping the result.
            if (!active) return;
            setResult(res);
            setPageState("completed");
          } catch (err) {
            if (!active) return;
            setErrorMessage(
              err instanceof Error ? err.message : "Failed to load result."
            );
            setPageState("failed");
          }
        } else if (status.status === "failed") {
          clearInterval(id);
          setErrorMessage(
            status.error_message ?? "Job failed without an error message."
          );
          setPageState("failed");
        }
      } catch {
        // Transient network error — keep polling; do not stop the job.
      }
    }, 2000);

    return () => {
      active = false;
      clearInterval(id);
    };
  }, [pageState, jobId]);

  // -------------------------------------------------------------------------
  // Form helpers
  // -------------------------------------------------------------------------

  function setField<K extends keyof FormValues>(key: K, value: FormValues[K]) {
    setForm((prev) => ({ ...prev, [key]: value }));
  }

  async function handleSubmit(e: React.FormEvent<HTMLFormElement>) {
    e.preventDefault();
    setErrorMessage(null);
    setResult(null);
    setJobStatus(null);
    setPageState("submitting");

    try {
      const res = await submitExtraction({
        youtube_url: form.youtube_url,
        prompt: form.prompt,
        transcript_source: form.transcript_source,
        asr_engine: form.asr_engine,
        llm_model: form.llm_model,
        translation_target: form.translation_target.trim() || null,
        output_mode: form.output_mode,
        noise_filter_level: form.noise_filter_level,
        show_evidence: form.show_evidence,
        preserve_original_transcript: form.preserve_original_transcript,
      });
      setJobId(res.job_id);
      setPageState("polling");
    } catch (err) {
      setErrorMessage(
        err instanceof Error ? err.message : "Submission failed."
      );
      setPageState("failed");
    }
  }

  function handleReset() {
    setPageState("idle");
    setJobId(null);
    setJobStatus(null);
    setResult(null);
    setErrorMessage(null);
  }

  const isRunning = pageState === "submitting" || pageState === "polling";

  // -------------------------------------------------------------------------
  // Render
  // -------------------------------------------------------------------------

  return (
    <div className="mx-auto max-w-2xl px-4 py-10">
      <header className="mb-8">
        <h1 className="text-2xl font-bold text-zinc-900">
          YouTube Video Extractor
        </h1>
        <p className="mt-1 text-sm text-zinc-500">
          Extract only what matters from a video using a prompt.
        </p>
      </header>

      {/* ------------------------------------------------------------------ */}
      {/* Extraction form                                                      */}
      {/* ------------------------------------------------------------------ */}
      <form onSubmit={handleSubmit} className="space-y-4">
        {/* YouTube URL */}
        <div>
          <label className="block text-sm font-medium text-zinc-700">
            YouTube URL
          </label>
          <input
            type="url"
            required
            placeholder="https://www.youtube.com/watch?v=..."
            value={form.youtube_url}
            onChange={(e) => setField("youtube_url", e.target.value)}
            className="mt-1 w-full rounded border border-zinc-300 px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-blue-500"
          />
        </div>

        {/* Prompt */}
        <div>
          <label className="block text-sm font-medium text-zinc-700">
            Prompt
          </label>
          <textarea
            required
            rows={3}
            placeholder="e.g. Extract all practical advice on guitar chord building"
            value={form.prompt}
            onChange={(e) => setField("prompt", e.target.value)}
            className="mt-1 w-full rounded border border-zinc-300 px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-blue-500"
          />
        </div>

        {/* Transcript source + ASR engine */}
        <div className="grid grid-cols-2 gap-4">
          <div>
            <label className="block text-sm font-medium text-zinc-700">
              Transcript source
            </label>
            <select
              value={form.transcript_source}
              onChange={(e) => setField("transcript_source", e.target.value)}
              className="mt-1 w-full rounded border border-zinc-300 px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-blue-500"
            >
              <option value="auto">Auto</option>
              <option value="youtube_captions">YouTube captions</option>
              <option value="stt">Speech-to-text</option>
            </select>
          </div>

          <div>
            <label className="block text-sm font-medium text-zinc-700">
              ASR engine
            </label>
            <select
              value={form.asr_engine}
              disabled={form.transcript_source === "youtube_captions"}
              onChange={(e) => setField("asr_engine", e.target.value)}
              className="mt-1 w-full rounded border border-zinc-300 px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-blue-500 disabled:cursor-not-allowed disabled:bg-zinc-100 disabled:text-zinc-400"
            >
              <option value="faster_whisper">faster-whisper</option>
              <option value="dolphin">Dolphin ASR</option>
            </select>
          </div>
        </div>

        {/* LLM + Translation */}
        <div className="grid grid-cols-2 gap-4">
          <div>
            <label className="block text-sm font-medium text-zinc-700">
              LLM model
            </label>
            <select
              value={form.llm_model}
              onChange={(e) => setField("llm_model", e.target.value)}
              className="mt-1 w-full rounded border border-zinc-300 px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-blue-500"
            >
              <option value="qwen2.5-7b-instruct">Qwen2.5-7B-Instruct</option>
              <option value="llama3.1-8b-instruct">Llama-3.1-8B-Instruct</option>
            </select>
          </div>

          <div>
            <label className="block text-sm font-medium text-zinc-700">
              Translate to (optional)
            </label>
            <input
              type="text"
              placeholder="e.g. en, fr, de"
              value={form.translation_target}
              onChange={(e) => setField("translation_target", e.target.value)}
              className="mt-1 w-full rounded border border-zinc-300 px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-blue-500"
            />
          </div>
        </div>

        {/* Output mode + Noise filter */}
        <div className="grid grid-cols-2 gap-4">
          <div>
            <label className="block text-sm font-medium text-zinc-700">
              Output mode
            </label>
            <select
              value={form.output_mode}
              onChange={(e) => setField("output_mode", e.target.value)}
              className="mt-1 w-full rounded border border-zinc-300 px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-blue-500"
            >
              <option value="highlights_first">Highlights first</option>
              <option value="full_detail">Full detail</option>
            </select>
          </div>

          <div>
            <label className="block text-sm font-medium text-zinc-700">
              Noise filter
            </label>
            <select
              value={form.noise_filter_level}
              onChange={(e) => setField("noise_filter_level", e.target.value)}
              className="mt-1 w-full rounded border border-zinc-300 px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-blue-500"
            >
              <option value="low">Low</option>
              <option value="medium">Medium</option>
              <option value="aggressive">Aggressive</option>
            </select>
          </div>
        </div>

        {/* Checkboxes */}
        <div className="space-y-2">
          <label className="flex items-center gap-2 text-sm text-zinc-700">
            <input
              type="checkbox"
              checked={form.show_evidence}
              onChange={(e) => setField("show_evidence", e.target.checked)}
              className="rounded border-zinc-300"
            />
            Show evidence script
          </label>
          <label className="flex items-center gap-2 text-sm text-zinc-700">
            <input
              type="checkbox"
              checked={form.preserve_original_transcript}
              onChange={(e) =>
                setField("preserve_original_transcript", e.target.checked)
              }
              className="rounded border-zinc-300"
            />
            Preserve original transcript
          </label>
        </div>

        {/* Submit */}
        <button
          type="submit"
          disabled={isRunning}
          className="w-full rounded bg-blue-600 px-4 py-2 text-sm font-semibold text-white hover:bg-blue-700 disabled:cursor-not-allowed disabled:bg-blue-300"
        >
          {isRunning ? "Processing…" : "Extract"}
        </button>
      </form>

      {/* ------------------------------------------------------------------ */}
      {/* Progress panel (submitting / polling)                               */}
      {/* ------------------------------------------------------------------ */}
      {isRunning && (
        <JobProgressPanel
          stage={jobStatus?.stage ?? null}
          progress_pct={jobStatus?.progress_pct ?? null}
          warning={jobStatus?.warning_message}
        />
      )}

      {/* ------------------------------------------------------------------ */}
      {/* Error banner                                                         */}
      {/* ------------------------------------------------------------------ */}
      {pageState === "failed" && (
        <div className="mt-6 rounded border border-red-200 bg-red-50 p-4">
          <p className="text-sm font-medium text-red-800">Error</p>
          <p className="mt-1 text-sm text-red-700">{errorMessage}</p>
          <button
            onClick={handleReset}
            className="mt-3 text-sm font-medium text-red-600 underline hover:text-red-800"
          >
            Dismiss and try again
          </button>
        </div>
      )}

      {/* ------------------------------------------------------------------ */}
      {/* Results                                                              */}
      {/* ------------------------------------------------------------------ */}
      {pageState === "completed" && result && (
        <div className="mt-8 space-y-0">
          {/* Warning from completed job (e.g. translation skipped) */}
          {jobStatus?.warning_message && (
            <p className="mb-4 rounded bg-amber-50 px-3 py-2 text-sm text-amber-800 border border-amber-200">
              ⚠ {jobStatus.warning_message}
            </p>
          )}

          {result.video && <VideoMetadataCard video={result.video} />}
          <HighlightSummaryCard highlights={result.highlights} />
          <SectionResults
            sections={result.sections}
            showEvidence={form.show_evidence}
          />
        </div>
      )}
    </div>
  );
}
