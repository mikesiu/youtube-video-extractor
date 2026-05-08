"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import AsrEnginePicker, {
  type AsrEngineId,
} from "@/components/AsrEnginePicker";
import JobProgressPanel from "@/components/JobProgressPanel";
import ModelPicker from "@/components/ModelPicker";
import ScriptViewer from "@/components/ScriptViewer";
import QaPanel from "@/components/QaPanel";
import type { QaHistoryEntry } from "@/components/QaPanel";
import SummaryPanel from "@/components/SummaryPanel";
import VideoMetadataCard from "@/components/VideoMetadataCard";
import {
  fetchModels,
  fetchTranscript,
  requestQa,
  requestSummary,
  startTranscriptionPoll,
  submitTranscription,
} from "@/lib/api";
import type { TranscriptionJobStatus, TranscriptResponse } from "@/lib/types";

type Phase = "idle" | "submitting" | "polling" | "ready" | "error";

/** Ensures this tag appears in Local (Ollama); listed first when merged. */
const EXTRA_OLLAMA_MODEL_IDS: string[] = ["qwen2.5:1.5b"];

function mergeLlmModelList(apiModels: string[]): string[] {
  const rest = apiModels.filter((id) => !EXTRA_OLLAMA_MODEL_IDS.includes(id));
  return [...EXTRA_OLLAMA_MODEL_IDS, ...rest];
}

function pickDefaultLocalModel(models: string[]): string {
  const local = models.filter((id) => !id.startsWith("openai/"));
  const preferred = local.find((id) => id.includes("qwen"));
  return preferred ?? local[0] ?? models[0] ?? "";
}

export default function Home() {
  const [url, setUrl] = useState("");
  const [phase, setPhase] = useState<Phase>("idle");
  const [jobId, setJobId] = useState<string | null>(null);
  const [pollStatus, setPollStatus] = useState<TranscriptionJobStatus | null>(
    null
  );
  const [transcript, setTranscript] = useState<TranscriptResponse | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const cancelPollRef = useRef<(() => void) | null>(null);

  const [llmModels, setLlmModels] = useState<string[]>([]);
  const [asrEngines, setAsrEngines] = useState<string[]>([]);
  const [asrEngine, setAsrEngine] = useState<AsrEngineId>("whisperx");
  const [modelId, setModelId] = useState("");
  const [openaiKey, setOpenaiKey] = useState("");
  const [summaryMarkdown, setSummaryMarkdown] = useState<string | null>(null);
  const [summaryTruncated, setSummaryTruncated] = useState(false);
  const [summaryLoading, setSummaryLoading] = useState(false);
  const [summarizeError, setSummarizeError] = useState<string | null>(null);
  const [qaEntries, setQaEntries] = useState<QaHistoryEntry[]>([]);
  const [qaLoading, setQaLoading] = useState(false);
  const [qaError, setQaError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    void fetchModels()
      .then((m) => {
        if (cancelled) return;
        const llm = mergeLlmModelList(m.llm);
        setLlmModels(llm);
        setAsrEngines(m.asr);
        setModelId((prev) =>
          prev && llm.includes(prev) ? prev : pickDefaultLocalModel(llm)
        );
        setAsrEngine((prev) =>
          m.asr.includes(prev) ? prev : "whisperx"
        );
      })
      .catch(() => {
        if (cancelled) return;
        setLlmModels([]);
        setAsrEngines([]);
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const clearAnalysis = useCallback(() => {
    setSummaryMarkdown(null);
    setSummaryTruncated(false);
    setSummarizeError(null);
    setOpenaiKey("");
    setSummaryLoading(false);
    setQaEntries([]);
    setQaError(null);
    setQaLoading(false);
  }, []);

  const reset = useCallback(() => {
    cancelPollRef.current?.();
    cancelPollRef.current = null;
    setPhase("idle");
    setJobId(null);
    setPollStatus(null);
    setTranscript(null);
    setErrorMessage(null);
    clearAnalysis();
    setModelId((prev) =>
      prev && llmModels.includes(prev)
        ? prev
        : pickDefaultLocalModel(llmModels)
    );
  }, [clearAnalysis, llmModels]);

  const onSubmit = useCallback(
    async (e: React.FormEvent) => {
      e.preventDefault();
      const trimmed = url.trim();
      if (!trimmed) return;

      cancelPollRef.current?.();
      cancelPollRef.current = null;
      setErrorMessage(null);
      setTranscript(null);
      setPollStatus(null);
      clearAnalysis();
      setPhase("submitting");

      try {
        const res = await submitTranscription({
          youtube_url: trimmed,
          asr_engine: asrEngine,
        });
        setJobId(res.transcript_job_id);
        setPhase("polling");
      } catch (err) {
        setPhase("error");
        setErrorMessage(
          err instanceof Error ? err.message : "Could not start transcription"
        );
      }
    },
    [url, clearAnalysis, asrEngine]
  );

  useEffect(() => {
    if (phase !== "polling" || !jobId) return;

    const { cancel } = startTranscriptionPoll({
      jobId,
      onStatus: setPollStatus,
      onReady: () => {
        void (async () => {
          try {
            const tr = await fetchTranscript(jobId);
            setTranscript(tr);
            setPhase("ready");
            clearAnalysis();
          } catch (err) {
            setPhase("error");
            setErrorMessage(
              err instanceof Error
                ? err.message
                : "Could not load transcript"
            );
          }
        })();
      },
      onFailed: (message) => {
        setPhase("error");
        setErrorMessage(message);
      },
      onPollError: (err) => {
        setPhase("error");
        setErrorMessage(err.message);
      },
    });

    cancelPollRef.current = cancel;
    return () => {
      cancel();
      cancelPollRef.current = null;
    };
  }, [phase, jobId, clearAnalysis]);

  const onSummarize = useCallback(async () => {
    if (!transcript || !modelId) return;
    setSummarizeError(null);
    setSummaryLoading(true);
    try {
      const res = await requestSummary({
        transcriptId: transcript.transcript_id,
        modelId,
        openaiApiKey: modelId.startsWith("openai/") ? openaiKey : null,
      });
      setSummaryMarkdown(res.content);
      setSummaryTruncated(res.is_truncated);
    } catch (err) {
      setSummarizeError(
        err instanceof Error ? err.message : "Summarization failed"
      );
    } finally {
      setSummaryLoading(false);
    }
  }, [transcript, modelId, openaiKey]);

  const onQaAsk = useCallback(
    async (question: string) => {
      if (!transcript || !modelId) return;
      setQaError(null);
      setQaLoading(true);
      try {
        const res = await requestQa({
          transcriptId: transcript.transcript_id,
          question,
          modelId,
          openaiApiKey: modelId.startsWith("openai/") ? openaiKey : null,
        });
        setQaEntries((prev) => [
          {
            question,
            answer: res.answer,
            refused: res.refused,
            retrievalUsed: res.retrieval_used,
          },
          ...prev,
        ]);
      } catch (err) {
        setQaError(
          err instanceof Error ? err.message : "Could not get an answer"
        );
      } finally {
        setQaLoading(false);
      }
    },
    [transcript, modelId, openaiKey]
  );

  const busy = phase === "submitting" || phase === "polling";
  const needsOpenAiKey = modelId.startsWith("openai/");
  const canSummarize =
    Boolean(transcript && modelId && (!needsOpenAiKey || openaiKey.trim()));
  const analysisBusy = summaryLoading || qaLoading;

  return (
    <main className="mx-auto max-w-3xl px-4 py-10">
      <h1 className="text-2xl font-semibold tracking-tight text-zinc-900 dark:text-zinc-100">
        YouTube transcript
      </h1>
      <p className="mt-2 text-sm text-zinc-600 dark:text-zinc-400">
        Paste a YouTube URL. We use YouTube captions when available; otherwise
        we download audio and transcribe with the ASR engine you choose below.
      </p>

      {asrEngines.length > 0 ? (
        <div className="mt-4">
          <AsrEnginePicker
            engines={asrEngines}
            value={asrEngine}
            onChange={setAsrEngine}
            disabled={busy}
          />
        </div>
      ) : null}

      <form onSubmit={onSubmit} className="mt-6 flex flex-col gap-3 sm:flex-row">
        <input
          type="url"
          name="youtube_url"
          autoComplete="off"
          placeholder="https://www.youtube.com/watch?v=…"
          value={url}
          onChange={(e) => setUrl(e.target.value)}
          disabled={busy}
          className="min-w-0 flex-1 rounded-lg border border-zinc-300 bg-white px-3 py-2 text-sm text-zinc-900 shadow-sm placeholder:text-zinc-400 focus:border-blue-500 focus:outline-none focus:ring-2 focus:ring-blue-500/30 disabled:opacity-60 dark:border-zinc-600 dark:bg-zinc-900 dark:text-zinc-100"
        />
        <button
          type="submit"
          disabled={busy || !url.trim()}
          className="rounded-lg bg-blue-600 px-4 py-2 text-sm font-medium text-white shadow-sm hover:bg-blue-700 disabled:cursor-not-allowed disabled:opacity-50"
        >
          {phase === "submitting"
            ? "Starting…"
            : phase === "polling"
              ? "Working…"
              : "Transcribe"}
        </button>
      </form>

      {phase === "error" && errorMessage ? (
        <div
          className="mt-6 rounded-lg border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-800 dark:border-red-900 dark:bg-red-950/40 dark:text-red-200"
          role="alert"
        >
          {errorMessage}
        </div>
      ) : null}

      {phase === "polling" && pollStatus ? (
        <JobProgressPanel
          stage={pollStatus.stage}
          progress_pct={pollStatus.progress_pct}
          warning={pollStatus.warning}
        />
      ) : null}

      {phase === "ready" && transcript ? (
        <div className="mt-8 space-y-6">
          <VideoMetadataCard
            video={{
              video_id: transcript.video.video_id,
              title: transcript.video.title,
              channel: transcript.video.channel,
              duration_seconds: transcript.video.duration_seconds,
              thumbnail_url: transcript.video.thumbnail_url,
            }}
          />
          <ScriptViewer
            segments={transcript.segments}
            videoTitle={transcript.video.title ?? undefined}
            videoChannel={transcript.video.channel ?? undefined}
            source={transcript.source}
          />

          <section
            className="rounded-xl border border-zinc-200 bg-zinc-50/80 p-5 dark:border-zinc-700 dark:bg-zinc-900/40"
            aria-labelledby="analysis-heading"
          >
            <h2
              id="analysis-heading"
              className="text-lg font-semibold text-zinc-900 dark:text-zinc-100"
            >
              Analysis
            </h2>
            <p className="mt-1 text-sm text-zinc-600 dark:text-zinc-400">
              Summarize this transcript with a local Ollama model (default) or
              your own OpenAI API key. The key stays in the browser until you
              send this request — it is not stored on the server.
            </p>

            {llmModels.length > 0 ? (
              <div className="mt-4">
                <ModelPicker
                  models={llmModels}
                  value={modelId}
                  onChange={setModelId}
                  disabled={analysisBusy}
                />
              </div>
            ) : (
              <p className="mt-4 text-sm text-amber-800 dark:text-amber-200">
                Could not load models. Is the backend running?
              </p>
            )}

            {needsOpenAiKey ? (
              <div className="mt-4">
                <label
                  htmlFor="openai-key"
                  className="block text-sm font-medium text-zinc-800 dark:text-zinc-200"
                >
                  OpenAI API key
                </label>
                <input
                  id="openai-key"
                  type="password"
                  name="openai_api_key"
                  autoComplete="off"
                  value={openaiKey}
                  onChange={(e) => setOpenaiKey(e.target.value)}
                  disabled={analysisBusy}
                  placeholder="sk-…"
                  className="mt-1 w-full max-w-md rounded-lg border border-zinc-300 bg-white px-3 py-2 font-mono text-sm text-zinc-900 dark:border-zinc-600 dark:bg-zinc-900 dark:text-zinc-100"
                />
              </div>
            ) : null}

            <div className="mt-4 flex flex-wrap items-center gap-3">
              <button
                type="button"
                onClick={() => void onSummarize()}
                disabled={!canSummarize || analysisBusy || !llmModels.length}
                className="rounded-lg bg-emerald-600 px-4 py-2 text-sm font-medium text-white shadow-sm hover:bg-emerald-700 disabled:cursor-not-allowed disabled:opacity-50"
              >
                {summaryLoading ? "Summarizing…" : "Summarize video"}
              </button>
              {summaryMarkdown && !summaryLoading ? (
                <span className="text-xs text-zinc-500">
                  Tip: same model + transcript hits the server cache for instant
                  repeat.
                </span>
              ) : null}
            </div>

            {summarizeError ? (
              <div
                className="mt-4 rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-sm text-red-800 dark:border-red-900 dark:bg-red-950/40 dark:text-red-200"
                role="alert"
              >
                {summarizeError}
              </div>
            ) : null}

            {summaryMarkdown ? (
              <SummaryPanel
                content={summaryMarkdown}
                isTruncated={summaryTruncated}
              />
            ) : null}

            <QaPanel
              disabled={
                !canSummarize || !llmModels.length || summaryLoading
              }
              loading={qaLoading}
              error={qaError}
              entries={qaEntries}
              onAsk={onQaAsk}
            />
          </section>

          <button
            type="button"
            onClick={reset}
            className="text-sm font-medium text-blue-600 hover:text-blue-800 dark:text-blue-400 dark:hover:text-blue-300"
          >
            Transcribe another video
          </button>
        </div>
      ) : null}
    </main>
  );
}
