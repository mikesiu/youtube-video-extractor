"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import AsrEnginePicker, {
  type AsrEngineId,
} from "@/components/AsrEnginePicker";
import JobProgressPanel from "@/components/JobProgressPanel";
import CredentialsSettingsDialog from "@/components/CredentialsSettingsDialog";
import ModelPicker from "@/components/ModelPicker";
import MarkdownExportBar from "@/components/MarkdownExportBar";
import ScriptViewer from "@/components/ScriptViewer";
import QaPanel from "@/components/QaPanel";
import SummaryLanguagePicker from "@/components/SummaryLanguagePicker";
import SummaryPanel from "@/components/SummaryPanel";
import VideoMetadataCard from "@/components/VideoMetadataCard";
import {
  fetchModels,
  fetchTranscript,
  requestKnowledge,
  requestQa,
  requestSummary,
  startTranscriptionPoll,
  submitTranscription,
  submitTranscriptionUpload,
} from "@/lib/api";
import { loadCredentialsVault } from "@/lib/credentialsStore";
import {
  buildKnowledgeMarkdown,
  buildQaMarkdownAll,
  buildQaMarkdownSingle,
  buildSummaryMarkdown,
  buildTranscriptMarkdown,
  downloadMarkdownFile,
  transcriptExportBasename,
} from "@/lib/exportMarkdown";
import type {
  LlmModelInfo,
  QaHistoryEntry,
  SummaryLanguage,
  TranscriptionJobStatus,
  TranscriptResponse,
} from "@/lib/types";

type Phase = "idle" | "submitting" | "polling" | "ready" | "error";

function pickDefaultLocalModel(models: LlmModelInfo[]): string {
  const local = models.filter((m) => !m.id.startsWith("openai/"));
  const preferred =
    local.find((m) => m.id === "qwen3-14b") ??
    local.find((m) => m.id.includes("qwen"));
  return preferred?.id ?? local[0]?.id ?? models[0]?.id ?? "";
}

export default function Home() {
  const [url, setUrl] = useState("");
  const [mp4File, setMp4File] = useState<File | null>(null);
  const [phase, setPhase] = useState<Phase>("idle");
  const [jobId, setJobId] = useState<string | null>(null);
  const [pollStatus, setPollStatus] = useState<TranscriptionJobStatus | null>(
    null
  );
  const [transcript, setTranscript] = useState<TranscriptResponse | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const cancelPollRef = useRef<(() => void) | null>(null);

  const [llmModels, setLlmModels] = useState<LlmModelInfo[]>([]);
  const [asrEngines, setAsrEngines] = useState<string[]>([]);
  const [asrEngine, setAsrEngine] = useState<AsrEngineId>("whisperx");
  const [modelId, setModelId] = useState("");
  const [credentialsTick, setCredentialsTick] = useState(0);
  const [credentialsOpen, setCredentialsOpen] = useState(false);
  const [openAiProfileId, setOpenAiProfileId] = useState<string | null>(null);
  const [summaryLanguage, setSummaryLanguage] =
    useState<SummaryLanguage>("en");
  const [summaryMarkdown, setSummaryMarkdown] = useState<string | null>(null);
  const [summaryModelId, setSummaryModelId] = useState<string | null>(null);
  const [summaryTruncated, setSummaryTruncated] = useState(false);
  const [summaryLoading, setSummaryLoading] = useState(false);
  const [summarizeError, setSummarizeError] = useState<string | null>(null);
  const [knowledgeMarkdown, setKnowledgeMarkdown] = useState<string | null>(
    null
  );
  const [knowledgeModelId, setKnowledgeModelId] = useState<string | null>(null);
  const [knowledgeTruncated, setKnowledgeTruncated] = useState(false);
  const [knowledgeLoading, setKnowledgeLoading] = useState(false);
  const [knowledgeError, setKnowledgeError] = useState<string | null>(null);
  const [qaEntries, setQaEntries] = useState<QaHistoryEntry[]>([]);
  const [qaLoading, setQaLoading] = useState(false);
  const [qaError, setQaError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    void fetchModels()
      .then((m) => {
        if (cancelled) return;
        setLlmModels(m.llm_models);
        setAsrEngines(m.asr);
        setModelId((prev) =>
          prev && m.llm.includes(prev) ? prev : pickDefaultLocalModel(m.llm_models)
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
    setSummaryModelId(null);
    setSummaryTruncated(false);
    setSummarizeError(null);
    setSummaryLoading(false);
    setKnowledgeMarkdown(null);
    setKnowledgeModelId(null);
    setKnowledgeTruncated(false);
    setKnowledgeError(null);
    setKnowledgeLoading(false);
    setQaEntries([]);
    setQaError(null);
    setQaLoading(false);
  }, []);

  useEffect(() => {
    if (!modelId.startsWith("openai/")) return;
    const v = loadCredentialsVault();
    setOpenAiProfileId((prev) => {
      if (prev && v.profiles.some((p) => p.id === prev)) return prev;
      const d = v.defaultOpenAiProfileId;
      if (d && v.profiles.some((p) => p.id === d)) return d;
      return v.profiles.find((p) => p.apiKey.trim())?.id ?? null;
    });
  }, [modelId, credentialsTick]);

  const { openAiCredential, credentialVault } = useMemo(() => {
    void credentialsTick;
    const v = loadCredentialsVault();
    if (!modelId.startsWith("openai/")) {
      return {
        openAiCredential: {
          key: null as string | null,
          base: null as string | null,
        },
        credentialVault: v,
      };
    }
    const pid = openAiProfileId ?? v.defaultOpenAiProfileId;
    const p =
      v.profiles.find((x) => x.id === pid) ??
      v.profiles.find((x) => x.apiKey.trim());
    const key = p?.apiKey?.trim() || null;
    const base = p?.baseUrl?.trim() || null;
    return {
      openAiCredential: { key, base },
      credentialVault: v,
    };
  }, [modelId, openAiProfileId, credentialsTick]);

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
      prev && llmModels.some((m) => m.id === prev)
        ? prev
        : pickDefaultLocalModel(llmModels)
    );
    setMp4File(null);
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
      setMp4File(null);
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

  const onSubmitMp4 = useCallback(async () => {
    if (!mp4File) return;

    cancelPollRef.current?.();
    cancelPollRef.current = null;
    setErrorMessage(null);
    setTranscript(null);
    setPollStatus(null);
    clearAnalysis();
    setUrl("");
    setPhase("submitting");

    try {
      const res = await submitTranscriptionUpload(mp4File, asrEngine);
      setJobId(res.transcript_job_id);
      setPhase("polling");
    } catch (err) {
      setPhase("error");
      setErrorMessage(
        err instanceof Error ? err.message : "Could not start transcription"
      );
    }
  }, [clearAnalysis, asrEngine, mp4File]);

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
        language: summaryLanguage,
        openaiApiKey: modelId.startsWith("openai/") ? openAiCredential.key : null,
        openaiApiBase:
          modelId.startsWith("openai/") && openAiCredential.base
            ? openAiCredential.base
            : null,
      });
      setSummaryMarkdown(res.content);
      setSummaryModelId(res.model_id);
      setSummaryTruncated(res.is_truncated);
    } catch (err) {
      setSummarizeError(
        err instanceof Error ? err.message : "Summarization failed"
      );
    } finally {
      setSummaryLoading(false);
    }
  }, [
    transcript,
    modelId,
    summaryLanguage,
    openAiCredential.key,
    openAiCredential.base,
  ]);

  const onGenerateKnowledge = useCallback(async () => {
    if (!transcript || !modelId) return;
    setKnowledgeError(null);
    setKnowledgeLoading(true);
    try {
      const res = await requestKnowledge({
        transcriptId: transcript.transcript_id,
        modelId,
        language: summaryLanguage,
        openaiApiKey: modelId.startsWith("openai/") ? openAiCredential.key : null,
        openaiApiBase:
          modelId.startsWith("openai/") && openAiCredential.base
            ? openAiCredential.base
            : null,
      });
      setKnowledgeMarkdown(res.content);
      setKnowledgeModelId(res.model_id);
      setKnowledgeTruncated(res.is_truncated);
    } catch (err) {
      setKnowledgeError(
        err instanceof Error ? err.message : "Knowledge generation failed"
      );
    } finally {
      setKnowledgeLoading(false);
    }
  }, [
    transcript,
    modelId,
    summaryLanguage,
    openAiCredential.key,
    openAiCredential.base,
  ]);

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
          openaiApiKey: modelId.startsWith("openai/") ? openAiCredential.key : null,
          openaiApiBase:
            modelId.startsWith("openai/") && openAiCredential.base
              ? openAiCredential.base
              : null,
        });
        setQaEntries((prev) => [
          {
            id: crypto.randomUUID(),
            question,
            answer: res.answer,
            refused: res.refused,
            retrievalUsed: res.retrieval_used,
            model_id: res.model_id,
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
    [transcript, modelId, openAiCredential.key, openAiCredential.base]
  );

  const onExportTranscript = useCallback(() => {
    if (!transcript) return;
    const md = buildTranscriptMarkdown(transcript);
      downloadMarkdownFile(
        transcriptExportBasename(transcript.video.video_id, "transcript"),
      md
    );
  }, [transcript]);

  const onExportSummary = useCallback(() => {
    if (!transcript || summaryMarkdown == null) return;
    const md = buildSummaryMarkdown({
      video: transcript.video,
      transcriptId: transcript.transcript_id,
      content: summaryMarkdown,
      isTruncated: summaryTruncated,
      modelId: summaryModelId,
    });
    downloadMarkdownFile(
      transcriptExportBasename(transcript.video.video_id, "summary"),
      md
    );
  }, [transcript, summaryMarkdown, summaryTruncated, summaryModelId]);

  const onExportKnowledge = useCallback(() => {
    if (!transcript || knowledgeMarkdown == null) return;
    const md = buildKnowledgeMarkdown({
      video: transcript.video,
      transcriptId: transcript.transcript_id,
      content: knowledgeMarkdown,
      isTruncated: knowledgeTruncated,
      modelId: knowledgeModelId,
    });
    downloadMarkdownFile(
      transcriptExportBasename(transcript.video.video_id, "knowledge"),
      md
    );
  }, [transcript, knowledgeMarkdown, knowledgeTruncated, knowledgeModelId]);

  const onExportQaAll = useCallback(() => {
    if (!transcript || qaEntries.length === 0) return;
    const md = buildQaMarkdownAll({
      video: transcript.video,
      transcriptId: transcript.transcript_id,
      entries: qaEntries,
    });
    downloadMarkdownFile(
      transcriptExportBasename(transcript.video.video_id, "qa-all"),
      md
    );
  }, [transcript, qaEntries]);

  const onExportQaEntry = useCallback(
    (entry: QaHistoryEntry) => {
      if (!transcript) return;
      const md = buildQaMarkdownSingle({
        video: transcript.video,
        transcriptId: transcript.transcript_id,
        entry,
      });
      const short = entry.id.replace(/-/g, "").slice(0, 8);
      downloadMarkdownFile(
        transcriptExportBasename(transcript.video.video_id, `qa-${short}`),
        md
      );
    },
    [transcript]
  );

  const busy = phase === "submitting" || phase === "polling";
  const needsOpenAiKey = modelId.startsWith("openai/");
  const canSummarize =
    Boolean(
      transcript &&
        modelId &&
        (!needsOpenAiKey || Boolean(openAiCredential.key?.trim()))
    );
  const analysisBusy = summaryLoading || knowledgeLoading || qaLoading;

  return (
    <main className="mx-auto max-w-3xl px-4 py-10">
      <h1 className="text-2xl font-semibold tracking-tight text-zinc-900 dark:text-zinc-100">
        Video transcript
      </h1>
      <p className="mt-2 text-sm text-zinc-600 dark:text-zinc-400">
        Paste a YouTube URL or upload an MP4 from your machine. YouTube captions
        are used when available; otherwise we transcribe audio with the ASR
        engine you choose below. Long media is transcribed in segments so jobs
        can finish without running out of memory.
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
              : "Transcribe URL"}
        </button>
      </form>

      <div className="mt-6 flex flex-col gap-3 sm:flex-row sm:items-center">
        <label className="flex min-w-0 flex-1 flex-col gap-1 text-sm text-zinc-700 dark:text-zinc-300">
          <span className="font-medium">Or upload MP4</span>
          <input
            type="file"
            name="mp4_file"
            accept=".mp4,video/mp4"
            disabled={busy}
            onChange={(e) => setMp4File(e.target.files?.[0] ?? null)}
            className="text-sm file:mr-3 file:rounded-md file:border-0 file:bg-zinc-200 file:px-3 file:py-1.5 file:text-sm file:font-medium file:text-zinc-900 hover:file:bg-zinc-300 disabled:opacity-60 dark:file:bg-zinc-700 dark:file:text-zinc-100 dark:hover:file:bg-zinc-600"
          />
        </label>
        <button
          type="button"
          onClick={() => void onSubmitMp4()}
          disabled={busy || !mp4File}
          className="rounded-lg bg-blue-600 px-4 py-2 text-sm font-medium text-white shadow-sm hover:bg-blue-700 disabled:cursor-not-allowed disabled:opacity-50"
        >
          {phase === "submitting"
            ? "Starting…"
            : phase === "polling"
              ? "Working…"
              : "Transcribe file"}
        </button>
      </div>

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
          <MarkdownExportBar
            onExportTranscript={onExportTranscript}
            onExportSummary={onExportSummary}
            onExportKnowledge={onExportKnowledge}
            onExportQaAll={onExportQaAll}
            canExportSummary={Boolean(summaryMarkdown)}
            canExportKnowledge={Boolean(knowledgeMarkdown)}
            canExportQaAll={qaEntries.length > 0}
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
            <div className="flex flex-wrap items-start justify-between gap-3">
              <h2
                id="analysis-heading"
                className="text-lg font-semibold text-zinc-900 dark:text-zinc-100"
              >
                Analysis
              </h2>
              <button
                type="button"
                onClick={() => setCredentialsOpen(true)}
                disabled={analysisBusy}
                className="rounded-lg border border-zinc-300 bg-white px-3 py-1.5 text-sm font-medium text-zinc-800 shadow-sm hover:bg-zinc-50 disabled:opacity-60 dark:border-zinc-600 dark:bg-zinc-900 dark:text-zinc-100 dark:hover:bg-zinc-800"
              >
                API credentials…
              </button>
            </div>
            <p className="mt-1 text-sm text-zinc-600 dark:text-zinc-400">
              Summarize with a local Ollama model or an OpenAI-compatible model.
              Keys live in your browser (see API credentials); they are sent only
              when you run summarize or Q&amp;A and are not stored on the server.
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
              <div className="mt-4 space-y-2">
                <label
                  htmlFor="openai-profile"
                  className="block text-sm font-medium text-zinc-800 dark:text-zinc-200"
                >
                  Credential profile for OpenAI models
                </label>
                <select
                  id="openai-profile"
                  disabled={analysisBusy}
                  className="w-full max-w-md rounded-lg border border-zinc-300 bg-white px-3 py-2 text-sm text-zinc-900 dark:border-zinc-600 dark:bg-zinc-900 dark:text-zinc-100"
                  value={openAiProfileId ?? ""}
                  onChange={(e) =>
                    setOpenAiProfileId(e.target.value || null)
                  }
                >
                  <option value="">— select profile —</option>
                  {credentialVault.profiles.map((p) => (
                    <option key={p.id} value={p.id}>
                      {p.name} ({p.providerType})
                    </option>
                  ))}
                </select>
                {credentialVault.profiles.length === 0 ? (
                  <p className="text-sm text-amber-800 dark:text-amber-200">
                    No profiles yet. Open &quot;API credentials…&quot; to add one.
                  </p>
                ) : !openAiCredential.key ? (
                  <p className="text-sm text-amber-800 dark:text-amber-200">
                    Selected profile has no API key. Edit it in settings.
                  </p>
                ) : null}
              </div>
            ) : null}

            <div className="mt-4 flex flex-wrap items-center gap-3">
              <SummaryLanguagePicker
                value={summaryLanguage}
                onChange={setSummaryLanguage}
                disabled={analysisBusy}
              />
              <button
                type="button"
                onClick={() => void onSummarize()}
                disabled={!canSummarize || analysisBusy || !llmModels.length}
                className="rounded-lg bg-emerald-600 px-4 py-2 text-sm font-medium text-white shadow-sm hover:bg-emerald-700 disabled:cursor-not-allowed disabled:opacity-50"
              >
                {summaryLoading ? "Summarizing…" : "Summarize video"}
              </button>
              <button
                type="button"
                onClick={() => void onGenerateKnowledge()}
                disabled={!canSummarize || analysisBusy || !llmModels.length}
                className="rounded-lg bg-teal-700 px-4 py-2 text-sm font-medium text-white shadow-sm hover:bg-teal-800 disabled:cursor-not-allowed disabled:opacity-50"
              >
                {knowledgeLoading
                  ? "Generating knowledge…"
                  : "Generate knowledge MD"}
              </button>
              {(summaryMarkdown || knowledgeMarkdown) &&
              !summaryLoading &&
              !knowledgeLoading ? (
                <span className="text-xs text-zinc-500">
                  Tip: same model + transcript + language hits the server cache
                  for instant repeat.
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

            {knowledgeError ? (
              <div
                className="mt-4 rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-sm text-red-800 dark:border-red-900 dark:bg-red-950/40 dark:text-red-200"
                role="alert"
              >
                {knowledgeError}
              </div>
            ) : null}

            {summaryMarkdown ? (
              <SummaryPanel
                content={summaryMarkdown}
                isTruncated={summaryTruncated}
              />
            ) : null}

            {knowledgeMarkdown ? (
              <div className="mt-4">
                <h3 className="text-sm font-semibold text-zinc-800 dark:text-zinc-200">
                  Knowledge document
                </h3>
                <SummaryPanel
                  content={knowledgeMarkdown}
                  isTruncated={knowledgeTruncated}
                />
              </div>
            ) : null}

            <QaPanel
              disabled={
                !canSummarize ||
                !llmModels.length ||
                summaryLoading ||
                knowledgeLoading
              }
              loading={qaLoading}
              error={qaError}
              entries={qaEntries}
              onAsk={onQaAsk}
              onExportEntry={onExportQaEntry}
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

      <CredentialsSettingsDialog
        open={credentialsOpen}
        onClose={() => setCredentialsOpen(false)}
        onVaultChanged={() => setCredentialsTick((n) => n + 1)}
      />
    </main>
  );
}
