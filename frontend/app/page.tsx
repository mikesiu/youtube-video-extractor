"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import JobProgressPanel from "@/components/JobProgressPanel";
import ScriptViewer from "@/components/ScriptViewer";
import VideoMetadataCard from "@/components/VideoMetadataCard";
import {
  fetchTranscript,
  startTranscriptionPoll,
  submitTranscription,
} from "@/lib/api";
import type { TranscriptionJobStatus, TranscriptResponse } from "@/lib/types";

type Phase = "idle" | "submitting" | "polling" | "ready" | "error";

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

  const reset = useCallback(() => {
    cancelPollRef.current?.();
    cancelPollRef.current = null;
    setPhase("idle");
    setJobId(null);
    setPollStatus(null);
    setTranscript(null);
    setErrorMessage(null);
  }, []);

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
      setPhase("submitting");

      try {
        const res = await submitTranscription({ youtube_url: trimmed });
        setJobId(res.transcript_job_id);
        setPhase("polling");
      } catch (err) {
        setPhase("error");
        setErrorMessage(
          err instanceof Error ? err.message : "Could not start transcription"
        );
      }
    },
    [url]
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
  }, [phase, jobId]);

  const busy = phase === "submitting" || phase === "polling";

  return (
    <main className="mx-auto max-w-3xl px-4 py-10">
      <h1 className="text-2xl font-semibold tracking-tight text-zinc-900 dark:text-zinc-100">
        YouTube transcript
      </h1>
      <p className="mt-2 text-sm text-zinc-600 dark:text-zinc-400">
        Paste a YouTube URL. We fetch captions when available, otherwise run
        WhisperX on the audio (see backend setup).
      </p>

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
