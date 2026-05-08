"use client";

import type { FC } from "react";
import { useCallback, useMemo, useState } from "react";
import type { TranscriptSegment, TranscriptSource } from "@/lib/types";

export interface ScriptViewerProps {
  segments: TranscriptSegment[];
  videoTitle?: string;
  videoChannel?: string;
  source: TranscriptSource;
}

function formatTotalDuration(seconds: number): string {
  const s = Math.max(0, Math.round(seconds));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const r = s % 60;
  if (h > 0) {
    return `${h}:${String(m).padStart(2, "0")}:${String(r).padStart(2, "0")}`;
  }
  return `${m}:${String(r).padStart(2, "0")}`;
}

function sourceHeadline(source: TranscriptSource): string {
  if (source === "youtube_captions") return "YouTube captions";
  if (source === "sensevoice") return "SenseVoice";
  return "WhisperX";
}

function sourceDescription(source: TranscriptSource): string {
  if (source === "youtube_captions") {
    return "Subtitles from the video — no separate speech-to-text step.";
  }
  if (source === "sensevoice") {
    return "Transcribed from downloaded audio using SenseVoice (FunASR).";
  }
  return "Transcribed from downloaded audio using WhisperX.";
}

function sourceIndicatorClass(source: TranscriptSource): string {
  if (source === "youtube_captions") {
    return "border-emerald-200 bg-emerald-50 text-emerald-950 dark:border-emerald-800/80 dark:bg-emerald-950/35 dark:text-emerald-100";
  }
  if (source === "sensevoice") {
    return "border-violet-200 bg-violet-50 text-violet-950 dark:border-violet-800/80 dark:bg-violet-950/35 dark:text-violet-100";
  }
  return "border-sky-200 bg-sky-50 text-sky-950 dark:border-sky-800/80 dark:bg-sky-950/35 dark:text-sky-100";
}

const ScriptViewer: FC<ScriptViewerProps> = ({
  segments,
  videoTitle,
  videoChannel,
  source,
}) => {
  const [copied, setCopied] = useState<string | null>(null);

  const totalEnd = useMemo(() => {
    if (!segments.length) return 0;
    return Math.max(...segments.map((s) => s.end));
  }, [segments]);

  const onCopyTimestamp = useCallback(async (ts: string) => {
    const payload = `[${ts}]`;
    try {
      await navigator.clipboard.writeText(payload);
      setCopied(ts);
      window.setTimeout(() => setCopied(null), 1600);
    } catch {
      setCopied(null);
    }
  }, []);

  const title = videoTitle?.trim() || "Transcript";

  return (
    <div className="mt-6 overflow-hidden rounded-lg border border-zinc-200 bg-white dark:border-zinc-700 dark:bg-zinc-900">
      <header className="sticky top-0 z-10 border-b border-zinc-200 bg-white/95 px-4 py-3 backdrop-blur dark:border-zinc-700 dark:bg-zinc-900/95">
        <div className="flex flex-wrap items-baseline gap-x-2 gap-y-1">
          <h2 className="text-base font-semibold text-zinc-900 dark:text-zinc-100">
            {title}
          </h2>
          <span className="text-zinc-400 dark:text-zinc-500">·</span>
          <span className="text-sm text-zinc-600 dark:text-zinc-400">
            {segments.length} segments
          </span>
          <span className="text-zinc-400 dark:text-zinc-500">·</span>
          <span className="text-sm tabular-nums text-zinc-600 dark:text-zinc-400">
            {formatTotalDuration(totalEnd)} total
          </span>
        </div>

        <div
          className={`mt-3 rounded-lg border px-3 py-2.5 ${sourceIndicatorClass(source)}`}
          role="status"
          aria-label={`Transcript source: ${sourceHeadline(source)}`}
        >
          <p className="text-xs font-semibold uppercase tracking-wide opacity-80">
            Transcript source
          </p>
          <p className="mt-0.5 text-sm font-semibold leading-snug">
            {source === "youtube_captions"
              ? "YouTube captions"
              : `Speech-to-text · ${sourceHeadline(source)}`}
          </p>
          <p className="mt-1 text-xs leading-relaxed opacity-90">
            {sourceDescription(source)}
          </p>
        </div>

        {videoChannel ? (
          <p className="mt-2 text-sm text-zinc-500 dark:text-zinc-400">
            {videoChannel}
          </p>
        ) : null}
      </header>

      <ul className="max-h-[min(70vh,48rem)] divide-y divide-zinc-100 overflow-y-auto dark:divide-zinc-800">
        {segments.map((seg, i) => (
          <li
            key={`${seg.start}-${seg.end}-${i}`}
            className="flex gap-3 px-4 py-2.5 text-sm leading-relaxed hover:bg-zinc-50 dark:hover:bg-zinc-800/50"
          >
            <button
              type="button"
              onClick={() => onCopyTimestamp(seg.timestamp)}
              className="shrink-0 select-none font-mono text-xs text-blue-600 underline decoration-blue-300 underline-offset-2 hover:text-blue-800 dark:text-blue-400 dark:hover:text-blue-300"
              title="Copy timestamp"
            >
              [{seg.timestamp}]
            </button>
            <span className="min-w-0 text-zinc-800 dark:text-zinc-200">
              {seg.text}
            </span>
          </li>
        ))}
      </ul>

      {copied ? (
        <p
          className="border-t border-zinc-100 px-4 py-2 text-xs text-emerald-700 dark:border-zinc-800 dark:text-emerald-400"
          role="status"
        >
          Copied {copied} to clipboard
        </p>
      ) : null}
    </div>
  );
};

export default ScriptViewer;
