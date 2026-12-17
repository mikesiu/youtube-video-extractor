"use client";

import type { FC } from "react";

export interface MarkdownExportBarProps {
  onExportTranscript: () => void;
  onExportSummary: () => void;
  onExportKnowledge: () => void;
  onExportQaAll: () => void;
  canExportSummary: boolean;
  canExportKnowledge: boolean;
  canExportQaAll: boolean;
}

const MarkdownExportBar: FC<MarkdownExportBarProps> = ({
  onExportTranscript,
  onExportSummary,
  onExportKnowledge,
  onExportQaAll,
  canExportSummary,
  canExportKnowledge,
  canExportQaAll,
}) => {
  return (
    <section
      className="rounded-xl border border-zinc-200 bg-white p-4 dark:border-zinc-700 dark:bg-zinc-900"
      aria-labelledby="export-md-heading"
    >
      <h2
        id="export-md-heading"
        className="text-sm font-semibold text-zinc-900 dark:text-zinc-100"
      >
        Export Markdown
      </h2>
      <p className="mt-1 text-xs text-zinc-600 dark:text-zinc-400">
        Download .md files for use in other tools or LLM chats.
      </p>
      <div className="mt-3 flex flex-wrap gap-2">
        <button
          type="button"
          onClick={onExportTranscript}
          className="rounded-lg border border-zinc-300 bg-zinc-50 px-3 py-1.5 text-sm font-medium text-zinc-800 hover:bg-zinc-100 dark:border-zinc-600 dark:bg-zinc-800 dark:text-zinc-100 dark:hover:bg-zinc-700"
        >
          Transcript
        </button>
        <button
          type="button"
          onClick={onExportSummary}
          disabled={!canExportSummary}
          className="rounded-lg border border-zinc-300 bg-zinc-50 px-3 py-1.5 text-sm font-medium text-zinc-800 hover:bg-zinc-100 disabled:cursor-not-allowed disabled:opacity-50 dark:border-zinc-600 dark:bg-zinc-800 dark:text-zinc-100 dark:hover:bg-zinc-700"
        >
          Summary
        </button>
        <button
          type="button"
          onClick={onExportKnowledge}
          disabled={!canExportKnowledge}
          className="rounded-lg border border-zinc-300 bg-zinc-50 px-3 py-1.5 text-sm font-medium text-zinc-800 hover:bg-zinc-100 disabled:cursor-not-allowed disabled:opacity-50 dark:border-zinc-600 dark:bg-zinc-800 dark:text-zinc-100 dark:hover:bg-zinc-700"
        >
          Knowledge
        </button>
        <button
          type="button"
          onClick={onExportQaAll}
          disabled={!canExportQaAll}
          className="rounded-lg border border-zinc-300 bg-zinc-50 px-3 py-1.5 text-sm font-medium text-zinc-800 hover:bg-zinc-100 disabled:cursor-not-allowed disabled:opacity-50 dark:border-zinc-600 dark:bg-zinc-800 dark:text-zinc-100 dark:hover:bg-zinc-700"
        >
          All Q&amp;A
        </button>
      </div>
    </section>
  );
};

export default MarkdownExportBar;
