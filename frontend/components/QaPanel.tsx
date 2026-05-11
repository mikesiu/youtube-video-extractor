"use client";

import type { FC } from "react";
import { useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import type { QaHistoryEntry } from "@/lib/types";

export type { QaHistoryEntry } from "@/lib/types";

export interface QaPanelProps {
  disabled: boolean;
  loading: boolean;
  error: string | null;
  entries: QaHistoryEntry[];
  onAsk: (question: string) => Promise<void>;
  onExportEntry?: (entry: QaHistoryEntry) => void;
}

const QaPanel: FC<QaPanelProps> = ({
  disabled,
  loading,
  error,
  entries,
  onAsk,
  onExportEntry,
}) => {
  const [question, setQuestion] = useState("");

  const submit = async () => {
    const q = question.trim();
    if (!q || loading || disabled) return;
    await onAsk(q);
    setQuestion("");
  };

  return (
    <div className="mt-6 border-t border-zinc-200 pt-6 dark:border-zinc-700">
      <h3 className="text-base font-semibold text-zinc-900 dark:text-zinc-100">
        Ask about this video
      </h3>
      <p className="mt-1 text-sm text-zinc-600 dark:text-zinc-400">
        Answers use only the transcript. If it is not there, the model replies
        with the standard refusal line.
      </p>

      <div className="mt-4 flex flex-col gap-3">
        <label htmlFor="qa-question" className="sr-only">
          Your question
        </label>
        <textarea
          id="qa-question"
          rows={3}
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          disabled={disabled || loading}
          placeholder="e.g. What example did they give for …?"
          className="w-full resize-y rounded-lg border border-zinc-300 bg-white px-3 py-2 text-sm text-zinc-900 placeholder:text-zinc-400 focus:border-blue-500 focus:outline-none focus:ring-2 focus:ring-blue-500/30 disabled:opacity-60 dark:border-zinc-600 dark:bg-zinc-900 dark:text-zinc-100"
        />
        <div>
          <button
            type="button"
            onClick={() => void submit()}
            disabled={
              disabled || loading || !question.trim()
            }
            className="rounded-lg bg-violet-600 px-4 py-2 text-sm font-medium text-white shadow-sm hover:bg-violet-700 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {loading ? "Asking…" : "Ask"}
          </button>
        </div>
      </div>

      {error ? (
        <div
          className="mt-4 rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-sm text-red-800 dark:border-red-900 dark:bg-red-950/40 dark:text-red-200"
          role="alert"
        >
          {error}
        </div>
      ) : null}

      {entries.length > 0 ? (
        <ul className="mt-6 space-y-6">
          {entries.map((e) => (
            <li
              key={e.id}
              className="rounded-lg border border-zinc-200 bg-white dark:border-zinc-700 dark:bg-zinc-900"
            >
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-zinc-100 px-4 py-2 dark:border-zinc-800">
                <span className="text-xs font-medium uppercase tracking-wide text-zinc-500 dark:text-zinc-400">
                  Question
                </span>
                {onExportEntry ? (
                  <button
                    type="button"
                    onClick={() => onExportEntry(e)}
                    className="text-xs font-medium text-blue-600 hover:text-blue-800 dark:text-blue-400 dark:hover:text-blue-300"
                  >
                    Export Markdown
                  </button>
                ) : null}
              </div>
              <p className="px-4 py-3 text-sm text-zinc-800 dark:text-zinc-200">
                {e.question}
              </p>
              {e.refused ? (
                <div className="border-t border-zinc-100 px-4 py-2 dark:border-zinc-800">
                  <span className="inline-flex rounded-full bg-zinc-200 px-2 py-0.5 text-xs font-semibold text-zinc-800 dark:bg-zinc-700 dark:text-zinc-100">
                    Refusal
                  </span>
                </div>
              ) : null}
              <div className="prose prose-zinc dark:prose-invert max-w-none border-t border-zinc-100 px-4 py-4 prose-pre:bg-zinc-100 dark:border-zinc-800 dark:prose-pre:bg-zinc-800">
                <ReactMarkdown remarkPlugins={[remarkGfm]}>
                  {e.answer}
                </ReactMarkdown>
              </div>
              {e.retrievalUsed ? (
                <p className="border-t border-zinc-100 px-4 py-3 text-xs italic text-zinc-500 dark:border-zinc-800 dark:text-zinc-400">
                  <span className="mr-2 inline-flex rounded-full bg-sky-100 px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wide text-sky-900 not-italic dark:bg-sky-950/80 dark:text-sky-100">
                    Snippets
                  </span>
                  This video is very long. The answer was generated using the
                  most relevant snippets.
                </p>
              ) : null}
            </li>
          ))}
        </ul>
      ) : null}
    </div>
  );
};

export default QaPanel;
