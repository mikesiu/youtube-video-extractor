"use client";

import type { FC } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

export interface SummaryPanelProps {
  content: string;
  isTruncated?: boolean;
}

const SummaryPanel: FC<SummaryPanelProps> = ({ content, isTruncated }) => {
  return (
    <div className="mt-4 rounded-lg border border-zinc-200 bg-white dark:border-zinc-700 dark:bg-zinc-900">
      {isTruncated ? (
        <div
          className="border-b border-amber-200 bg-amber-50 px-4 py-3 text-sm text-amber-950 dark:border-amber-900/60 dark:bg-amber-950/50 dark:text-amber-100"
          role="status"
        >
          <span className="mr-2 inline-flex rounded-full bg-amber-200 px-2 py-0.5 text-xs font-semibold text-amber-900 dark:bg-amber-800 dark:text-amber-100">
            Truncated input
          </span>
          Transcript exceeded model context limits. This summary is based on a
          truncated version of the video.
        </div>
      ) : null}
      <div className="prose prose-zinc dark:prose-invert max-w-none px-4 py-4 prose-headings:scroll-mt-20 prose-pre:bg-zinc-100 dark:prose-pre:bg-zinc-800">
        <ReactMarkdown remarkPlugins={[remarkGfm]}>{content}</ReactMarkdown>
      </div>
    </div>
  );
};

export default SummaryPanel;
