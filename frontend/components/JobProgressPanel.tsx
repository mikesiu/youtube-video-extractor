import type { FC } from "react";

interface Props {
  stage: string | null;
  progress_pct: number | null;
  warning?: string | null;
}

/** Human-readable labels for pipeline stage names (M1 transcription). */
const STAGE_LABELS: Record<string, string> = {
  validating: "Validating request",
  fetching_metadata: "Fetching video metadata",
  fetching_transcript: "Fetching transcript",
  transcribing: "Transcribing audio",
  normalizing: "Normalizing transcript",
  persisting_transcript: "Saving transcript",
  ready: "Complete",
};

function stageLabel(stage: string | null): string {
  if (!stage) return "Starting…";
  return STAGE_LABELS[stage] ?? stage.replace(/_/g, " ");
}

const JobProgressPanel: FC<Props> = ({ stage, progress_pct, warning }) => {
  const pct = progress_pct ?? 0;

  return (
    <div className="mt-6 rounded border border-zinc-200 bg-zinc-50 p-4 dark:border-zinc-700 dark:bg-zinc-900/50">
      <div className="mb-2 flex items-center justify-between text-sm">
        <span className="font-medium text-zinc-700 dark:text-zinc-300">
          {stageLabel(stage)}
        </span>
        <span className="tabular-nums text-zinc-500 dark:text-zinc-400">
          {pct}%
        </span>
      </div>

      <div className="h-2 w-full overflow-hidden rounded-full bg-zinc-200 dark:bg-zinc-700">
        <div
          className="h-2 rounded-full bg-blue-500 transition-all duration-300"
          style={{ width: `${pct}%` }}
        />
      </div>

      {warning ? (
        <p className="mt-3 rounded border border-amber-200 bg-amber-50 px-3 py-2 text-sm text-amber-800 dark:border-amber-900 dark:bg-amber-950/40 dark:text-amber-200">
          {warning}
        </p>
      ) : null}
    </div>
  );
};

export default JobProgressPanel;
