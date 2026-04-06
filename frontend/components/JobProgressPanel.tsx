import type { FC } from "react";

interface Props {
  stage: string | null;
  progress_pct: number | null;
  warning?: string | null;
}

/** Human-readable labels for pipeline stage names. */
const STAGE_LABELS: Record<string, string> = {
  validating: "Validating request",
  parsing_video_id: "Parsing video ID",
  fetching_metadata: "Fetching video metadata",
  fetching_transcript: "Fetching transcript",
  normalizing: "Normalizing transcript",
  merging: "Merging segments",
  chunking: "Chunking transcript",
  persisting_transcript: "Saving transcript",
  analyzing_prompt: "Analyzing prompt",
  retrieving_chunks: "Retrieving relevant chunks",
  classifying_chunks: "Classifying chunks",
  generating_result: "Generating result",
  persisting_result: "Saving result",
};

function stageLabel(stage: string | null): string {
  if (!stage) return "Starting…";
  return STAGE_LABELS[stage] ?? stage.replace(/_/g, " ");
}

const JobProgressPanel: FC<Props> = ({ stage, progress_pct, warning }) => {
  const pct = progress_pct ?? 0;

  return (
    <div className="mt-6 rounded border border-zinc-200 bg-zinc-50 p-4">
      <div className="mb-2 flex items-center justify-between text-sm">
        <span className="font-medium text-zinc-700">{stageLabel(stage)}</span>
        <span className="tabular-nums text-zinc-500">{pct}%</span>
      </div>

      {/* Progress bar */}
      <div className="h-2 w-full overflow-hidden rounded-full bg-zinc-200">
        <div
          className="h-2 rounded-full bg-blue-500 transition-all duration-300"
          style={{ width: `${pct}%` }}
        />
      </div>

      {/* Non-fatal warning (e.g. translation skipped) */}
      {warning && (
        <p className="mt-3 rounded bg-amber-50 px-3 py-2 text-sm text-amber-800 border border-amber-200">
          ⚠ {warning}
        </p>
      )}
    </div>
  );
};

export default JobProgressPanel;
