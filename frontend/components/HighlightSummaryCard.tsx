import type { FC } from "react";
import type { HighlightItem } from "@/lib/types";

interface Props {
  highlights: HighlightItem[];
}

const HighlightSummaryCard: FC<Props> = ({ highlights }) => {
  if (highlights.length === 0) {
    return (
      <div className="mt-4 rounded border border-zinc-200 bg-white p-4 text-sm text-zinc-500">
        No highlights found.
      </div>
    );
  }

  return (
    <div className="mt-4 rounded border border-zinc-200 bg-white p-4">
      <h3 className="mb-3 font-semibold text-zinc-900">Highlights</h3>
      <ul className="space-y-3">
        {highlights.map((h, i) => (
          <li key={i} className="flex gap-3">
            <span className="shrink-0 font-mono text-sm text-zinc-400">
              {h.timestamp}
            </span>
            <div>
              <p className="font-medium text-zinc-800">{h.title}</p>
              <p className="mt-0.5 text-sm text-zinc-600">{h.summary}</p>
            </div>
          </li>
        ))}
      </ul>
    </div>
  );
};

export default HighlightSummaryCard;
