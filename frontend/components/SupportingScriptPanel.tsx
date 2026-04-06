import type { FC } from "react";
import type { SupportingSnippet } from "@/lib/types";

interface Props {
  snippets: SupportingSnippet[];
}

const SupportingScriptPanel: FC<Props> = ({ snippets }) => {
  if (snippets.length === 0) return null;

  return (
    <details className="mt-2">
      <summary className="cursor-pointer text-sm font-medium text-zinc-500 hover:text-zinc-700">
        Evidence script ({snippets.length} snippet{snippets.length !== 1 ? "s" : ""})
      </summary>
      <ul className="mt-2 space-y-2 border-l-2 border-zinc-200 pl-3">
        {snippets.map((s, i) => (
          <li key={i}>
            <span className="font-mono text-xs text-zinc-400">
              {s.timestamp_start} → {s.timestamp_end}
            </span>
            <p className="mt-0.5 text-sm text-zinc-600">{s.text}</p>
          </li>
        ))}
      </ul>
    </details>
  );
};

export default SupportingScriptPanel;
