import type { FC } from "react";
import type { SectionItem } from "@/lib/types";
import SupportingScriptPanel from "./SupportingScriptPanel";

interface Props {
  sections: SectionItem[];
  showEvidence: boolean;
}

const SectionResults: FC<Props> = ({ sections, showEvidence }) => {
  if (sections.length === 0) return null;

  return (
    <div className="mt-4 space-y-3">
      <h3 className="font-semibold text-zinc-900">Sections</h3>
      {sections.map((section, i) => (
        <details key={i} className="rounded border border-zinc-200 bg-white">
          <summary className="cursor-pointer px-4 py-3 font-medium text-zinc-800 hover:bg-zinc-50">
            {section.title}
          </summary>
          <div className="px-4 pb-4 pt-2">
            {section.points.length > 0 && (
              <ul className="space-y-2">
                {section.points.map((point, j) => (
                  <li key={j} className="flex gap-3">
                    <span className="shrink-0 font-mono text-sm text-zinc-400">
                      {point.timestamp}
                    </span>
                    <p className="text-sm text-zinc-700">{point.detail}</p>
                  </li>
                ))}
              </ul>
            )}
            {showEvidence && (
              <SupportingScriptPanel snippets={section.supporting_script} />
            )}
          </div>
        </details>
      ))}
    </div>
  );
};

export default SectionResults;
