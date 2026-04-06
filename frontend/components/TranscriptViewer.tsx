import type { FC } from "react";

interface Props {
  rawText: string | null;
  translatedText?: string | null;
}

// TODO: The backend ResultResponse does not yet expose full transcript text.
// This component will be wired up when that data is added to the results API.
const TranscriptViewer: FC<Props> = ({ rawText, translatedText }) => {
  if (!rawText) {
    return (
      <div className="mt-4 rounded border border-zinc-200 bg-zinc-50 p-4 text-sm text-zinc-500">
        Full transcript not available in this view.
      </div>
    );
  }

  return (
    <div className="mt-4 space-y-4">
      <div>
        <h3 className="mb-1 font-semibold text-zinc-900">Transcript</h3>
        <pre className="max-h-64 overflow-y-auto whitespace-pre-wrap rounded border border-zinc-200 bg-zinc-50 p-3 text-sm text-zinc-700">
          {rawText}
        </pre>
      </div>

      {translatedText && (
        <div>
          <h3 className="mb-1 font-semibold text-zinc-900">Translation</h3>
          <pre className="max-h-64 overflow-y-auto whitespace-pre-wrap rounded border border-zinc-200 bg-zinc-50 p-3 text-sm text-zinc-700">
            {translatedText}
          </pre>
        </div>
      )}
    </div>
  );
};

export default TranscriptViewer;
