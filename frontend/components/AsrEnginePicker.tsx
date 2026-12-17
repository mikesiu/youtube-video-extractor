"use client";

import type { FC } from "react";

export type AsrEngineId = "whisperx" | "sensevoice";

export interface AsrEnginePickerProps {
  engines: string[];
  value: AsrEngineId;
  onChange: (engine: AsrEngineId) => void;
  disabled?: boolean;
}

const LABELS: Record<string, string> = {
  whisperx: "WhisperX (fallback when no captions)",
  sensevoice: "SenseVoice / FunASR (better for Cantonese / Chinese)",
};

const AsrEnginePicker: FC<AsrEnginePickerProps> = ({
  engines,
  value,
  onChange,
  disabled,
}) => {
  if (!engines.length) return null;

  return (
    <fieldset className="space-y-2" disabled={disabled}>
      <legend className="text-sm font-medium text-zinc-800 dark:text-zinc-200">
        Speech-to-text (when YouTube has no captions)
      </legend>
      <div className="flex flex-col gap-2 sm:flex-row sm:flex-wrap">
        {engines.map((id) => {
          const engineId = id as AsrEngineId;
          return (
            <label
              key={id}
              className={`flex cursor-pointer items-center gap-2 rounded-lg border px-3 py-2 text-sm ${
                value === id
                  ? "border-blue-500 bg-blue-50 dark:border-blue-400 dark:bg-blue-950/40"
                  : "border-zinc-200 bg-white dark:border-zinc-700 dark:bg-zinc-900"
              }`}
            >
              <input
                type="radio"
                name="asr_engine"
                value={id}
                checked={value === id}
                onChange={() => onChange(engineId)}
                className="text-blue-600"
              />
              <span className="text-xs text-zinc-800 dark:text-zinc-200">
                {LABELS[id] ?? id}
              </span>
            </label>
          );
        })}
      </div>
    </fieldset>
  );
};

export default AsrEnginePicker;
