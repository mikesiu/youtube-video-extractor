"use client";

import type { FC } from "react";
import type { LlmModelInfo } from "@/lib/types";

export interface ModelPickerProps {
  models: LlmModelInfo[];
  value: string;
  onChange: (modelId: string) => void;
  disabled?: boolean;
}

function isOpenAiModel(id: string): boolean {
  return id.startsWith("openai/");
}

const ModelPicker: FC<ModelPickerProps> = ({
  models,
  value,
  onChange,
  disabled,
}) => {
  const ollama = models.filter((m) => !isOpenAiModel(m.id));
  const openai = models.filter((m) => isOpenAiModel(m.id));

  return (
    <fieldset className="space-y-3" disabled={disabled}>
      <legend className="text-sm font-medium text-zinc-800 dark:text-zinc-200">
        Model
      </legend>
      {ollama.length > 0 ? (
        <div className="space-y-2">
          <p className="text-xs font-medium uppercase tracking-wide text-zinc-500">
            Local (Ollama)
          </p>
          <div className="flex flex-col gap-2 sm:flex-row sm:flex-wrap">
            {ollama.map((model) => (
              <label
                key={model.id}
                className={`flex cursor-pointer items-start gap-2 rounded-lg border px-3 py-2 text-sm ${
                  value === model.id
                    ? "border-blue-500 bg-blue-50 dark:border-blue-400 dark:bg-blue-950/40"
                    : "border-zinc-200 bg-white dark:border-zinc-700 dark:bg-zinc-900"
                }`}
              >
                <input
                  type="radio"
                  name="llm_model"
                  value={model.id}
                  checked={value === model.id}
                  onChange={() => onChange(model.id)}
                  className="mt-0.5 text-blue-600"
                />
                <span className="min-w-0">
                  <span className="block font-medium text-zinc-900 dark:text-zinc-100">
                    {model.display_name}
                  </span>
                  <span className="block text-xs text-zinc-500">
                    {model.purpose}
                  </span>
                  <span className="mt-0.5 block font-mono text-[10px] text-zinc-400">
                    {model.id}
                  </span>
                </span>
              </label>
            ))}
          </div>
        </div>
      ) : null}
      {openai.length > 0 ? (
        <div className="space-y-2">
          <p className="text-xs font-medium uppercase tracking-wide text-zinc-500">
            OpenAI (BYOK)
          </p>
          <div className="flex flex-col gap-2 sm:flex-row sm:flex-wrap">
            {openai.map((model) => (
              <label
                key={model.id}
                className={`flex cursor-pointer items-start gap-2 rounded-lg border px-3 py-2 text-sm ${
                  value === model.id
                    ? "border-blue-500 bg-blue-50 dark:border-blue-400 dark:bg-blue-950/40"
                    : "border-zinc-200 bg-white dark:border-zinc-700 dark:bg-zinc-900"
                }`}
              >
                <input
                  type="radio"
                  name="llm_model"
                  value={model.id}
                  checked={value === model.id}
                  onChange={() => onChange(model.id)}
                  className="mt-0.5 text-blue-600"
                />
                <span className="min-w-0">
                  <span className="block font-medium text-zinc-900 dark:text-zinc-100">
                    {model.display_name}
                  </span>
                  <span className="block font-mono text-[10px] text-zinc-400">
                    {model.id}
                  </span>
                </span>
              </label>
            ))}
          </div>
        </div>
      ) : null}
    </fieldset>
  );
};

export default ModelPicker;
