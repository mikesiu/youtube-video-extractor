"use client";

import type { FC } from "react";
import type { SummaryLanguage } from "@/lib/types";

export interface SummaryLanguagePickerProps {
  value: SummaryLanguage;
  onChange: (language: SummaryLanguage) => void;
  disabled?: boolean;
}

const OPTIONS: { id: SummaryLanguage; label: string }[] = [
  { id: "en", label: "English" },
  { id: "zh-Hant", label: "繁體中文" },
];

const SummaryLanguagePicker: FC<SummaryLanguagePickerProps> = ({
  value,
  onChange,
  disabled,
}) => {
  return (
    <label className="inline-flex items-center gap-2 text-sm text-zinc-700 dark:text-zinc-300">
      <span className="font-medium whitespace-nowrap">Summary language</span>
      <select
        aria-label="Summary language"
        disabled={disabled}
        className="rounded-lg border border-zinc-300 bg-white px-3 py-2 text-sm text-zinc-900 disabled:cursor-not-allowed disabled:opacity-50 dark:border-zinc-600 dark:bg-zinc-900 dark:text-zinc-100"
        value={value}
        onChange={(e) => onChange(e.target.value as SummaryLanguage)}
      >
        {OPTIONS.map((opt) => (
          <option key={opt.id} value={opt.id}>
            {opt.label}
          </option>
        ))}
      </select>
    </label>
  );
};

export default SummaryLanguagePicker;
