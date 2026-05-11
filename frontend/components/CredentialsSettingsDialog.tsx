"use client";

import type { FC } from "react";
import { useCallback, useEffect, useRef, useState } from "react";
import type { ApiCredentialProfile, CredentialsVaultFile } from "@/lib/types";
import {
  pullUserCredentialsFromServer,
  pushUserCredentialsToServer,
} from "@/lib/api";
import {
  deleteProfile,
  exportCredentialsJson,
  importCredentialsJson,
  loadCredentialsVault,
  newProfileId,
  saveCredentialsVault,
  setDefaultOpenAiProfileId,
  upsertProfile,
} from "@/lib/credentialsStore";

export interface CredentialsSettingsDialogProps {
  open: boolean;
  onClose: () => void;
  onVaultChanged: () => void;
}

const CredentialsSettingsDialog: FC<CredentialsSettingsDialogProps> = ({
  open,
  onClose,
  onVaultChanged,
}) => {
  const [vault, setVault] = useState<CredentialsVaultFile>(loadCredentialsVault);
  const [editing, setEditing] = useState<ApiCredentialProfile | null>(null);
  const [isNew, setIsNew] = useState(false);
  const [banner, setBanner] = useState<string | null>(null);
  const importRef = useRef<HTMLInputElement | null>(null);

  const refresh = useCallback(() => {
    setVault(loadCredentialsVault());
  }, []);

  useEffect(() => {
    if (open) {
      refresh();
      setEditing(null);
      setIsNew(false);
      setBanner(null);
    }
  }, [open, refresh]);

  const onSaveProfile = useCallback(() => {
    if (!editing) return;
    const name = editing.name.trim();
    const key = editing.apiKey.trim();
    if (!name || !key) {
      setBanner("Name and API key are required.");
      return;
    }
    upsertProfile({ ...editing, name, apiKey: key });
    refresh();
    setEditing(null);
    setIsNew(false);
    setBanner(null);
  }, [editing, refresh]);

  const onDelete = useCallback(
    (id: string) => {
      if (!window.confirm("Delete this credential profile?")) return;
      deleteProfile(id);
      refresh();
      if (editing?.id === id) {
        setEditing(null);
        setIsNew(false);
      }
    },
    [editing, refresh]
  );

  const onExport = useCallback(() => {
    const blob = new Blob([exportCredentialsJson()], {
      type: "application/json",
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "youtube-video-extractor-credentials.json";
    a.rel = "noopener";
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  }, []);

  const onImportFile = useCallback(
    (e: React.ChangeEvent<HTMLInputElement>) => {
      const file = e.target.files?.[0];
      e.target.value = "";
      if (!file) return;
      const mode = window.confirm(
        "OK = merge profiles by id, Cancel = replace entire vault"
      )
        ? "merge"
        : "replace";
      void file.text().then((text) => {
        const r = importCredentialsJson(text, mode);
        if (!r.ok) {
          setBanner(r.error);
          return;
        }
        refresh();
        setBanner(`Imported (${mode}).`);
        onVaultChanged();
      });
    },
    [refresh, onVaultChanged]
  );

  const onPullServer = useCallback(async () => {
    setBanner(null);
    const r = await pullUserCredentialsFromServer();
    if (!r.ok) {
      if (r.reason === "disabled") {
        setBanner(
          "Server file sync is disabled. Set USER_CREDENTIALS_FILENAME in backend .env."
        );
      } else {
        setBanner(r.message ?? "Pull failed");
      }
      return;
    }
    saveCredentialsVault(r.data);
    refresh();
    setBanner("Loaded from server into this browser.");
    onVaultChanged();
  }, [refresh, onVaultChanged]);

  const onPushServer = useCallback(async () => {
    setBanner(null);
    const r = await pushUserCredentialsToServer(loadCredentialsVault());
    if (!r.ok) {
      if (r.reason === "disabled") {
        setBanner(
          "Server file sync is disabled. Set USER_CREDENTIALS_FILENAME in backend .env."
        );
      } else {
        setBanner(r.message ?? "Push failed");
      }
      return;
    }
    setBanner("Saved to server credentials file.");
  }, []);

  if (!open) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/50 p-4"
      role="presentation"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div
        className="max-h-[90vh] w-full max-w-lg overflow-y-auto rounded-xl border border-zinc-200 bg-white p-5 shadow-xl dark:border-zinc-700 dark:bg-zinc-900"
        role="dialog"
        aria-modal="true"
        aria-labelledby="cred-settings-title"
        onMouseDown={(e) => e.stopPropagation()}
      >
        <div className="flex items-start justify-between gap-3">
          <h2
            id="cred-settings-title"
            className="text-lg font-semibold text-zinc-900 dark:text-zinc-100"
          >
            API credentials
          </h2>
          <button
            type="button"
            onClick={onClose}
            className="rounded px-2 py-1 text-sm text-zinc-500 hover:bg-zinc-100 hover:text-zinc-800 dark:hover:bg-zinc-800 dark:hover:text-zinc-200"
          >
            Close
          </button>
        </div>
        <p className="mt-2 text-xs text-zinc-600 dark:text-zinc-400">
          Stored in your browser (localStorage). Plaintext — avoid on shared
          machines. Only <span className="font-mono">openai/*</span> models use
          these keys today; other provider types are for your records until
          backends exist.
        </p>

        {banner ? (
          <p className="mt-3 rounded border border-amber-200 bg-amber-50 px-3 py-2 text-xs text-amber-900 dark:border-amber-900 dark:bg-amber-950/50 dark:text-amber-100">
            {banner}
          </p>
        ) : null}

        <div className="mt-4 flex flex-wrap gap-2">
          <button
            type="button"
            onClick={onExport}
            className="rounded-lg border border-zinc-300 bg-white px-3 py-1.5 text-xs font-medium text-zinc-800 dark:border-zinc-600 dark:bg-zinc-800 dark:text-zinc-100"
          >
            Export JSON
          </button>
          <button
            type="button"
            onClick={() => importRef.current?.click()}
            className="rounded-lg border border-zinc-300 bg-white px-3 py-1.5 text-xs font-medium text-zinc-800 dark:border-zinc-600 dark:bg-zinc-800 dark:text-zinc-100"
          >
            Import JSON
          </button>
          <input
            ref={importRef}
            type="file"
            accept="application/json,.json"
            className="hidden"
            onChange={onImportFile}
          />
          <button
            type="button"
            onClick={() => void onPullServer()}
            className="rounded-lg border border-zinc-300 bg-white px-3 py-1.5 text-xs font-medium text-zinc-800 dark:border-zinc-600 dark:bg-zinc-800 dark:text-zinc-100"
          >
            Pull from server
          </button>
          <button
            type="button"
            onClick={() => void onPushServer()}
            className="rounded-lg border border-zinc-300 bg-white px-3 py-1.5 text-xs font-medium text-zinc-800 dark:border-zinc-600 dark:bg-zinc-800 dark:text-zinc-100"
          >
            Push to server
          </button>
        </div>

        <div className="mt-4 border-t border-zinc-200 pt-4 dark:border-zinc-700">
          <p className="text-xs font-medium text-zinc-500">Default for OpenAI models</p>
          <select
            className="mt-1 w-full rounded-lg border border-zinc-300 bg-white px-2 py-2 text-sm dark:border-zinc-600 dark:bg-zinc-950 dark:text-zinc-100"
            value={vault.defaultOpenAiProfileId ?? ""}
            onChange={(e) => {
              const v = e.target.value;
              setDefaultOpenAiProfileId(v || null);
              refresh();
              onVaultChanged();
            }}
          >
            <option value="">— none —</option>
            {vault.profiles.map((p) => (
              <option key={p.id} value={p.id}>
                {p.name} ({p.providerType})
              </option>
            ))}
          </select>
        </div>

        <ul className="mt-4 space-y-2">
          {vault.profiles.map((p) => (
            <li
              key={p.id}
              className="flex items-center justify-between gap-2 rounded-lg border border-zinc-200 px-3 py-2 text-sm dark:border-zinc-700"
            >
              <div className="min-w-0">
                <div className="truncate font-medium text-zinc-900 dark:text-zinc-100">
                  {p.name}
                </div>
                <div className="truncate text-xs text-zinc-500">
                  {p.providerType}
                  {p.baseUrl ? ` · ${p.baseUrl}` : ""}
                </div>
              </div>
              <div className="flex shrink-0 gap-1">
                <button
                  type="button"
                  className="rounded px-2 py-1 text-xs text-blue-600 hover:underline dark:text-blue-400"
                  onClick={() => {
                    setEditing({ ...p });
                    setIsNew(false);
                  }}
                >
                  Edit
                </button>
                <button
                  type="button"
                  className="rounded px-2 py-1 text-xs text-red-600 hover:underline dark:text-red-400"
                  onClick={() => onDelete(p.id)}
                >
                  Delete
                </button>
              </div>
            </li>
          ))}
        </ul>

        <button
          type="button"
          className="mt-3 w-full rounded-lg border border-dashed border-zinc-300 py-2 text-sm text-zinc-600 hover:border-zinc-400 hover:bg-zinc-50 dark:border-zinc-600 dark:text-zinc-300 dark:hover:bg-zinc-800/50"
          onClick={() => {
            setEditing({
              id: newProfileId(),
              name: "",
              providerType: "openai",
              apiKey: "",
              baseUrl: "",
            });
            setIsNew(true);
          }}
        >
          + Add profile
        </button>

        {editing ? (
          <div className="mt-4 space-y-3 rounded-lg border border-blue-200 bg-blue-50/50 p-3 dark:border-blue-900 dark:bg-blue-950/30">
            <p className="text-xs font-medium text-blue-900 dark:text-blue-100">
              {isNew ? "New profile" : "Edit profile"}
            </p>
            <label className="block text-xs">
              <span className="text-zinc-600 dark:text-zinc-400">Display name</span>
              <input
                className="mt-1 w-full rounded border border-zinc-300 px-2 py-1.5 text-sm dark:border-zinc-600 dark:bg-zinc-950 dark:text-zinc-100"
                value={editing.name}
                onChange={(e) =>
                  setEditing({ ...editing, name: e.target.value })
                }
              />
            </label>
            <label className="block text-xs">
              <span className="text-zinc-600 dark:text-zinc-400">
                Provider type (free text)
              </span>
              <input
                className="mt-1 w-full rounded border border-zinc-300 px-2 py-1.5 text-sm dark:border-zinc-600 dark:bg-zinc-950 dark:text-zinc-100"
                value={editing.providerType}
                onChange={(e) =>
                  setEditing({ ...editing, providerType: e.target.value })
                }
              />
            </label>
            <label className="block text-xs">
              <span className="text-zinc-600 dark:text-zinc-400">API key</span>
              <input
                type="password"
                autoComplete="off"
                className="mt-1 w-full rounded border border-zinc-300 px-2 py-1.5 font-mono text-sm dark:border-zinc-600 dark:bg-zinc-950 dark:text-zinc-100"
                value={editing.apiKey}
                onChange={(e) =>
                  setEditing({ ...editing, apiKey: e.target.value })
                }
              />
            </label>
            <label className="block text-xs">
              <span className="text-zinc-600 dark:text-zinc-400">
                OpenAI-compatible base URL (optional)
              </span>
              <input
                className="mt-1 w-full rounded border border-zinc-300 px-2 py-1.5 font-mono text-sm dark:border-zinc-600 dark:bg-zinc-950 dark:text-zinc-100"
                placeholder="https://api.openai.com/v1"
                value={editing.baseUrl ?? ""}
                onChange={(e) =>
                  setEditing({ ...editing, baseUrl: e.target.value || null })
                }
              />
            </label>
            <div className="flex gap-2">
              <button
                type="button"
                onClick={onSaveProfile}
                className="rounded-lg bg-blue-600 px-3 py-1.5 text-sm font-medium text-white"
              >
                Save profile
              </button>
              <button
                type="button"
                onClick={() => {
                  setEditing(null);
                  setIsNew(false);
                }}
                className="rounded-lg border border-zinc-300 px-3 py-1.5 text-sm dark:border-zinc-600"
              >
                Cancel
              </button>
            </div>
          </div>
        ) : null}
      </div>
    </div>
  );
};

export default CredentialsSettingsDialog;
