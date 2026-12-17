import type {
  QaHistoryEntry,
  TranscriptResponse,
  TranscriptVideo,
} from "@/lib/types";

function isoNow(): string {
  return new Date().toISOString();
}

function metaLine(label: string, value: string | null | undefined): string {
  const v = value?.trim();
  return `- **${label}:** ${v && v.length > 0 ? v : "—"}`;
}

function videoContextBlock(
  video: TranscriptVideo,
  transcriptId: string
): string {
  return [
    "## Context",
    "",
    metaLine("Video ID", video.video_id),
    metaLine("Title", video.title ?? null),
    metaLine("Channel", video.channel ?? null),
    metaLine("Transcript ID", transcriptId),
    metaLine("Exported (UTC)", isoNow()),
    "",
  ].join("\n");
}

export function buildTranscriptMarkdown(transcript: TranscriptResponse): string {
  const { video, transcript_id, source, language, segments } = transcript;
  const title = video.title?.trim() || "Transcript";
  const lines: string[] = [
    `# ${title}`,
    "",
    videoContextBlock(video, transcript_id),
    metaLine("Transcript source", source),
    metaLine("Language", language ?? null),
    "",
    "## Transcript",
    "",
  ];
  for (const seg of segments) {
    lines.push(`[${seg.timestamp}] ${seg.text}`);
  }
  lines.push("");
  return lines.join("\n");
}

export function buildSummaryMarkdown(args: {
  video: TranscriptVideo;
  transcriptId: string;
  content: string;
  isTruncated: boolean;
  modelId: string | null;
}): string {
  const { video, transcriptId, content, isTruncated, modelId } = args;
  const title = video.title?.trim() || "Video";
  const header: string[] = [
    `# Summary: ${title}`,
    "",
    videoContextBlock(video, transcriptId),
    metaLine("Summary truncated", isTruncated ? "yes" : "no"),
    metaLine("Model", modelId ?? null),
    "",
    "## Summary",
    "",
    content.trimEnd(),
    "",
  ];
  return header.join("\n");
}

export function buildKnowledgeMarkdown(args: {
  video: TranscriptVideo;
  transcriptId: string;
  content: string;
  isTruncated: boolean;
  modelId: string | null;
}): string {
  const { video, transcriptId, content, isTruncated, modelId } = args;
  const title = video.title?.trim() || "Video";
  const header: string[] = [
    `# Knowledge: ${title}`,
    "",
    videoContextBlock(video, transcriptId),
    metaLine("Knowledge truncated", isTruncated ? "yes" : "no"),
    metaLine("Model", modelId ?? null),
    "",
    "## Knowledge document",
    "",
    content.trimEnd(),
    "",
  ];
  return header.join("\n");
}

function qaEntrySection(
  index: number,
  e: QaHistoryEntry,
  numbered: boolean
): string {
  const h = numbered ? `Q&A ${index + 1}` : "Q&A";
  return [
    `## ${h}`,
    "",
    "### Question",
    "",
    e.question.trim(),
    "",
    "### Answer",
    "",
    e.answer.trimEnd(),
    "",
    "### Flags",
    "",
    `- **refused:** ${e.refused ? "yes" : "no"}`,
    `- **retrieval_used:** ${e.retrievalUsed ? "yes" : "no"}`,
    `- **model_id:** ${e.model_id}`,
    "",
  ].join("\n");
}

export function buildQaMarkdownAll(args: {
  video: TranscriptVideo;
  transcriptId: string;
  entries: QaHistoryEntry[];
}): string {
  const { video, transcriptId, entries } = args;
  const title = video.title?.trim() || "Video";
  const head = [
    `# Q&A: ${title}`,
    "",
    videoContextBlock(video, transcriptId),
    metaLine("Entries", String(entries.length)),
    "",
  ].join("\n");
  const body = entries
    .map((e, i) => qaEntrySection(i, e, entries.length > 1))
    .join("\n");
  return head + body;
}

export function buildQaMarkdownSingle(args: {
  video: TranscriptVideo;
  transcriptId: string;
  entry: QaHistoryEntry;
}): string {
  const { video, transcriptId, entry } = args;
  const title = video.title?.trim() || "Video";
  const head = [
    `# Q&A: ${title}`,
    "",
    videoContextBlock(video, transcriptId),
    metaLine("Entry ID", entry.id),
    "",
  ].join("\n");
  return head + qaEntrySection(0, entry, false);
}

/** Keeps filename portable across OSes and browsers. */
export function safeFilenameSegment(raw: string): string {
  return raw
    .replace(/[/\\?%*:|"<>]/g, "-")
    .replace(/\s+/g, "-")
    .replace(/-+/g, "-")
    .replace(/^-|-$/g, "")
    .slice(0, 120) || "export";
}

export function downloadMarkdownFile(filenameBase: string, content: string): void {
  const base = safeFilenameSegment(filenameBase);
  const name = base.toLowerCase().endsWith(".md") ? base : `${base}.md`;
  const blob = new Blob([content], {
    type: "text/markdown;charset=utf-8",
  });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  a.rel = "noopener";
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

export function transcriptExportBasename(
  videoId: string,
  suffix: string
): string {
  const vid = safeFilenameSegment(videoId);
  const suf = safeFilenameSegment(suffix);
  return `media-${vid}-${suf}`;
}

/** @deprecated Use `transcriptExportBasename` */
export const youtubeExportBasename = transcriptExportBasename;
