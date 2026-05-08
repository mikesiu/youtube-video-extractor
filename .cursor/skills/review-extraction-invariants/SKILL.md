---
name: review-extraction-invariants
description: Use when reviewing a diff that touches the extraction pipeline - transcript ingestion, chunking, retrieval, classification, LLM extraction, results persistence, or the results UI. Enforces the seven non-negotiable project invariants from `CLAUDE.md`, `docs/build-spec.md`, and `docs/codiing-standards.md`. Refuses to issue an `approve` verdict if any must-fix item remains or if the relevant invariants are not all addressed.
---

# review-extraction-invariants

This skill is a code-review gate, not a refactoring tool. It checks the diff against the seven invariants that define this product. They override aesthetic preferences. If any invariant is violated, the review verdict is `changes-requested`, regardless of how clean the rest of the code looks.

## When to use

Use this skill before merging any change that touches:

- `backend/app/services/youtube/`
- `backend/app/services/asr/`
- `backend/app/services/transcript/`
- `backend/app/services/retrieval/`
- `backend/app/services/llm/`
- `backend/app/services/jobs/`
- `backend/app/api/routes_videos.py`, `routes_jobs.py`, `routes_results.py`, `routes_models.py`
- `backend/app/db/models.py`, `db/schemas.py`, any `crud_*.py` related to transcripts/chunks/results
- `frontend/components/HighlightSummaryCard.tsx`, `SectionResults.tsx`, `SupportingScriptPanel.tsx`, `TranscriptViewer.tsx`, `JobProgressPanel.tsx`, `VideoMetadataCard.tsx`
- `frontend/lib/api.ts`, `frontend/lib/types.ts`
- `frontend/app/page.tsx`, `frontend/app/history/page.tsx`

Skip this skill for documentation-only diffs or test-only diffs that don't change pipeline behavior.

## Inputs you need

- `git diff <base>...HEAD` (or the PR diff) for every changed file under the paths above.
- A copy of the seven invariants below.

## The seven invariants

1. **No generic whole-transcript summarization.** Final output must be prompt-guided extraction; collapsing the transcript into one summary is forbidden (`CLAUDE.md` -> "Output behavior", `docs/build-spec.md` -> "IMPORTANT IMPLEMENTATION RULES").
2. **Timestamped traceability.** Every highlight, section point, and supporting-script entry must carry timestamps and link back to specific transcript chunks (`chunk_ids`) (`docs/codiing-standards.md` -> "Project-specific rules").
3. **Original and translated transcripts stay separate.** Never write translated text into the original `text` column or vice versa. The split between `transcript_segments.text` / `translated_text` and `transcript_chunks.text` / `translated_text` must be preserved.
4. **Provider swappability.** ASR engines and LLM models are selected through their registry/factory. Concrete classes (`FasterWhisperService`, `DolphinService`, `OllamaClient`, etc.) must NOT be imported into route, job, or pipeline code that should be provider-agnostic.
5. **Job pipeline persists artifacts and updates status.** Every stage in `backend/app/services/jobs/` must save intermediate artifacts (transcripts, chunks, labels, results) and update job status/progress on both success and failure paths (`docs/build-spec.md` -> Phase 7, `database-patterns.mdc`).
6. **Thin routes.** Route files in `backend/app/api/` validate input, call services, and shape responses. They do NOT contain ORM queries, LLM calls, or multi-branch business logic.
7. **Results UI surfaces evidence.** `HighlightSummaryCard`, `SectionResults`, `SupportingScriptPanel`, and `TranscriptViewer` must continue to render timestamps and allow users to expand to the supporting script (`docs/build-spec.md` -> Phase 9).

## Step-by-step review

### 1. Triage the diff

For each changed file, decide which invariants apply:

| File area | Invariants in scope |
|---|---|
| `services/llm/` extraction/section_builder/answer_renderer | 1, 2, 4 |
| `services/transcript/` chunker/merger/aligner | 2, 3 |
| `services/retrieval/` | 2 |
| `services/jobs/` | 4, 5, 6 |
| `services/asr/` | 3, 4 |
| `db/models.py`, `db/schemas.py`, `crud_*.py` | 2, 3 |
| `api/routes_*.py` | 4, 6 |
| `frontend/components/{HighlightSummaryCard,SectionResults,SupportingScriptPanel,TranscriptViewer}.tsx` | 2, 7 |
| `frontend/lib/types.ts` (and `lib/api.ts`) | 2, 3 (must mirror backend) |

### 2. Walk each invariant

For every invariant in scope, ask the concrete question and capture a `Yes`/`No`/`Not in scope` answer with file/line evidence.

- **Invariant 1**: Does any new prompt template, service, or post-processor produce a one-shot summary of the entire transcript? Look for prompts that say "summarize the video" or services that ignore `chunk_labels` and feed the full transcript to the LLM. If the LLM call collapses to a single summarization step, this is a Reject.
- **Invariant 2**: For every emitted highlight/section point/supporting-script item, can you trace it back to `chunk_ids` and a `start_seconds`/`end_seconds` (or `hh:mm:ss`)? Inspect `results_json` shape and the rendering side. If any field that previously carried timestamps now drops them, Reject.
- **Invariant 3**: Search the diff for assignments that mix `text` and `translated_text`. Any place where a translated string is written into `text` (or vice versa) is a Reject. Confirm `transcripts.source_language` and `target_language` are still distinct columns.
- **Invariant 4**: `rg -n "from .*services\.(asr|llm)\.(faster_whisper_service|dolphin_service|ollama_client)" backend/app` for any non-registry import. If a route or pipeline module imports a concrete provider class, Reject.
- **Invariant 5**: For every job stage modified, confirm a status/progress update happens on success AND in the `except` block, and that intermediate artifacts (transcript, chunks, labels) are persisted before the next stage starts. Missing failure-path persistence is a Reject.
- **Invariant 6**: Open each touched route file. If you see an ORM query, an LLM call, or business branching beyond exception->HTTPException mapping, Reject.
- **Invariant 7**: For UI changes, verify timestamps are still rendered and the supporting script is still expandable. If a visual refactor removed timestamp display, Reject.

### 3. Schema parity

Confirm that any new field or shape added to `backend/app/db/schemas.py` has a matching declaration in `frontend/lib/types.ts`, and vice versa. Drift here is a `must-fix` because it silently breaks the result rendering.

### 4. Produce the review report

Emit the report in this exact shape:

```
Review report
- Findings:
  - <invariant #> | <file>:<line range> | <observation>
- Must-fix:
  - <invariant #> | <file>:<line range> | <what is wrong> | <what must change>
- Suggestions (non-blocking):
  - <file>:<line range> | <suggestion>
- Verdict: approve | changes-requested
```

## Hard exit criteria

- [ ] Each invariant in scope was addressed with at least one `Findings` entry citing a file path and line range.
- [ ] Every `Must-fix` entry names the violated invariant number, the offending file/line range, and the concrete change required.
- [ ] If the diff touches code in `services/llm/`, `services/transcript/`, `services/retrieval/`, `services/jobs/`, `services/asr/`, or the results UI, the report MUST address every invariant from the table in step 1 for that area. Refuse to issue a verdict otherwise.
- [ ] Verdict is `approve` ONLY when zero `Must-fix` items remain.
- [ ] Verdict is `changes-requested` whenever any invariant returned `No` for in-scope code.

If any box is unchecked, do not emit a verdict. Re-run the relevant step.
