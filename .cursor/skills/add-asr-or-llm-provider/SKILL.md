---
name: add-asr-or-llm-provider
description: Use when the user asks to add a new ASR engine (e.g. another Whisper variant) or LLM backend (e.g. another Ollama model or a non-Ollama provider). Enforces the provider-based design: implement the abstract interface, register in the engine registry, expose via `/api/models`, surface in the frontend selector, and add tests proving the engine resolves and produces normalized output.
---

# add-asr-or-llm-provider

The architecture rule in `CLAUDE.md` and `.cursor/rules/00-project-context.mdc` is non-negotiable: ASR and LLM choices are swappable through provider interfaces. Concrete classes must NOT be imported in route or pipeline code. This skill walks the exact file changes required to add a new provider without breaking that invariant.

## When to use

- "Add support for `<engine>` ASR/LLM."
- Wiring a new Ollama model alias.
- Replacing or extending `faster_whisper`, `dolphin`, `qwen2.5-7b-instruct`, or `llama3.1-8b-instruct`.

Do NOT use this skill for non-provider changes (route logic, prompts, chunking).

## Decide: ASR or LLM

| Layer | Base interface | Registry | Models route field |
|---|---|---|---|
| ASR | `backend/app/services/asr/base.py` (`ASRProvider`) | `backend/app/services/asr/registry.py` (`ASR_REGISTRY`) | `asr` array in `backend/app/api/routes_models.py` |
| LLM | `backend/app/services/llm/base.py` (`LLMProvider`) | `backend/app/services/llm/` (registry/factory pattern) | `llm` array in `backend/app/api/routes_models.py` |

## Step-by-step (ASR path)

### 1. Read the contract

Read these files in full BEFORE writing anything:
- `backend/app/services/asr/base.py` - the `ASRProvider` ABC and the canonical `TranscriptSegment` dataclass.
- `backend/app/services/asr/transcript_normalizer.py` - the only allowed exit shape.
- `backend/app/services/asr/registry.py` - registration pattern + `KeyError` behavior.
- One existing provider (`faster_whisper_service.py` or `dolphin_service.py`) as a reference implementation.

### 2. Implement the provider

Create `backend/app/services/asr/<provider>_service.py`:

- Subclass `ASRProvider`.
- Implement `transcribe(audio_path, language=None, task="transcribe") -> list[TranscriptSegment]`.
- Each emitted `TranscriptSegment` must set `source="<provider>"` (matching the registry key).
- Defer heavy model loading (lazy `_ensure_loaded`) so registry lookup is cheap.
- Raise from `backend/app/core/exceptions.py` for transport/model failures; do NOT raise generic `Exception`.

### 3. Register the engine

Edit `backend/app/services/asr/registry.py` and add the new class to `ASR_REGISTRY`:

```python
ASR_REGISTRY: dict[str, type[ASRProvider]] = {
    "faster_whisper": FasterWhisperService,
    "dolphin": DolphinService,
    "<key>": <ProviderClass>,
}
```

Keep registry.py as the leaf module per the existing comment - do NOT add provider imports to `base.py`.

### 4. Surface in `/api/models`

Edit `backend/app/api/routes_models.py` and append the engine key to the `asr` list. Do not change the response model shape.

### 5. Optional: configurable default

Only if the new engine is a sensible default, edit `backend/app/config.py` to allow it as a value for `DEFAULT_ASR_ENGINE`. Do NOT change the existing default unless the user asked for it.

### 6. Tests

Add `backend/app/tests/test_asr_<provider>.py` covering at minimum:

- `get_asr_provider("<key>")` returns an instance of your class.
- `get_asr_provider("nope")` raises `KeyError` with a message that includes the available engines.
- A unit test that calls `.transcribe()` against a tiny fixture audio (or a mocked model) and asserts each returned `TranscriptSegment` has the seven required fields populated, with `source == "<key>"`.
- A test that the output passes through `transcript_normalizer` without dropping fields.

Use the patterns in `backend/app/tests/test_transcript_normalizer.py` as a reference.

### 7. Frontend selector (only if the engine is user-selectable)

The `/api/models` array drives the frontend ASR selector. Confirm the new key surfaces in `frontend/app/page.tsx` and that the `lib/types.ts` union or list of allowed engines includes it. If the type is a hand-rolled union, add the new literal there.

### 8. Run `verify-changes`

End with the `verify-changes` skill. Specifically confirm that `GET /api/models` lists the new engine.

## Step-by-step (LLM path)

Mirror the ASR path against the LLM layer:

1. Read `backend/app/services/llm/base.py` (`LLMProvider`, `LLMMessage`, `LLMResponse`, `LLMProviderError`) and one existing client (e.g. `ollama_client.py`).
2. Implement `<provider>_client.py` under `backend/app/services/llm/` with `chat(messages, *, json_mode=False) -> LLMResponse`. On JSON parse failures set `parsed=None`; do NOT raise.
3. Register the model key in the LLM registry/factory (mirroring `asr/registry.py`). If a registry module does not yet exist, follow the same leaf-module pattern: only the registry imports concrete clients.
4. Append the model key to the `llm` array in `backend/app/api/routes_models.py`.
5. Add tests under `backend/app/tests/` covering registry resolution, an unknown-key error path, and a `chat` round-trip with `json_mode=True` and a parsable JSON response.
6. Surface the model in the frontend LLM selector via `/api/models`.
7. Run `verify-changes`.

## Hard exit criteria

- [ ] New provider class implements every abstract method of its base (`transcribe` for ASR, `chat` for LLM).
- [ ] The provider is registered in the appropriate registry/factory module - and ONLY there.
- [ ] No route or pipeline file imports the concrete class directly. Selection still happens via the registry/factory.
- [ ] Engine key appears in the relevant array of `GET /api/models` and the response is `200`.
- [ ] `python -m pytest -q backend/app/tests/ -k <provider>` passes.
- [ ] An unknown-key call to the registry raises `KeyError` (or `LLMProviderError` for LLM) with a message listing available engines.
- [ ] For ASR: every emitted `TranscriptSegment` has all seven fields populated and `source` matches the registry key.
- [ ] For LLM in `json_mode=True`: a malformed response sets `parsed=None` and does NOT raise.
- [ ] `verify-changes` skill ran and produced a clean report.

If any box is unchecked, do not declare the engine ready. Fix and re-run.
