from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy.orm import Session, joinedload

from ...config import get_settings
from ...db.crud_summaries import create_summary, find_cached_summary
from ...db.models import Transcript
from ..llm_v2.exceptions import MissingApiKeyError, UnknownModelError
from ..llm_v2.router import get_summarize_provider, openai_api_model_for
from ..transcription.timestamp_format import format_display_timestamp
from .errors import TranscriptNotFoundError
from .language import (
    SummaryLanguage,
    build_summarize_system_prompt,
    effective_prompt_version,
    normalize_summary_language,
)
from .token_count import count_tokens_openai, count_tokens_ollama_heuristic
from .truncation import build_truncated_user_text


@dataclass
class SummarizeOutcome:
    summary_id: str
    content: str
    model_id: str
    cached: bool
    is_truncated: bool
    language: SummaryLanguage = "en"


def summarize_transcript(
    db: Session,
    *,
    transcript_id: str,
    model_id: str,
    openai_api_key: str | None,
    openai_api_base: str | None = None,
    language: str | None = "en",
) -> SummarizeOutcome:
    settings = get_settings()
    lang = normalize_summary_language(language)

    tr = (
        db.query(Transcript)
        .options(joinedload(Transcript.segments))
        .filter(Transcript.id == transcript_id)
        .first()
    )
    if tr is None:
        raise TranscriptNotFoundError()

    if model_id not in settings.all_llm_model_ids():
        raise UnknownModelError(model_id)

    segs = sorted(tr.segments, key=lambda s: s.start_seconds)
    lines = [
        f"[{format_display_timestamp(s.start_seconds)}] {s.text}" for s in segs
    ]

    system = build_summarize_system_prompt(
        settings.summarize_system_prompt, lang
    )
    pv = effective_prompt_version(settings.summarize_prompt_version, lang)

    if model_id.startswith("openai/"):
        api_model = openai_api_model_for(model_id)

        def count_fn(text: str) -> int:
            return count_tokens_openai(text, api_model)

        context_limit = settings.openai_max_context_tokens
    else:
        count_fn = count_tokens_ollama_heuristic
        context_limit = settings.ollama_num_ctx

    system_tok = count_fn(system)
    reserve_out = settings.summarize_max_output_tokens
    margin = settings.summarize_token_safety_margin
    user_budget = context_limit - system_tok - reserve_out - margin
    if user_budget < 256:
        user_budget = max(128, context_limit // 4)

    user_text, is_trunc = build_truncated_user_text(
        lines,
        user_token_budget=user_budget,
        count_tokens=count_fn,
    )

    skip_summary_cache = False
    if model_id.startswith("openai/"):
        custom_base = (openai_api_base or "").strip().rstrip("/")
        default_base = settings.openai_api_base.strip().rstrip("/")
        skip_summary_cache = bool(
            custom_base and custom_base != default_base
        )

    cached_row = None
    if not skip_summary_cache:
        cached_row = find_cached_summary(
            db,
            transcript_id=transcript_id,
            model_id=model_id,
            prompt_version=pv,
            is_truncated=is_trunc,
        )
    if cached_row:
        return SummarizeOutcome(
            summary_id=cached_row.id,
            content=cached_row.content,
            model_id=model_id,
            cached=True,
            is_truncated=is_trunc,
            language=lang,
        )

    try:
        provider = get_summarize_provider(
            model_id, openai_api_key, openai_api_base=openai_api_base
        )
    except MissingApiKeyError:
        raise

    completion = provider.complete(
        system=system,
        user=user_text,
        temperature=settings.summarize_temperature,
        max_tokens=settings.summarize_max_output_tokens,
    )

    usage = {
        "prompt_tokens": completion.prompt_tokens,
        "completion_tokens": completion.completion_tokens,
    }
    row = create_summary(
        db,
        transcript_id=transcript_id,
        model_id=model_id,
        prompt_version=pv,
        is_truncated=is_trunc,
        content=completion.content,
        token_usage=usage,
    )
    return SummarizeOutcome(
        summary_id=row.id,
        content=row.content,
        model_id=model_id,
        cached=False,
        is_truncated=is_trunc,
        language=lang,
    )
