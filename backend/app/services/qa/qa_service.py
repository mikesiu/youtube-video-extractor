from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy.orm import Session, joinedload

from ...config import get_settings
from ...db.models import Transcript
from ..llm_v2.exceptions import MissingApiKeyError, UnknownModelError
from ..llm_v2.router import get_summarize_provider, openai_api_model_for
from ..summarization.errors import TranscriptNotFoundError
from ..summarization.token_count import count_tokens_openai, count_tokens_ollama_heuristic
from ..transcription.timestamp_format import format_display_timestamp
from .bm25_retrieval import select_lines_bm25
from .constants import QA_REFUSAL_SENTINEL
from .errors import TranscriptTooLongError
from .qa_messages import build_qa_user_message


@dataclass
class QaOutcome:
    answer: str
    model_id: str
    token_usage: dict[str, int] | None
    refused: bool
    retrieval_used: bool


def _is_refusal(answer: str) -> bool:
    return answer.strip() == QA_REFUSAL_SENTINEL


def ask_transcript(
    db: Session,
    *,
    transcript_id: str,
    question: str,
    model_id: str,
    openai_api_key: str | None,
    openai_api_base: str | None = None,
) -> QaOutcome:
    settings = get_settings()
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

    system = settings.qa_system_prompt

    if model_id.startswith("openai/"):
        api_model = openai_api_model_for(model_id)

        def count_fn(text: str) -> int:
            return count_tokens_openai(text, api_model)

        context_limit = settings.openai_max_context_tokens
    else:
        count_fn = count_tokens_ollama_heuristic
        context_limit = settings.ollama_num_ctx

    system_tok = count_fn(system)
    reserve_out = settings.qa_max_output_tokens
    margin = settings.qa_token_safety_margin
    input_budget = max(0, context_limit - reserve_out - margin)
    user_content_budget = input_budget - system_tok
    if user_content_budget < 32:
        raise TranscriptTooLongError(
            estimated_prompt_tokens=system_tok,
            limit=input_budget,
        )

    full_user = build_qa_user_message(lines, question)
    if count_fn(full_user) <= user_content_budget:
        user_text = full_user
        retrieval_used = False
    else:
        selected = select_lines_bm25(
            lines,
            question,
            count_tokens=count_fn,
            max_user_tokens=user_content_budget,
            top_n=settings.qa_bm25_top_n,
            neighbor_radius=settings.qa_bm25_neighbor_radius,
        )
        user_text = build_qa_user_message(selected, question)
        retrieval_used = True
        if count_fn(user_text) > user_content_budget:
            raise TranscriptTooLongError(
                estimated_prompt_tokens=count_fn(user_text),
                limit=user_content_budget,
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
        temperature=settings.qa_temperature,
        max_tokens=settings.qa_max_output_tokens,
    )

    answer = completion.content
    usage: dict[str, int] | None = None
    if completion.prompt_tokens is not None and completion.completion_tokens is not None:
        usage = {
            "input": completion.prompt_tokens,
            "output": completion.completion_tokens,
        }

    return QaOutcome(
        answer=answer,
        model_id=model_id,
        token_usage=usage,
        refused=_is_refusal(answer),
        retrieval_used=retrieval_used,
    )
