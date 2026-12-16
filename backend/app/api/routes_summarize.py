from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from ..db import schemas
from ..dependencies import get_db
from ..services.llm_v2.exceptions import (
    MissingApiKeyError,
    OpenAiUpstreamError,
    UnknownModelError,
    http_status_for_openai_upstream,
)
from ..services.summarization.errors import TranscriptNotFoundError
from ..services.summarization.summarize_service import summarize_transcript

router = APIRouter()


@router.post(
    "/transcripts/{transcript_id}/summarize",
    response_model=schemas.SummarizeResponse,
)
def post_summarize(
    transcript_id: str,
    body: schemas.SummarizeRequest,
    db: Session = Depends(get_db),
) -> schemas.SummarizeResponse:
    try:
        out = summarize_transcript(
            db,
            transcript_id=transcript_id,
            model_id=body.model_id,
            openai_api_key=body.openai_api_key,
            openai_api_base=body.openai_api_base,
            language=body.language,
        )
    except TranscriptNotFoundError:
        raise HTTPException(status_code=404, detail="transcript_not_found") from None
    except MissingApiKeyError:
        raise HTTPException(status_code=400, detail="missing_api_key") from None
    except UnknownModelError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except OpenAiUpstreamError as exc:
        raise HTTPException(
            status_code=http_status_for_openai_upstream(exc.status_code),
            detail={
                "code": "openai_upstream_error",
                "openai_status": exc.status_code,
                "message": exc.message,
            },
        ) from None

    return schemas.SummarizeResponse(
        summary_id=out.summary_id,
        content=out.content,
        model_id=out.model_id,
        cached=out.cached,
        is_truncated=out.is_truncated,
        language=out.language,
    )


@router.get(
    "/summaries/{summary_id}",
    response_model=schemas.SummaryDetailResponse,
)
def get_summary(
    summary_id: str,
    db: Session = Depends(get_db),
) -> schemas.SummaryDetailResponse:
    from ..db.models import Summary

    row = db.query(Summary).filter(Summary.id == summary_id).first()
    if row is None:
        raise HTTPException(status_code=404, detail="summary_not_found")
    return schemas.SummaryDetailResponse(
        content=row.content,
        model_id=row.model_id,
        created_at=row.created_at,
        is_truncated=row.is_truncated,
    )
