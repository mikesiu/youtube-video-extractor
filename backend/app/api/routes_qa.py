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
from ..services.qa.errors import TranscriptTooLongError
from ..services.qa.qa_service import ask_transcript
from ..services.summarization.errors import TranscriptNotFoundError

router = APIRouter()


@router.post(
    "/transcripts/{transcript_id}/qa",
    response_model=schemas.QaResponse,
)
def post_qa(
    transcript_id: str,
    body: schemas.QaRequest,
    db: Session = Depends(get_db),
) -> schemas.QaResponse:
    try:
        out = ask_transcript(
            db,
            transcript_id=transcript_id,
            question=body.question,
            model_id=body.model_id,
            openai_api_key=body.openai_api_key,
            openai_api_base=body.openai_api_base,
        )
    except TranscriptNotFoundError:
        raise HTTPException(status_code=404, detail="transcript_not_found") from None
    except MissingApiKeyError:
        raise HTTPException(status_code=400, detail="missing_api_key") from None
    except UnknownModelError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except TranscriptTooLongError as exc:
        raise HTTPException(
            status_code=422,
            detail={
                "code": "transcript_too_long",
                "estimated_prompt_tokens": exc.estimated_prompt_tokens,
                "limit": exc.limit,
            },
        ) from None
    except OpenAiUpstreamError as exc:
        raise HTTPException(
            status_code=http_status_for_openai_upstream(exc.status_code),
            detail={
                "code": "openai_upstream_error",
                "openai_status": exc.status_code,
                "message": exc.message,
            },
        ) from None

    usage = None
    if out.token_usage:
        usage = schemas.QaTokenUsage(
            input=out.token_usage["input"],
            output=out.token_usage["output"],
        )

    return schemas.QaResponse(
        answer=out.answer,
        model_id=out.model_id,
        token_usage=usage,
        refused=out.refused,
        retrieval_used=out.retrieval_used,
    )
