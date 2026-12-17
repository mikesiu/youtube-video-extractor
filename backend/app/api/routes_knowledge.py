from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from ..db import schemas
from ..dependencies import get_db
from ..services.knowledge.knowledge_service import generate_knowledge_document
from ..services.llm_v2.exceptions import (
    MissingApiKeyError,
    OpenAiUpstreamError,
    UnknownModelError,
    http_status_for_openai_upstream,
)
from ..services.summarization.errors import TranscriptNotFoundError

router = APIRouter()


@router.post(
    "/transcripts/{transcript_id}/knowledge",
    response_model=schemas.KnowledgeResponse,
)
def post_knowledge(
    transcript_id: str,
    body: schemas.KnowledgeRequest,
    db: Session = Depends(get_db),
) -> schemas.KnowledgeResponse:
    try:
        out = generate_knowledge_document(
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

    return schemas.KnowledgeResponse(
        knowledge_id=out.knowledge_id,
        content=out.content,
        model_id=out.model_id,
        cached=out.cached,
        is_truncated=out.is_truncated,
        language=out.language,
    )
