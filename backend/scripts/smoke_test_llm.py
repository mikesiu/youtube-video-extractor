from app.services.llm.ollama_client import get_llm_provider
from app.services.llm.extraction_service import ExtractionService
from app.services.llm.classification_service import ClassificationService
from app.services.retrieval.types import RetrievalResult


def main() -> None:
    provider = get_llm_provider("qwen2.5-7b-instruct")

    extraction_service = ExtractionService(provider)
    classification_service = ClassificationService(provider)

    print("=== Prompt analysis ===")
    analysis = extraction_service.analyze_prompt(
        "Extract all advice about finding the key of a song and ignore sponsor messages."
    )
    print(analysis)

    print("\n=== Chunk classification ===")

    chunk = RetrievalResult(
        chunk_db_id="1",
        chunk_logical_id="chunk_001",
        transcript_id="tx1",
        start_seconds=120.0,
        end_seconds=145.0,
        text=(
            "To find the key of a song, first identify the note that feels like home. "
            "Then test whether the melody resolves naturally to that note."
        ),
        translated_text=None,
        score=1.0,
        method="keyword",
    )

    results = classification_service.classify_chunks(
        user_prompt="Find advice about determining the key of a song",
        targets=["finding the key of a song"],
        chunks=[chunk],
    )

    for result in results:
        print(result)


if __name__ == "__main__":
    main()