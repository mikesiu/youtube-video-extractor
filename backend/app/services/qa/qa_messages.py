"""Shared Q&A user message shape (avoids import cycles between qa_service and bm25)."""


def build_qa_user_message(transcript_lines: list[str], question: str) -> str:
    body = "\n".join(transcript_lines)
    return f"Transcript:\n{body}\n\nQuestion: {question.strip()}"
