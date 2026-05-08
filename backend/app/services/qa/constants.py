"""Q&A prompts and refusal sentinel — single source of truth for M4."""

QA_REFUSAL_SENTINEL = "The video does not contain this information."

QA_SYSTEM_PROMPT = (
    "You are a precise data extractor. Answer the user's question using ONLY "
    "the provided transcript. If the answer is not contained within the transcript, "
    f"reply exactly with '{QA_REFUSAL_SENTINEL}' "
    "Do not use outside knowledge."
)
