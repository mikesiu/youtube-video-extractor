"""Prompt template builders for the LLM layer.

All functions are pure — no network calls.  Each returns a list[LLMMessage]
ready to pass directly to LLMProvider.chat().

intent_rules is imported for its static rule data (expansion questions, section
hints).  It makes no network calls and has no circular dependencies.

Three templates:
  1. build_prompt_analysis_messages   — extract structured targets from a user prompt
  2. build_chunk_classification_messages — label one transcript chunk
  3. build_extraction_messages         — generate highlights + sections from relevant chunks
"""

from .base import LLMMessage
from .intent_rules import get_intent_rule


def build_prompt_analysis_messages(
    user_prompt: str,
    intent_type: str = "general",
) -> list[LLMMessage]:
    """Build messages to extract structured extraction targets from the user's prompt.

    Required output schema:
        {
          "targets": ["<specific thing to extract>", ...],
          "exclusions": ["<things to skip>", ...],
          "intent_summary": "<one sentence>"
        }

    Args:
        user_prompt: The (possibly normalized/expanded) prompt to analyze.
        intent_type: Detected intent category from intent_rules.detect_intents().
            Used to select intent-specific expansion question guidance.

    Returns:
        [system message, user message]
    """
    rule = get_intent_rule(intent_type)
    # Format each expansion question as a bullet point for the system message.
    intent_hint_lines = "\n".join(f"  - {q}" for q in rule.expansion_questions)
    intent_hint = (
        f"The detected intent is '{intent_type}'. "
        f"Generate targets that address these specific questions:\n{intent_hint_lines}"
    )

    system = (
        "You are an extraction target analyzer. Given a user's question or instruction "
        "about a video, identify the specific extraction targets: concrete claims, advice, "
        "steps, facts, or examples that would directly satisfy the request.\n\n"
        f"Intent guidance:\n{intent_hint}\n\n"
        "Rules:\n"
        "- Each target must be specific enough that a transcript chunk either contains it "
        "or does not — do not produce vague topic labels.\n"
        "- Produce at least 3 targets and no more than 8.\n"
        "- Exclusions are types of content to skip (e.g. sponsorships, channel intros, "
        "off-topic tangents).\n"
        "- intent_summary is a single sentence describing what the user wants.\n\n"
        "You must output ONLY valid JSON with this exact structure:\n"
        '{\n'
        '  "targets": ["<specific thing to look for>", ...],\n'
        '  "exclusions": ["<things to skip>", ...],\n'
        '  "intent_summary": "<one sentence>"\n'
        '}'
    )

    user = (
        f'Analyze this extraction request and identify specific targets:\n\n'
        f'"{user_prompt}"\n\n'
        f"Respond with JSON only."
    )

    return [
        LLMMessage(role="system", content=system),
        LLMMessage(role="user", content=user),
    ]


def build_chunk_classification_messages(
    user_prompt: str,
    targets: list[str],
    chunk_text: str,
    chunk_id: str,
    timestamp_start: str,
    timestamp_end: str,
) -> list[LLMMessage]:
    """Build messages to classify a single transcript chunk.

    Required output schema:
        {
          "chunk_id": "<the chunk_id provided>",
          "label": "<directly_relevant|partially_relevant|filler|sponsor|intro_outro|unrelated>",
          "confidence": <float 0.0–1.0>,
          "matched_targets": ["<targets this chunk addresses>"],
          "reasons": ["<brief reason for this classification>"]
        }

    Args:
        user_prompt: The normalized prompt (from PromptAnalysis.normalized_prompt).
        targets: Specific extraction targets from prompt analysis.
        chunk_text: The transcript text of this chunk.
        chunk_id: Logical chunk identifier (e.g. "chunk_00003").
        timestamp_start: Formatted start time (e.g. "00:02:31").
        timestamp_end: Formatted end time (e.g. "00:03:10").

    Returns:
        [system message, user message]
    """
    targets_str = "\n".join(f"- {t}" for t in targets) if targets else "- (none specified)"

    system = (
        "You are a transcript chunk classifier. Determine whether a chunk of transcript "
        "text contains direct evidence for the user's extraction targets.\n\n"
        "Labels:\n"
        "- directly_relevant: chunk contains specific evidence, steps, advice, or facts "
        "that directly answer one or more targets\n"
        "- partially_relevant: chunk contains some relevant material but is mostly "
        "off-topic or incomplete\n"
        "- filler: generic transitions, verbal tics (um/uh), repetition, or empty speech\n"
        "- sponsor: product sponsorship, ad read, or promotional content\n"
        "- intro_outro: channel intro, outro, subscribe reminders, or off-topic framing\n"
        "- unrelated: content that has nothing to do with the targets\n\n"
        "This is NOT summarization. Label based on whether the chunk contains direct "
        "evidence, not whether it is generally related to the topic.\n\n"
        "You must output ONLY valid JSON with this exact structure:\n"
        '{\n'
        '  "chunk_id": "<the chunk_id you were given>",\n'
        '  "label": "<one of the labels above>",\n'
        '  "confidence": <float 0.0 to 1.0>,\n'
        '  "matched_targets": ["<targets this chunk addresses>"],\n'
        '  "reasons": ["<brief reason for this classification>"]\n'
        '}'
    )

    user = (
        f'User request: "{user_prompt}"\n\n'
        f"Extraction targets:\n{targets_str}\n\n"
        f"Chunk ID: {chunk_id}\n"
        f"Timestamp: {timestamp_start} \u2192 {timestamp_end}\n"
        f'Transcript text:\n"""\n{chunk_text}\n"""\n\n'
        f"Classify this chunk and respond with JSON only."
    )

    return [
        LLMMessage(role="system", content=system),
        LLMMessage(role="user", content=user),
    ]


def build_extraction_messages(
    user_prompt: str,
    targets: list[str],
    classified_chunks: list[dict],
    section_hints: tuple[str, ...] = (),
) -> list[LLMMessage]:
    """Build messages to generate highlights and sections from relevant chunks.

    Each dict in classified_chunks must contain:
        chunk_id, text, timestamp_start, timestamp_end, label

    Required output schema:
        {
          "highlights": [
            {
              "title": "<short headline>",
              "timestamp": "<hh:mm:ss>",
              "summary": "<one sentence of direct evidence>",
              "chunk_ids": ["<chunk_id>"]
            }
          ],
          "sections": [
            {
              "title": "<section topic>",
              "points": [
                { "timestamp": "<hh:mm:ss>", "detail": "<specific evidence>" }
              ],
              "supporting_script": [
                {
                  "chunk_id": "<chunk_id>",
                  "timestamp_start": "<hh:mm:ss>",
                  "timestamp_end": "<hh:mm:ss>",
                  "text": "<verbatim or near-verbatim excerpt>"
                }
              ]
            }
          ]
        }

    Args:
        user_prompt: The normalized prompt for LLM context.
        targets: Specific extraction targets from prompt analysis.
        classified_chunks: List of relevant chunks to extract from.
        section_hints: Suggested section titles from the intent rule.  Injected
            as advisory guidance — the LLM may deviate if the content warrants it.

    Returns:
        [system message, user message]
    """
    targets_str = "\n".join(f"- {t}" for t in targets) if targets else "- (none specified)"

    chunk_parts: list[str] = []
    for c in classified_chunks:
        chunk_parts.append(
            f"[{c['chunk_id']}] {c['timestamp_start']} \u2192 {c['timestamp_end']}\n{c['text']}"
        )
    chunks_str = "\n\n".join(chunk_parts)

    section_hints_block = ""
    if section_hints:
        hints_list = "\n".join(f"  - {h}" for h in section_hints)
        section_hints_block = (
            f"\nSuggested section structure (use only if supported by the chunks; "
            f"omit or rename sections with no evidence):\n{hints_list}\n"
        )

    system = (
        "You are a precision video content extractor. Extract specific evidence from the "
        "provided transcript chunks that directly answers the user's request.\n\n"
        "Rules:\n"
        "- Do NOT produce a generic summary of the video\n"
        "- Only use content from the provided chunks — do not hallucinate or add information "
        "not present in the text\n"
        "- Every highlight and section point must reference a specific chunk_id and timestamp\n"
        "- supporting_script text should preserve the speaker's phrasing as closely as possible\n"
        "- If the chunks do not contain enough evidence for a target, omit that target rather "
        "than fabricating content\n"
        f"{section_hints_block}\n"
        "You must output ONLY valid JSON with this exact structure:\n"
        '{\n'
        '  "highlights": [\n'
        '    {\n'
        '      "title": "<short headline>",\n'
        '      "timestamp": "<hh:mm:ss>",\n'
        '      "summary": "<one sentence of direct evidence from the chunk>",\n'
        '      "chunk_ids": ["<chunk_id>"]\n'
        '    }\n'
        '  ],\n'
        '  "sections": [\n'
        '    {\n'
        '      "title": "<section topic>",\n'
        '      "points": [\n'
        '        { "timestamp": "<hh:mm:ss>", "detail": "<specific evidence>" }\n'
        '      ],\n'
        '      "supporting_script": [\n'
        '        {\n'
        '          "chunk_id": "<chunk_id>",\n'
        '          "timestamp_start": "<hh:mm:ss>",\n'
        '          "timestamp_end": "<hh:mm:ss>",\n'
        '          "text": "<verbatim or near-verbatim excerpt>"\n'
        '        }\n'
        '      ]\n'
        '    }\n'
        '  ]\n'
        '}'
    )

    user = (
        f'User request: "{user_prompt}"\n\n'
        f"Extraction targets:\n{targets_str}\n\n"
        f"Relevant transcript chunks:\n{chunks_str}\n\n"
        f"Extract only what directly satisfies the request. Respond with JSON only."
    )

    return [
        LLMMessage(role="system", content=system),
        LLMMessage(role="user", content=user),
    ]
