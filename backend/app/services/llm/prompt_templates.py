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


def _language_instruction(output_language: str) -> str:
    """Return a language constraint line for the given BCP-47 target, or empty string."""
    if output_language == "zh-TW":
        return (
            "IMPORTANT: You MUST respond in Traditional Chinese (繁體中文). "
            "Do NOT use Simplified Chinese (简体中文) characters under any circumstances.\n"
        )
    if output_language == "en":
        return "IMPORTANT: You MUST respond in English.\n"
    return ""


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

    # broad_overview requests broad coverage, so allow more targets to ensure
    # enough classification anchors for a comprehensive result.
    targets_count_guidance = (
        "Produce at least 5 targets and no more than 12."
        if intent_type == "broad_overview"
        else "Produce at least 3 targets and no more than 8."
    )

    system = (
        "You are an extraction target analyzer. Given a user's question or instruction "
        "about a video, identify the specific extraction targets: concrete claims, advice, "
        "steps, facts, or examples that would directly satisfy the request.\n\n"
        f"Intent guidance:\n{intent_hint}\n\n"
        "Rules:\n"
        "- Each target must be specific enough that a transcript chunk either contains it "
        "or does not — do not produce vague topic labels.\n"
        f"- {targets_count_guidance}\n"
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
    output_mode: str = "highlights_first",
    output_language: str = "",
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
        output_mode: "full_detail" uses inclusive classification to pass more chunks
            to extraction; "highlights_first" uses strict relevance filtering.

    Returns:
        [system message, user message]
    """
    targets_str = "\n".join(f"- {t}" for t in targets) if targets else "- (none specified)"

    if output_mode == "full_detail":
        relevance_guidance = (
            "Classification guidance (full_detail mode — err toward inclusion):\n"
            "- Label as 'directly_relevant' if the chunk contains any substantive content "
            "that addresses one or more targets.\n"
            "- Label as 'partially_relevant' if the chunk touches any relevant subject matter, "
            "even loosely or briefly.\n"
            "- Reserve 'filler', 'sponsor', 'intro_outro', and 'unrelated' only for chunks "
            "that are genuinely empty of content, commercial, or entirely off-topic."
        )
    else:
        relevance_guidance = (
            "Classification guidance (highlights_first mode — prefer precision):\n"
            "- Label as 'directly_relevant' only if the chunk contains specific evidence "
            "that directly answers one or more targets.\n"
            "- Label as 'partially_relevant' if the chunk has some relevant material but "
            "is mostly off-topic or incomplete.\n"
            "- Label as 'unrelated' if the chunk does not address the targets."
        )

    lang_line = _language_instruction(output_language)
    system = (
        f"{lang_line}"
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
        f"{relevance_guidance}\n\n"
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
    highlight_hints: tuple[str, ...] = (),
    output_mode: str = "highlights_first",
    output_language: str = "",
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
        highlight_hints: Suggested highlight angles from the intent rule.  Used in
            full_detail mode to guide the LLM toward diverse, meaningful highlights.
        output_mode: "full_detail" produces broader coverage with more sections and
            points; "highlights_first" focuses on the most important highlights.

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

    if output_mode == "full_detail":
        # In full_detail mode, do NOT ask the model to generate highlights.
        # Asking for both highlights and comprehensive sections in one pass
        # overloads 7B models — they produce 1 thin section and stop.
        # Highlights are derived from sections programmatically after extraction.
        depth_instructions = (
            "Coverage requirements (full_detail mode):\n"
            "- Set `highlights` to an empty array []. Do not generate highlights — "
            "they will be derived from sections automatically.\n"
            "- Focus all effort on producing comprehensive sections.\n"
            "- Create one section per distinct topic area covered by the chunks; "
            "use as many sections as the content genuinely supports.\n"
            "- Section titles must name the specific content found — derive the title "
            "from what the chunks actually discuss, not a generic label.\n"
            "- Within each section, include every relevant supporting point the content provides.\n"
            "- Include supporting_script for the 1–2 chunks per section that best illustrate "
            "the content.\n"
            "- Favour coverage and completeness over brevity.\n"
            "- Only create a section if the chunks contain genuine evidence for it.\n"
        )
    else:
        depth_instructions = (
            "Coverage requirements (highlights_first mode):\n"
            "- Produce the 3–5 most important highlights as the primary output.\n"
            "- For EACH highlight, create exactly one matching section that expands it:\n"
            "  * The section title must match the highlight title exactly.\n"
            "  * The section points provide the detailed evidence behind that highlight.\n"
            "  * Include supporting_script for the 1–2 chunks that best support the highlight.\n"
            "- Do not create sections that have no corresponding highlight.\n"
            "- Focus on the highest-impact, most specific evidence rather than exhaustive coverage.\n"
        )

    # Schema is placed FIRST so small models see it before any other instruction.
    required_schema = (
        'REQUIRED OUTPUT FORMAT — you MUST use exactly these two top-level keys:\n'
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
        '}\n'
        'Do NOT invent other top-level keys. Output ONLY this JSON — no prose, no explanation.\n'
    )

    lang_line = _language_instruction(output_language)
    system = (
        f"{required_schema}\n"
        f"{lang_line}"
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
        f"{depth_instructions}\n"
        f"{section_hints_block}"
    )

    # The closing instruction must match the mode.  For full_detail, "extract only
    # what directly satisfies" conflicts with comprehensive coverage and causes
    # 7B models to return empty arrays for vague prompts.
    if output_mode == "full_detail":
        closing_instruction = (
            "Extract comprehensive evidence from the provided chunks to address the "
            "request as thoroughly as the content allows. Respond with JSON only."
        )
    else:
        closing_instruction = (
            "Extract only the most important content that directly satisfies the "
            "request. Respond with JSON only."
        )

    user = (
        f'User request: "{user_prompt}"\n\n'
        f"Extraction targets:\n{targets_str}\n\n"
        f"Relevant transcript chunks:\n{chunks_str}\n\n"
        f"{closing_instruction}"
    )

    return [
        LLMMessage(role="system", content=system),
        LLMMessage(role="user", content=user),
    ]


def build_full_transcript_messages(
    user_prompt: str,
    all_chunks: list[dict],
    output_language: str = "",
) -> list[LLMMessage]:
    """Build messages to process the COMPLETE video transcript in one LLM call.

    Unlike build_extraction_messages (which receives only pre-filtered chunks),
    this function receives every chunk in timestamp order.  The LLM is asked to
    cover the whole video rather than focus on a narrow keyword match.

    Use this for 'full_transcript' output_mode jobs — broad summaries and
    open-ended Q&A where no content should be excluded up front.

    Each dict in all_chunks must contain:
        chunk_id, text, timestamp_start, timestamp_end

    Required output schema is identical to build_extraction_messages so that
    the existing result rendering pipeline works without changes.

    Args:
        user_prompt: The user's original prompt (question or summary request).
        all_chunks: Every chunk for this transcript, ordered by start_seconds.
        output_language: BCP-47 code for LLM output language (e.g. "zh-TW").

    Returns:
        [system message, user message]
    """
    lang_line = _language_instruction(output_language)

    # Same schema block used in build_extraction_messages — keeps UI compatible.
    required_schema = (
        'REQUIRED OUTPUT FORMAT — you MUST use exactly these two top-level keys:\n'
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
        '}\n'
        'Do NOT invent other top-level keys. Output ONLY this JSON — no prose, no explanation.\n'
    )

    chunk_parts: list[str] = []
    for c in all_chunks:
        chunk_parts.append(
            f"[{c['chunk_id']}] {c['timestamp_start']} \u2192 {c['timestamp_end']}\n{c['text']}"
        )
    chunks_str = "\n\n".join(chunk_parts)

    system = (
        f"{required_schema}\n"
        f"{lang_line}"
        "You are a comprehensive video analyst. The complete transcript of a YouTube video "
        "is provided below in timestamp order. Read the ENTIRE transcript before responding.\n\n"
        "Your task:\n"
        "- If the user asks a question: answer it thoroughly using evidence from across the "
        "whole video, not just the beginning.\n"
        "- If the user asks for a summary: cover ALL major topics in the video, including "
        "topics that appear later in the video.\n\n"
        "Rules:\n"
        "- Create one section per distinct topic area — use as many sections as the content "
        "genuinely supports.\n"
        "- Every section point must reference a specific chunk_id and timestamp.\n"
        "- Highlights should capture the most important takeaways across the whole video.\n"
        "- supporting_script text should preserve the speaker's phrasing as closely as possible.\n"
        "- Only use content from the transcript — do not hallucinate or add external information.\n"
        "- Favour completeness and coverage over brevity.\n"
    )

    user = (
        f'User request: "{user_prompt}"\n\n'
        f"Complete transcript ({len(all_chunks)} chunks):\n{chunks_str}\n\n"
        "Read the entire transcript above, then respond with JSON only."
    )

    return [
        LLMMessage(role="system", content=system),
        LLMMessage(role="user", content=user),
    ]
