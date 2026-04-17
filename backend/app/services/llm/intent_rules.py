from __future__ import annotations

from dataclasses import dataclass, field
from typing import Pattern
import re


@dataclass(frozen=True)
class IntentRule:
    name: str
    patterns: tuple[Pattern[str], ...]
    expansion_questions: tuple[str, ...]
    section_hints: tuple[str, ...]
    highlight_hints: tuple[str, ...] = ()
    keywords_for_retrieval: tuple[str, ...] = ()
    allow_secondary: bool = True


def _rx(pattern: str) -> Pattern[str]:
    return re.compile(pattern, re.IGNORECASE | re.UNICODE)


INTENT_RULES: tuple[IntentRule, ...] = (
    IntentRule(
        name="comparison",
        patterns=(
            _rx(r"\bcompare\b"),
            _rx(r"\bcomparison\b"),
            _rx(r"\bversus\b|\bvs\.?\b"),
            _rx(r"\bdifference(s)?\b"),
            _rx(r"\bbetter than\b|\bwhich is better\b"),
            # Chinese patterns
            _rx(r"比較|對比|區別|差異|哪個好|哪個更好|vs|versus"),
        ),
        expansion_questions=(
            "What items, tools, models, or approaches are being compared?",
            "What similarities and differences are mentioned?",
            "What strengths, weaknesses, or trade-offs are described for each one?",
            "Does the speaker state a preference, ranking, or conclusion?",
            "What evidence is given for why one option may be better for a certain use case?",
        ),
        section_hints=(
            "Comparison overview",
            "Strengths",
            "Weaknesses",
            "Trade-offs",
            "Best fit by use case",
        ),
        highlight_hints=(
            "Most important comparison takeaway",
            "Best-performing option mentioned",
            "Biggest trade-off mentioned",
        ),
        keywords_for_retrieval=(
            "compare",
            "versus",
            "strengths",
            "weaknesses",
            "trade-offs",
            "better",
            "worse",
            "best fit",
        ),
    ),
    IntentRule(
        name="recommendation",
        patterns=(
            _rx(r"\brecommend\b|\brecommendation\b"),
            _rx(r"\bwhich should i use\b"),
            _rx(r"\bwhich one should i choose\b"),
            _rx(r"\bbest\b.*\bfor\b"),
            _rx(r"\bworth it\b"),
            # Chinese patterns
            _rx(r"推薦|建議|應該用|應該選|哪個適合|值得"),
        ),
        expansion_questions=(
            "What option is recommended or preferred?",
            "For whom or for what use case is it recommended?",
            "What reasons or evidence support the recommendation?",
            "What caveats, limitations, or alternatives are mentioned?",
        ),
        section_hints=(
            "Recommended option",
            "Why it is recommended",
            "Who it is best for",
            "Caveats and alternatives",
        ),
        highlight_hints=(
            "Top recommendation",
            "Best choice for a specific use case",
        ),
        keywords_for_retrieval=(
            "recommend",
            "best",
            "worth it",
            "choose",
            "preference",
            "best for",
        ),
    ),
    IntentRule(
        name="how_to",
        patterns=(
            _rx(r"\bhow to\b"),
            _rx(r"\bhow do i\b|\bhow do you\b"),
            _rx(r"\bsetup\b|\bset up\b"),
            _rx(r"\binstall\b|\binstallation\b"),
            _rx(r"\bconfigure\b|\bconfiguration\b"),
            # Chinese patterns
            _rx(r"如何|怎麼|怎樣|怎麽|點樣|設置|安裝|配置|教學"),
        ),
        expansion_questions=(
            "What steps or instructions are described?",
            "What prerequisites, tools, or dependencies are required?",
            "What warnings, caveats, or failure points are mentioned?",
            "What outcome is expected when the steps are completed?",
        ),
        section_hints=(
            "Prerequisites",
            "Steps",
            "Warnings and caveats",
            "Expected result",
        ),
        highlight_hints=(
            "Most important setup step",
            "Critical prerequisite",
            "Main warning",
        ),
        keywords_for_retrieval=(
            "how to",
            "setup",
            "install",
            "configure",
            "steps",
            "requirements",
            "warning",
        ),
    ),
    IntentRule(
        name="steps",
        patterns=(
            _rx(r"\bsteps\b"),
            _rx(r"\bprocess\b"),
            _rx(r"\bworkflow\b"),
            _rx(r"\bchecklist\b"),
            _rx(r"\bwalkthrough\b"),
        ),
        expansion_questions=(
            "What is the process or workflow being described?",
            "What are the steps in order?",
            "Which steps are optional or conditional?",
            "What checkpoints indicate success or progress?",
        ),
        section_hints=(
            "Process overview",
            "Ordered steps",
            "Optional steps",
            "Checkpoints",
        ),
        highlight_hints=(
            "Most important step",
            "Key checkpoint",
        ),
        keywords_for_retrieval=(
            "steps",
            "process",
            "workflow",
            "checklist",
            "walkthrough",
            "sequence",
        ),
    ),
    IntentRule(
        name="pros_cons",
        patterns=(
            _rx(r"\bpros and cons\b"),
            _rx(r"\bpros\b|\bcons\b"),
            _rx(r"\bstrength(s)?\b"),
            _rx(r"\bweakness(es)?\b"),
            _rx(r"\badvantage(s)?\b|\bdisadvantage(s)?\b"),
        ),
        expansion_questions=(
            "What strengths, benefits, or advantages are mentioned?",
            "What weaknesses, drawbacks, or limitations are mentioned?",
            "Under what conditions do these pros and cons matter most?",
        ),
        section_hints=(
            "Strengths",
            "Weaknesses",
            "Trade-offs in context",
        ),
        highlight_hints=(
            "Main strength",
            "Main weakness",
        ),
        keywords_for_retrieval=(
            "pros",
            "cons",
            "strengths",
            "weaknesses",
            "advantages",
            "disadvantages",
            "limitations",
        ),
    ),
    IntentRule(
        name="mistakes",
        patterns=(
            _rx(r"\bmistake(s)?\b"),
            _rx(r"\bpitfall(s)?\b"),
            _rx(r"\bwhat went wrong\b"),
            _rx(r"\bavoid\b"),
            _rx(r"\bproblem(s)?\b"),
            _rx(r"\berror(s)?\b"),
        ),
        expansion_questions=(
            "What mistakes, pitfalls, or errors are mentioned?",
            "What causes or triggers them?",
            "How can they be prevented or corrected?",
            "What warning signs are described?",
        ),
        section_hints=(
            "Common mistakes",
            "Causes",
            "How to avoid them",
            "How to fix them",
        ),
        highlight_hints=(
            "Most important pitfall",
            "Biggest mistake to avoid",
        ),
        keywords_for_retrieval=(
            "mistake",
            "pitfall",
            "avoid",
            "error",
            "problem",
            "fix",
            "warning",
        ),
    ),
    IntentRule(
        name="review",
        patterns=(
            _rx(r"\breview\b"),
            _rx(r"\bevaluate\b|\bevaluation\b"),
            _rx(r"\bimpression(s)?\b"),
            _rx(r"\bhow good\b"),
            _rx(r"\bverdict\b"),
        ),
        expansion_questions=(
            "How is the tool, model, or item evaluated overall?",
            "What evidence supports the evaluation?",
            "What strengths and weaknesses are highlighted?",
            "What is the overall verdict or takeaway?",
        ),
        section_hints=(
            "Overview",
            "Strengths",
            "Weaknesses",
            "Verdict",
        ),
        highlight_hints=(
            "Overall verdict",
            "Strongest positive",
            "Biggest limitation",
        ),
        keywords_for_retrieval=(
            "review",
            "evaluation",
            "impression",
            "verdict",
            "performance",
            "quality",
        ),
    ),
    IntentRule(
        name="pricing_value",
        patterns=(
            _rx(r"\bprice\b|\bpricing\b"),
            _rx(r"\bcost\b"),
            _rx(r"\bcheap\b|\bexpensive\b"),
            _rx(r"\bvalue\b"),
            _rx(r"\bworth it\b"),
            _rx(r"\bbudget\b"),
        ),
        expansion_questions=(
            "What pricing, cost, or token usage information is mentioned?",
            "What value judgment is made relative to quality or performance?",
            "Which option seems cheapest, most expensive, or best value?",
            "What trade-offs are described between cost and capability?",
        ),
        section_hints=(
            "Cost information",
            "Value for money",
            "Cheap vs expensive trade-offs",
        ),
        highlight_hints=(
            "Best value option",
            "Cheapest useful option",
            "Most expensive but strongest option",
        ),
        keywords_for_retrieval=(
            "price",
            "pricing",
            "cost",
            "token",
            "budget",
            "value",
            "worth it",
            "cheap",
            "expensive",
        ),
    ),
    IntentRule(
        name="features_capabilities",
        patterns=(
            _rx(r"\bfeature(s)?\b"),
            _rx(r"\bcapabilit(y|ies)\b"),
            _rx(r"\bwhat can it do\b"),
            _rx(r"\bfunction(s)?\b"),
            _rx(r"\bsupport(s|ed)?\b"),
        ),
        expansion_questions=(
            "What features or capabilities are mentioned?",
            "Which features belong to which tool, model, or option?",
            "What capability limits or missing features are mentioned?",
        ),
        section_hints=(
            "Key features",
            "Capabilities by item",
            "Limits or missing capabilities",
        ),
        highlight_hints=(
            "Most important capability",
            "Most notable missing feature",
        ),
        keywords_for_retrieval=(
            "features",
            "capabilities",
            "supports",
            "functions",
            "can do",
            "limitations",
        ),
    ),
    # broad_overview is placed after all specific intents so that specific intents
    # (comparison, how_to, steps, etc.) always take priority as the primary intent.
    # broad_overview only becomes primary when no specific intent matches.
    # It CAN appear as a secondary intent to complement specific intents.
    IntentRule(
        name="broad_overview",
        patterns=(
            _rx(r"\bdetails?\s+of\b"),
            _rx(r"\bfull\s+(detail|breakdown|overview|content|summary)\b"),
            _rx(r"\bdetailed\s+breakdown\b"),
            _rx(r"\btell\s+me\s+(everything|all)\b"),
            _rx(r"\bwhat\s+(is|was|does)\s+(the\s+)?video\s+(about|cover|say|discuss|explain)\b"),
            _rx(r"\bsummariz(e|ing)\b|\bsummarise\b"),
            _rx(r"\boverview\b"),
            _rx(r"\bcover\s+(everything|all)\b"),
            _rx(r"\beverything\s+(mentioned|covered|discussed|said|in\s+the\s+video)\b"),
            _rx(r"\bwhat\s+happened\b"),
            _rx(r"\bprovide\s+(the\s+)?(detail|content|breakdown|overview)\b"),
            _rx(r"\bfull\s+picture\b"),
            _rx(r"\bgive\s+me\s+(all|everything)\b"),
        ),
        expansion_questions=(
            "What are the main topics, themes, and subject areas covered in the video?",
            "What specific claims, facts, demonstrations, or examples are presented?",
            "What is the sequence and progression of the content?",
            "What practical advice, instructions, or recommendations are given?",
            "What concrete evidence, numbers, data points, or demonstrations are provided?",
            "What conclusions, takeaways, or final recommendations are stated?",
        ),
        section_hints=(
            "Introduction and context",
            "Main topics covered",
            "Key claims and evidence",
            "Practical details and examples",
            "Conclusions and takeaways",
        ),
        highlight_hints=(
            "Most important finding or claim",
            "Most actionable insight",
            "Core conclusion",
        ),
        keywords_for_retrieval=(
            "overview",
            "details",
            "explain",
            "describe",
            "discuss",
            "demonstrate",
            "main point",
            "key",
            "summary",
        ),
    ),
    IntentRule(
        name="general",
        patterns=(),
        expansion_questions=(
            "What concrete advice, facts, claims, or comparisons are most relevant to the topic?",
            "What practical takeaways are stated directly in the video?",
            "What parts are filler, sponsor content, or unrelated and should be ignored?",
        ),
        section_hints=(
            "Main takeaways",
            "Relevant evidence",
        ),
        highlight_hints=(
            "Top takeaway",
        ),
        keywords_for_retrieval=(
            "advice",
            "facts",
            "comparison",
            "takeaways",
        ),
        allow_secondary=False,
    ),
)


@dataclass(frozen=True)
class IntentDetectionResult:
    primary_intent: str
    secondary_intents: tuple[str, ...] = field(default_factory=tuple)


def detect_intents(prompt: str) -> IntentDetectionResult:
    text = prompt.strip().lower()
    if not text:
        return IntentDetectionResult(primary_intent="general")

    matched: list[str] = []
    for rule in INTENT_RULES:
        if rule.name == "general":
            continue
        if any(pattern.search(text) for pattern in rule.patterns):
            matched.append(rule.name)

    if not matched:
        return IntentDetectionResult(primary_intent="general")

    primary = matched[0]
    secondary = tuple(name for name in matched[1:] if name != primary)
    return IntentDetectionResult(primary_intent=primary, secondary_intents=secondary)


def get_intent_rule(name: str) -> IntentRule:
    for rule in INTENT_RULES:
        if rule.name == name:
            return rule
    return next(rule for rule in INTENT_RULES if rule.name == "general")


def build_normalized_prompt(user_prompt: str) -> tuple[IntentDetectionResult, str]:
    detection = detect_intents(user_prompt)

    primary_rule = get_intent_rule(detection.primary_intent)
    secondary_rules = [get_intent_rule(name) for name in detection.secondary_intents[:2]]

    questions: list[str] = list(primary_rule.expansion_questions)
    for rule in secondary_rules:
        for q in rule.expansion_questions:
            if q not in questions:
                questions.append(q)

    if not questions:
        return detection, user_prompt.strip()

    normalized = (
        f"{user_prompt.strip()} — Specifically: "
        + " ".join(questions)
    )
    return detection, normalized


def build_retrieval_query(user_prompt: str) -> str:
    detection, normalized_prompt = build_normalized_prompt(user_prompt)
    rule = get_intent_rule(detection.primary_intent)

    keyword_tail = " ".join(rule.keywords_for_retrieval)
    return f"{normalized_prompt} {keyword_tail}".strip()


def preferred_section_hints(user_prompt: str) -> tuple[str, ...]:
    detection = detect_intents(user_prompt)

    hints: list[str] = []
    primary_rule = get_intent_rule(detection.primary_intent)
    hints.extend(primary_rule.section_hints)

    for secondary in detection.secondary_intents[:2]:
        for hint in get_intent_rule(secondary).section_hints:
            if hint not in hints:
                hints.append(hint)

    return tuple(hints)


def preferred_highlight_hints(user_prompt: str) -> tuple[str, ...]:
    detection = detect_intents(user_prompt)

    hints: list[str] = []
    primary_rule = get_intent_rule(detection.primary_intent)
    hints.extend(primary_rule.highlight_hints)

    for secondary in detection.secondary_intents[:2]:
        for hint in get_intent_rule(secondary).highlight_hints:
            if hint not in hints:
                hints.append(hint)

    return tuple(hints)