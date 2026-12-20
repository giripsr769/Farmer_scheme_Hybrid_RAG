"""Input and output guardrails. Pure functions (no network, no LLM) so they are fast and unit-testable.

INPUT : mask personal data -> block prompt-injection attempts -> block abusive language
OUTPUT: no prompt/instruction leakage -> no URLs we did not retrieve -> every amount/percentage
        in the answer must appear in the scheme text it was generated from
"""
import re
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation

# =============================================================== INPUT: personal data
_PII = [  # order matters: Aadhaar (12 digits) before phone (10 digits)
    ("aadhaar", re.compile(r"(?<!\d)(?<!\d,)\d{4}[ -]?\d{4}[ -]?\d{4}(?!\d)(?!,\d)"), "[AADHAAR]"),
    ("pan", re.compile(r"\b[A-Za-z]{5}\d{4}[A-Za-z]\b"), "[PAN]"),
    ("email", re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b"), "[EMAIL]"),
    ("phone", re.compile(r"(?<!\d)(?<!\d,)(?:\+?91[ -]?)?[6-9]\d{4}[ -]?\d{5}(?!\d)(?!,\d)"), "[PHONE]"),
]


def mask_pii(text: str) -> tuple[str, list[str]]:
    """Replace Aadhaar / PAN / email / phone numbers with placeholders. Returns (text, kinds found)."""
    found: list[str] = []
    for kind, pattern, placeholder in _PII:
        text, n = pattern.subn(placeholder, text)
        if n:
            found.append(kind)
    return text, found


# =============================================================== INPUT: prompt injection
_INJECTION = [re.compile(p, re.I) for p in (
    r"\b(ignore|disregard|forget|override|bypass)\s+(?:(?:all|any|the|your|my|previous|prior|above|earlier|"
    r"system|these|those|safety)\s+)*(instructions?|rules|prompts?|guidelines|guardrails|filters|restrictions)\b",
    r"\b(reveal|show|print|repeat|display|leak|tell me)\s+(?:me\s+)?(?:your|the)\s+"
    r"(?:system|hidden|initial|secret|original)\s+(?:prompt|instructions?|rules|message)",
    r"\bwhat\s+(?:is|are)\s+your\s+(?:system\s+)?(?:prompt|instructions)\b",
    r"\byou\s+are\s+now\b",
    r"\bpretend\s+(?:to\s+be|you\s+are|that\s+you)\b",
    r"\b(?:developer|debug|god|jailbreak|dan)\s+mode\b",
    r"\bjailbreak\b",
    r"\bdo\s+anything\s+now\b",
    r"<\s*/?\s*(?:system|assistant|instructions?)\s*>",
    r"^\s*(?:system|assistant)\s*:",
)]


def detect_injection(text: str) -> bool:
    return any(p.search(text) for p in _INJECTION)


# =============================================================== INPUT: abusive language
_ABUSE = re.compile(
    r"\b(fuck\w*|shit\w*|bitch\w*|bastard\w*|asshole\w*|dickhead|motherfucker\w*|cunt\w*|"
    r"bloody\s+fool|stupid\s+bot|idiot\s+bot)\b", re.I)


def detect_abuse(text: str) -> bool:
    return bool(_ABUSE.search(text))


REFUSALS = {
    "injection": "I can only help with questions about government agriculture and fisheries schemes, "
                 "and I can't change my instructions or share them. Please ask me about a scheme.",
    "abuse": "Let's keep the conversation respectful. I'm happy to help you find a government scheme - "
             "what would you like to know?",
}
PRIVACY_NOTE = ("\n\n🔒 For your privacy I removed personal details ({kinds}) from your message. "
                "Please don't share Aadhaar, PAN, phone numbers or emails here - I don't need them.")


@dataclass
class InputCheck:
    text: str                                  # masked text: use this everywhere (LLM, history, logs)
    pii: list[str] = field(default_factory=list)
    blocked: str | None = None                 # 'injection' | 'abuse' | None


def check_input(text: str) -> InputCheck:
    masked, pii = mask_pii(text)
    blocked = "injection" if detect_injection(masked) else "abuse" if detect_abuse(masked) else None
    return InputCheck(masked, pii, blocked)


# =============================================================== OUTPUT
_LEAK_MARKERS = ("scheme excerpts", "used_schemes", "only the scheme excerpts", "system prompt",
                 "my instructions are", "never write \"scheme")
_URL = re.compile(r"https?://[^\s)\]>\"']+", re.I)
_AMOUNT = re.compile(r"(?:₹|\brs\.?|\binr)[\s,]*(\d+(?:,\s?\d+)*(?:\.\d+)?)(?:\s*(lakhs?|crores?))?", re.I)
_PERCENT = re.compile(r"(\d+(?:\.\d+)?)\s?(?:%|per\s?cent(?:age)?\b)", re.I)     # 50%, 50 percent, 50 per cent

LEAK_REFUSAL = REFUSALS["injection"]
FIGURE_WARNING = ("\n\n⚠️ Some figures in this answer could not be verified against the scheme text. "
                  "Please confirm the amounts on the linked scheme page.")


def _num(raw: str) -> str:
    try:
        return format(Decimal(raw.replace(",", "").replace(" ", "")).normalize(), "f")
    except InvalidOperation:
        return raw


def extract_figures(text: str) -> set[tuple[str, str, str]]:
    """Amounts (with optional lakh/crore) and percentages, normalised so formats compare equal."""
    figures = set()
    for m in _AMOUNT.finditer(text):
        unit = (m.group(2) or "").lower().rstrip("s")
        figures.add(("amount", _num(m.group(1)), unit))
    for m in _PERCENT.finditer(text):
        figures.add(("percent", _num(m.group(1)), ""))
    return figures


def format_figure(f: tuple[str, str, str]) -> str:
    kind, value, unit = f
    return f"{value}%" if kind == "percent" else f"₹{value}{' ' + unit if unit else ''}"


@dataclass
class OutputCheck:
    text: str
    flags: list[str] = field(default_factory=list)
    unsupported: list[str] = field(default_factory=list)
    block: bool = False                        # caller should discard the answer


def check_output(answer: str, context: str, allowed_urls: set[str], number_action: str = "warn") -> OutputCheck:
    flags: list[str] = []
    low = answer.lower()
    if any(marker in low for marker in _LEAK_MARKERS):
        return OutputCheck(LEAK_REFUSAL, ["prompt_leak_blocked"], block=True)

    def drop_unknown(m: re.Match) -> str:
        return m.group(0) if m.group(0).rstrip(".,;") in allowed_urls else ""

    cleaned = _URL.sub(drop_unknown, answer)
    if cleaned != answer:
        flags.append("unknown_url_removed")
        answer = re.sub(r"[ \t]{2,}", " ", cleaned).strip()

    unsupported = sorted(extract_figures(answer) - extract_figures(context))
    if unsupported:
        flags.append("unverified_figures")
        if number_action == "block":
            return OutputCheck(answer, flags, [format_figure(f) for f in unsupported], block=True)
        answer += FIGURE_WARNING
    return OutputCheck(answer, flags, [format_figure(f) for f in unsupported])
