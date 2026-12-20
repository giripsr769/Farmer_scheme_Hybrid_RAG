"""Text cleaning and section splitting.

Cleaning never touches digits, ₹, % or punctuation - only invisible characters and whitespace.
Splitting works on whole "units" (a heading line + the lines under it) so an amount is never
separated from the condition it belongs to, e.g. "For General Category" + "50% subsidy ...".
"""
import re

_INVISIBLE = dict.fromkeys(
    map(ord, "\ufeff\u200b\u200c\u200d\u2060\u00ad\u200e\u200f\u202a\u202b\u202c\u202d\u202e")
)
_HEADING_MAX = 70


def clean_text(text: str | None) -> str:
    if not text:
        return ""
    text = text.translate(_INVISIBLE).replace("\u00a0", " ")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = []
    for line in text.split("\n"):
        line = re.sub(r"[ ]{2,}", " ", line.replace("\u2028", " ")).strip()
        lines.append(line)
    text = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def is_heading(line: str) -> bool:
    """Short line that introduces the lines below it (e.g. 'For SC/ST/Woman Category')."""
    return (
        0 < len(line) <= _HEADING_MAX
        and "\t" not in line
        and not line.endswith((".", ";", ","))
    )


def _units(text: str) -> list[list[str]]:
    """Group lines into atomic units: heading line(s) stay glued to what follows them."""
    units: list[list[str]] = []
    cur: list[str] = []
    for line in text.split("\n"):
        if not line:                       # blank line: closes the unit unless a heading is pending
            if cur and not is_heading(cur[-1]):
                units.append(cur)
                cur = []
            continue
        if cur and is_heading(line) and not is_heading(cur[-1]):
            units.append(cur)
            cur = []
        cur.append(line)
    if cur:
        units.append(cur)
    return units


def _hard_split(unit: list[str], max_chars: int) -> list[str]:
    """A single unit larger than max_chars: split by lines, repeating a lead heading."""
    lead = unit[0] if len(unit) > 1 and is_heading(unit[0]) and not is_heading(unit[1]) else ""
    body = unit[1:] if lead else unit
    parts, cur, size = [], [], len(lead)
    for line in body:
        if cur and size + len(line) + 1 > max_chars:
            parts.append("\n".join(([lead] if lead else []) + cur))
            cur, size = [], len(lead)
        cur.append(line)
        size += len(line) + 1
    if cur:
        parts.append("\n".join(([lead] if lead else []) + cur))
    return parts


def split_section(text: str, max_chars: int) -> list[str]:
    """Split a section into chunks <= ~max_chars along unit boundaries."""
    text = clean_text(text)
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]
    pieces: list[str] = []
    for unit in _units(text):
        block = "\n".join(unit)
        pieces += [block] if len(block) <= max_chars else _hard_split(unit, max_chars)
    chunks, cur = [], ""
    for piece in pieces:
        if cur and len(cur) + len(piece) + 1 > max_chars:
            chunks.append(cur)
            cur = ""
        cur = f"{cur}\n{piece}" if cur else piece
    if cur:
        chunks.append(cur)
    return chunks


_TOKEN = re.compile(r"[a-z0-9₹%]+")


def tokenize(text: str) -> list[str]:
    """BM25 tokenizer: lowercase, keeps ₹ and % attached to numbers."""
    return _TOKEN.findall(text.lower())
