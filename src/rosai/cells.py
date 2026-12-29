"""CUAD as review-table cells: overlapping windows, JSON answers, sampled nones.

SYSTEM, SCHEMA and the user prompt must match the review-cell harness in legallabs.
"""

import json
import random
from dataclasses import dataclass

SYSTEM = (
    "You fill one cell of a contract review table. Answer only from the document text "
    "given. Every claim needs a citation: a quote copied character for character from "
    "the document. If the document does not answer the question, set not_found to true "
    "and value to null. Keep reasoning to one or two sentences."
)

SCHEMA = {
    "type": "object",
    "properties": {
        "value": {"type": ["string", "null"]},
        "reasoning": {"type": "string"},
        "citations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "document_id": {"type": "string"},
                    "page": {"type": "integer"},
                    "quote": {"type": "string"},
                },
                "required": ["document_id", "page", "quote"],
            },
        },
        "not_found": {"type": "boolean"},
    },
    "required": ["value", "reasoning", "citations", "not_found"],
}

_GUIDE = "Value must be the clause quoted exactly from the document."

# Shorter quotes do not verify, so a scrap of a cut clause is not a label.
_MIN_FRAGMENT = 12


class CellError(Exception):
    """The cell settings cannot produce usable windows."""


@dataclass(frozen=True)
class CellSettings:
    window_chars: int = 9000
    overlap_chars: int = 1200
    nones_per_clause: float = 1.0
    seed: int = 3407

    def __post_init__(self) -> None:
        if not 0 <= self.overlap_chars < self.window_chars:
            raise CellError("overlap_chars must be at least 0 and below window_chars")
        if self.nones_per_clause < 0:
            raise CellError("nones_per_clause cannot be negative")


@dataclass(frozen=True)
class Cell:
    """One question over one window. `quotes` is the answer; empty means none."""

    document_id: str
    category: str
    window: int
    context: str
    quotes: tuple[str, ...]


def settings_from(raw: dict) -> CellSettings:
    data = raw.get("cells") or {}
    defaults = CellSettings()
    return CellSettings(
        window_chars=int(data.get("window_chars", defaults.window_chars)),
        overlap_chars=int(data.get("overlap_chars", defaults.overlap_chars)),
        nones_per_clause=float(data.get("nones_per_clause", defaults.nones_per_clause)),
        seed=int(raw.get("seed", defaults.seed)),
    )


def windows(context: str, settings: CellSettings) -> tuple[tuple[int, str], ...]:
    """(start, text) slices that overlap, so a clause on an edge is whole in one of them."""
    size, step = settings.window_chars, settings.window_chars - settings.overlap_chars
    found = []
    start = 0
    while True:
        found.append((start, context[start : start + size]))
        if start + size >= len(context):
            return tuple(found)
        start += step


def visible(spans, start: int, end: int) -> tuple[str, ...]:
    """The part of each clause inside a window, in reading order, without repeats."""
    kept: list[str] = []
    for text, offset in sorted(spans, key=lambda span: span[1]):
        left, right = max(offset, start), min(offset + len(text), end)
        if right <= left:
            continue
        part = text[left - offset : right - offset].strip()
        if not part or (len(part) < len(text) and len(part) < _MIN_FRAGMENT):
            continue
        if part not in kept:
            kept.append(part)
    return tuple(kept)


def build_cells(rows, settings: CellSettings) -> tuple[Cell, ...]:
    """Every window of every row. Rows are cuad.clause_rows tuples."""
    cells = []
    for document_id, _split, category, context, spans in rows:
        for number, (start, text) in enumerate(windows(context, settings)):
            quotes = visible(spans, start, start + len(text))
            cells.append(Cell(document_id, category, number, text, quotes))
    return tuple(cells)


def balance(cells, settings: CellSettings) -> tuple[Cell, ...]:
    """Every clause, plus a seeded sample of nones, shuffled. For training only."""
    clauses = [cell for cell in cells if cell.quotes]
    nones = [cell for cell in cells if not cell.quotes]
    rng = random.Random(settings.seed)
    wanted = min(len(nones), round(len(clauses) * settings.nones_per_clause))
    mixed = clauses + rng.sample(nones, wanted)
    rng.shuffle(mixed)
    return tuple(mixed)


def messages(cell: Cell) -> list[dict[str, str]]:
    system = f"{SYSTEM}\nReply with only a JSON object matching this schema:\n{json.dumps(SCHEMA)}"
    user = (
        f'<document id="{cell.document_id}" page="1">\n{cell.context}\n</document>\n\n'
        f"\nColumn: {cell.category}\n"
        f'Question: Quote the clause of this contract about "{cell.category}", if any.\n'
        f"{_GUIDE}"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def completion(cell: Cell) -> str:
    """The first quote as value, all of them cited."""
    if cell.quotes:
        reply = {
            "value": cell.quotes[0],
            "reasoning": f"The document has a {cell.category} clause.",
            "citations": [
                {"document_id": cell.document_id, "page": 1, "quote": quote}
                for quote in cell.quotes
            ],
            "not_found": False,
        }
    else:
        reply = {
            "value": None,
            "reasoning": f"No {cell.category} clause in the text given.",
            "citations": [],
            "not_found": True,
        }
    return json.dumps(reply, ensure_ascii=False)


def quotes_in(reply: str) -> tuple[str, ...] | None:
    """Quotes a reply cites, or None when it is not the JSON that was asked for."""
    try:
        parsed = json.loads(reply)
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, dict) or not isinstance(parsed.get("citations"), list):
        return None
    if parsed.get("not_found") is True or not parsed.get("value"):
        return ()
    cited = [item.get("quote") for item in parsed["citations"] if isinstance(item, dict)]
    quotes = [quote for quote in cited if isinstance(quote, str) and quote.strip()]
    if not quotes and isinstance(parsed["value"], str):
        quotes = [parsed["value"]]
    return tuple(dict.fromkeys(quotes))
