"""Score cells per contract and clause type, after merging a contract's windows."""

import random
from collections import defaultdict
from dataclasses import dataclass

from rosai.cells import quotes_in
from rosai.metrics import token_f1


@dataclass(frozen=True)
class Answer:
    """One (contract, clause type) pair with its windows merged."""

    document_id: str
    category: str
    context: str
    gold: tuple[str, ...]
    predicted: tuple[str, ...]


def merge(rows, replies: dict[tuple[str, str], list[str]]) -> tuple[list[Answer], int]:
    """Union the quotes from every window of a contract. Also counts unreadable replies."""
    answers, broken = [], 0
    for document_id, _split, category, context, spans in rows:
        quotes: list[str] = []
        for reply in replies[(document_id, category)]:
            found = quotes_in(reply)
            if found is None:
                broken += 1
                continue
            quotes.extend(found)
        answers.append(
            Answer(
                document_id,
                category,
                context,
                tuple(text for text, _offset in spans),
                tuple(dict.fromkeys(quotes)),
            )
        )
    return answers, broken


def _flat(text: str) -> str:
    return " ".join(text.split()).casefold()


def _f1(hit: int, predicted: int, actual: int) -> float:
    return 2 * hit / (predicted + actual) if predicted + actual else 1.0


def _covered(answer: Answer) -> bool:
    """Every reference clause sits whole inside some predicted quote."""
    quotes = [_flat(quote) for quote in answer.predicted]
    return all(any(_flat(gold) in quote for quote in quotes) for gold in answer.gold)


def summarise(answers: list[Answer], broken: int = 0, replies: int = 0) -> dict[str, float]:
    present = [answer for answer in answers if answer.gold]
    claimed = [answer for answer in answers if answer.predicted]
    found = [answer for answer in present if answer.predicted]
    covered = [answer for answer in found if _covered(answer)]
    contexts = {answer.document_id: _flat(answer.context) for answer in answers}
    quotes = [
        (answer.document_id, quote) for answer in answers for quote in answer.predicted
    ]
    verbatim = sum(_flat(quote) in contexts[document] for document, quote in quotes)
    overlap = [token_f1(" ".join(a.predicted), " ".join(a.gold)) for a in present]
    return {
        "pairs": len(answers),
        "pairs_with_clause": len(present),
        "detection_f1": _f1(len(found), len(claimed), len(present)),
        "coverage_f1": _f1(len(covered), len(claimed), len(present)),
        "missed_clause_rate": 1 - len(found) / len(present) if present else 0.0,
        "false_alarm_rate": (
            (len(claimed) - len(found)) / (len(answers) - len(present))
            if len(answers) > len(present)
            else 0.0
        ),
        "token_f1_when_present": sum(overlap) / len(overlap) if overlap else 0.0,
        "verbatim_quote_rate": verbatim / len(quotes) if quotes else 1.0,
        "unreadable_reply_rate": broken / replies if replies else 0.0,
    }


def interval(
    answers: list[Answer], metric: str, *, seed: int = 3407, resamples: int = 200
) -> tuple[float, float]:
    """95% bootstrap interval over whole contracts: clauses in one are not independent."""
    by_contract: dict[str, list[Answer]] = defaultdict(list)
    for answer in answers:
        by_contract[answer.document_id].append(answer)
    # Counts add up across contracts, so each is reduced once and the resamples are sums.
    counts = {name: _counts(group) for name, group in by_contract.items()}
    names, rng = sorted(counts), random.Random(seed)
    values = []
    for _ in range(resamples):
        drawn = [counts[rng.choice(names)] for _ in names]
        found, covered, claimed, present = (sum(column) for column in zip(*drawn, strict=True))
        hit = covered if metric == "coverage_f1" else found
        values.append(_f1(hit, claimed, present))
    values.sort()
    return values[int(0.025 * resamples)], values[int(0.975 * resamples) - 1]


def _counts(answers: list[Answer]) -> tuple[int, int, int, int]:
    found = [answer for answer in answers if answer.gold and answer.predicted]
    return (
        len(found),
        sum(_covered(answer) for answer in found),
        sum(bool(answer.predicted) for answer in answers),
        sum(bool(answer.gold) for answer in answers),
    )
