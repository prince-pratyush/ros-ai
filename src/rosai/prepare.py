"""Turn a local CUAD-shaped pack into clause-span pairs and a dev split."""

import csv
import os
from dataclasses import dataclass
from pathlib import Path

from rosai.cuad import CUAD_CATEGORIES, CategoryError, clause_rows
from rosai.fetch import OfflineError, cached_download
from rosai.pack import Pack

_TASK = "clause_span"
_CATEGORY = "Governing Law"


class SplitError(Exception):
    """A document id disagrees with the split it was given."""


@dataclass(frozen=True)
class InstructionPair:
    document_id: str
    task: str
    messages: tuple[tuple[str, str], ...]
    completion: str


@dataclass(frozen=True)
class SplitProof:
    """train_ids is the train-side pool. dev_ids is carved from that pool."""

    train_ids: tuple[str, ...]
    dev_ids: tuple[str, ...]
    held_out_ids: tuple[str, ...]


@dataclass(frozen=True)
class Prepared:
    attribution: tuple[str, ...]
    split_proof: SplitProof
    train: tuple[InstructionPair, ...]
    dev: tuple[InstructionPair, ...]
    held_out: tuple[InstructionPair, ...]


# Chat wrapper plus the clause question. The remaining tokens are split
# between the contract window and the span the model has to quote.
_TEMPLATE_TOKENS = 32
_CHARS_PER_TOKEN = 4


def prepare(
    pack: Pack,
    *,
    archive: bytes | None = None,
    cache_dir: str | Path | None = None,
    read=None,
    categories: tuple[str, ...] | None = None,
    max_seq_length: int = 2048,
) -> Prepared:
    chosen = (_CATEGORY,) if categories is None else categories
    _require_known(chosen)
    rows = _rows(
        pack,
        archive=archive,
        cache_dir=cache_dir,
        read=read,
        categories=chosen,
    )
    train_pool = tuple(sorted({row[0] for row in rows if row[1] == "train"}))
    held_out_ids = tuple(sorted({row[0] for row in rows if row[1] == "test"}))
    dev_count = int(len(train_pool) * pack.dev_fraction)
    dev_ids = train_pool[-dev_count:] if dev_count else ()
    dev_set = set(dev_ids)
    by_document: dict[
        str, dict[str, tuple[str, str, str, str, tuple[tuple[str, int], ...]]]
    ] = {}
    for row in rows:
        by_document.setdefault(row[0], {})[row[2]] = row

    def pairs_for(document_ids: tuple[str, ...]) -> tuple[InstructionPair, ...]:
        built: list[InstructionPair] = []
        for document_id in document_ids:
            grouped = by_document[document_id]
            for category in chosen:
                built.extend(_pairs(grouped[category], max_seq_length))
        return tuple(built)

    train_ids = tuple(
        document_id for document_id in train_pool if document_id not in dev_set
    )
    train_pairs = pairs_for(train_ids)
    dev_pairs = pairs_for(dev_ids)
    held_out_pairs = pairs_for(held_out_ids)
    return Prepared(
        attribution=pack.attribution,
        split_proof=SplitProof(
            train_ids=train_pool,
            dev_ids=dev_ids,
            held_out_ids=held_out_ids,
        ),
        train=train_pairs,
        dev=dev_pairs,
        held_out=held_out_pairs,
    )


def split_rows(
    pack: Pack,
    *,
    categories: tuple[str, ...],
    archive: bytes | None = None,
    cache_dir: str | Path | None = None,
    read=None,
) -> dict[str, tuple]:
    """Clause rows by split. dev is carved from train exactly as prepare() does it."""
    _require_known(categories)
    rows = _rows(
        pack, archive=archive, cache_dir=cache_dir, read=read, categories=categories
    )
    pool = sorted({row[0] for row in rows if row[1] == "train"})
    count = int(len(pool) * pack.dev_fraction)
    dev = set(pool[-count:]) if count else set()
    return {
        "train": tuple(r for r in rows if r[1] == "train" and r[0] not in dev),
        "dev": tuple(r for r in rows if r[0] in dev),
        "held_out": tuple(r for r in rows if r[1] == "test"),
    }


def _rows(
    pack: Pack,
    *,
    archive: bytes | None,
    cache_dir: str | Path | None,
    read,
    categories: tuple[str, ...],
) -> tuple[tuple[str, str, str, str, tuple[tuple[str, int], ...]], ...]:
    published = _published_assignment() if pack.split == "published" else None
    found: list[tuple[str, str, str, str, tuple[tuple[str, int], ...]]] = []
    splits_by_id: dict[str, set[str]] = {}
    saw_csv = False
    for source in pack.sources:
        if not source.path:
            continue
        path = Path(source.path) / "labels.csv"
        if not path.is_file():
            continue
        saw_csv = True
        with path.open(newline="", encoding="utf-8") as handle:
            for record in csv.DictReader(handle):
                document_id = record["document_id"].strip()
                split = record["split"].strip()
                _require_published(published, document_id, split)
                seen = splits_by_id.setdefault(document_id, set())
                seen.add(split)
                if len(seen) > 1:
                    raise SplitError(f"{document_id} is in more than one split")
                context = str(record.get("context") or "")
                for category in categories:
                    if category not in record:
                        raise CategoryError(
                            f"{category} is not a category in {path}"
                        )
                    cell = record[category].strip()
                    found.append(
                        (
                            document_id,
                            split,
                            category,
                            context,
                            _locate(context, cell),
                        )
                    )
    if saw_csv:
        return tuple(found)
    pinned = any(source.url and source.sha256 for source in pack.sources)
    if archive is None and not pinned:
        return ()
    payload = _archive_bytes(pack, archive, cache_dir, read)
    for document_id, split, category, context, spans in clause_rows(
        payload, categories
    ):
        _require_published(published, document_id, split)
        seen = splits_by_id.setdefault(document_id, set())
        seen.add(split)
        if len(seen) > 1:
            raise SplitError(f"{document_id} is in more than one split")
        found.append((document_id, split, category, context, spans))
    return tuple(found)


def _archive_bytes(pack: Pack, archive: bytes | None, cache_dir, read) -> bytes:
    if archive is not None:
        return archive
    source = next(item for item in pack.sources if item.url and item.sha256)
    directory = Path(cache_dir) if cache_dir is not None else Path(".cache/rosai")
    cached = directory / source.sha256
    if (
        read is None
        and os.environ.get("ROSAI_DOWNLOAD_CUAD") != "1"
        and not cached.is_file()
    ):
        raise OfflineError(
            f"{source.id}: set ROSAI_DOWNLOAD_CUAD=1 to download CUAD"
        )
    return cached_download(source, directory, read=read)


def _published_assignment() -> dict[str, str]:
    path = Path(__file__).with_name("cuad_published_split.csv")
    assignment: dict[str, str] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for record in csv.DictReader(handle):
            assignment[record["document_id"].strip()] = record["split"].strip()
    return assignment


def _require_published(
    published: dict[str, str] | None, document_id: str, split: str
) -> None:
    if published is None:
        return
    expected = published.get(document_id)
    if expected != split:
        raise SplitError(
            f"{document_id} is labelled {split!r} but the published split is {expected!r}"
        )


def _require_known(categories: tuple[str, ...]) -> None:
    known = set(CUAD_CATEGORIES)
    for category in categories:
        if category not in known:
            raise CategoryError(f"{category} is not a CUAD category")


def _pairs(
    row: tuple[str, str, str, str, tuple[tuple[str, int], ...]],
    max_seq_length: int,
) -> tuple[InstructionPair, ...]:
    document_id, _split, category, context, spans = row
    question = f"Quote the {category} clause or answer none."
    if not context:
        texts = [text for text, _offset in spans if text]
        completion = " | ".join(texts) if texts else "none"
        return (
            InstructionPair(
                document_id=document_id,
                task=_TASK,
                messages=(("user", question),),
                completion=completion,
            ),
        )
    built: list[InstructionPair] = []
    for start, chunk in _windows(context, _window_chars(max_seq_length)):
        end = start + len(chunk)
        chosen = [
            text
            for text, offset in spans
            if text and start <= offset < end
        ]
        built.append(
            InstructionPair(
                document_id=document_id,
                task=_TASK,
                messages=(("user", f"{chunk}\n\n{question}"),),
                completion=" | ".join(chosen) if chosen else "none",
            )
        )
    return tuple(built)


def _window_chars(max_seq_length: int) -> int:
    usable = max(1, (max_seq_length - _TEMPLATE_TOKENS) // 2)
    return usable * _CHARS_PER_TOKEN


def _windows(context: str, size: int) -> tuple[tuple[int, str], ...]:
    chunks: list[tuple[int, str]] = []
    start = 0
    length = len(context)
    while start < length:
        end = min(start + size, length)
        chunks.append((start, context[start:end]))
        start = end
    return tuple(chunks)


def _locate(context: str, cell: str) -> tuple[tuple[str, int], ...]:
    """Character offsets for a label-file span. No context keeps the text only."""
    if not cell:
        return ()
    if not context:
        return tuple((part, 0) for part in _span_parts(cell))
    found: list[tuple[str, int]] = []
    cursor = 0
    for part in _span_parts(cell):
        offset = context.find(part, cursor)
        if offset < 0:
            offset = 0
        found.append((part, offset))
        cursor = offset + len(part)
    return tuple(found)


def _span_parts(cell: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in cell.split(" | ") if part.strip())
