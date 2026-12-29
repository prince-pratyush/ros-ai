import json

import pytest

from rosai.cell_score import interval, merge, summarise
from rosai.cells import (
    CellError,
    CellSettings,
    balance,
    build_cells,
    completion,
    messages,
    quotes_in,
    windows,
)

_LAW = "This Agreement is governed by the laws of Nevada."


def _row(name, context, *quotes, category="Governing Law", split="train"):
    spans = tuple((quote, context.index(quote)) for quote in quotes)
    return (name, split, category, context, spans)


def test_a_clause_on_a_window_edge_is_whole_in_the_next_window():
    context = "x" * 80 + _LAW + "y" * 100
    settings = CellSettings(window_chars=100, overlap_chars=60)
    cells = build_cells([_row("a", context, _LAW)], settings)
    assert any(cell.quotes == (_LAW,) for cell in cells)
    for cell in cells:
        assert all(quote in cell.context for quote in cell.quotes)


def test_windows_cover_the_whole_contract_and_stop_at_its_end():
    text = "".join(chr(97 + n % 26) for n in range(250))
    cut = windows(text, CellSettings(window_chars=100, overlap_chars=20))
    assert [start for start, _ in cut] == [0, 80, 160]
    assert cut[-1][1].endswith(text[-10:])
    assert windows("", CellSettings()) == ((0, ""),)


def test_an_overlap_as_long_as_the_window_is_refused():
    with pytest.raises(CellError):
        CellSettings(window_chars=100, overlap_chars=100)


def test_every_clause_is_kept_and_nones_are_sampled_the_same_way_each_time():
    rows = [_row(f"c{n}", "nothing here") for n in range(50)]
    rows += [_row(f"d{n}", _LAW, _LAW) for n in range(5)]
    settings = CellSettings(nones_per_clause=2)
    cells = build_cells(rows, settings)
    mixed = balance(cells, settings)
    assert sum(bool(cell.quotes) for cell in mixed) == 5
    assert len(mixed) == 15
    assert mixed == balance(cells, settings)


def test_the_prompt_matches_the_review_cell_format():
    [cell] = build_cells([_row("a", _LAW, _LAW)], CellSettings())
    system, user = messages(cell)
    assert system["role"] == "system"
    assert "Reply with only a JSON object matching this schema:" in system["content"]
    assert user["content"] == (
        f'<document id="a" page="1">\n{_LAW}\n</document>\n\n'
        "\nColumn: Governing Law\n"
        'Question: Quote the clause of this contract about "Governing Law", if any.\n'
        "Value must be the clause quoted exactly from the document."
    )


def test_a_reply_cites_every_clause_and_reads_back():
    context = f"{_LAW} Later: the laws of Ohio govern Exhibit B."
    second = "the laws of Ohio govern Exhibit B."
    [cell] = build_cells([_row("a", context, second, _LAW)], CellSettings())
    reply = json.loads(completion(cell))
    assert reply["value"] == _LAW
    assert [item["quote"] for item in reply["citations"]] == [_LAW, second]
    assert quotes_in(completion(cell)) == (_LAW, second)


def test_a_none_reads_back_as_no_quotes_and_broken_json_as_unreadable():
    [cell] = build_cells([_row("a", "nothing here")], CellSettings())
    assert quotes_in(completion(cell)) == ()
    assert quotes_in('{"value": "cut of') is None
    assert quotes_in("[]") is None


def test_scores_count_contracts_not_windows():
    rows = [_row("a", f"{_LAW} tail", _LAW), _row("b", "nothing"), _row("c", _LAW, _LAW)]
    found = completion(build_cells([rows[0]], CellSettings())[0])
    none = completion(build_cells([rows[1]], CellSettings())[0])
    replies = {
        ("a", "Governing Law"): [none, found, found],
        ("b", "Governing Law"): [found],
        ("c", "Governing Law"): [none, "not json"],
    }
    answers, broken = merge(rows, replies)
    scores = summarise(answers, broken, 6)
    assert scores["detection_f1"] == 0.5
    assert scores["missed_clause_rate"] == 0.5
    assert scores["false_alarm_rate"] == 1.0
    assert scores["verbatim_quote_rate"] == 0.5
    assert scores["unreadable_reply_rate"] == pytest.approx(1 / 6)
    low, high = interval(answers, "detection_f1")
    assert 0 <= low <= 0.5 <= high <= 1


def test_part_of_a_clause_is_detected_but_not_covered():
    rows = [_row("a", _LAW, _LAW)]
    part = json.dumps({"value": "laws of Nevada", "citations": [], "not_found": False})
    scores = summarise(*merge(rows, {("a", "Governing Law"): [part]}), 1)
    assert scores["detection_f1"] == 1.0
    assert scores["coverage_f1"] == 0.0
