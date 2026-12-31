"""CORD loader tests: pure-function tests always run; data tests run only when data/cord is downloaded."""

import pytest

from oi.data.cord import data_dir, load_split, parse_ground_truth, words_to_lines


def _w(text, x, y, h=10):
    return {
        "text": text,
        "quad": {"x1": x, "x2": x + 20, "x3": x + 20, "x4": x, "y1": y, "y2": y, "y3": y + h, "y4": y + h},
    }


def test_words_to_lines_orders_rows_and_columns():
    words = [_w("price", 200, 52), _w("Nasi", 10, 50), _w("TOTAL", 10, 90), _w("10", 200, 91)]
    assert words_to_lines(words) == ["Nasi price", "TOTAL 10"]
    assert words_to_lines([]) == []


def test_parse_ground_truth():
    gt = {
        "gt_parse": {"total": {"total_price": "10"}},
        "valid_line": [{"words": [_w("TOTAL", 0, 0), _w("10", 50, 1)]}],
    }
    text, target = parse_ground_truth(gt)
    assert text == "TOTAL 10" and target == {"total": {"total_price": "10"}}


def _complete() -> bool:
    """All 6 parquet files present and ending in the parquet magic bytes (guards half-finished downloads)."""
    fs = list((data_dir() / "data").glob("*.parquet")) if (data_dir() / "data").exists() else []
    if len(fs) < 6:
        return False
    for f in fs:
        with open(f, "rb") as h:
            h.seek(-4, 2)
            if h.read() != b"PAR1":
                return False
    return True


@pytest.mark.skipif(not _complete(), reason="CORD not (fully) downloaded")
def test_split_sizes_and_nonempty():
    sizes = {s: load_split(s) for s in ("train", "dev", "test")}
    assert {k: len(v) for k, v in sizes.items()} == {"train": 800, "dev": 100, "test": 100}
    ex = sizes["dev"][0]
    assert ex.text.strip() and isinstance(ex.target, dict) and ex.target
