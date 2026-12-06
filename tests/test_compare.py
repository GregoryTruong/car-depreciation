"""Tests for comparing two cars: reading "Make Model Trim" and picking the cheaper one."""

import numpy as np
import pandas as pd
import pytest

from src.compare import cheaper, save_chart
from src.depreciation import parse_car

LISTINGS = pd.DataFrame({
    "make": ["Toyota", "Toyota", "Land Rover", "Land Rover", "Jeep", "Jeep",
             "Hyundai", "Hyundai"],
    "model": ["RAV4", "RAV4", "Range Rover", "Range Rover Sport", "Wrangler", "Wrangler",
              "Elantra", "Elantra N"],
    "trim": ["XLE", None, "HSE", "SE", "Unlimited Sport", "Rubicon", "N Line", None],
})


@pytest.mark.parametrize("text, expected", [
    ("Toyota RAV4", ("Toyota", "RAV4", None, False)),
    ("toyota rav4 xle", ("Toyota", "RAV4", "XLE", True)),
    ("Toyota RAV4 base", ("Toyota", "RAV4", None, True)),  # base = no listed trim
    ("Land Rover Range Rover", ("Land Rover", "Range Rover", None, False)),
    # The longest model name wins, so "Sport" isn't mistaken for a trim.
    ("Land Rover Range Rover Sport", ("Land Rover", "Range Rover Sport", None, False)),
    ("Land Rover Range Rover Sport SE", ("Land Rover", "Range Rover Sport", "SE", True)),
    ("Jeep Wrangler Unlimited Sport", ("Jeep", "Wrangler", "Unlimited Sport", True)),
    ("Hyundai Elantra N", ("Hyundai", "Elantra N", None, False)),
    # "Elantra N" has no trim "Line", so it falls back to "Elantra" with trim "N Line".
    ("Hyundai Elantra N Line", ("Hyundai", "Elantra", "N Line", True)),
])
def test_parse_car_splits_make_model_and_trim(text, expected):
    assert parse_car(LISTINGS, text) == expected


def test_parse_car_needs_a_model():
    with pytest.raises(ValueError, match="needs a make and a model"):
        parse_car(LISTINGS, "Toyota")


def test_parse_car_suggests_close_spellings():
    with pytest.raises(ValueError, match="Did you mean: Toyota RAV4"):
        parse_car(LISTINGS, "Toyta RAV4")


def test_parse_car_lists_trims_when_the_trim_is_unknown():
    with pytest.raises(ValueError, match=r"XLE \(1\)"):
        parse_car(LISTINGS, "Toyota RAV4 TRD Pro")


def car(make: str, model: str, trim: str | None) -> dict:
    """A made-up car result: worth $40k new, losing 10% a year."""
    values = pd.Series(40_000 * 0.9 ** np.arange(11), index=range(11))
    curve = pd.DataFrame({"age": range(1, 11), "value": values[1:].values})
    curve["low"], curve["high"] = curve["value"] * 0.9, curve["value"] * 1.1
    return {"specs": {"make": make, "model": model, "trim": trim}, "values": values,
            "curve": curve, "sweet_spot": 2, "show_range": True}


def test_cheaper_names_the_car_that_loses_less():
    cars = [car("Toyota", "RAV4", "XLE"), car("BMW", "X5", None)]
    assert cheaper(cars, [3_000, 5_500]) == (
        "Toyota RAV4 XLE loses $2,500/yr less than the BMW X5 Base.")
    assert cheaper(cars, [5_500, 3_000]).startswith("BMW X5 Base loses $2,500/yr less")


def test_cheaper_calls_a_tiny_gap_a_tie():
    cars = [car("Toyota", "RAV4", "XLE"), car("Honda", "CR-V", "EX")]
    assert cheaper(cars, [3_000, 3_030]) == "About the same."


def test_save_chart_writes_a_png(tmp_path):
    path = tmp_path / "compare.png"
    save_chart([car("Toyota", "RAV4", "XLE"), car("Honda", "CR-V", None)], str(path))
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
