"""Tests for the model showdown: the rising-curve check and a tiny end-to-end run."""

import numpy as np
import pandas as pd
import pytest

from src.showdown import candidates, chart, compare, rising_curves


class Depreciates:
    """Loses 10% a year: never rises."""

    def predict(self, rows):
        return 40_000 * 0.9 ** rows["age"].to_numpy()


class BumpsAtFive:
    """Loses 10% a year, but car 0 jumps up 5% at age 5."""

    def predict(self, rows):
        values = 40_000 * 0.9 ** rows["age"].to_numpy()
        bump = (rows["car"].to_numpy() == 0) & (rows["age"].to_numpy() == 5)
        return np.where(bump, values / 0.9 * 1.05, values)


CARS = pd.DataFrame({"car": [0, 1, 2, 3], "age": [3, 3, 3, 3], "mileage": [0, 0, 0, 0]})


def test_rising_curves_is_zero_for_a_model_that_only_depreciates():
    assert rising_curves(Depreciates(), CARS) == 0


def test_rising_curves_counts_each_car_with_a_bump():
    assert rising_curves(BumpsAtFive(), CARS) == pytest.approx(0.25)


def test_rising_curves_ages_cars_with_mileage():
    class MileageOnly:
        def predict(self, rows):
            assert (rows["mileage"] == rows["age"] * 1_000).all()
            return -rows["mileage"].to_numpy()

    assert rising_curves(MileageOnly(), CARS, miles_per_year=1_000) == 0


def fake_listings(n: int = 240) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(0)
    X = pd.DataFrame({
        "make": rng.choice(["Toyota", "Honda", "BMW"], n),
        "model": rng.choice(["A", "B", "C", "D"], n),
        "trim": rng.choice(["XLE", "EX", None], n),
        "body": rng.choice(["SUV", "Sedan"], n),
        "drivetrain": rng.choice(["FWD", "AWD/4WD"], n),
        "fuel": rng.choice(["Gas", "Hybrid"], n),
        "age": rng.integers(0, 12, n),
        "mileage": rng.uniform(0, 150_000, n),
    })
    luxury = np.where(X["make"] == "BMW", 1.5, 1.0)
    y = pd.Series(30_000 * luxury * 0.88 ** X["age"] * rng.uniform(0.9, 1.1, n))
    return X, y


def test_every_contender_trains_and_gets_scored(tmp_path):
    X, y = fake_listings()
    quick = {name: (model, settings, min(tries, 2))
             for name, (model, settings, tries) in candidates().items()}
    results = compare(X, y, quick, folds=2, curve_cars=10)
    assert set(results["model"]) == set(quick)
    assert results["test_error_dollars"].is_monotonic_increasing  # best first
    worst = results.set_index("model")["test_error_dollars"]
    assert worst.idxmax() == "Median guess"  # every real model beats guessing
    chart(results, tmp_path / "showdown.png")
    assert (tmp_path / "showdown.png").read_bytes()[:4] == b"\x89PNG"
