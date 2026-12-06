"""Tests for explaining one car's value with Shapley values."""

import numpy as np
import pandas as pd
import pytest

from src.explain import GROUPS, bar, explain_car, overall_effects, shapley_values

BACKGROUND = pd.DataFrame({"a": [0.0, 2.0, 4.0], "b": [1.0, 1.0, 4.0], "c": [5.0, 5.0, 5.0]})
CAR = pd.Series({"a": 10.0, "b": 3.0, "c": 5.0})


def test_additive_model_gives_each_input_its_own_change():
    # With no interactions, an input's effect is just how far this car's value moves
    # the prediction from the background average.
    def predict(rows):
        return 2 * rows["a"] + 3 * rows["b"] + rows["c"]

    base, effects = shapley_values(predict, CAR, BACKGROUND, {"a": ["a"], "b": ["b"], "c": ["c"]})
    assert base == pytest.approx(predict(BACKGROUND).mean())
    assert effects["a"] == pytest.approx(2 * (10 - 2))
    assert effects["b"] == pytest.approx(3 * (3 - 2))
    assert effects["c"] == pytest.approx(0)  # same value as every background car


def test_an_interaction_is_split_evenly():
    background = pd.DataFrame({"a": [0.0], "b": [0.0]})
    car = pd.Series({"a": 1.0, "b": 1.0})
    _, effects = shapley_values(lambda rows: rows["a"] * rows["b"], car, background,
                                {"a": ["a"], "b": ["b"]})
    assert effects == pytest.approx({"a": 0.5, "b": 0.5})


def test_effects_add_up_to_the_estimate():
    def predict(rows):
        return np.sin(rows["a"]) * rows["b"] + rows["a"] * rows["c"] ** 2

    groups = {"ab": ["a", "b"], "c": ["c"]}
    base, effects = shapley_values(predict, CAR, BACKGROUND, groups)
    estimate = predict(pd.DataFrame([CAR]))[0]
    assert base + sum(effects.values()) == pytest.approx(estimate)


class LogRegressor:
    """Stands in for the trained model: log(value) drops 0.1 per year, +0.5 for a Porsche."""

    def predict(self, features):
        return (10 - 0.1 * features["age"].to_numpy()
                + 0.5 * (features["make"].astype(str) == "Porsche").to_numpy())


class Wrapper:
    regressor_ = LogRegressor()


COLUMNS = ["make", "model", "trim", "body", "drivetrain", "fuel", "age", "mileage"]
BACKGROUND_CARS = pd.DataFrame([["Toyota", "RAV4", "XLE", "SUV", "AWD/4WD", "Gas", 2, 20_000],
                                ["Honda", "Civic", None, "Sedan", "FWD", "Gas", 4, 40_000]],
                               columns=COLUMNS)


def test_explain_car_reports_percent_changes_biggest_first():
    columns, background = COLUMNS, BACKGROUND_CARS
    car = dict(zip(columns, ["Porsche", "911", None, "Coupe", "RWD", "Gas", 13, 50_000]))
    bundle = {"model": Wrapper(), "known_models": {"Porsche 911"}, "known_trims": set()}
    table = explain_car(bundle, car, background)
    assert list(table["group"][:2]) == ["Age", "Make and model"]
    assert table.set_index("group").loc["Age", "percent"] == pytest.approx(np.exp(-1.0) - 1)
    assert table.set_index("group").loc["Make and model", "percent"] == pytest.approx(
        np.exp(0.5) - 1)
    assert table.set_index("group").loc["Trim", "value"] == "Base"
    assert set(table["group"]) == set(GROUPS)
    assert table.attrs["estimate"] == pytest.approx(np.exp(10 - 1.3 + 0.5))


def test_bar_points_left_for_a_drop_and_right_for_a_rise():
    assert bar(-0.5, 0.5, width=4) == "####|    "
    assert bar(0.25, 0.5, width=4) == "    |##  "


def test_rare_models_and_trims_are_labeled_as_the_model_sees_them():
    car = dict(zip(COLUMNS, ["Porsche", "911", "Carrera", "Coupe", "RWD", "Gas", 3, 30_000]))
    bundle = {"model": Wrapper(), "known_models": {"Toyota RAV4"}, "known_trims": {"XLE"}}
    shown = explain_car(bundle, car, BACKGROUND_CARS).set_index("group")["value"]
    assert shown["Make and model"] == "Porsche (rare model)"
    assert shown["Trim"] == "Other (rare trim)"


def test_overall_effects_average_the_size_of_drops_and_rises():
    # Age is the only thing that matters: ages 2 and 4 sit 0.1 above and below the
    # average log value, so their effects are +10.5% and -9.5%, averaging 10%.
    bundle = {"model": Wrapper(), "known_models": set(), "known_trims": set()}
    effects = overall_effects(bundle, BACKGROUND_CARS, cars=2, background_size=2)
    assert effects.index[0] == "Age"
    assert effects["Age"] == pytest.approx((np.expm1(0.1) - np.expm1(-0.1)) / 2)
    assert effects["Mileage"] == pytest.approx(0)
