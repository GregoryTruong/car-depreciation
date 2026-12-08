"""Model showdown: is gradient boosting really the right model?  Run:  python -m src.showdown

Six kinds of model try to predict the same used-car prices:
  1. Median guess        every car gets the median price (the floor to beat)
  2. Linear regression   one straight-line formula on log(price)
  3. Nearest neighbors   price of the most similar cars in the training data
  4. Random forest       hundreds of deep decision trees, averaged
  5. Neural network      a small multi-layer perceptron
  6. Gradient boosting   the model the rest of the project uses

To keep it fair:
  - All of them see the same inputs and the same 80% of cars. All but the median guess
    predict log(price).
  - Each model's settings are tuned with 5-fold cross-validation on those 80%: the cars
    are split into 5 parts, it trains on 4 and is scored on the 5th, five times over.
  - The last 20% of cars stays locked away until the end. Every tuned model is scored
    on it once, so the final numbers come from cars no tuning step ever saw.

It also checks something accuracy alone misses: whether a model's value ever goes UP
as a car gets older. The depreciation curves need it to only go down.

Takes about 4 minutes on a 4-core machine. Saves reports/showdown.json and reports/figures/model_showdown.png.
"""

import json
import time

import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, RandomizedSearchCV, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from src.config import FIGURES_DIR, LISTINGS_FILE, REPORTS_DIR
from src.features import (
    CATEGORICAL,
    NUMERIC,
    build_model,
    most_common_models,
    most_common_trims,
    prepare_features,
)

SHOWDOWN_FILE = REPORTS_DIR / "showdown.json"
CURVE_CARS = 300  # test cars used to check whether value ever rises with age
CURVE_MILES_PER_YEAR = 10_300  # roughly the typical yearly mileage in the data


def fill_missing():
    """Missing trims become the text "missing" so the encoders can handle them."""
    return SimpleImputer(strategy="constant", fill_value="missing")


def one_hot_inputs() -> ColumnTransformer:
    """One yes/no column per category value, and age and mileage on the same scale.

    Linear models, nearest neighbors and neural networks need this: they can't read
    category names, and they treat big numbers (miles) as more important than small
    ones (years) unless both are scaled.
    """
    return ColumnTransformer([
        ("categories", Pipeline([("fill", fill_missing()),
                                 ("onehot", OneHotEncoder(handle_unknown="ignore"))]),
         CATEGORICAL),
        ("numbers", StandardScaler(), NUMERIC),
    ])


def numbered_inputs() -> ColumnTransformer:
    """Each category value becomes a number. Fine for trees, which only ask "is it this one?"."""
    return ColumnTransformer([
        ("categories", Pipeline([("fill", fill_missing()),
                                 ("number", OrdinalEncoder(handle_unknown="use_encoded_value",
                                                           unknown_value=-1))]),
         CATEGORICAL),
    ], remainder="passthrough")


def on_log_scale(inputs, model) -> TransformedTargetRegressor:
    return TransformedTargetRegressor(regressor=Pipeline([("inputs", inputs), ("model", model)]),
                                      func=np.log, inverse_func=np.exp)


def candidates() -> dict[str, tuple]:
    """Each contender: (untrained model, settings to search, how many settings to try).

    Settings are searched at random from the ranges given ("randomized search"), which
    finds good values far faster than trying every combination.
    """
    s = "regressor__model__"
    return {
        "Median guess": (DummyRegressor(strategy="median"), {}, 0),
        "Linear regression": (
            on_log_scale(one_hot_inputs(), Ridge()),
            {s + "alpha": loguniform(0.01, 30)}, 8),
        "Nearest neighbors": (
            on_log_scale(one_hot_inputs(), KNeighborsRegressor()),
            {s + "n_neighbors": randint(3, 30), s + "weights": ["uniform", "distance"]}, 8),
        "Random forest": (
            on_log_scale(numbered_inputs(), RandomForestRegressor(n_estimators=200,
                                                                  random_state=42)),
            {s + "min_samples_leaf": randint(1, 10), s + "max_features": [0.3, 0.5, 0.8, 1.0]},
            8),
        "Neural network": (
            on_log_scale(one_hot_inputs(), MLPRegressor(early_stopping=True, max_iter=400,
                                                        random_state=42)),
            {s + "hidden_layer_sizes": [(64,), (128,), (128, 64), (256, 128)],
             s + "alpha": loguniform(1e-5, 1e-1),
             s + "learning_rate_init": loguniform(3e-4, 3e-3),
             s + "batch_size": [64, 200]}, 12),
        "Gradient boosting": (
            build_model(),
            {"regressor__boost__learning_rate": loguniform(0.02, 0.3),
             "regressor__boost__max_leaf_nodes": randint(15, 128),
             "regressor__boost__min_samples_leaf": randint(3, 40),
             "regressor__boost__l2_regularization": loguniform(1e-3, 10),
             "regressor__boost__max_features": [0.5, 0.8, 1.0]}, 20),
    }


def tune(model, settings: dict, tries: int, X: pd.DataFrame, y: pd.Series, folds: int,
         seed: int = 42) -> tuple:
    """Pick the best settings by cross-validation. Returns (model refit on all of X, info).

    info has the cross-validated average dollar error of the chosen settings, how much it
    varied between folds, and the settings themselves.
    """
    search = RandomizedSearchCV(
        model, settings or {}, n_iter=max(tries, 1), cv=KFold(folds, shuffle=True,
                                                               random_state=seed),
        scoring="neg_mean_absolute_error", random_state=seed, n_jobs=-1, refit=True)
    search.fit(X, y)
    best = search.best_index_
    chosen = {name.split("__")[-1]: value for name, value in search.best_params_.items()}
    return search.best_estimator_, {
        "cv_error_dollars": round(-float(search.cv_results_["mean_test_score"][best])),
        "cv_error_spread_dollars": round(float(search.cv_results_["std_test_score"][best])),
        "settings": {k: v.item() if hasattr(v, "item") else v for k, v in chosen.items()},
    }


def rising_curves(model, cars: pd.DataFrame, max_age: int = 15,
                  miles_per_year: float = CURVE_MILES_PER_YEAR) -> float:
    """Share of cars whose predicted value goes UP somewhere between age 0 and max_age.

    Each car is aged one year at a time, with typical mileage added each year (so age
    and mileage rise together; neither is checked on its own). A good
    depreciation model should give 0: older and more driven never means worth more.
    A rise of under $1 is ignored, since that's just rounding.
    """
    ages = np.arange(max_age + 1)
    rows = cars.iloc[np.repeat(np.arange(len(cars)), len(ages))].reset_index(drop=True)
    rows["age"] = np.tile(ages, len(cars))
    rows["mileage"] = rows["age"] * miles_per_year
    values = np.asarray(model.predict(rows)).reshape(len(cars), len(ages))
    return float((np.diff(values, axis=1) > 1).any(axis=1).mean())


def compare(X: pd.DataFrame, y: pd.Series, models: dict[str, tuple], folds: int = 5,
            curve_cars: int = CURVE_CARS) -> pd.DataFrame:
    """Tune every model on 80% of the cars, then score each once on the other 20%."""
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    curve_sample = X_test.sample(min(curve_cars, len(X_test)), random_state=42)
    rows = []
    for name, (model, settings, tries) in models.items():
        start = time.time()
        fitted, info = tune(model, settings, tries, X_train, y_train, folds)
        predicted = fitted.predict(X_test)
        rows.append({
            "model": name,
            **info,
            "test_error_dollars": round(mean_absolute_error(y_test, predicted)),
            "test_median_error_percent": round(
                100 * float(np.median(np.abs(predicted - y_test) / y_test)), 1),
            "test_r2": round(float(r2_score(y_test, predicted)), 3),
            "rising_curves_percent": round(100 * rising_curves(fitted, curve_sample), 1),
            "seconds": round(time.time() - start),
        })
        print(f"  {name:<19} ${rows[-1]['test_error_dollars']:>6,} avg error  "
              f"({rows[-1]['seconds']}s)", flush=True)
    return pd.DataFrame(rows).sort_values("test_error_dollars").reset_index(drop=True)


def chart(results: pd.DataFrame, path) -> None:
    """Average error of each tuned model on the locked-away cars, best one highlighted."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    shown = results[results["model"] != "Median guess"].iloc[::-1]
    best = results["model"].iloc[0]
    colors = ["#0F766E" if name == best else "#94A3B8" for name in shown["model"]]
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    ax.barh(shown["model"], shown["test_error_dollars"], color=colors)
    for y, value in enumerate(shown["test_error_dollars"]):
        ax.text(value, y, f"  ${value:,.0f}", va="center", fontsize=9)
    guess = results.loc[results["model"] == "Median guess", "test_error_dollars"]
    note = f" (median guess: ${guess.iloc[0]:,.0f})" if len(guess) else ""
    ax.set(xlabel=f"Average error on 20% of cars no model saw{note}",
           title="Which model predicts used-car prices best? (lower is better)")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    cars = pd.read_parquet(LISTINGS_FILE)
    X = prepare_features(cars, most_common_models(cars), most_common_trims(cars))
    y = cars["value"]
    print(f"Tuning 6 models with 5-fold cross-validation on {round(len(X) * 0.8):,} cars, "
          f"then testing each on the other {len(X) - round(len(X) * 0.8):,}:\n")
    results = compare(X, y, candidates())

    table = results.set_index("model")[["cv_error_dollars", "test_error_dollars",
                                        "test_median_error_percent", "test_r2",
                                        "rising_curves_percent"]]
    table.columns = ["CV error ($)", "Test error ($)", "Median error (%)", "R²",
                     "Curves that rise (%)"]
    print("\n" + table.to_string())
    print("\nCV error: average across the 5 folds while tuning. Test error: on the locked-away "
          "cars.\nCurves that rise: share of test cars whose value goes up somewhere as they "
          "age.")

    REPORTS_DIR.mkdir(exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    SHOWDOWN_FILE.write_text(json.dumps(results.to_dict(orient="records"), indent=2,
                                        default=str))
    chart(results, FIGURES_DIR / "model_showdown.png")
    print(f"\nSaved {SHOWDOWN_FILE.relative_to(REPORTS_DIR.parent)} and "
          "reports/figures/model_showdown.png")


if __name__ == "__main__":
    main()
