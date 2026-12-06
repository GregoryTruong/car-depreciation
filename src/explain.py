"""Why is a car worth what it's worth?  Run:  python -m src.explain Toyota RAV4 --age 3

Breaks the model's estimate for one car into the part each input is responsible for,
using Shapley values: the same idea the SHAP library uses, computed exactly here.

How it works, in plain terms:
  Start from a "typical car": the model's average estimate over a sample of real
  listings. Then hand the model this car's details one at a time (its model, its
  age, its mileage, ...) and watch how the estimate moves. The order you hand them
  over changes how much each one seems to matter, so every possible order is tried
  and averaged. The result adds up exactly: typical car + all the effects = estimate.

Effects are measured on the model's log(value) scale, which means they're
percentages that multiply together (+20% and -10% together give x1.2 x 0.9 = +8%),
not dollars that add up.

Optional:
  --age 3             age of the car in years (default: its sweet spot)
  --miles 40000       odometer miles (default: typical for that age)
  --trim XLE          a specific trim (default: the model's most common trim)
"""

import argparse
from itertools import combinations
from math import factorial

import numpy as np
import pandas as pd

from src.features import FEATURES

# The things the explanation talks about. Make and model are one item: the model
# name already says the make, and splitting them would credit "Toyota" for what
# is really "RAV4". Each group is a list of model inputs.
GROUPS = {
    "Make and model": ["make", "model"],
    "Trim": ["trim"],
    "Body style": ["body"],
    "Drivetrain": ["drivetrain"],
    "Fuel type": ["fuel"],
    "Age": ["age"],
    "Mileage": ["mileage"],
}
GROUPS_COLUMNS = [column for columns in GROUPS.values() for column in columns]
BACKGROUND_SIZE = 200  # how many real listings define the "typical car"


def shapley_values(predict, car: pd.Series, background: pd.DataFrame,
                   groups: dict[str, list[str]]) -> tuple[float, dict[str, float]]:
    """Exact Shapley values of `predict` for one car, against a background sample.

    `predict` takes a DataFrame and returns one number per row. For every subset S
    of groups, the background rows get this car's values for the groups in S and
    their average prediction is v(S). A group's Shapley value is its average extra
    contribution v(S + group) - v(S) over all subsets, weighted by how many orderings
    of the groups each subset stands for.

    Returns (v(nothing) = the typical car, {group: effect}). The effects always add
    up to v(everything) - v(nothing).
    """
    names = list(groups)
    n = len(names)
    subsets = [frozenset(s) for size in range(n + 1) for s in combinations(names, size)]

    # One big batch: every subset's version of the background, predicted at once.
    batches = []
    for subset in subsets:
        rows = background.copy()
        for name in subset:
            for column in groups[name]:
                rows[column] = car[column]
        batches.append(rows)
    predictions = np.asarray(predict(pd.concat(batches, ignore_index=True)))
    v = dict(zip(subsets, predictions.reshape(len(subsets), len(background)).mean(axis=1)))

    effects = {}
    for name in names:
        total = 0.0
        for subset in subsets:
            if name in subset:
                continue
            weight = factorial(len(subset)) * factorial(n - len(subset) - 1) / factorial(n)
            total += weight * (v[subset | {name}] - v[subset])
        effects[name] = total
    return v[frozenset()], effects


def explain_car(bundle: dict, car: dict, background: pd.DataFrame) -> pd.DataFrame:
    """Each group's effect on this car's estimated value, biggest first.

    Columns: group, value (this car's value for it), percent (the effect as a % change
    in price) and log_effect (the raw Shapley value on the log scale).
    """
    from src.features import prepare_features

    def predict_log(rows: pd.DataFrame) -> np.ndarray:
        features = prepare_features(rows, bundle["known_models"], bundle["known_trims"])
        return bundle["model"].regressor_.predict(features)

    car = pd.Series(car)
    base, effects = shapley_values(predict_log, car, background[FEATURES], GROUPS)
    # Show what the model actually saw: rare models and trims are grouped as "Other".
    shown_as = {c: str(car[c]) if pd.notna(car[c]) else "Base" for c in GROUPS_COLUMNS}
    if f"{car['make']} {car['model']}" not in bundle["known_models"]:
        shown_as["model"] = "(rare model)"
    if pd.notna(car["trim"]) and car["trim"] not in bundle["known_trims"]:
        shown_as["trim"] = "Other (rare trim)"
    rows = []
    for group, effect in effects.items():
        shown = " ".join(shown_as[c] for c in GROUPS[group])
        rows.append({"group": group, "value": shown, "log_effect": effect,
                     "percent": float(np.expm1(effect))})
    table = pd.DataFrame(rows).sort_values("log_effect", key=np.abs, ascending=False)
    table.attrs["typical_value"] = float(np.exp(base))
    table.attrs["estimate"] = float(np.exp(base + sum(effects.values())))
    return table.reset_index(drop=True)


def background_sample(listings: pd.DataFrame, size: int = BACKGROUND_SIZE) -> pd.DataFrame:
    """A fixed random sample of real listings that stands for the "typical car"."""
    return listings.sample(min(size, len(listings)), random_state=42).reset_index(drop=True)


def overall_effects(bundle: dict, listings: pd.DataFrame, cars: int = 100,
                    background_size: int = 100) -> pd.Series:
    """How much each group moves prices on average, across a sample of real cars.

    For each sampled car, takes the size of each group's effect as a % change in
    price, ignoring whether it raised or lowered it (-30% and +30% both count as 30%).
    The result is the average of those, biggest first. A smaller background than
    explain_car's default keeps this quick, since it explains hundreds of cars.
    """
    background = background_sample(listings, background_size)
    sample = listings.sample(min(cars, len(listings)), random_state=7)
    sizes = []
    for _, car in sample[FEATURES].iterrows():
        table = explain_car(bundle, car.to_dict(), background)
        sizes.append(dict(zip(table["group"], table["percent"].abs())))
    return pd.DataFrame(sizes).mean().sort_values(ascending=False)


def chart_overall(effects: pd.Series, path) -> None:
    """A bar chart of overall_effects: what moves used-car prices the most."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 3.6))
    ordered = effects.sort_values()
    ax.barh(ordered.index, ordered.values, color="#0F766E")
    for y, value in enumerate(ordered.values):
        ax.text(value, y, f" {value:.0%}", va="center", fontsize=9)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))
    ax.set(xlabel="Average size of the effect on a car's price",
           title="What moves a used car's price the most")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def bar(percent: float, scale: float, width: int = 20) -> str:
    """A small text bar: left of the line lowers the price, right of it raises it."""
    filled = min(width, round(abs(percent) / scale * width)) if scale else 0
    if percent < 0:
        return " " * (width - filled) + "#" * filled + "|" + " " * width
    return " " * width + "|" + "#" * filled + " " * (width - filled)


def main():
    from src.depreciation import (
        describe_car,
        find_model,
        find_trim,
        is_rare_model,
        load_data,
        miles_per_year,
        trim_label,
        typical_specs,
    )

    parser = argparse.ArgumentParser(description="Explain what sets one car's estimated value.")
    parser.add_argument("make", help='e.g. Toyota (use quotes for two words: "Land Rover")')
    parser.add_argument("model", help='e.g. RAV4 or "Grand Cherokee"')
    parser.add_argument("--age", type=int, help="age in years (default: its sweet spot)")
    parser.add_argument("--miles", type=float, help="odometer miles (default: typical for the age)")
    parser.add_argument("--trim", help="e.g. XLE (default: the most common trim)")
    args = parser.parse_args()
    if args.age is not None and not 0 <= args.age <= 15:
        parser.error("--age must be between 0 and 15")
    if args.miles is not None and args.miles < 0:
        parser.error("--miles can't be negative")

    listings, new_prices, bundle = load_data()
    try:
        make, model = find_model(listings, args.make, args.model)
        trim = find_trim(listings, make, model, args.trim) if args.trim is not None else None
    except ValueError as error:
        parser.exit(1, f"{error}\n")
    specs = (typical_specs(listings, make, model, trim) if args.trim is not None
             else typical_specs(listings, make, model))
    yearly_miles = miles_per_year(listings)
    age = args.age
    if age is None:
        age = describe_car(listings, new_prices, bundle, specs, yearly_miles)["sweet_spot"]
    miles = args.miles if args.miles is not None else age * yearly_miles

    car = {**specs, "age": age, "mileage": miles}
    table = explain_car(bundle, car, background_sample(listings))
    typical, estimate = table.attrs["typical_value"], table.attrs["estimate"]

    name = f"{make} {model} {trim_label(specs['trim'])}"
    print(f"\n{name}, {age} year{'s' if age != 1 else ''} old, {miles:,.0f} miles")
    print(f"Estimated value: ${estimate:,.0f}\n")
    print(f"A typical car in the data is worth ${typical:,.0f}. What moves this one from there:\n")
    scale = table["percent"].abs().max()
    for row in table.itertuples():
        value = row.value if row.group not in ("Age", "Mileage") else (
            f"{age} yrs" if row.group == "Age" else f"{miles:,.0f} mi")
        print(f"  {row.group:<15} {value[:22]:<22} {row.percent:>+6.0%}  {bar(row.percent, scale)}")
    print("\nPercentages multiply rather than add: +20% and -10% together make +8%.")
    print("They come from Shapley values (the idea behind SHAP), computed exactly.")
    print("The typical car mixes every age and mileage, so a car of average age can get a")
    print("small boost: very old cars pull the typical value down more than new ones lift it.")
    if is_rare_model(bundle, make, model):
        print(f"\nNote: too few {make} {model} listings to learn it by name, so the model "
              f"treats it as\na rare {make} model.")
    print("\nThis is the model's raw estimate. src.predict smooths the curve over all ages, "
          "so its\nvalue for the same age can differ by a few percent.")


if __name__ == "__main__":
    main()
