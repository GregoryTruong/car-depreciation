"""Compare two cars side by side.  Run:  python -m src.compare "Toyota RAV4" "Honda CR-V"

Each car is "Make Model" with an optional trim at the end: "Toyota RAV4 XLE",
"Ford F150 Raptor", "Land Rover Defender".

Optional:
  --hold 5            how many years you plan to keep the car (default 3)
  --miles 15000       how many miles you drive per year (default: typical from the data)
  --chart out.png     also save a chart of both curves
"""

import argparse

from src.depreciation import (
    MAX_AGE,
    describe_car,
    is_rare_model,
    load_data,
    miles_per_year,
    ownership_cost,
    parse_car,
    trim_label,
    typical_specs,
)


def years_old(age: int) -> str:
    return "new" if age == 0 else ("1 year old" if age == 1 else f"{age} years old")


def car_name(car: dict) -> str:
    specs = car["specs"]
    return f"{specs['make']} {specs['model']} {trim_label(specs['trim'])}"


def cheaper(cars: list[dict], costs: list[float]) -> str:
    """One line saying which car loses less value per year, and by how much."""
    first, second = costs
    if abs(first - second) < 50:
        return "About the same."
    winner, loser = (0, 1) if first < second else (1, 0)
    return (f"{car_name(cars[winner])} loses ${abs(first - second):,.0f}/yr less "
            f"than the {car_name(cars[loser])}.")


def save_chart(cars: list[dict], path: str) -> None:
    import matplotlib

    matplotlib.use("Agg")  # draw to a file without opening a window
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for car, color in zip(cars, ("#0F766E", "#B45309")):
        values, curve = car["values"], car["curve"]
        ax.plot(values.index, values.values, color=color, linewidth=2, label=car_name(car))
        if car["show_range"]:
            ax.fill_between(curve["age"], curve["low"], curve["high"], color=color, alpha=0.15,
                            linewidth=0)
        spot = car["sweet_spot"]
        ax.scatter([spot], [values[spot]], color=color, s=40, zorder=3)
    ax.set(xlabel="Age (years)", ylabel="Value ($)",
           title="Value by age (shaded = likely range, dot = sweet spot)")
    ax.set_xticks(range(0, MAX_AGE + 1))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x / 1000:,.0f}k"))
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Compare the depreciation of two cars.")
    parser.add_argument("first", help='e.g. "Toyota RAV4" or "Toyota RAV4 XLE" (use quotes)')
    parser.add_argument("second", help='e.g. "Honda CR-V"')
    parser.add_argument("--hold", type=int, default=3, help="years you plan to keep it")
    parser.add_argument("--miles", type=float, help="miles you drive per year")
    parser.add_argument("--chart", help="save a chart of both curves to this file (.png)")
    args = parser.parse_args()
    if args.hold < 1:
        parser.error("--hold must be at least 1 year")
    if args.hold >= MAX_AGE:
        parser.error(f"--hold must be less than {MAX_AGE} years (the curves stop at {MAX_AGE})")
    if args.miles is not None and args.miles <= 0:
        parser.error("--miles must be more than 0")

    listings, new_prices, bundle = load_data()
    yearly_miles = args.miles if args.miles is not None else miles_per_year(listings)
    cars = []
    for text in (args.first, args.second):
        try:
            make, model, trim, trim_given = parse_car(listings, text)
        except ValueError as error:
            parser.exit(1, f"{error}\n")
        specs = (typical_specs(listings, make, model, trim) if trim_given
                 else typical_specs(listings, make, model))
        car = describe_car(listings, new_prices, bundle, specs, yearly_miles)
        car["show_range"] = not is_rare_model(bundle, make, model)
        car["listings"] = int(((listings["make"] == make) & (listings["model"] == model)).sum())
        cars.append(car)

    width = max(len(car_name(car)) for car in cars) + 2
    print(f"\n{yearly_miles:,.0f} miles/year\n")
    for car in cars:
        specs = car["specs"]
        estimated = "estimated" in car["price_source"]
        print(f"  {car_name(car):<{width}}{specs['body']}, {specs['drivetrain']}, {specs['fuel']}"
              f"  ({car['listings']} listings)  new: ${car['new_price']:,.0f}"
              f"{' (estimated)' if estimated else ''}")
    if any("estimated" in car["price_source"] for car in cars):
        print("  Estimated new prices assume the typical 20% first-year drop, so 'bought new'\n"
              "  costs are less exact than the used-car numbers.")

    print(f"\n{'Age':>4}" + "".join(f"  {car_name(car)[:24]:>24}" for car in cars))
    for age in range(0, MAX_AGE + 1):
        cells = []
        for car in cars:
            value = car["values"][age]
            share = value / car["new_price"]
            marker = "*" if age == car["sweet_spot"] else " "
            cells.append(f"${value:>8,.0f} ({share:>4.0%}){marker}")
        print(f"{age:>4}" + "".join(f"  {cell:>24}" for cell in cells))
    print("* = sweet spot (best age to buy)")

    print(f"\nAverage value lost per year, keeping it {args.hold} "
          f"year{'s' if args.hold != 1 else ''}:")
    costs_new = [ownership_cost(car["values"], 0, args.hold) for car in cars]
    print("  Bought new:        " + "   ".join(
        f"{car_name(car)} ${cost:,.0f}" for car, cost in zip(cars, costs_new)))
    print(f"    {cheaper(cars, costs_new)}")
    # Each car at its own sweet spot (as far as the 10-year curve allows).
    buy_ages = [min(car["sweet_spot"], MAX_AGE - args.hold) for car in cars]
    costs_spot = [ownership_cost(car["values"], age, args.hold)
                  for car, age in zip(cars, buy_ages)]
    print("  At sweet spot:     " + "   ".join(
        f"{car_name(car)} ${cost:,.0f} ({years_old(age)})"
        for car, cost, age in zip(cars, costs_spot, buy_ages)))
    print(f"    {cheaper(cars, costs_spot)}")

    kept = [car["values"][5] / car["values"][1] for car in cars]
    print("\nValue kept from year 1 to year 5:  " + "   ".join(
        f"{car_name(car)} {share:.0%}" for car, share in zip(cars, kept)))

    for car in cars:
        if car["listings"] < 40:
            print(f"\nNote: fewer than 40 listings for the {car_name(car)}, "
                  "so treat its curve as rough.")
    if args.chart:
        save_chart(cars, args.chart)
        print(f"\nSaved chart to {args.chart}")


if __name__ == "__main__":
    main()
