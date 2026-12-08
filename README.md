# Car Depreciation Analyzer

[![tests](https://github.com/GregoryTruong/car-depreciation/actions/workflows/tests.yml/badge.svg)](https://github.com/GregoryTruong/car-depreciation/actions/workflows/tests.yml)

**When is the smartest time to buy a used car?**

Sites like AutoTrader tell you whether *one listing* is a fair price. They don't tell you
*which car* holds its value, or *how old* a car should be before you buy it. This project
treats cars like assets that lose value: it trains a machine learning model on
**16,000+ used-car listings** to estimate depreciation curves for each model, find the
"sweet spot" age to buy, and rank which cars hold their value best.

It runs as a **terminal pipeline**: download, clean, train, analyze. Plus a small
command-line tool to look up any car.

## Key findings

- **The first year is the most expensive.** A 1-year-old car is worth about **80%** of
  its new price on average, so roughly 20% disappears in year one.
- **Buying at the sweet spot cut the yearly cost of ownership roughly in half** for 5 of
  the 6 example models. For a
  Toyota Camry kept 3 years, you'd lose about $4,400/year buying new vs. about
  $2,300/year buying it 2 years old.
- **Toyota holds value best.** Tacoma, Corolla and 4Runner keep 75-78% of their
  value from year 1 to year 5. **Luxury SUVs lose the most**: a Porsche Cayenne keeps 46%
  and a BMW X5 47%.
- **The car you pick matters more than how old it is.** Across 300 random listings, make
  and model move a price by 24% on average, age by 21% and mileage by 19%. Trim adds
  8%, and body style and fuel type barely matter once the model is known (see
  [why a car is worth what it's worth](#why-is-a-car-worth-what-its-worth)).
- **Electric cars depreciate a little faster than gas cars** (60% vs. 62% kept from year 1
  to 5). Only 14 electric models had enough data, so this is a weak signal.

![Depreciation curves](reports/figures/example_curves.png)

![Best and worst models](reports/figures/best_worst_models.png)

Full results with all charts: [reports/findings.md](reports/findings.md)

## The model

A **gradient boosting** model (scikit-learn `HistGradientBoostingRegressor`) predicts a
car's market value from its make, model, trim, body style, drivetrain, fuel type, age and
mileage. Tested on 3,294 cars it never saw during training:

| Model | Avg error | Median error | R² |
|---|---|---|---|
| Median guess (baseline) | $13,862 | 38.4% | -0.05 |
| Linear regression (baseline) | $3,433 | 7.9% | 0.89 |
| **Gradient boosting** | **$2,530** | **5.6%** | **0.93** |

Adding **trim level** (a base Camry LE vs. a sporty XSE, or an F150 XL vs. a Raptor) cut the
average error by 28%, from $3,532 to $2,530, and put 47% of estimates inside Kelley Blue
Book's fair price range, up from 37%.

Design choices:
- **Predicts log(value)** so errors are measured as percentages, not dollars. A $2,000
  miss matters more on a $10,000 car than on an $80,000 one.
- **Trim names are shared across brands.** "Limited" or "Platinum" means a well-equipped
  car at Toyota, Ford or Jeep, so the model learns from all of them. In a side-by-side test
  this was more accurate than treating every model + trim pair as its own category.
  Drivetrain and body words are stripped first, so "XLE AWD" and "XLE" are the same trim,
  and listings with no real trim name ("AWD", "4MATIC Sedan", "Base") count as the base trim.
- **Monotonic constraints:** value can only go *down* as age and mileage go up. Without
  this, noise could make a 6-year-old car "worth more" than a 5-year-old one.
- **Smoothed curves:** each model's predictions are fit with a constant-percentage
  decline, so random bumps don't decide the sweet spot.

### Model showdown: why gradient boosting?

Six kinds of model competed on the same cars (`python -m src.showdown`). Each one's
settings were tuned with 5-fold cross-validation on 80% of the cars, then every tuned
model was scored once on the other 20%, which no tuning step ever saw. Gradient boosting
got the most tuning tries (20), the neural network 12, and the others 8.

| Model | CV error | Test error | Median error | R² | Rising curves* |
|---|---|---|---|---|---|
| Neural network | **$2,286** | **$2,256** | **4.8%** | **0.944** | 0% |
| Gradient boosting (tuned) | $2,597 | $2,348 | 5.0% | 0.937 | 0%, guaranteed |
| Nearest neighbors | $2,934 | $2,696 | 5.4% | 0.927 | 60% |
| Linear regression | $3,501 | $3,432 | 7.8% | 0.885 | 0% |
| Random forest | $4,325 | $4,080 | 9.1% | 0.851 | 57% |
| Median guess | $13,599 | $13,862 | 38.4% | -0.05 | |

_*Share of 300 test cars whose estimate goes up somewhere as the car ages from 0 to 15
years, with typical mileage added each year._

![Model showdown](reports/figures/model_showdown.png)

What it shows:
- **A small neural network is the most accurate.** It beat gradient boosting in all 5
  cross-validation folds, by about $310 a car (12%) on average. On the final test cars
  the gap was only $90, so the test number flatters gradient boosting.
- **Tuning helped gradient boosting.** On the same test cars it went from $2,530 with the
  settings the project uses now to $2,348.
- **Accuracy isn't everything here.** Nearest neighbors and the random forest make about
  6 in 10 cars "gain value" at some age, which would break the depreciation curves.
  Gradient boosting can be *forced* never to do that (the monotonic constraints below).
  The neural network didn't do it on the cars checked, but nothing guarantees it.
- **The random forest came last**, behind plain linear regression. A likely reason is
  that the 250 car model names reach it as arbitrary numbers, so its trees can't easily
  group similar models. I didn't tune it further.

The project keeps gradient boosting for now: the neural network is more accurate, but
gradient boosting is the one that can promise a car never gains value as it ages.

**What matters most** (how much accuracy drops when a column is shuffled): the specific
model matters most, then age and mileage, then trim, with make, drivetrain, fuel and body
much smaller.

### Price ranges

A single number hides how much prices vary, so every value also comes with a **likely
range**: the middle 80% of what similar cars are worth. Two extra gradient boosting models
predict the low end (10th percentile) and high end (90th percentile) instead of the typical
value. Models like this tend to make ranges too narrow, so a quarter of the training cars is
held back to measure that and stretch the range to match ("conformal" calibration).

Checked on the 3,294 unseen test cars, **81.5%** landed inside their range (the goal is 80%).
A typical range is about 24% of the car's value wide, for example $33k to $39k for a
2-year-old RAV4 XLE. Ranges are wider, and a little less reliable (about 77% coverage), for
cheap older cars, where condition matters more.

In the year-by-year table the range is smoothed like the value, so it never jumps up as the
car ages. Models with fewer than 10 listings get no range at all: they're grouped together
as "Other", so their range would come from all rare cars mixed together and be too wide to
help.

### Reality check on a second dataset

The model was also tested against **real dealer asking prices** from a separate source
(Marketcheck). Dealers asked a median of **10% above** the model's market value, which
is expected since asking prices are a starting point for negotiation.

![Reality check](reports/figures/reality_check.png)

## How the "sweet spot" is defined

The sweet spot is the **first age at which a car starts losing value more slowly than its
10-year average.** Before that point you're paying for the steep early drop (including
"driving off the lot"). After it, depreciation has calmed down.

## Try it

```bash
python -m src.predict Toyota RAV4
```
```
Toyota RAV4 XLE  (SUV, AWD/4WD, Gas)
Based on 244 listings, 101 of them this trim, 10,293 miles/year
Most common trim shown. Others: LE, XLE Premium, Limited, XSE, SE  (use --trim)

 Age     Miles      Value       Likely range  % of new  Lost that year
   0         0  $  47,856                         100%
   1    10,293  $  38,521    $36.5k - $42.0k       80%          $9,335
   2    20,585  $  35,312    $33.4k - $38.6k       74%          $3,209  <- sweet spot
   3    30,878  $  32,371    $30.6k - $35.4k       68%          $2,942
   ...
Likely range: about 8 in 10 similar cars are worth an amount in this range.

Keeping it 3 years, average value lost per year:
  Buy new:            $5,162/yr
  Buy 2 years old:    $2,703/yr  (saves $2,458/yr)
```

Options: `--trim Limited` (a specific trim, default is the most common one; `--trim base`
for listings without a named trim),
`--hold 5` (years you'll keep it), `--miles 15000` (miles you drive per year).

### Compare two cars

```bash
python -m src.compare "Toyota RAV4" "Honda CR-V" --hold 5 --chart compare.png
```
```
10,293 miles/year

  A  Toyota RAV4 XLE  SUV, AWD/4WD, Gas  (101 listings of this trim, 244 total)  new: $47,856 (estimated)
  B  Honda CR-V EX-L  SUV, AWD/4WD, Gas  (94 listings of this trim, 282 total)  new: $38,750
  Estimated new prices assume the typical 20% first-year drop, so 'bought new'
  costs are less exact than the used-car numbers.

 Age                         A                         B
   0         $  47,856 (100%)          $  38,750 (100%)
   1         $  38,521 ( 80%)          $  37,200 ( 96%)
   2         $  35,312 ( 74%)*         $  34,258 ( 88%)
   3         $  32,371 ( 68%)          $  31,548 ( 81%)
   ...
   5         $  27,202 ( 57%)          $  26,755 ( 69%)
   6         $  24,936 ( 52%)          $  24,639 ( 64%)*
   ...
* = sweet spot (best age to buy)

Average value lost per year, keeping it 5 years:
  Bought new:        Toyota RAV4 XLE $4,131   Honda CR-V EX-L $2,399
    Honda CR-V EX-L loses $1,732/yr less than the Toyota RAV4 XLE.
  Bought used:       Toyota RAV4 XLE $2,491 (2 years old)   Honda CR-V EX-L $1,807 (5 years old)
    Honda CR-V EX-L loses $684/yr less than the Toyota RAV4 XLE.
    The curve stops at 10 years, so the Honda CR-V EX-L is bought 5 years old instead of at its sweet spot (6 years old).

Value kept from year 1 to year 5:  Toyota RAV4 XLE 71%   Honda CR-V EX-L 72%
```

![RAV4 vs CR-V](reports/figures/compare_rav4_crv.png)

Each car is written as "Make Model", with an optional trim at the end: `"Ford F150 Raptor"`,
`"Land Rover Range Rover Sport"`, `"Toyota RAV4 base"`. `--chart` saves both curves with
their likely ranges. The RAV4 XLE had no new listings, so its new price is estimated (the
tool says so). That's why it looks like it loses more in year one.

### Why is a car worth what it's worth?

```bash
python -m src.explain Nissan Versa --age 5
```
```
Nissan Versa SV, 5 years old, 51,463 miles
Estimated value: $13,889

A typical car in the data is worth $25,505. What moves this one from there:

  Make and model  Nissan Versa             -42%  ####################|
  Drivetrain      FWD                       -9%                  ####|
  Trim            SV                        -8%                  ####|
  Age             5 yrs                     +7%                      |####
  Mileage         51,463 mi                 +5%                      |##
  Body style      Sedan                     -1%                      |
  Fuel type       Gas                       +0%                      |
```

This splits one estimate into the part each input is responsible for. It starts from a
"typical car" (the model's estimate averaged over 200 real listings, on the log scale it
predicts in), then hands the model
this car's details one at a time and watches the estimate move. The order changes how much
each detail seems to matter, so every order is tried and averaged. These are
[Shapley values](https://en.wikipedia.org/wiki/Shapley_value), the idea behind the SHAP
library. With only 7 inputs every combination can be checked (128 of them), so they are
computed exactly instead of approximated, and they always add up to the estimate.

Being 5 years old slightly *raises* the Versa's value. The typical car is an average over
listings from brand new to 15+ years old, and the old, high-mileage ones pull that
average down more than the new ones pull it up.
A Chevrolet Corvette Stingray at the same age gets +66% from its model and +16% from its trim.

Done for 300 random listings (against a smaller 100-listing typical car, to keep it quick),
the average size of each effect, up or down, shows what moves prices overall:

![What moves prices](reports/figures/price_drivers.png)

Options: `--age 3`, `--miles 40000`, `--trim Limited`. Make and model count as one input,
since the model name already says the make. Models and trims with too few listings are
learned as "Other", and the output says so. The estimate is the model's raw number, so it
can differ by a few percent from `src.predict`, which smooths the whole curve.

I wrote the Shapley code myself instead of using the `shap` package: its tree explainer
didn't add up to the model's own predictions for this model's categorical inputs (off by
a factor of almost 4 on some cars), and exact values are cheap with this few inputs.

## Run the pipeline

Needs Python 3.11 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python -m src.download   # 1. get the data (~29 MB)
python -m src.clean      # 2. clean and standardize it
python -m src.train      # 3. train the model, print accuracy
python -m src.analyze    # 4. depreciation analysis, charts, findings.md
python -m src.showdown   # optional: 6 models compared with cross-validation (~4 min)
pytest                   # tests
```

## Project structure

```
src/
  config.py        File paths and data sources
  download.py      Step 1: download raw data
  clean.py         Step 2: clean and match labels across both datasets
  features.py      Model inputs and the gradient boosting setup
  train.py         Step 3: train, compare against baselines, measure accuracy
  depreciation.py  Value curves, sweet spot and cost-of-ownership math
  analyze.py       Step 4: rankings, charts and the findings report
  predict.py       Command-line tool for one car
  compare.py       Command-line tool for two cars side by side
  explain.py       Shapley values: why one car is worth what it's worth
  showdown.py      Six model types tuned and compared with cross-validation
tests/             Tests for the cleaning rules and depreciation math
reports/           Charts, findings and accuracy metrics (generated)
```

## Data

- **AutoTrader listings** (Sept 2026), free sample from
  [Rebrowser on Hugging Face](https://huggingface.co/datasets/rebrowser/autotrader-dataset),
  CC BY-NC 4.0. The free sample hides listing prices, so a car's value is the midpoint of
  its **Kelley Blue Book fair price range**. New-car MSRPs come from the new listings.
- **Marketcheck dealer listings**
  ([Hugging Face](https://huggingface.co/datasets/Marketcheck/us_used_car_inventory_data)),
  used only for the reality check.

## Limitations

- **One snapshot in time.** The curves compare *different* cars of different ages listed
  in the same month, not the same car followed over 10 years.
- **New prices are today's prices.** A 2018 car cost less new than a 2026 one, so
  long-term depreciation is somewhat overstated.
- **Trim names are messy.** Sellers type them freely ("AWD 2.5 S w/ Preferred Package"),
  so rare spellings fall into an "Other" group, and "Base" also covers listings whose trim
  wasn't given. Rankings and charts use each model's most common trim.
- **New prices per trim are sparse.** Only 327 trims had new listings. For the rest, the new
  price is estimated from the car's 1-year-old value and the typical 20% first-year drop.
- **US data.** The pipeline is built so a different market (for example Ontario
  listings) could be swapped in through `download.py` and `clean.py`.
