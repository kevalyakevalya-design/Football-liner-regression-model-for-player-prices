# Understanding baseline.py

`football_value/baseline.py` estimates player market value in euros using **ridge regression**, a regularized form of linear regression. This guide covers its methods, maths, inputs, and output. The separate LLM guide is `README_MODEL.md`.

**Current status:** the implementation is tested, but the included dataset is synthetic. Real football accuracy has not been measured. The target is historical market value, which differs from an actual transfer fee.

## 1. Inputs and outputs

The Python API receives a list of dictionaries. Each row represents one player's completed-season performance and context available before a dated valuation.

| Input | Meaning |
|---|---|
| `player_id` | Stable identifier; not a predictive feature |
| `season_end_date` | End of the season being summarized |
| `feature_as_of` | Date when all inputs were available |
| `valuation_date` | Date of the historical label or requested estimate |
| `data_kind` | `real` or `synthetic` |
| `age`, `minutes` | Required numeric features |
| `position`, `league` | Required categorical features |
| `market_value_eur` | Required for training/evaluation, optional for prediction |

Optional numeric features are `goals_per90`, `assists_per90`, `xg_per90`, `xa_per90`, `tackles_per90`, `interceptions_per90`, `saves_per90`, and `contract_months`.

Per-90 rates are `season total / minutes × 90`. Keep provider definitions consistent. Use Python `None` or a blank CSV cell for an unknown value; zero means an observed zero.

The feature list is explicit. Player IDs, dates, target values, and arbitrary extra columns are excluded from regression inputs. This prevents a current-value column from accidentally becoming a predictor.

Each row uses **one completed season**. Several seasons provide more training examples; the model does not yet combine a player's three-season history or calculate development trends.

`predict` returns a NumPy array of euro estimates. `explain` returns estimates and contributing factors. `evaluate` returns errors and benchmark comparisons. None calls the LLM.

## 2. Imports and class structure

`numpy` handles arrays, statistics, and least squares. `json` saves and loads the fitted state. `Path` manages files, and `math` checks scalar settings. Imports from `.data` supply the feature definitions and validation rules.

The leading dot means a sibling module in the package. Use package imports or the CLI from the project directory; running `baseline.py` alone can cause a relative-import error.

`self` stores an instance's settings and learned state. `_design` is a static helper because it does not need instance state. `load` is a class method so it can construct a fitted instance. Underscore-prefixed methods are internal helpers by convention.

## 3. The regression maths

A linear model combines features using learned coefficients:

```text
prediction = intercept + beta1*z1 + beta2*z2 + ... + betap*zp
```

Here, the target is `y = log(1 + market_value_eur)`, using the natural logarithm. NumPy's `log1p` calculates it accurately. Adding one allows genuine zero targets.

A log target compresses the scale of expensive players and emphasizes relative differences more than raw euro squared error. It does not optimize exact percentage error.

Ridge solves:

```text
minimize: sum_i (y_i - intercept - Z_i @ beta)^2
          + alpha * sum_j beta_j^2
```

`Z` is the standardized feature matrix. The first term rewards fitting labels; the second discourages large coefficients. This helps when inputs overlap, such as goals and expected goals.

Larger `alpha` means stronger regularization. The default `10` is a starting setting, not a value tuned on football data. Alpha must be positive; this implementation does not accept ordinary unregularized regression with alpha zero. The intercept is not penalized.

The objective uses a sum of errors, so a fixed alpha's relative influence changes with training-set size. Tune it using a separate chronological validation period.

To return to euros:

```text
estimate = max(0, exp(predicted_log_value) - 1)
```

The model is linear in its coefficients, but transformed inputs and an exponential output make its relationship with raw statistics nonlinear. Including both age and age squared lets it learn an age curve without hardcoding a peak age.

## 4. ValuationBaseline.__init__

`ValuationBaseline(alpha=10.0)` checks that alpha is positive and finite, rejects booleans, and stores it as a float. It initializes `state=None`, meaning no model has been fitted yet.

Prediction and saving require fitted or loaded state. Fitting uses a direct least-squares solution, so there are no epochs or neural-network optimizer steps.

## 5. _design: constructing the feature matrix

`_design(rows, medians, categories)` returns a numeric matrix, ordered column names, and original-feature group names. Medians and category lists are supplied rather than learned inside this helper.

For each numeric input, it:

1. Creates a missingness flag: one for unknown, zero for observed.
2. Replaces unknown values with the saved training median.
3. Transforms minutes using `log(1 + minutes)`.
4. Adds value and missingness columns.
5. Adds age squared for the age feature.

For example, if training median xG per 90 is 0.20:

```text
observed 0.35 → value 0.35, missing flag 0
unknown      → value 0.20, missing flag 1
observed 0   → value 0.00, missing flag 0
```

This lets the model distinguish observed values from replacements, but does not recover unknown statistics. Age and minutes are required, so their missingness flags remain zero for valid rows.

Log minutes can express diminishing changes with raw playing time. The coefficient's sign is learned; more minutes are not automatically rewarded.

Positions and leagues become one-hot columns: one for the matching category, zero otherwise. Category lists are sorted for reproducible ordering. All training-observed categories get columns; ridge handles their linear dependencies.

With ten numeric features, four positions, and five leagues, the matrix has 30 columns: ten values, ten missingness flags, age squared, and nine category flags.

Column names distinguish `age`, `age_missing`, and `age_squared`; all share group `age` for explanations. Category columns similarly share `position` or `league`. `np.column_stack` assembles the matrix, and a finiteness check rejects transformation overflow.

## 6. fit: learning the baseline

`fit(rows)` performs these steps:

1. **Validate:** require historical targets and at least two rows. Two is a software minimum, not enough evidence for a useful valuation model.
2. **Learn medians and bounds:** ignore missing values when calculating each numeric median, minimum, and maximum. A wholly missing feature gets a zero placeholder and `None` bounds; it cannot learn a varying value effect.
3. **Learn categories:** use only categories present in training.
4. **Build features:** call `_design` with those training-derived settings.
5. **Standardize:** subtract each column's training mean and divide by its population standard deviation. This includes categories and missingness flags. Scales below `1e-12` become one to avoid dividing by zero.
6. **Transform labels:** calculate `log1p` values. Their mean becomes the intercept because the feature columns are centered.
7. **Solve ridge:** obtain coefficients with augmented least squares.
8. **Store state:** retain everything needed to reproduce predictions and return `self`.

Standardization uses:

```text
Z_ij = (X_ij - training_mean_j) / training_scale_j
```

The augmented system is:

```text
A = [Z; sqrt(alpha) * identity_matrix]
c = [targets - intercept; zeros]
coefficients = least_squares(A, c)
```

The added identity rows produce the ridge penalty. With `n` records and `p` columns, `A` has shape `[n+p, p]`. `np.linalg.lstsq` avoids explicitly inverting a normal-equation matrix. Nonfinite coefficients are rejected.

Saved state includes format/model identifiers, target/currency, provenance, alpha, training counts/dates, medians, bounds, categories, column names/groups, means/scales, coefficients, and intercept. Arrays become lists for JSON. Individual training records are not stored.

The intercept is a mean **log value**, not a mean euro value. Bounds are used for warnings, not input clipping.

## 7. _predict_parts and predict

`_predict_parts(rows)` performs the shared prediction work:

- Require fitted state and validate inputs; labels may be absent.
- Require matching real/synthetic provenance.
- Require every valuation date to be later than the final training date.
- Rebuild columns using saved medians/categories and check their names.
- Standardize using saved means/scales, multiply by coefficients, and sum with the intercept.
- Apply `expm1`, floor negative euro estimates at zero, and reject nonfinite results.

It returns cleaned rows, euro estimates, raw log estimates, and per-column contributions. `predict(rows)` returns just the euro array.

Prediction never learns new preprocessing. If a target is supplied, it is validated but not used to predict. Public prediction also deliberately rejects training-era dates, so this interface cannot calculate in-sample scores using `predict(training_rows)`.

A valid category absent from training gets zeros in its raw category columns. It has no dedicated learned coefficient. After centering, those zeros become negative training means, so its grouped contribution need not be zero; `explain` warns about it.

## 8. explain: understanding the reasons

`explain(rows)` runs the same prediction calculation, then groups contributions by original feature. Age includes its age, missingness, and squared-age columns; all position flags combine into one position factor.

```text
column contribution = standardized value * coefficient
raw log prediction = intercept + sum of grouped contributions
```

Groups are sorted by absolute contribution. Each factor contains its feature name, input value, contribution, and `raises`, `lowers`, or `neutral` direction.

Contributions are relative to the **mean transformed training feature vector**, which may not represent any actual player. They add in log space, not euros. A contribution of `+0.4`, holding others fixed, multiplies `1 + raw value` by `exp(0.4)`, approximately 1.492.

These describe model associations, not causal effects. A positive age contribution at 24 does not necessarily mean increasing age to 25 raises the estimate. Correlated inputs can also change coefficients and contribution signs.

Reports include player/date, provenance, final euro estimate, intercept, raw log prediction, factors, and warnings. Warnings cover missing inputs, wholly missing training features, out-of-range values, unseen categories, synthetic data, fewer than 450 minutes, and zero-clipped estimates.

The 450-minute threshold is a reporting rule. Warnings do not automatically discount prices or create uncertainty intervals. Numeric ranges do not clip inputs.

## 9. save and load

`save(path)` requires fitted state, creates the parent directory, and writes formatted UTF-8 JSON. `allow_nan=False` refuses nonfinite JSON numbers.

Saving coefficients alone would be insufficient: the same input needs the same imputation, column order, and standardization.

`ValuationBaseline.load(path)` reads the JSON without retraining. It checks model/version/target/currency identifiers, alpha, array lengths and finiteness, positive scales, finite intercept, and matching group count. It then returns the restored instance.

These are selected structural checks, not a complete metadata audit. Do not manually alter saved training dates or provenance. Prediction equality after saving/reloading is covered by tests.

## 10. metrics and evaluate

`metrics(actual, predicted)` requires matching nonempty one-dimensional vectors of finite nonnegative euro values. It returns:

| Metric | Meaning |
|---|---|
| `count` | Number of examples |
| `mae_eur` | Mean absolute euro error |
| `median_absolute_error_eur` | Middle absolute euro error |
| `rmsle` | Root mean squared difference between log1p estimates and labels |

For labels `[0, 10]` and estimates `[2, 6]`, absolute errors are `[2, 4]`; MAE and median error are both 3. RMSLE is neither euros nor an exact percentage or confidence score.

`evaluate(model, train, test)` validates labeled records and evaluates an already fitted model. It compares ridge with two training-derived benchmarks: one global median and a median per position, falling back to the global median for unseen positions.

It also reports ridge errors by position/league, date ranges, row counts, and how many test rows have player IDs absent from training. That count concerns rows, not distinct players.

Pass the same training records used to fit the model. The helper does not independently verify their identity; the CLI supplies them correctly. Small subgroup counts provide weak evidence. A player can appear at different dates in both sets, since the task is to estimate later values and identity is not a predictor.

## 11. Supporting data rules

In `data.py`:

- `parse_date` requires exact `YYYY-MM-DD` dates.
- `number` converts numeric inputs and rejects invalid, negative, nonfinite, boolean, or required-missing values.
- `validate_rows` checks required fields, accepted categories, age 14–60, consistent provenance, and unique player/date pairs. Per-90 values must be blank at zero minutes.
- `read_csv` rejects duplicate headers or mismatched field counts, then validates records.
- `temporal_split` puts valuation dates before a cutoff in training and dates on/after it in testing.

The enforced ordering is:

```text
season_end_date <= feature_as_of <= valuation_date
season_end_date < valuation_date
```

Dates are declarations: source publication times and retrospective corrections still require an audit. No random split or automatic validation set is used. Reserve a separate chronological validation period for tuning and keep the final test period untouched.

## 12. Run it

From the project directory:

```python
from football_value.baseline import ValuationBaseline, evaluate
from football_value.data import temporal_split
from football_value.demo import synthetic_rows

train, test = temporal_split(synthetic_rows(), "2024-01-01")
model = ValuationBaseline(alpha=10).fit(train)
print(evaluate(model, train, test)["ridge"])
print(model.explain([test[0]])[0])
model.save("runs/guide/baseline.json")
restored = ValuationBaseline.load("runs/guide/baseline.json")
```

Or use the CLI:

```sh
python3 -m football_value demo --output demo_output

python3 -m football_value train \
  --csv data/players.csv --test-from 2024-01-01 \
  --output runs/first_baseline
```

The first command uses invented data. The second requires a populated historical CSV. Outputs include the model, evaluation, and prediction reports. The saved model remains trained only on earlier records; test labels are not used to refit it.

For later unlabeled snapshots, use the `predict` command shown in the main README. The complete input contract is in `data/SCHEMA.md`.

## 13. Current limits

There are no multi-season trends, position-by-stat interactions, injury inputs, calibrated intervals, or LLM-generated explanations. Shared coefficients may not capture different roles well. The model needs consistent real historical labels and later-season evaluation before its accuracy can be assessed.

Exponentiating a mean log prediction does not generally produce the arithmetic mean euro value; this baseline has no bias correction. Linear regression is a starting benchmark, not an established best model. See `VERIFICATION.md` for the checks performed.
