print("hello world!! im so excited ")
"""Ridge regression on log(1 + market value), using NumPy only.

All preprocessing is fitted on training rows. The feature allowlist excludes
player identity, dates, and valuations. Contributions explain the fitted model,
not causal effects on transfer prices.
"""

import json
import math
from pathlib import Path

import numpy as np

from .data import CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET, validate_rows


class ValuationBaseline:
    def __init__(self, alpha=10.0):
        if isinstance(alpha, bool) or not math.isfinite(alpha) or alpha <= 0:
            raise ValueError("alpha must be positive and finite")
        self.alpha = float(alpha)
        self.state = None

    @staticmethod
    def _design(rows, medians, categories):
        columns, names, groups = [], [], []
        for name in NUMERIC_FEATURES:
            missing = np.array([r[name] is None for r in rows], dtype=float)
            values = np.array([medians[name] if r[name] is None else r[name] for r in rows])
            if name == "minutes":
                values = np.log1p(values)
            columns.append(values)
            names.append("log1p_minutes" if name == "minutes" else name)
            groups.append(name)
            columns.append(missing)
            names.append(name + "_missing")
            groups.append(name)
            if name == "age":
                columns.append(values ** 2)
                names.append("age_squared")
                groups.append(name)
        for name in CATEGORICAL_FEATURES:
            for category in categories[name]:
                columns.append(np.array([r[name] == category for r in rows], dtype=float))
                names.append(f"{name}={category}")
                groups.append(name)
        matrix = np.column_stack(columns)
        if not np.isfinite(matrix).all():
            raise ValueError("Feature transformation produced nonfinite values")
        return matrix, names, groups

    def fit(self, rows):
        rows = validate_rows(rows)
        if len(rows) < 2:
            raise ValueError("Need at least two training rows")
        medians, bounds = {}, {}
        for name in NUMERIC_FEATURES:
            values = [r[name] for r in rows if r[name] is not None]
            medians[name] = float(np.median(values)) if values else 0.0
            bounds[name] = [min(values), max(values)] if values else None
        categories = {name: sorted({r[name] for r in rows}) for name in CATEGORICAL_FEATURES}
        matrix, names, groups = self._design(rows, medians, categories)
        means, scales = matrix.mean(axis=0), matrix.std(axis=0)
        scales[scales < 1e-12] = 1.0
        standardized = (matrix - means) / scales
        targets = np.log1p([r[TARGET] for r in rows])
        intercept = float(targets.mean())
        # Augmented least squares avoids explicitly inverting X.T @ X.
        augmented = np.vstack([standardized, np.sqrt(self.alpha) * np.eye(matrix.shape[1])])
        rhs = np.concatenate([targets - intercept, np.zeros(matrix.shape[1])])
        coefficients = np.linalg.lstsq(augmented, rhs, rcond=None)[0]
        if not np.isfinite(coefficients).all():
            raise ValueError("Model fitting produced nonfinite coefficients")
        self.state = {
            "format_version": 1,
            "model_type": "ridge_log1p_market_value",
            "target": TARGET,
            "currency": "EUR",
            "data_kind": rows[0]["data_kind"],
            "alpha": self.alpha,
            "training_rows": len(rows),
            "training_min_date": min(r["valuation_date"] for r in rows),
            "training_max_date": max(r["valuation_date"] for r in rows),
            "medians": medians, "bounds": bounds, "categories": categories,
            "feature_names": names, "feature_groups": groups,
            "means": means.tolist(), "scales": scales.tolist(),
            "coefficients": coefficients.tolist(), "intercept": intercept,
        }
        return self

    def _predict_parts(self, rows):
        if self.state is None:
            raise ValueError("Fit or load the model first")
        rows = validate_rows(rows, require_target=False)
        state = self.state
        if rows[0]["data_kind"] != state["data_kind"]:
            raise ValueError("Model and input data_kind differ; synthetic models cannot value real players")
        if any(r["valuation_date"] <= state["training_max_date"] for r in rows):
            raise ValueError("Prediction dates must be after the model's last training valuation date")
        matrix, names, _ = self._design(rows, state["medians"], state["categories"])
        if names != state["feature_names"]:
            raise ValueError("Model feature schema mismatch")
        contributions = ((matrix - state["means"]) / state["scales"]) * state["coefficients"]
        log_predictions = state["intercept"] + contributions.sum(axis=1)
        with np.errstate(over="ignore", invalid="ignore"):
            predictions = np.maximum(0, np.expm1(log_predictions))
        if not np.isfinite(predictions).all():
            raise ValueError("Nonfinite prediction; check input scale and training coverage")
        return rows, predictions, log_predictions, contributions

    def predict(self, rows):
        return self._predict_parts(rows)[1]

    def explain(self, rows):
        """Exact grouped contributions in log1p euros; no generated factual claims."""
        rows, predictions, logs, contributions = self._predict_parts(rows)
        reports = []
        for row, prediction, log_prediction, components in zip(rows, predictions, logs, contributions):
            grouped = {}
            for name, component in zip(self.state["feature_groups"], components):
                grouped[name] = grouped.get(name, 0.0) + float(component)
            factors = [{"feature": name, "input_value": row[name],
                        "log1p_contribution": amount,
                        "direction": "raises" if amount > 0 else "lowers" if amount < 0 else "neutral"}
                       for name, amount in sorted(grouped.items(), key=lambda x: -abs(x[1]))]
            warnings = []
            if self.state["data_kind"] == "synthetic":
                warnings.append("SYNTHETIC DEMO: this is not a real player valuation")
            for name in NUMERIC_FEATURES:
                bounds = self.state["bounds"][name]
                if row[name] is None:
                    warnings.append(f"Missing {name}; training median and missingness flag used")
                elif bounds is None:
                    warnings.append(f"No observed {name} in training; its value effect is unlearned")
                elif not bounds[0] <= row[name] <= bounds[1]:
                    warnings.append(f"{name} is outside the observed training range")
            for name in CATEGORICAL_FEATURES:
                if row[name] not in self.state["categories"][name]:
                    warnings.append(f"Unseen {name}: {row[name]}; no category effect was learned")
            if row["minutes"] < 450:
                warnings.append("Fewer than 450 minutes; limited performance evidence")
            if log_prediction < 0:
                warnings.append("Negative raw euro estimate clipped to zero")
            reports.append({
                "player_id": row["player_id"], "valuation_date": row["valuation_date"],
                "data_kind": row["data_kind"], "estimated_market_value_eur": float(prediction),
                "base_log1p_value": self.state["intercept"],
                "raw_log1p_prediction": float(log_prediction),
                "factors": factors, "warnings": warnings,
                "explanation": "Contributions are relative to the training mean feature vector, "
                               "add in log(1 + euros), and describe model associations, not causes.",
            })
        return reports

    def save(self, path):
        if self.state is None:
            raise ValueError("Fit the model before saving")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.state, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path):
        state = json.loads(Path(path).read_text(encoding="utf-8"))
        if (state.get("format_version") != 1 or state.get("model_type") != "ridge_log1p_market_value"
                or state.get("target") != TARGET or state.get("currency") != "EUR"):
            raise ValueError("Unsupported valuation model format")
        model = cls(state["alpha"])
        count = len(state["feature_names"])
        for name in ("means", "scales", "coefficients"):
            arr = np.asarray(state[name], dtype=float)
            if arr.shape != (count,) or not np.isfinite(arr).all():
                raise ValueError(f"Invalid saved {name}")
        if any(x <= 0 for x in state["scales"]) or not math.isfinite(state["intercept"]):
            raise ValueError("Invalid saved scaling or intercept")
        if len(state["feature_groups"]) != count:
            raise ValueError("Invalid saved feature groups")
        model.state = state
        return model


def metrics(actual, predicted):
    actual, predicted = np.asarray(actual, dtype=float), np.asarray(predicted, dtype=float)
    if actual.ndim != 1 or actual.shape != predicted.shape or not len(actual):
        raise ValueError("Metrics require matching nonempty vectors")
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all() or (actual < 0).any() or (predicted < 0).any():
        raise ValueError("Metrics require finite nonnegative values")
    errors = predicted - actual
    return {
        "count": len(actual),
        "mae_eur": float(np.abs(errors).mean()),
        "median_absolute_error_eur": float(np.median(np.abs(errors))),
        "rmsle": float(np.sqrt(np.mean((np.log1p(predicted) - np.log1p(actual)) ** 2))),
    }


def evaluate(model, train, test):
    train, test = validate_rows(train), validate_rows(test)
    predicted = model.predict(test)
    actual = [r[TARGET] for r in test]
    median = float(np.median([r[TARGET] for r in train]))
    by_position = {p: float(np.median([r[TARGET] for r in train if r["position"] == p]))
                   for p in {r["position"] for r in train}}
    position_predictions = [by_position.get(r["position"], median) for r in test]
    groups = {}
    for column in ("position", "league"):
        groups[column] = {}
        for group in sorted({r[column] for r in test}):
            indices = [i for i, r in enumerate(test) if r[column] == group]
            groups[column][group] = metrics(np.asarray(actual)[indices], predicted[indices])
    training_ids = {r["player_id"] for r in train}
    return {
        "data_kind": model.state["data_kind"],
        "scope": "Synthetic pipeline check only" if model.state["data_kind"] == "synthetic"
                 else "Historical held-out evaluation; not a guarantee of future accuracy",
        "training_rows": len(train), "test_rows": len(test),
        "training_max_date": max(r["valuation_date"] for r in train),
        "test_min_date": min(r["valuation_date"] for r in test),
        "test_max_date": max(r["valuation_date"] for r in test),
        "test_rows_with_unseen_player": sum(r["player_id"] not in training_ids for r in test),
        "ridge": metrics(actual, predicted),
        "global_median": metrics(actual, [median] * len(test)),
        "position_median": metrics(actual, position_predictions),
        "by_group": groups,
    }

"""Ridge regression on log(1 + market value), using NumPy only.

All preprocessing is fitted on training rows. The feature allowlist excludes
player identity, dates, and valuations. Contributions explain the fitted model,
not causal effects on transfer prices.
"""

import json
import math
import numbers
from pathlib import Path

import numpy as np

from .data import CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET, validate_rows


class ValuationBaseline:
    def __init__(self, alpha=10.0):
        if (isinstance(alpha, bool) or not isinstance(alpha, numbers.Real)
                or not math.isfinite(alpha) or alpha <= 0):
            raise ValueError("alpha must be positive and finite")
        self.alpha = float(alpha)
        self.state = None

    @staticmethod
    def _design(rows, medians, categories):
        columns, names, groups = [], [], []
        for name in NUMERIC_FEATURES:
            missing = np.array([r[name] is None for r in rows], dtype=float)
            values = np.array([medians[name] if r[name] is None else r[name] for r in rows])
            if name == "minutes":
                values = np.log1p(values)
            columns.append(values)
            names.append("log1p_minutes" if name == "minutes" else name)
            groups.append(name)
            columns.append(missing)
            names.append(name + "_missing")
            groups.append(name)
            if name == "age":
                columns.append(values ** 2)
                names.append("age_squared")
                groups.append(name)
        for name in CATEGORICAL_FEATURES:
            for category in categories[name]:
                columns.append(np.array([r[name] == category for r in rows], dtype=float))
                names.append(f"{name}={category}")
                groups.append(name)
        matrix = np.column_stack(columns)
        if not np.isfinite(matrix).all():
            raise ValueError("Feature transformation produced nonfinite values")
        return matrix, names, groups

    def fit(self, rows):
        rows = validate_rows(rows)
        if len(rows) < 2:
            raise ValueError("Need at least two training rows")
        if len({r["data_kind"] for r in rows}) != 1:
            raise ValueError("Training rows must all share one data_kind")
        medians, bounds = {}, {}
        for name in NUMERIC_FEATURES:
            values = [r[name] for r in rows if r[name] is not None]
            medians[name] = float(np.median(values)) if values else 0.0
            bounds[name] = [min(values), max(values)] if values else None
        categories = {name: sorted({r[name] for r in rows}) for name in CATEGORICAL_FEATURES}
        matrix, names, groups = self._design(rows, medians, categories)
        means, scales = matrix.mean(axis=0), matrix.std(axis=0)
        scales[scales < 1e-12] = 1.0
        standardized = (matrix - means) / scales
        targets = np.log1p([r[TARGET] for r in rows])
        intercept = float(targets.mean())
        # Augmented least squares avoids explicitly inverting X.T @ X.
        augmented = np.vstack([standardized, np.sqrt(self.alpha) * np.eye(matrix.shape[1])])
        rhs = np.concatenate([targets - intercept, np.zeros(matrix.shape[1])])
        coefficients = np.linalg.lstsq(augmented, rhs, rcond=None)[0]
        if not np.isfinite(coefficients).all():
            raise ValueError("Model fitting produced nonfinite coefficients")
        self.state = {
            "format_version": 1,
            "model_type": "ridge_log1p_market_value",
            "target": TARGET,
            "currency": "EUR",
            "data_kind": rows[0]["data_kind"],
            "alpha": self.alpha,
            "training_rows": len(rows),
            "training_min_date": min(r["valuation_date"] for r in rows),
            "training_max_date": max(r["valuation_date"] for r in rows),
            "medians": medians, "bounds": bounds, "categories": categories,
            "feature_names": names, "feature_groups": groups,
            "means": means.tolist(), "scales": scales.tolist(),
            "coefficients": coefficients.tolist(), "intercept": intercept,
        }
        return self

    def _predict_parts(self, rows):
        if self.state is None:
            raise ValueError("Fit or load the model first")
        rows = validate_rows(rows, require_target=False)
        state = self.state
        if any(r["data_kind"] != state["data_kind"] for r in rows):
            raise ValueError("Model and input data_kind differ; synthetic models cannot value real players")
        if any(r["valuation_date"] <= state["training_max_date"] for r in rows):
            raise ValueError("Prediction dates must be after the model's last training valuation date")
        matrix, names, _ = self._design(rows, state["medians"], state["categories"])
        if names != state["feature_names"]:
            raise ValueError("Model feature schema mismatch")
        contributions = ((matrix - state["means"]) / state["scales"]) * state["coefficients"]
        log_predictions = state["intercept"] + contributions.sum(axis=1)
        with np.errstate(over="ignore", invalid="ignore"):
            predictions = np.maximum(0, np.expm1(log_predictions))
        if not np.isfinite(predictions).all():
            raise ValueError("Nonfinite prediction; check input scale and training coverage")
        return rows, predictions, log_predictions, contributions

    def predict(self, rows):
        return self._predict_parts(rows)[1]

    def explain(self, rows):
        """Exact grouped contributions in log1p euros; no generated factual claims."""
        rows, predictions, logs, contributions = self._predict_parts(rows)
        reports = []
        for row, prediction, log_prediction, components in zip(rows, predictions, logs, contributions):
            grouped = {}
            for name, component in zip(self.state["feature_groups"], components):
                grouped[name] = grouped.get(name, 0.0) + float(component)
            factors = [{"feature": name, "input_value": row[name],
                        "log1p_contribution": amount,
                        "direction": "raises" if amount > 0 else "lowers" if amount < 0 else "neutral"}
                       for name, amount in sorted(grouped.items(), key=lambda x: -abs(x[1]))]
            warnings = []
            if self.state["data_kind"] == "synthetic":
                warnings.append("SYNTHETIC DEMO: this is not a real player valuation")
            for name in NUMERIC_FEATURES:
                bounds = self.state["bounds"][name]
                if row[name] is None:
                    warnings.append(f"Missing {name}; training median and missingness flag used")
                elif bounds is None:
                    warnings.append(f"No observed {name} in training; its value effect is unlearned")
                elif not bounds[0] <= row[name] <= bounds[1]:
                    warnings.append(f"{name} is outside the observed training range")
            for name in CATEGORICAL_FEATURES:
                if row[name] not in self.state["categories"][name]:
                    warnings.append(f"Unseen {name}: {row[name]}; no category effect was learned")
            if row["minutes"] is not None and row["minutes"] < 450:
                warnings.append("Fewer than 450 minutes; limited performance evidence")
            if log_prediction < 0:
                warnings.append("Negative raw euro estimate clipped to zero")
            reports.append({
                "player_id": row["player_id"], "valuation_date": row["valuation_date"],
                "data_kind": row["data_kind"], "estimated_market_value_eur": float(prediction),
                "base_log1p_value": self.state["intercept"],
                "raw_log1p_prediction": float(log_prediction),
                "factors": factors, "warnings": warnings,
                "explanation": "Contributions are relative to the training mean feature vector, "
                               "add in log(1 + euros), and describe model associations, not causes.",
            })
        return reports

    def save(self, path):
        if self.state is None:
            raise ValueError("Fit the model before saving")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.state, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path):
        state = json.loads(Path(path).read_text(encoding="utf-8"))
        if (state.get("format_version") != 1 or state.get("model_type") != "ridge_log1p_market_value"
                or state.get("target") != TARGET or state.get("currency") != "EUR"):
            raise ValueError("Unsupported valuation model format")
        required = {"data_kind", "alpha", "training_rows", "training_min_date", "training_max_date",
                    "medians", "bounds", "categories", "feature_names", "feature_groups",
                    "means", "scales", "coefficients", "intercept"}
        missing = required - set(state)
        if missing:
            raise ValueError(f"Saved model is missing fields: {sorted(missing)}")
        model = cls(state["alpha"])
        count = len(state["feature_names"])
        for name in ("means", "scales", "coefficients"):
            arr = np.asarray(state[name], dtype=float)
            if arr.shape != (count,) or not np.isfinite(arr).all():
                raise ValueError(f"Invalid saved {name}")
        if any(x <= 0 for x in state["scales"]) or not math.isfinite(state["intercept"]):
            raise ValueError("Invalid saved scaling or intercept")
        if len(state["feature_groups"]) != count:
            raise ValueError("Invalid saved feature groups")
        model.state = state
        return model


def metrics(actual, predicted):
    actual, predicted = np.asarray(actual, dtype=float), np.asarray(predicted, dtype=float)
    if actual.ndim != 1 or actual.shape != predicted.shape or not len(actual):
        raise ValueError("Metrics require matching nonempty vectors")
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all() or (actual < 0).any() or (predicted < 0).any():
        raise ValueError("Metrics require finite nonnegative values")
    errors = predicted - actual
    return {
        "count": len(actual),
        "mae_eur": float(np.abs(errors).mean()),
        "median_absolute_error_eur": float(np.median(np.abs(errors))),
        "rmsle": float(np.sqrt(np.mean((np.log1p(predicted) - np.log1p(actual)) ** 2))),
    }


def evaluate(model, train, test):
    train, test = validate_rows(train), validate_rows(test)
    predicted = model.predict(test)
    actual = [r[TARGET] for r in test]
    median = float(np.median([r[TARGET] for r in train]))
    by_position = {p: float(np.median([r[TARGET] for r in train if r["position"] == p]))
                   for p in {r["position"] for r in train}}
    position_predictions = [by_position.get(r["position"], median) for r in test]
    groups = {}
    for column in ("position", "league"):
        groups[column] = {}
        for group in sorted({r[column] for r in test}):
            indices = [i for i, r in enumerate(test) if r[column] == group]
            groups[column][group] = metrics(np.asarray(actual)[indices], predicted[indices])
    training_ids = {r["player_id"] for r in train}
    return {
        "data_kind": model.state["data_kind"],
        "scope": "Synthetic pipeline check only" if model.state["data_kind"] == "synthetic"
                 else "Historical held-out evaluation; not a guarantee of future accuracy",
        "training_rows": len(train), "test_rows": len(test),
        "training_max_date": max(r["valuation_date"] for r in train),
        "test_min_date": min(r["valuation_date"] for r in test),
        "test_max_date": max(r["valuation_date"] for r in test),
        "test_rows_with_unseen_player": sum(r["player_id"] not in training_ids for r in test),
        "ridge": metrics(actual, predicted),
        "global_median": metrics(actual, [median] * len(test)),
        "position_median": metrics(actual, position_predictions),
        "by_group": groups,
    }

