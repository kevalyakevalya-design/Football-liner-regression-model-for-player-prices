"""Turn the Premier League players workbook into rows for ValuationBaseline.

One row per dated market valuation. Every statistic is taken from seasons that
had already ended on the valuation date, so no row sees the future:

- "2023/2024" style seasons end on 30 June of the second year.
- "2023" and "2025 USA" style seasons are treated as ending on 31 December
  (later than the true end for tournaments, which can only drop data, never leak it).

"Recent" stats sum every competition whose season ended in the 12 months up
to the valuation date. Missing stays missing (None): the workbook says blank
means unavailable, not zero, so the model's missingness flags handle it.
"""

import math
import numbers
import re
from datetime import date

import pandas as pd

TARGET = "market_value_eur"
NUMERIC_FEATURES = [
    "age",               # years, at the valuation date
    "height_cm",
    "minutes",           # recent minutes, all senior competitions
    "appearances",       # recent appearances
    "goals",             # recent goals
    "assists",           # recent assists
    "european_minutes",  # recent minutes in international club cups
    "career_minutes",    # all minutes in seasons ended before the valuation date
]
CATEGORICAL_FEATURES = [
    "position",          # Goalkeeper / Defender / Midfielder / Attacker
    "league",            # domestic league with the most recent minutes
    "preferred_foot",
]
UNKNOWN = "Unknown"
DATA_KINDS = {"real", "synthetic"}


def _season_end(season):
    season = str(season).strip()
    split = re.match(r"^(\d{4})/(\d{4})$", season)
    if split:
        return pd.Timestamp(int(split.group(2)), 6, 30)
    single = re.match(r"^(\d{4})\b", season)
    if single:
        return pd.Timestamp(int(single.group(1)), 12, 31)
    raise ValueError(f"Unrecognised season format: {season!r}")


def _total(series):
    value = series.sum(min_count=1)
    return None if pd.isna(value) else float(value)


def _text(value):
    return UNKNOWN if pd.isna(value) or not str(value).strip() else str(value).strip()


def _features(player, career, when):
    """Feature dict for one player at one date. `career` holds only this player's rows."""
    dob = player["date_of_birth"]
    age = None if pd.isna(dob) else (when - dob).days / 365.25
    height = player["height_cm"]
    row = {
        "age": age,
        "height_cm": None if pd.isna(height) else float(height),
        "position": _text(player["position"]),
        "preferred_foot": _text(player["preferred_foot"]),
    }
    ended = career[career["season_end"] <= when]
    recent = ended[ended["season_end"] > when - pd.DateOffset(years=1)]
    row["career_minutes"] = _total(ended["minutes_played"]) if len(ended) else None
    if len(recent):
        row["minutes"] = _total(recent["minutes_played"])
        row["appearances"] = _total(recent["appearances"])
        row["goals"] = _total(recent["goals"])
        row["assists"] = _total(recent["assists"])
        cups = recent[recent["competition_format"] == "International cup"]
        row["european_minutes"] = _total(cups["minutes_played"]) if len(cups) else 0.0
        leagues = recent[recent["competition_format"] == "Domestic league"]
        by_league = leagues.groupby("competition")["minutes_played"].sum()
        row["league"] = str(by_league.idxmax()) if len(by_league) and by_league.max() > 0 else "No league minutes"
    else:
        row.update(minutes=None, appearances=None, goals=None, assists=None,
                   european_minutes=None, league=UNKNOWN)
    return row


def _load_sheets(xlsx_path):
    book = pd.ExcelFile(xlsx_path)
    players = book.parse("Players")
    players["player_id"] = players["player_id"].astype(str)
    players["date_of_birth"] = pd.to_datetime(players["date_of_birth"], errors="coerce")
    if players["player_id"].duplicated().any():
        raise ValueError("Players sheet has duplicate player_id values")
    career = book.parse("Career_history")
    career["player_id"] = career["player_id"].astype(str)
    career["season_end"] = career["season"].map(_season_end)
    values = book.parse("Market_values")
    values["player_id"] = values["player_id"].astype(str)
    return players, career, values


def load_valuation_rows(xlsx_path, data_kind="real"):
    """Every verified (non-DK) valuation as a training/evaluation row, oldest first.

    Also returns a {player_id: player_name} lookup for reporting.
    """
    players, career, values = _load_sheets(xlsx_path)
    values = values[values["value_status"] != "DK"].copy()
    values[TARGET] = pd.to_numeric(values[TARGET], errors="coerce")
    values["valuation_date"] = pd.to_datetime(values["valuation_date"], errors="coerce")
    values = values.dropna(subset=[TARGET, "valuation_date"])
    by_player = {pid: group for pid, group in career.groupby("player_id")}
    empty = career.iloc[:0]
    info = players.set_index("player_id")
    rows = []
    for v in values.sort_values(["valuation_date", "player_id"]).itertuples(index=False):
        if v.player_id not in info.index:
            continue
        when = pd.Timestamp(v.valuation_date)
        row = _features(info.loc[v.player_id], by_player.get(v.player_id, empty), when)
        row.update(player_id=v.player_id, valuation_date=when.date().isoformat(),
                   data_kind=data_kind, **{TARGET: float(getattr(v, TARGET))})
        rows.append(row)
    names = dict(zip(players["player_id"], players["player_name"]))
    return validate_rows(rows), names


def load_current_rows(xlsx_path, as_of, data_kind="real"):
    """One unlabelled row per player in the Players sheet, valued at `as_of` (YYYY-MM-DD).

    Also returns per-player info (name, club, latest verified EUR valuation) for reporting.
    """
    players, career, values = _load_sheets(xlsx_path)
    when = pd.Timestamp(date.fromisoformat(as_of))
    by_player = {pid: group for pid, group in career.groupby("player_id")}
    empty = career.iloc[:0]
    values = values[values["value_status"] != "DK"].copy()
    values[TARGET] = pd.to_numeric(values[TARGET], errors="coerce")
    values["valuation_date"] = pd.to_datetime(values["valuation_date"], errors="coerce")
    values = values.dropna(subset=[TARGET, "valuation_date"])
    latest = values.sort_values("valuation_date").groupby("player_id").tail(1).set_index("player_id")
    rows, info = [], {}
    for _, player in players.iterrows():
        pid = player["player_id"]
        row = _features(player, by_player.get(pid, empty), when)
        row.update(player_id=pid, valuation_date=when.date().isoformat(), data_kind=data_kind)
        rows.append(row)
        has_value = pid in latest.index
        info[pid] = {
            "player_name": player["player_name"],
            "current_club": player["current_club"],
            "latest_market_value_eur": float(latest.loc[pid, TARGET]) if has_value else None,
            "latest_valuation_date": latest.loc[pid, "valuation_date"].date().isoformat() if has_value else None,
        }
    return validate_rows(rows, require_target=False), info


def validate_rows(rows, require_target=True):
    """Check rows and return clean copies (numbers as float, missing as None)."""
    rows = list(rows)
    if not rows:
        raise ValueError("No rows supplied")
    required = ["player_id", "valuation_date", "data_kind", *NUMERIC_FEATURES, *CATEGORICAL_FEATURES]
    if require_target:
        required.append(TARGET)
    clean = []
    for i, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"Row {i} is not a dict")
        missing = [k for k in required if k not in row]
        if missing:
            raise ValueError(f"Row {i} is missing {missing}")
        out = dict(row)
        out["player_id"] = str(row["player_id"])
        try:
            parsed = date.fromisoformat(row["valuation_date"])
        except (TypeError, ValueError):
            raise ValueError(f"Row {i}: valuation_date must be a YYYY-MM-DD string") from None
        if parsed.isoformat() != row["valuation_date"]:
            raise ValueError(f"Row {i}: valuation_date must be a YYYY-MM-DD string")
        if row["data_kind"] not in DATA_KINDS:
            raise ValueError(f"Row {i}: data_kind must be one of {sorted(DATA_KINDS)}")
        for name in NUMERIC_FEATURES:
            value = row[name]
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, numbers.Real) or not math.isfinite(value):
                raise ValueError(f"Row {i}: {name} must be a finite number or None")
            if value < 0:
                raise ValueError(f"Row {i}: {name} cannot be negative")
            out[name] = float(value)
        for name in CATEGORICAL_FEATURES:
            if not isinstance(row[name], str) or not row[name]:
                raise ValueError(f"Row {i}: {name} must be a nonempty string")
        if require_target:
            target = row[TARGET]
            if (isinstance(target, bool) or not isinstance(target, numbers.Real)
                    or not math.isfinite(target) or target < 0):
                raise ValueError(f"Row {i}: {TARGET} must be a finite nonnegative number")
            out[TARGET] = float(target)
        clean.append(out)
    if len({r["data_kind"] for r in clean}) != 1:
        raise ValueError("All rows must share one data_kind")
    return clean
