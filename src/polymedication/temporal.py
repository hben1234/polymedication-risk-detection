"""Build leakage-aware patient snapshots for prospective medication analysis."""

from __future__ import annotations

import pandas as pd


FEATURE_COLUMNS = [
    "medications_started_lookback",
    "active_medications_at_index",
    "total_cost_lookback",
    "avg_duration_lookback",
    "avg_base_cost_lookback",
    "avg_coverage_lookback",
]


def temporal_group_split(
    snapshots: pd.DataFrame,
    test_size: float = 0.3,
    random_state: int = 42,
) -> tuple[list[int], list[int]]:
    """Split chronologically, keep patients disjoint, and purge overlapping horizons."""
    required = {"patient_id", "index_date", "target_date"}
    missing = required.difference(snapshots.columns)
    if missing:
        raise ValueError(f"Missing split columns: {', '.join(sorted(missing))}")
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")

    dates = pd.Index(snapshots["index_date"].dropna().sort_values().unique())
    split_at = int(len(dates) * (1 - test_size))
    if split_at <= 0 or split_at >= len(dates):
        raise ValueError("Not enough distinct index dates for a temporal split.")
    test_start = dates[split_at]

    test_candidates = snapshots["index_date"] >= test_start
    test_patients_available = pd.Series(
        snapshots.loc[test_candidates, "patient_id"].dropna().unique()
    )
    train_patients_available = set(
        snapshots.loc[snapshots["target_date"] < test_start, "patient_id"].dropna()
    )
    if test_patients_available.empty or not train_patients_available:
        raise ValueError(
            "The data is insufficient for a chronological, patient-disjoint split."
        )

    test_patient_count = max(1, int(round(len(test_patients_available) * test_size)))
    test_patient_count = min(test_patient_count, len(test_patients_available))
    test_patients = set(
        test_patients_available.sample(n=test_patient_count, random_state=random_state)
    )
    train_patients = train_patients_available.difference(test_patients)
    if not train_patients:
        raise ValueError(
            "The data is insufficient for a chronological, patient-disjoint split."
        )
    train_mask = (
        (snapshots["target_date"] < test_start)
        & snapshots["patient_id"].isin(train_patients)
    )
    test_mask = (
        (snapshots["index_date"] >= test_start)
        & snapshots["patient_id"].isin(test_patients)
    )
    train_indices = snapshots.index[train_mask].tolist()
    test_indices = snapshots.index[test_mask].tolist()
    if not train_indices or not test_indices:
        raise ValueError(
            "The data is insufficient for a chronological, patient-disjoint split."
        )
    return train_indices, test_indices


def build_temporal_snapshots(
    events: pd.DataFrame,
    lookback_months: int = 12,
    forecast_months: int = 6,
    polypharmacy_threshold: int = 5,
) -> pd.DataFrame:
    """Create monthly snapshots using only prior data and a future point-in-time label.

    The observation window is assumed complete through the latest medication start
    or stop date in the input. Validate that assumption against the source dataset
    before interpreting zero future medications as a negative outcome.
    """
    required = {
        "PATIENT",
        "DESCRIPTION",
        "START",
        "STOP",
        "TOTALCOST",
        "BASE_COST",
        "PAYER_COVERAGE",
        "duration_days",
    }
    missing = required.difference(events.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")
    if lookback_months <= 0 or forecast_months <= 0 or polypharmacy_threshold <= 0:
        raise ValueError("Lookback, forecast, and threshold values must be positive.")

    data = events.copy()
    data["START"] = pd.to_datetime(data["START"], errors="coerce")
    data["STOP"] = pd.to_datetime(data["STOP"], errors="coerce")
    for column in ("TOTALCOST", "BASE_COST", "PAYER_COVERAGE"):
        data[column] = pd.to_numeric(data[column], errors="coerce")

    data = data.dropna(subset=["PATIENT", "DESCRIPTION", "START"])
    data = data[data["STOP"].isna() | (data["STOP"] >= data["START"])]
    if data.empty:
        raise ValueError("No valid medication events remain after date validation.")

    observation_end = max(data["START"].max(), data["STOP"].max())
    first_index = data["START"].min() + pd.DateOffset(months=lookback_months)
    last_index = observation_end - pd.DateOffset(months=forecast_months)
    index_dates = pd.date_range(first_index, last_index, freq="MS")
    if index_dates.empty:
        raise ValueError(
            "The dataset does not span the requested lookback and forecast periods."
        )

    effective_stop = data["STOP"].fillna(observation_end)
    snapshots = []

    for index_date in index_dates:
        lookback_start = index_date - pd.DateOffset(months=lookback_months)
        target_date = index_date + pd.DateOffset(months=forecast_months)

        history = data[
            (data["START"] >= lookback_start) & (data["START"] < index_date)
        ]
        if history.empty:
            continue

        features = history.groupby("PATIENT").agg(
            medications_started_lookback=("DESCRIPTION", "nunique"),
            total_cost_lookback=("TOTALCOST", "sum"),
            avg_duration_lookback=("duration_days", "mean"),
            avg_base_cost_lookback=("BASE_COST", "mean"),
            avg_coverage_lookback=("PAYER_COVERAGE", "mean"),
        )

        active_at_index = data[
            (data["START"] <= index_date) & (effective_stop >= index_date)
        ].groupby("PATIENT")["DESCRIPTION"].nunique()
        future_active = data[
            (data["START"] <= target_date) & (effective_stop >= target_date)
        ].groupby("PATIENT")["DESCRIPTION"].nunique()

        features["active_medications_at_index"] = (
            active_at_index.reindex(features.index).fillna(0).astype(int)
        )
        features["future_active_medications"] = (
            future_active.reindex(features.index).fillna(0).astype(int)
        )
        features["future_polypharmacy"] = (
            features["future_active_medications"] >= polypharmacy_threshold
        ).astype(int)
        features["index_date"] = index_date
        features["target_date"] = target_date
        features = features.reset_index().rename(columns={"PATIENT": "patient_id"})
        snapshots.append(features)

    if not snapshots:
        raise ValueError("No patient snapshots have sufficient lookback history.")

    result = pd.concat(snapshots, ignore_index=True)
    return result[
        [
            "patient_id",
            "index_date",
            "target_date",
            *FEATURE_COLUMNS,
            "future_active_medications",
            "future_polypharmacy",
        ]
    ]
