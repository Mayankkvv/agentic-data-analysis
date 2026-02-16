from __future__ import annotations
from typing import List

from typing import Optional, Dict, Any
import pandas as pd


SUPPORTED_AGGS = {"mean", "sum", "median"}


def aggregation_tool(
    df: pd.DataFrame,
    metric: str,
    operation: str = "mean",
    group_by: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Performs statistical aggregation on a selected metric.
    Supports: mean, sum, median, and optional groupby.

    Expected output format (example):
    {
      "metric": "throughput",
      "aggregation": "mean",
      "value": 12.8
    }
    """
    if metric not in df.columns:
        raise ValueError(f"Metric '{metric}' not found in dataset columns.")

    operation = operation.strip().lower()
    if operation not in SUPPORTED_AGGS:
        raise ValueError(f"Unsupported aggregation '{operation}'. Choose from: {sorted(SUPPORTED_AGGS)}")

    # Ensure numeric
    series = pd.to_numeric(df[metric], errors="coerce")
    if series.notna().sum() == 0:
        raise ValueError(f"Metric '{metric}' has no numeric values to aggregate.")

    # GROUP BY case
    if group_by:
        if group_by not in df.columns:
            raise ValueError(f"Group-by column '{group_by}' not found in dataset columns.")

        grouped = df.copy()
        grouped[metric] = series  # replace with numeric version

        if operation == "mean":
            result = grouped.groupby(group_by)[metric].mean()
        elif operation == "sum":
            result = grouped.groupby(group_by)[metric].sum()
        else:  # median
            result = grouped.groupby(group_by)[metric].median()

        # Convert to a plain dict for clean JSON-like output
        value_dict = {str(k): float(v) for k, v in result.dropna().items()}

        return {
            "metric": metric,
            "aggregation": operation,
            "group_by": group_by,
            "value": value_dict,
        }

    # NON groupby case
    if operation == "mean":
        value = float(series.mean())
    elif operation == "sum":
        value = float(series.sum())
    else:  # median
        value = float(series.median())

    return {
        "metric": metric,
        "aggregation": operation,
        "value": value,
    }


def _interpret_correlation(r: float) -> str:
    """
    Human-friendly interpretation of Pearson correlation.
    """
    abs_r = abs(r)

    if abs_r < 0.10:
        strength = "Negligible"
    elif abs_r < 0.30:
        strength = "Weak"
    elif abs_r < 0.50:
        strength = "Moderate"
    elif abs_r < 0.70:
        strength = "Strong"
    else:
        strength = "Very strong"

    if r > 0:
        direction = "positive"
    elif r < 0:
        direction = "negative"
    else:
        direction = "no"

    if direction == "no":
        return f"{strength} correlation (no linear relationship)"
    return f"{strength} {direction} correlation"


def correlation_tool(df: pd.DataFrame, x: str, y: str) -> Dict[str, Any]:
    """
    Calculates Pearson correlation between two numeric variables.

    Expected output format:
    {
      "x": "throughput",
      "y": "cycle_time_in_days",
      "correlation": -0.62,
      "interpretation": "Moderate negative correlation"
    }
    """
    if x not in df.columns:
        raise ValueError(f"Column '{x}' not found in dataset.")
    if y not in df.columns:
        raise ValueError(f"Column '{y}' not found in dataset.")

    x_series = pd.to_numeric(df[x], errors="coerce")
    y_series = pd.to_numeric(df[y], errors="coerce")

    valid = pd.DataFrame({"x": x_series, "y": y_series}).dropna()
    if len(valid) < 3:
        raise ValueError("Not enough valid numeric rows to compute correlation (need at least 3).")

    r = float(valid["x"].corr(valid["y"]))  # Pearson by default
    interpretation = _interpret_correlation(r)

    return {
        "x": x,
        "y": y,
        "correlation": round(r, 4),
        "interpretation": interpretation,
    }


def anomaly_detection_tool(
    df: pd.DataFrame,
    metric: str,
    date_col: str = "date",
    z_threshold: float = 3.5,
    max_anomalies: int = 15,
) -> Dict[str, Any]:
    """
    Detect unusual spikes/drops using robust MAD-based z-score.

    Output format:
    {
      "metric": "...",
      "anomalies_detected": 3,
      "dates": ["YYYY-MM-DD", ...],
      "summary": "Unusual spikes/drops detected"
    }
    """
    if metric not in df.columns:
        raise ValueError(f"Metric '{metric}' not found in dataset.")
    if date_col not in df.columns:
        raise ValueError(
            f"Date column '{date_col}' not found. "
            f"Make sure your dataset has a 'date' column or pass the correct date_col."
        )

    # Ensure datetime
    dates = pd.to_datetime(df[date_col], errors="coerce")
    values = pd.to_numeric(df[metric], errors="coerce")

    temp = pd.DataFrame({"date": dates, "value": values}).dropna()
    if temp.empty or len(temp) < 10:
        raise ValueError("Not enough valid rows (need at least ~10) to detect anomalies reliably.")

    temp = temp.sort_values("date").reset_index(drop=True)

    # Robust statistics: median and MAD
    median = temp["value"].median()
    abs_dev = (temp["value"] - median).abs()
    mad = abs_dev.median()

    if mad == 0 or pd.isna(mad):
        # If MAD is 0, values are nearly constant -> no meaningful anomaly detection
        return {
            "metric": metric,
            "anomalies_detected": 0,
            "dates": [],
            "summary": "No anomalies detected (metric is nearly constant).",
        }

    # Modified z-score (robust)
    # 0.6745 makes it comparable to standard z-score under normal distribution
    temp["mz"] = 0.6745 * (temp["value"] - median) / mad

    anomalies = temp[temp["mz"].abs() >= z_threshold].copy()

    if anomalies.empty:
        return {
            "metric": metric,
            "anomalies_detected": 0,
            "dates": [],
            "summary": "No unusual spikes or drops detected.",
        }

    # Decide spike/drop summary
    spikes = (anomalies["mz"] > 0).sum()
    drops = (anomalies["mz"] < 0).sum()

    if spikes > 0 and drops > 0:
        summary = "Unusual spikes and drops detected"
    elif spikes > 0:
        summary = "Unusual spikes detected"
    else:
        summary = "Unusual drops detected"

    # Limit to most extreme anomalies (by absolute z-score)
    anomalies = anomalies.reindex(anomalies["mz"].abs().sort_values(ascending=False).index)
    anomalies = anomalies.head(max_anomalies)

    date_list: List[str] = anomalies["date"].dt.strftime("%Y-%m-%d").tolist()

    return {
        "metric": metric,
        "anomalies_detected": int(len(date_list)),
        "dates": date_list,
        "summary": summary,
    }

