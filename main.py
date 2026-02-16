from __future__ import annotations

import os
import pandas as pd

from agent import build_agent, ask

DATA_PATH = os.path.join("data", "samples_dev_metrics_daily.csv")


def load_dataset(path: str = DATA_PATH) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Dataset not found at: {path}\n"
            f"Expected: agentic-data-analysis/data/samples_dev_metrics_daily.csv"
        )

    df = pd.read_csv(path)
    if df.empty:
        raise ValueError("Loaded dataset is empty.")

    # Detect date column (common names)
    possible_date_cols = ["date", "ds", "day", "timestamp", "created_at"]
    date_col = next((c for c in possible_date_cols if c in df.columns), None)

    if date_col:
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
        df = df.dropna(subset=[date_col]).sort_values(date_col).reset_index(drop=True)

    # Try to convert object columns that are mostly numeric
    if date_col:
        ignore = {date_col}
    else:
        ignore = set()

    obj_cols = [c for c in df.select_dtypes(include=["object", "string"]).columns.tolist() if c not in ignore]
    for c in obj_cols:
        converted = pd.to_numeric(df[c], errors="coerce")
        if converted.notna().mean() >= 0.80:
            df[c] = converted

    # Basic sanity prints
    print("✅ Dataset loaded")
    print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")
    if date_col:
        print(f"Date column: {date_col}")
        print(f"Date range: {df[date_col].min().date()} → {df[date_col].max().date()}")
    print(f"Missing values (total): {int(df.isna().sum().sum())}")
    return df


SUGGESTED_QUESTIONS = [
    "What is the average throughput?",
    "What is the median cycle_time_in_days?",
    "Find anomalies in cycle_time_in_days.",
    "Is throughput correlated with cycle_time_in_days?",
    "Is incidents correlated with employee_count?",
    "What is the sum of commits_count?",
]


def run_cli():
    df = load_dataset()
    agent = build_agent(df)

    print("\n==============================")
    print("🤖 Agentic Data Analysis CLI")
    print("==============================\n")

    print("Suggested questions:")
    for i, q in enumerate(SUGGESTED_QUESTIONS, 1):
        print(f"  {i}. {q}")

    print("\nType your question (or type: exit)\n")

    while True:
        user_q = input("You: ").strip()
        if not user_q:
            continue
        if user_q.lower() in {"exit", "quit", "q"}:
            print("Bye 👋")
            break

        try:
            response = ask(agent, user_q)
            print("\nAgent:\n" + response + "\n")
        except Exception as e:
            print(f"\n⚠️ Error: {e}\n")


if __name__ == "__main__":
    run_cli()
