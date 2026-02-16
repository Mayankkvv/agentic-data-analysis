import streamlit as st
import pandas as pd
import os

from agent import build_agent, ask

DATA_PATH = os.path.join("data", "samples_dev_metrics_daily.csv")

SUGGESTED_QUESTIONS = [
    "What is the average throughput?",
    "What is the median cycle_time_in_days?",
    "Find anomalies in cycle_time_in_days.",
    "Is throughput correlated with cycle_time_in_days?",
    "Is incidents correlated with employee_count?",
    "What is the sum of commits_count?",
]


@st.cache_data
def load_dataset(path: str = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)

    # date handling
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df = df.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)

    # convert mostly-numeric object/string columns
    ignore = {"date"} if "date" in df.columns else set()
    obj_cols = [c for c in df.select_dtypes(include=["object", "string"]).columns.tolist() if c not in ignore]
    for c in obj_cols:
        converted = pd.to_numeric(df[c], errors="coerce")
        if converted.notna().mean() >= 0.80:
            df[c] = converted

    return df


@st.cache_resource
def load_agent(df: pd.DataFrame):
    return build_agent(df)


def main():
    st.set_page_config(page_title="Agentic Data Analysis", layout="wide")
    st.title("🤖 Agentic Data Analysis System")
    st.caption("LangChain + Groq + Pandas | Tool-based reasoning")

    df = load_dataset()
    agent = load_agent(df)

    with st.expander("📌 Dataset Summary"):
        st.write(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")
        if "date" in df.columns:
            st.write(f"Date range: {df['date'].min().date()} → {df['date'].max().date()}")
        st.dataframe(df.head(10), use_container_width=True)

    st.subheader("💬 Ask a question")
    col1, col2 = st.columns([2, 1])

    with col2:
        st.write("**Suggested questions**")
        selected = st.radio("Pick one:", SUGGESTED_QUESTIONS, index=0)

    with col1:
        user_q = st.text_input("Type your question:", value=selected)

        if st.button("Analyze"):
            if not user_q.strip():
                st.warning("Please enter a question.")
                return

            with st.spinner("Thinking..."):
                try:
                    response = ask(agent, user_q)
                    st.success("Done ✅")
                    st.markdown("### Answer")
                    st.code(response)
                except Exception as e:
                    st.error(f"Error: {e}")


if __name__ == "__main__":
    main()
