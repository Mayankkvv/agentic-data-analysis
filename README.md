🧠 Agentic Data Analysis System (LangChain + Groq)

An intelligent, tool-driven data analysis system built using LangChain, Groq (OpenAI-compatible LLM), and Pandas.
The system interprets natural language queries, selects the appropriate analytical tool, executes deterministic computations, and returns structured results with explanations.

🚀 Overview

This project implements an Agentic Data Analysis System capable of:

📊 Statistical Aggregation (mean, sum, median, group-by)
🔎 Correlation Analysis between variables
🚨 Anomaly Detection (spikes/drops over time)
💬 Natural Language CLI interface
Unlike traditional scripts, this system uses an LLM-powered routing layer that decides which analytical tool to invoke based on user intent.


🏗️ Architecture
User Query
     ↓
LangChain Router (LLM-based Tool Selection)
     ↓
Python Tool Layer (Deterministic Computation)
     ↓
Structured JSON Output + Explanation


🔹 Key Components

LangChain LCEL Pipeline
ChatPromptTemplate
ChatOpenAI
StrOutputParser
Groq LLM (OpenAI-compatible endpoint)
Pandas-based analytical tools
CLI Chatbot Interface

🛠️ Tools Implemented
1️⃣ Aggregation Tool
Supports:
Mean
Sum
Median
Optional Group By

Example Output:
{
  "metric": "throughput",
  "aggregation": "mean",
  "value": 3.9613
}

2️⃣ Correlation Tool
Computes Pearson correlation and interprets strength.
Example:
{
  "x": "throughput",
  "y": "cycle_time_in_days",
  "correlation": -0.62,
  "interpretation": "Moderate negative correlation"
}

3️⃣ Anomaly Detection Tool
Detects unusual spikes/drops over time using a robust MAD-based method.
Example:
{
  "metric": "cycle_time_in_days",
  "anomalies_detected": 3,
  "dates": ["2024-03-12", "2024-07-21"],
  "summary": "Unusual spikes detected"
}

📂 Project Structure
agentic-data-analysis/
│
├── data/
│   └── samples_dev_metrics_daily.csv
├── tools.py
├── agent.py
├── main.py
├── requirements.txt
└── .env

💡 Example Interaction
You: What is the average throughput?

Agent:
{
  "metric": "throughput",
  "aggregation": "mean",
  "value": 3.9613
}

I computed the mean of throughput which is 3.9613.


