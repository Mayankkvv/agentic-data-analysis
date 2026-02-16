from __future__ import annotations

import os
import json
import re
from dataclasses import dataclass
from typing import Any, Dict

import pandas as pd
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from tools import aggregation_tool, correlation_tool, anomaly_detection_tool

load_dotenv()


@dataclass
class LangChainRouterAgent:
    df: pd.DataFrame
    chain: Any  # LCEL chain


def _extract_json_object(text: str) -> Dict[str, Any]:
    """Extract the first JSON object from model output."""
    # Direct parse
    try:
        return json.loads(text)
    except Exception:
        pass

    # Find {...} block
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not m:
        raise ValueError(f"Could not find JSON in LLM output:\n{text}")

    block = m.group(0)
    try:
        return json.loads(block)
    except Exception as e:
        raise ValueError(f"Found JSON-like block but couldn't parse it.\nBlock:\n{block}\nError: {e}")


def build_agent(df: pd.DataFrame) -> LangChainRouterAgent:
    """
    LangChain-based (LCEL) agent:
    prompt -> LLM -> output parser
    LLM returns {"tool": "...", "args": {...}}
    Then Python executes the chosen tool.
    """

    api_key = os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("OPENAI_BASE_URL", "https://api.groq.com/openai/v1")
    model_name = os.getenv("OPENAI_MODEL", "llama3-70b-8192")

    if not api_key:
        raise ValueError("OPENAI_API_KEY missing. Put your Groq key in .env as OPENAI_API_KEY=...")

    llm = ChatOpenAI(
        model=model_name,
        temperature=0,
        api_key=api_key,
        base_url=base_url,
    )

    prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            (
                "You are an agentic data analysis router built with LangChain.\n"
                "You MUST choose exactly ONE tool and provide arguments in PURE JSON.\n\n"
                "Available tools and required args:\n"
                "1) aggregation_tool args: {{\"metric\": string, \"operation\": \"mean\"|\"sum\"|\"median\", \"group_by\"?: string}}\n"
                "2) correlation_tool args: {{\"x\": string, \"y\": string}}\n"
                "3) anomaly_detection_tool args: {{\"metric\": string, \"date_col\"?: string, \"z_threshold\"?: number}}\n\n"
                "Rules:\n"
                "- average/mean/sum/median/group => aggregation_tool\n"
                "- correlation/relationship => correlation_tool\n"
                "- anomalies/spikes/drops/outliers => anomaly_detection_tool\n"
                "- Use ONLY column names from the provided list.\n\n"
                "Output JSON ONLY in this format:\n"
                "{{\"tool\":\"aggregation_tool|correlation_tool|anomaly_detection_tool\",\"args\":{{...}}}}"
            ),
        ),
        (
            "user",
            "Dataset columns: {columns}\n\nUser question: {question}\nReturn JSON only.",
        ),
    ]
)


    # LCEL chain
    chain = prompt | llm | StrOutputParser()

    return LangChainRouterAgent(df=df, chain=chain)


def ask(agent: LangChainRouterAgent, user_query: str) -> str:
    # 1) LangChain route selection
    text = agent.chain.invoke({"columns": list(agent.df.columns), "question": user_query})
    route = _extract_json_object(text)

    if "tool" not in route or "args" not in route:
        raise ValueError(f"Router output missing 'tool'/'args'. Got:\n{route}")

    tool_name = route["tool"]
    args = route["args"]

    # 2) Execute tool in Python (deterministic)
    if tool_name == "aggregation_tool":
        result = aggregation_tool(
            df=agent.df,
            metric=args["metric"],
            operation=args.get("operation", "mean"),
            group_by=args.get("group_by"),
        )
        explanation = (
            f"I computed the {result['aggregation']} of **{result['metric']}** "
            + (f"grouped by **{result['group_by']}**." if "group_by" in result else ".")
        )

    elif tool_name == "correlation_tool":
        result = correlation_tool(df=agent.df, x=args["x"], y=args["y"])
        explanation = (
            f"The correlation between **{result['x']}** and **{result['y']}** is {result['correlation']}. "
            f"That indicates: {result['interpretation']}."
        )

    elif tool_name == "anomaly_detection_tool":
        result = anomaly_detection_tool(
            df=agent.df,
            metric=args["metric"],
            date_col=args.get("date_col", "date"),
            z_threshold=float(args.get("z_threshold", 3.5)),
        )
        explanation = (
            f"I checked **{result['metric']}** over time and found {result['anomalies_detected']} anomalies. "
            f"{result['summary']}."
        )

    else:
        raise ValueError(f"Unknown tool selected: {tool_name}")

    # 3) Output: tool JSON + explanation (assignment style)
    return json.dumps(result, indent=2) + "\n\n" + explanation
