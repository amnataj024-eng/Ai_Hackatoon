import json
import os
import time
from pathlib import Path
import pandas as pd
from dotenv import load_dotenv
from groq import Groq
from analytics import defect_rates_by_product, sales_metrics
from rag import CATEGORIES, PolicyRAG

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env", override=True)

GROQ_FALLBACK_MODELS = [
    m.strip()
    for m in [
        os.getenv("GROQ_MODEL", ""),
        "openai/gpt-oss-20b",
        "openai/gpt-oss-120b",
        "qwen/qwen3.8-27b",
    ]
    if m.strip()
]

RETRYABLE_ERROR_KEYS = (
    "model_not_found",
    "does not exist",
    "decommissioned",
    "404",
    "rate_limit_exceeded",
    "429",
    "timeout",
    "temporarily unavailable",
    "503",
    "502",
)


def _groq_client():
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        try:
            import streamlit as st

            api_key = st.secrets.get("GROQ_API_KEY")
        except Exception:
            api_key = None
    if not api_key:
        raise ValueError("GROQ_API_KEY missing in .env or Streamlit secrets")
    return Groq(api_key=str(api_key).strip())


def _extract_json_object(raw_text: str) -> dict:
    text = (raw_text or "").strip()
    text = text.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    if not text:
        return {}
    try:
        data = json.loads(text)
        return data if isinstance(data, dict) else {}
    except Exception:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                data = json.loads(text[start : end + 1])
                return data if isinstance(data, dict) else {}
            except Exception:
                return {}
        return {}


def _ask_groq(
    prompt: str,
    model: str | None = None,
    temperature: float = 0.2,
    max_tokens: int = 900,
) -> str:
    client = _groq_client()
    candidates = [model] if model else []
    candidates.extend(GROQ_FALLBACK_MODELS)

    seen = set()
    last_err = None

    for model_name in candidates:
        if not model_name or model_name in seen:
            continue
        seen.add(model_name)

        for attempt in range(2):
            try:
                resp = client.chat.completions.create(
                    model=model_name,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                msg = resp.choices[0].message if resp and resp.choices else None
                content = (getattr(msg, "content", None) or "").strip()
                if content:
                    return content
                # Reasoning models can occasionally leave content empty; retry once or move on
                if attempt == 0:
                    time.sleep(0.4)
                    continue
                break
            except Exception as exc:
                last_err = exc
                msg_text = str(exc).lower()
                if any(k in msg_text for k in RETRYABLE_ERROR_KEYS):
                    if ("429" in msg_text or "rate_limit" in msg_text) and attempt == 0:
                        time.sleep(1.2)
                        continue
                    break
                raise

    if last_err is not None:
        return (
            "AI service is currently busy or rate-limited. "
            "Please wait a few seconds and try again."
        )
    return "No response received from the model."


def classify_reviews(reviews_df, out_csv="Hackathon/classified_reviews.csv", force=False):
    out_path = Path(out_csv)
    if out_path.exists() and not force:
        return pd.read_csv(out_path)

    if reviews_df is None or reviews_df.empty or "review_text" not in reviews_df.columns:
        out = reviews_df.copy() if reviews_df is not None else pd.DataFrame()
        if not out.empty:
            out["category"] = "Positive Feedback"
        return out

    unique_texts = reviews_df["review_text"].dropna().astype(str).unique().tolist()
    mapping = {}

    batch_size = 25
    for i in range(0, len(unique_texts), batch_size):
        batch = unique_texts[i : i + batch_size]
        prompt = (
            f"Classify each customer review into EXACTLY one category from: {CATEGORIES}.\n"
            "Return ONLY a valid JSON object mapping each exact review text to its category.\n"
            f"Reviews: {json.dumps(batch, ensure_ascii=False)}"
        )
        raw = _ask_groq(prompt, temperature=0.1, max_tokens=900)
        parsed = _extract_json_object(raw)
        for text in batch:
            cat = parsed.get(text, "Positive Feedback")
            mapping[text] = cat if cat in CATEGORIES else "Positive Feedback"

    out = reviews_df.copy()
    out["category"] = out["review_text"].astype(str).map(mapping).fillna("Positive Feedback")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    return out


class RetailMultiAgent:
    def __init__(self, orders_df, reviews_df, products_df, rag: PolicyRAG):
        self.orders_df = orders_df
        self.reviews_df = reviews_df
        self.products_df = products_df
        self.rag = rag

    def data_analyst_agent(self):
        try:
            m = sales_metrics(self.orders_df, include_all_statuses=True)
            top = (
                m["top_products"][["product_name", "net_revenue"]]
                .head(5)
                .to_dict(orient="records")
            )
            monthly = m["monthly"].tail(6).to_dict(orient="records")
            return {
                "total_net_revenue_pkr": round(float(m["net_revenue"]), 2),
                "clean_orders": int(m["orders_count"]),
                "top_5_products": top,
                "recent_monthly_trend": monthly,
            }
        except Exception as exc:
            return {"error": str(exc)}

    def classification_agent(self):
        if self.reviews_df is None or "category" not in self.reviews_df.columns:
            return {"status": "reviews_not_classified"}
        try:
            rates = defect_rates_by_product(self.reviews_df, self.products_df)
            return {
                "category_counts": self.reviews_df["category"].value_counts().head(8).to_dict(),
                "defect_ranking": rates.head(6).to_dict(orient="records"),
            }
        except Exception as exc:
            return {"error": str(exc)}

    def knowledge_agent(self, query):
        if self.rag is None:
            return {"insufficient_info": True, "hits": []}
        try:
            hits = self.rag.search(query, k=3) or []
        except Exception:
            return {"insufficient_info": True, "hits": []}
        if not hits or all(float(h.get("distance", 999)) > 1.65 for h in hits):
            return {"insufficient_info": True, "hits": []}
        return {"insufficient_info": False, "hits": hits}

    def manager_agent(self, query):
        q = (query or "").lower()
        return {
            "sales": any(
                k in q
                for k in ["revenue", "sales", "month", "top", "highest", "investigate"]
            ),
            "reviews": any(
                k in q
                for k in ["defect", "complaint", "review", "investigate", "feedback"]
            ),
            "policy": any(
                k in q
                for k in [
                    "refund",
                    "return",
                    "warranty",
                    "policy",
                    "replace",
                    "days",
                    "delivery",
                    "earbuds",
                ]
            ),
        }

    def recommendation_agent(self, query):
        clean_query = (query or "").strip()
        if not clean_query:
            return {
                "answer": "Please enter a question to analyze.",
                "trace": [],
                "sources": [],
                "insufficient_info": True,
            }

        route = self.manager_agent(clean_query)
        trace = ["Manager Agent: routed query"]
        payload = {}

        if route["sales"] or not any(route.values()):
            payload["sales_metrics"] = self.data_analyst_agent()
            trace.append("Data Analyst Agent: computed PKR revenue & top products")

        if route["reviews"] or not any(route.values()):
            payload["review_insights"] = self.classification_agent()
            trace.append("Classification Agent: aggregated categories & defect rates")

        kb = self.knowledge_agent(clean_query)
        trace.append("Knowledge Agent: retrieved policy chunks")

        kb_compact = {
            "insufficient_info": kb["insufficient_info"],
            "hits": [
                {
                    "source": h.get("source"),
                    "distance": round(float(h.get("distance", 0.0)), 2),
                    "text": (h.get("text") or "")[:350],
                }
                for h in kb["hits"]
            ],
        }

        prompt = (
            "You are the Recommendation Agent for a retail company in Pakistan.\n"
            "Use ONLY the provided data and policy snippets. Never invent numbers or policies.\n"
            "If policy info is insufficient for a policy question, state clearly that the "
            "documents do not contain enough information.\n"
            "Cite sources like [Warranty_Policy.txt]. Give concise, actionable business "
            "recommendations.\n\n"
            f"Query: {clean_query}\n"
            f"Data Context: {json.dumps(payload, default=str)}\n"
            f"Knowledge Base Retrieval: {json.dumps(kb_compact, default=str)}\n"
        )
        answer = _ask_groq(prompt, temperature=0.2, max_tokens=900)
        trace.append("Recommendation Agent: synthesized final answer")

        return {
            "answer": answer,
            "trace": trace,
            "sources": kb["hits"],
            "insufficient_info": kb["insufficient_info"],
        }