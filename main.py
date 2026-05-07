import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["USE_TF"] = "0"       
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
torch.set_num_threads(1)
import re
import numpy as np
import pandas as pd
import faiss
from sentence_transformers import SentenceTransformer
from groq import Groq
from dotenv import load_dotenv
from fastapi import FastAPI
from pydantic import BaseModel


# ─────────────────────────────────────────────
# 1. LOAD & PREPARE DATA
# ─────────────────────────────────────────────
DATA_PATH = "Online Retail.xlsx"
load_dotenv()
df = pd.read_excel(DATA_PATH)
df.dropna(subset=["Quantity", "UnitPrice"], inplace=True)
df = df[df["Quantity"] > 0]
df = df[df["UnitPrice"] > 0]
df["Revenue"] = df["Quantity"] * df["UnitPrice"]   # Required calculated field

print(f"[✓] Dataset loaded: {len(df):,} rows | Revenue = Quantity × UnitPrice")


# ─────────────────────────────────────────────
# 2. BASIC ANALYTICS FUNCTIONS  (Type 1)
#    Must use Python/Pandas — NOT LLM
# ─────────────────────────────────────────────

def get_total_revenue() -> str:
    total = df["Revenue"].sum()
    return f"Total Revenue: £{total:,.2f}"


def get_top_products(n: int = 3) -> str:
    top = (
        df.groupby("Description")["Revenue"]
        .sum()
        .sort_values(ascending=False)
        .head(n)
        .reset_index()
    )
    lines = [f"Top {n} Products by Revenue:"]
    for rank, (_, row) in enumerate(top.iterrows(), start=1):
        lines.append(f"  {rank}. {row['Description']} — £{row['Revenue']:,.2f}")
    return "\n".join(lines)


def get_top_country() -> str:
    top = (
        df.groupby("Country")["Revenue"]
        .sum()
        .sort_values(ascending=False)
        .head(1)
        .reset_index()
    )
    country = top.iloc[0]["Country"]
    revenue  = top.iloc[0]["Revenue"]
    return f"Country with Highest Revenue: {country} — £{revenue:,.2f}"


# ─────────────────────────────────────────────
# 3. RAG SETUP  (Type 2)
# ─────────────────────────────────────────────

def build_text_documents(sample_size: int = 200) -> list:
    """Convert dataset rows into readable sentences for embedding."""
    sample = df.sample(n=min(sample_size, len(df)), random_state=42)
    docs = []
    for _, row in sample.iterrows():
        docs.append(
            f"Customer from {row['Country']} bought {int(row['Quantity'])} units "
            f"of '{row['Description']}' (StockCode: {row['StockCode']}) "
            f"at £{row['UnitPrice']:.2f} each, "
            f"generating £{row['Revenue']:.2f} revenue "
            f"on invoice {row['InvoiceNo']}."
        )

    # Aggregate summary documents for richer retrieval
    total_rev   = df["Revenue"].sum()
    top_country = df.groupby("Country")["Revenue"].sum().idxmax()
    top_product = df.groupby("Description")["Revenue"].sum().idxmax()
    country_bd  = ", ".join(
        f"{c}: £{r:,.2f}" for c, r in
        df.groupby("Country")["Revenue"].sum()
          .sort_values(ascending=False).head(5).items()
    )
    product_bd  = ", ".join(
        f"'{p}': £{r:,.2f}" for p, r in
        df.groupby("Description")["Revenue"].sum()
          .sort_values(ascending=False).head(5).items()
    )

    docs.append(
        f"Overall summary: {len(df):,} transactions across "
        f"{df['Country'].nunique()} countries. Total revenue £{total_rev:,.2f}. "
        f"Top country: {top_country}. Top product: '{top_product}'."
    )
    docs.append(f"Revenue by country (top 5): {country_bd}.")
    docs.append(f"Revenue by product (top 5): {product_bd}.")
    docs.append(
        "Customer purchasing behavior: Most customers are from the UK, purchasing "
        "wholesale quantities of gift and household items. Average order values and "
        "repeat purchasing patterns indicate B2B-style buying. "
        "Popular categories include home decor, kitchenware, and seasonal gifts."
    )
    docs.append(
        "Business trends: UK dominates revenue share. European countries like "
        "Germany, France, and EIRE also contribute significantly. "
        "High-volume, low-price items drive most transactions."
    )
    return docs


print("[...] Building RAG document corpus...")
documents = build_text_documents(sample_size=200)

# ─────────────────────────────────────────────
# HuggingFace Embeddings
# ─────────────────────────────────────────────

print("[...] Loading embedding model...")

embedding_model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2",
    device="cpu"
)
embedding_model.max_seq_length = 128

print("[...] Creating embeddings...")
doc_matrix = embedding_model.encode(
    documents,
    convert_to_numpy=True,
    normalize_embeddings=True,
    batch_size=16,
    show_progress_bar=True
).astype("float32")
dimension = doc_matrix.shape[1]

faiss_index = faiss.IndexFlatIP(dimension)
faiss_index.add(doc_matrix)

print(f"[✓] FAISS index ready: {faiss_index.ntotal} docs")


def retrieve_context(question: str, top_k: int = 5) -> str:
    """
    Semantic retrieval using sentence-transformer embeddings.
    """

    q_vec = embedding_model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True
    ).astype("float32")

    scores, indices = faiss_index.search(q_vec, top_k)

    retrieved = [
        documents[i]
        for i in indices[0]
        if i < len(documents)
    ]

    return "\n".join(retrieved)
# ─────────────────────────────────────────────
# 4. QUESTION ROUTER
# ─────────────────────────────────────────────

ANALYTICS_PATTERNS = {
    "total_revenue": re.compile(
        r"total.{0,20}revenue|revenue.{0,20}total|how much.*revenue|overall revenue",
        re.IGNORECASE,
    ),
    "top_products": re.compile(
        r"top.{0,10}product|best.{0,10}product|best.{0,10}sell|product.{0,10}sales",
        re.IGNORECASE,
    ),
    "top_country": re.compile(
        r"top.{0,10}country|best.{0,10}country|which country|highest.{0,20}revenue|country.*highest",
        re.IGNORECASE,
    ),
}


def route_question(question: str) -> str:
    """
    Returns 'analytics:<key>' for analytical questions,
    or 'rag' for open/trend/explanation questions.
    """
    for key, pattern in ANALYTICS_PATTERNS.items():
        if pattern.search(question):
            return f"analytics:{key}"
    return "rag"



groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))  # reads ANTHROPIC_API_KEY from env


def call_llm(question: str, context: str) -> str:
    """
    Ask Llama model via Groq.
    """

    system_prompt = (
        "You are a concise business analyst. "
        "Answer ONLY using the provided context "
        "from the Online Retail dataset. "
        "Be factual and concise."
    )

    user_prompt = f"""
Context:
{context}

Question:
{question}
"""

    try:
        response = groq_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.3,
            max_tokens=512,
        )

        return response.choices[0].message.content

    except Exception as e:
        return f"LLM Error: {str(e)}"

  
# ─────────────────────────────────────────────
# 6. FASTAPI APPLICATION
# ─────────────────────────────────────────────

app = FastAPI(title="Mini AI Assistant", version="1.0.0")


class QuestionRequest(BaseModel):
    question: str


class AnswerResponse(BaseModel):
    question: str
    answer: str
    route: str


@app.post("/ask", response_model=AnswerResponse)
def ask(request: QuestionRequest):
    """
    Main endpoint.
    Routes to Pandas analytics function (Type 1) or RAG + LLM pipeline (Type 2).
    """
    question = request.question.strip()
    route    = route_question(question)

    if route == "analytics:total_revenue":
        answer = get_total_revenue()

    elif route == "analytics:top_products":
        answer = get_top_products(n=3)

    elif route == "analytics:top_country":
        answer = get_top_country()

    else:
        context = retrieve_context(question, top_k=5)
        answer  = call_llm(question, context)

    return AnswerResponse(question=question, answer=answer, route=route)


@app.get("/")
def root():
    return {
        "status": "Mini AI Assistant is running",
        "endpoint": "POST /ask",
        "body": {"question": "<your query>"},
        "example_queries": [
            "What is total revenue?",
            "Top 3 products by sales?",
            "Which country has highest revenue?",
            "Describe customer purchasing behavior",
            "What trends do you observe?",
            "Why is UK leading?",
        ],
    }
