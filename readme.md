# Mini AI Assistant — RAG + Basic Analytics

A chatbot that answers business questions from the Online Retail dataset using two approaches: pure Pandas for analytics queries, and RAG + LLM for open-ended questions.

---

## What It Does

**Type 1 — Analytics (Pandas, no LLM)**

- "What is total revenue?" → sums Revenue column directly
- "Top 3 products by sales?" → groupby + sort on Revenue
- "Which country has highest revenue?" → groupby Country

**Type 2 — RAG + LLM (Groq / Llama)**

- "Describe customer purchasing behavior"
- "What trends do you observe?"
- "Why is UK leading?"

A regex router decides which path to take. Analytics questions go straight to Pandas. Everything else goes through FAISS retrieval → Llama 3.3 70B via Groq.

---

## Tech Stack

| Component       | Tool                                       |
| --------------- | ------------------------------------------ |
| Data processing | Pandas                                     |
| Embeddings      | `all-MiniLM-L6-v2` (sentence-transformers) |
| Vector search   | FAISS (in-memory, IndexFlatIP)             |
| LLM             | Llama 3.3 70B via Groq API                 |
| API framework   | FastAPI                                    |

---

## Setup

**1. Clone and create virtual environment**

```bash
git clone <your-repo-url>
cd mini-ai-assistant
python -m venv .venv
source .venv/bin/activate
```

**2. Install dependencies**

```bash
pip install -r requirements.txt
```

**3. Add your API key**

Create a `.env` file:

```
GROQ_API_KEY=your_groq_api_key_here
```

**4. Add the dataset**

Download the Online Retail dataset from [UCI ML Repository](https://archive.ics.uci.edu/dataset/352/online+retail) and place `Online Retail.xlsx` in the project root.

**5. Run the server**

```bash
uvicorn main:app --port 8000
```

---

## Usage

**Endpoint:** `POST /ask`

**Request:**

```json
{ "question": "What is total revenue?" }
```

**Response:**

```json
{
    "question": "What is total revenue?",
    "answer": "Total Revenue: £9,747,747.93",
    "route": "analytics:total_revenue"
}
```

Interactive docs available at `http://localhost:8000/docs`

---

## Project Structure

```
mini-ai-assistant/
├── main.py               # Full application code
├── requirements.txt      # Dependencies
├── .env                  # API keys (not committed)
├── Online Retail.xlsx    # Dataset (not committed)
└── README.md
```

---

## Note on FAISS

The vector index is built in memory at startup — no index file is saved to disk. Rebuild time is a few seconds each restart. To persist the index, add `faiss.write_index(faiss_index, "vector_store.index")` after building it.
