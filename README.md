# Enterprise Search (RAG with Citations)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sabarish-ss/enterprise-search/blob/main/notebook.ipynb)

Grounded enterprise Q&A over interlinked internal documents using Gemini 3.8 Flash (`google_genai:gemini-3.8-flash`), LangChain, and LangGraph, evaluated on retrieval MRR/Recall, generation faithfulness, and FastAPI latency under load.

## Quick Start
- **Notebook:** [`notebook.ipynb`](./notebook.ipynb) | [Open directly in Google Colab](https://colab.research.google.com/github/sabarish-ss/enterprise-search/blob/main/notebook.ipynb)
- **Runtime:** CPU works; T4 GPU speeds up embeddings and cross-encoder reranking
- **LLM & Stack:** `google_genai:gemini-3.8-flash` (`langchain-google-genai`, `langgraph`, `faiss-cpu`, `rank_bm25`, `fastapi`)
- **Colab Auth:** Reads `GEMINI_API_KEY` or `GOOGLE_API_KEY` automatically from Colab Secrets (falls back to prompt if absent)
- **Run Modes:** `QUICK_RUN = True` (10 docs, 10 questions) | `QUICK_RUN = False` (40 docs, 40 questions)

## Architecture & Decision Flowchart

```text
                        ● Start: notebook.ipynb
                                   │
                                   ▼
                 ┌───────────────────────────────────┐
                 │  Step 0-2: Auth & Ground Truth    │
                 │  • load_gemini_key() via Secrets  │
                 │  • make_company_docs() + QA gold  │
                 └─────────────────┬─────────────────┘
                                   │
                                   ▼
                 ┌───────────────────────────────────┐
                 │  Step 3-4: Chunk & Index          │
                 │  • Split docs (add_header=True)   │
                 │  • Build FAISS + BM25 indexes     │
                 └─────────────────┬─────────────────┘
                                   │
                                   ▼
                 ┌───────────────────────────────────┐
                 │  Step 5-6: Retrieval Experiment   │
                 │  • Compare 4 search strategies    │
                 └─────────────────┬─────────────────┘
                                   │
       ┌───────────────┬───────────┴───────────┬───────────────┐
       ▼               ▼                       ▼               ▼
   [ BM25 ]      [ Semantic ]             [ Hybrid ]    [ Hybrid+Rerank ]
       │               │                       │               │
       └───────────────┴───────────┬───────────┴───────────────┘
                                   ▼
                 Rerank MRR gain > latency cost?
                       │                   │
                 Yes ──┘                   └── No
                  │                             │
                  ▼                             ▼
      [ ✔ Use Hybrid + Rerank ]      [ ✔ Use Hybrid / BM25 ]
                  │                             │
                  └──────────────┬──────────────┘
                                 ▼
                 ┌───────────────────────────────────┐
                 │  Step 7: LangGraph RAG Pipeline   │
                 │  • retrieve() -> generate()       │
                 │  • gemini-3.8-flash + citations   │
                 └─────────────────┬─────────────────┘
                                   │
                                   ▼
                 ┌───────────────────────────────────┐
                 │  Step 8: Generation Evals         │
                 │  • Verdict: faithful + complete?  │
                 └─────────────────┬─────────────────┘
                                   │
             Pass? ────────────────┴──────────────── Fail?
               │                                       │
               ▼                                       ▼
     [ ✔ Verified Answer ]              ┌──────────────────────────────┐
               │                        │ Triage Failure Bucket:       │
               │                        │ • Context missing -> Retrieval │
               │                        │ • Context present -> Prompt   │
               └───────────────────┬────┴──────────────┬───────────────┘
                                   │                   │
                                   └─────────┬─────────┘
                                             ▼
                 ┌───────────────────────────────────┐
                 │  Step 9: FastAPI + Load Test      │
                 │  • /ask endpoint (concurrent)     │
                 │  • Measure p95 latency vs clients │
                 └─────────────────┬─────────────────┘
                                   │
            p95 > SLA? ────────────┴──────────── Within SLA?
                │                                    │
                ▼                                    ▼
   [ Cut K / Cache / Tune ]             [ ✔ Ready for Production ]
                │                                    │
                └─────────────────┬──────────────────┘
                                  ▼
                 ● Step 10: Record Winner in Decision Log
```
