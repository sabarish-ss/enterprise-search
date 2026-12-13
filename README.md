# Enterprise Search (RAG with Citations)

Grounded enterprise Q&A over interlinked internal documents, evaluated on retrieval MRR/Recall, generation faithfulness, and FastAPI latency under concurrent load.

## Quick Start
- **Notebook:** [`notebook.ipynb`](./notebook.ipynb)
- **Runtime:** CPU works; T4 GPU speeds up embeddings and cross-encoder reranking
- **Run Modes:** `QUICK_RUN = True` (10 docs, 10 questions) | `QUICK_RUN = False` (40 docs, 40 questions)
- **API Serving:** Step 9 launches FastAPI `/ask` endpoint and runs multi-client load tests

## Architecture & Decision Flowchart

```text
                        ● Start: notebook.ipynb
                                   │
                                   ▼
                 ┌───────────────────────────────────┐
                 │  Step 0-2: Setup & Ground Truth   │
                 │  • make_company_docs()            │
                 │  • make_questions() -> QA gold    │
                 └─────────────────┬─────────────────┘
                                   │
                                   ▼
                 ┌───────────────────────────────────┐
                 │  Step 3-4: Chunk & Index          │
                 │  • Split docs (add_header=True)   │
                 │  • Build vector + BM25 indexes    │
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
                 │  • Structured Answer + citations  │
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
               │                        └──────────────┬───────────────┘
               └───────────────────┬───────────────────┘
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
   [ Cut K / Cheaper LLM / Cache ]      [ ✔ Ready for Production ]
                │                                    │
                └─────────────────┬──────────────────┘
                                  ▼
                 ● Step 10: Record Winner in Decision Log
```

## Key Decisions Captured
- **Retrieval Trade-off:** BM25 exact ID matching vs. semantic paraphrases vs. reranking latency cost.
- **Chunking:** Impact of prepending document headers on small vs. large chunk sizes.
- **Failure Triage:** Separate retrieval misses from generation hallucinations before tuning.
