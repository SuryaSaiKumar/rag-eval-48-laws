\# RAG Evaluation: 48 Laws of Power



Hybrid retrieval (BM25 + vector) RAG pipeline evaluated against a 30-question

golden set, comparing two chunking/retrieval strategies.



\## Setup

\- LLM: Llama 3.1 8B (Q4\_K\_M, Ollama, CPU — AMD Ryzen 5 7530U, 32 GB RAM)

\- Embeddings: all-MiniLM-L6-v2 (sentence-transformers, local)

\- Vector store: ChromaDB (persistent, local)

\- Keyword retrieval: BM25Okapi (rank-bm25)

\- Corpus: 48 Laws of Power (Laws 1–25, \~4,400 words)



\## Results



| Metric | Strategy A | Strategy B |

|---|---|---|

| Chunk size | 500 words | 200 words |

| Overlap | 50 words | 30 words |

| Merge weight (vec/bm25) | 0.6 / 0.4 | 0.5 / 0.5 |

| Chunks in index | \~10 | 26 |

| Answer rate | 20/30 (67%) | 16/30 (53%) |

| Refusal rate | 33% | 47% |

| Avg time/query | 110s | 56s |



\## Finding



Smaller chunks (200 vs 500) doubled inference speed but reduced answer rate

by 14 percentage points. The 5-chunk retrieval window at 200 words provides

\~1,000 words of context — below the threshold for Llama 3.1 8B to synthesise

a complete answer. At 500 words, the \~2,500-word context window is sufficient.



\*\*Conclusion:\*\* For this model and corpus, 500-word chunks with 0.6/0.4

vector/BM25 weighting is the better trade-off. The optimal chunk size lies

between 200 and 500 words.



\## Refusal Breakdown (Strategy A)



Of the 10 refusals:

\- 4 were \*\*correct refusals\*\* (Laws 26–29 not in corpus)

\- 6 were \*\*retrieval failures\*\* (content exists but wrong chunk retrieved)



\## Files

\- `corpus/test.txt` — 48 Laws of Power (Laws 1–25)

\- `golden\_set.json` — 30 questions with ground truths

\- `rag\_pipeline.py` — hybrid RAG pipeline

\- `eval\_harness.py` — batch evaluation script

\- `reports/raw\_results.json` — raw model outputs (Strategy B)   

