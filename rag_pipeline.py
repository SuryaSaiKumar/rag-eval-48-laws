import chromadb
from chromadb.utils import embedding_functions
from rank_bm25 import BM25Okapi
import requests
import json
import re

# --- Config ---
MODEL_NAME = "llama3.1:8b"
OLLAMA_URL = "http://localhost:11434/api/generate"
CHROMA_DIR = "./chroma_db"

# --- Load corpus ---
def load_corpus(path="corpus/test.txt"):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()

def chunk_text(text, chunk_size=200, overlap=30):
    """Simple character-based chunking with overlap."""
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunk_words = words[i:i+chunk_size]
        chunks.append(" ".join(chunk_words))
        i += chunk_size - overlap
    return chunks

# --- Build index ---
def build_index():
    text = load_corpus()
    chunks = chunk_text(text)
    print(f"Corpus: {len(text)} chars, {len(chunks)} chunks")

    # ChromaDB (vector)
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    try:
        client.delete_collection("animal_farm")
    except:
        pass
    col = client.get_or_create_collection("animal_farm", embedding_function=ef)

    # Clear and re-add
    ids = [f"doc_{i}" for i in range(len(chunks))]
    col.add(ids=ids, documents=chunks)
    print(f"Vector index: {len(chunks)} docs in ChromaDB")

    # BM25 (keyword)
    tokenized = [c.lower().split() for c in chunks]
    bm25 = BM25Okapi(tokenized)
    return col, bm25, chunks   

# --- Hybrid retrieval ---
def retrieve(query, col, bm25, chunks, top_k=5):
    # Vector search
    vec_results = col.query(query_texts=[query], n_results=top_k)
    vec_ids = vec_results["ids"][0]
    vec_scores = vec_results["distances"][0]  # lower = better

    # BM25 search
    query_tokens = query.lower().split()
    bm25_scores = bm25.get_scores(query_tokens)
    bm25_top = sorted(range(len(bm25_scores)), key=lambda x: -bm25_scores[x])[:top_k]

    # Merge: score = 0.6 * normalized_vector + 0.4 * normalized_bm25
    all_ids = list(set(vec_ids + [f"doc_{i}" for i in bm25_top]))
    merged = []
    for doc_id in all_ids:
        idx = int(doc_id.split("_")[1])
        v_score = 1.0 - vec_scores[vec_ids.index(doc_id)] if doc_id in vec_ids else 0.0
        b_score = bm25_scores[idx] / (max(bm25_scores) + 1e-10)
        merged.append((doc_id, 0.6 * v_score + 0.4 * b_score))   

    merged.sort(key=lambda x: -x[1])
    top = merged[:top_k]
    return [(doc_id, score, chunks[int(doc_id.split("_")[1])]) for doc_id, score in top]

# --- Generate answer ---
def generate_answer(query, context_chunks):
    context = "\n\n".join([f"[Source {i+1}]: {c}" for i, c in enumerate(context_chunks)])
    prompt = (
        f"Answer the following question using ONLY the provided context. "
        f"If the answer is not in the context, say 'I don't have enough information to answer this.'\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {query}\n\n"
        f"Answer:"
    )
    r = requests.post(OLLAMA_URL, json={
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": False,
        "options": {"num_thread": 12, "num_ctx": 4096, "temperature": 0}
    })
    return r.json()["response"].strip()

# --- Full pipeline (single question) ---
def ask(question, col, bm25, chunks):
    results = retrieve(question, col, bm25, chunks, top_k=5)
    context = [r[2] for r in results]
    answer = generate_answer(question, context)
    return {
        "question": question,
        "answer": answer,
        "retrieved_contexts": context,
        "retrieval_scores": [(r[0], r[1]) for r in results]
    }   