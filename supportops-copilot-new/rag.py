from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import math
import re


BASE_DIR = Path(__file__).parent
CORPUS_DIR = BASE_DIR / "data" / "corpus"
# Lightweight local TF-IDF-style retriever is the default so the app runs without
# chromadb / sentence-transformers. Those remain optional dependencies.


@dataclass
class SimpleRetriever:
    docs: list[dict]

    def query(self, query_text: str, n_results: int = 4):
        query_tokens = _tokenize(query_text)
        scored = []
        for doc in self.docs:
            score = _cosine_similarity(query_tokens, doc["tokens"])
            scored.append((score, doc))
        scored.sort(key=lambda item: item[0], reverse=True)
        top = [doc for score, doc in scored[:n_results] if score > 0]
        if not top:
            top = [doc for _, doc in scored[:n_results]]
        return top


def _load_docs():
    docs = []
    for path in sorted(CORPUS_DIR.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        for index, chunk in enumerate(_chunk_text(text)):
            docs.append(
                {
                    "source": path.stem,
                    "chunk": index,
                    "text": chunk,
                    "tokens": _tokenize(chunk),
                }
            )
    return docs


def _chunk_text(text: str, chunk_size: int = 380, overlap: int = 60):
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = min(len(words), start + chunk_size)
        chunks.append(" ".join(words[start:end]))
        if end >= len(words):
            break
        start = max(0, end - overlap)
    return [chunk for chunk in chunks if chunk.strip()]


def _tokenize(text: str):
    return re.findall(r"[a-z0-9]+", text.lower())


def _cosine_similarity(query_tokens, doc_tokens):
    q = Counter(query_tokens)
    d = Counter(doc_tokens)
    if not q or not d:
        return 0.0
    numerator = sum(q[token] * d[token] for token in q if token in d)
    q_norm = math.sqrt(sum(value * value for value in q.values()))
    d_norm = math.sqrt(sum(value * value for value in d.values()))
    return numerator / (q_norm * d_norm) if q_norm and d_norm else 0.0


def build_retriever():
    # Use a lightweight local retriever so the app still runs without external ML packages.
    return SimpleRetriever(_load_docs())


def retrieve_context(retriever, query: str, k: int = 4):
    hits = retriever.query(query, n_results=k)
    return [{"source": hit["source"], "chunk": hit["chunk"], "text": hit["text"]} for hit in hits]


def evaluate_retrieval(retriever):
    queries = [
        "How do customers reset a password?",
        "What should I tell a user when export fails after upgrading?",
        "How are refunds handled for annual plans?",
        "How do I rotate an API key after a security incident?",
        "Can I downgrade from Pro to Starter mid-cycle?",
    ]
    expected = {
        queries[0]: {"password", "reset"},
        queries[1]: {"export", "upgrade", "plan", "billing"},
        queries[2]: {"refund", "annual"},
        queries[3]: {"api", "key", "incident", "revoke"},
        queries[4]: {"downgrade", "cycle", "billing"},
    }
    rows = []
    for query in queries:
        hits = retrieve_context(retriever, query, k=2)
        joined = " ".join(hit["text"].lower() for hit in hits)
        relevant = any(token in joined for token in expected.get(query, set()))
        rows.append(
            {
                "query": query,
                "top_sources": ", ".join(hit["source"] for hit in hits),
                "relevant": relevant,
            }
        )
    return rows
