"""Task 2: Sparse (BM25), Dense (embeddings), Hybrid (reciprocal rank fusion)."""
import re
import numpy as np
from rank_bm25 import BM25Okapi
from .common import DATA, ROOT, jsonl, sentences, norm

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

def tokens(t):
    return re.findall(r"[a-z0-9\u0900-\u097f]+", t.lower())

def chunk(doc, size=170):
    """Pack whole sentences into ~size words; repeat the last sentence as overlap."""
    buf, words = [], 0
    for s in sentences(doc["text"]):
        buf.append(s); words += len(s[2].split())
        if words >= size:
            yield buf[0][0], buf[-1][1]
            buf = buf[-1:] if len(buf[-1][2].split()) < size // 2 else []
            words = sum(len(x[2].split()) for x in buf)
    if buf:
        yield buf[0][0], buf[-1][1]

class Index:
    def __init__(self, dense=True):
        self.docs = {d["document_id"]: d for d in jsonl(DATA / "clean_corpus" / "documents.jsonl")}
        self.chunks = [(d["document_id"], a, b) for d in self.docs.values() for a, b in chunk(d)]
        self.bm25 = BM25Okapi([tokens(self.docs[d]["title"] + " " + self.text(i)) for i, (d, _, _) in enumerate(self.chunks)])
        self.model = self.vectors = None
        self.dense_error = None
        if dense:
            try:
                self._build_dense()
            except Exception as err:  # Task 5: report the failed step, keep Sparse working
                self.dense_error = f"step=dense_index model={EMBED_MODEL} error={type(err).__name__}: {err}"

    def _build_dense(self):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(EMBED_MODEL)
        cache = ROOT / "storage" / f"embeddings_{len(self.chunks)}.npy"
        if cache.exists():
            self.vectors = np.load(cache)
        else:
            self.vectors = self.model.encode([self.text(i) for i in range(len(self.chunks))],
                                             normalize_embeddings=True, batch_size=64, show_progress_bar=True)
            cache.parent.mkdir(exist_ok=True)
            np.save(cache, self.vectors)

    def text(self, i):
        d, a, b = self.chunks[i]
        return self.docs[d]["text"][a:b]

    def coverage(self):
        return {"records": len({c[0] for c in self.chunks}),
                "words": sum(len(d["text"].split()) for d in self.docs.values()),
                "passages": len(self.chunks)}

    def allowed(self, doc_id, f):
        d = self.docs[doc_id]
        for key, field in (("court", "court"), ("document_type", "document_type")):
            if f.get(key) and d.get(field) != f[key]:
                return False
        if f.get("decision_date_to") and not (d.get("decision_date") and d["decision_date"] <= f["decision_date_to"]):
            return False
        return True

    def search(self, query, method="hybrid", k=5, filters=None):
        keep = [i for i, c in enumerate(self.chunks) if self.allowed(c[0], filters or {})]
        def rank(scores):
            return sorted(keep, key=lambda i: -scores[i])[:100]
        lists = []
        if method in ("sparse", "hybrid"):
            lists.append(rank(self.bm25.get_scores(tokens(query))))
        if method in ("dense", "hybrid") and self.vectors is not None:
            lists.append(rank(self.vectors @ self.model.encode(query, normalize_embeddings=True)))
        fused = {}
        for ranking in lists:
            for pos, i in enumerate(ranking):
                fused[i] = fused.get(i, 0) + 1 / (60 + pos + 1)
        return [{"id": i, "document_id": self.chunks[i][0], "start": self.chunks[i][1], "end": self.chunks[i][2],
                 "title": self.docs[self.chunks[i][0]]["title"], "text": self.text(i), "score": s}
                for i, s in sorted(fused.items(), key=lambda x: -x[1])[:k]]

def answer(query, hits, max_sentences=4):
    """Extractive answer: copy the best source sentences, each tied to its passage number."""
    q = set(tokens(query)) - set("the a an of is are was does do can what when how to in on and or it for".split())
    scored = []
    for n, h in enumerate(hits, 1):
        for _, _, s in sentences(h["text"]):
            words = set(tokens(s))
            if 8 <= len(s.split()) <= 70:
                scored.append((len(q & words) / max(len(q), 1) - 0.02 * n, n, norm(s)))
    scored.sort(reverse=True)
    best, seen = [], set()
    for score, n, s in scored:
        if score >= 0.25 and s not in seen:
            best.append(f"{s} [{n}]"); seen.add(s)
        if len(best) == max_sentences:
            break
    return best if len(best) >= 2 else ["The supplied sources do not contain enough evidence to answer this."]

def petition_question(text):
    """Derive the research question from the petition's request paragraph."""
    m = re.search(r"requests research on whether (.+?)\.", norm(text))
    return f"Research question: whether {m.group(1)}?" if m else norm(text)[:300]

def matches(hit, ref):
    """Same document and at least 50% of the reference span covered."""
    if hit["document_id"] != ref["document_id"]:
        return False
    overlap = min(hit["end"], ref["offset_end"]) - max(hit["start"], ref["offset_start"])
    return overlap >= 0.5 * (ref["offset_end"] - ref["offset_start"])

def metrics(hits, refs):
    found = [r for r in refs if any(matches(h, r) for h in hits[:5])]
    first = next((n for n, h in enumerate(hits[:5], 1) if any(matches(h, r) for r in refs)), None)
    return len(found) / len(refs), 1 / first if first else 0.0

def evaluate(index):
    from .ingest import matter_docs
    refs = {r["query_id"]: r["relevant_passages"] for r in jsonl(DATA / "evaluation" / "retrieval_reference_passages.jsonl")}
    rows = []
    methods = ["sparse"] + (["dense", "hybrid"] if index.vectors is not None else [])
    for q in jsonl(DATA / "evaluation" / "retrieval_queries.jsonl"):
        question = q.get("question") or petition_question(matter_docs("matter-a")["petition"]["text"])
        for m in methods:
            hits = index.search(question, m, 5, q)
            recall, mrr = metrics(hits, refs[q["query_id"]])
            rows.append({"query": q["query_id"], "method": m, "recall@5": recall, "mrr@5": mrr,
                         "first_document": hits[0]["document_id"] if hits else None})
    return rows
