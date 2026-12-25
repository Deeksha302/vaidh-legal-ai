"""Task 4a: payment comparison and claim checking. Never reads reference answers."""
import re
from .common import norm, sentences
from .ingest import PATTERNS, matter_docs

def payment_fields(text):
    out = {k: {"value": "missing", "sentence": None, "start": None, "end": None}
           for k in ("status", "amount", "date")}
    def put(key, value, s, a, b):
        out[key] = {"value": value, "sentence": s, "start": a, "end": b}
    for a, b, s in sentences(text):
        n = norm(s)
        if re.search(r"(paid|completed) in full|fully (paid|settled)", n) and not re.search(r"\b(not|denies)\b", n):
            put("status", "fully paid (asserted)", s, a, b)
        elif re.search(r"received only|partially paid", n):
            put("status", "partially paid (asserted)", s, a, b)
        if re.search(r"received only|\bwas paid\b|has paid", n):
            amt = re.search(PATTERNS["AMOUNT"], n)
            if amt:
                put("amount", amt.group(), s, a, b)
            date = re.search(PATTERNS["DATE"], n)
            if date:  # only a date in the payment sentence itself
                put("date", date.group(), s, a, b)
    return out

def _found(kind, text):
    return set(re.findall(PATTERNS[kind], norm(text)))

STOP = set("the a an of was is it that on in to and only says states asserts has been by for".split())

def check(claim, cited, matter):
    """claim: str. cited: evidence dict. Returns (decision, reason)."""
    doc_id = cited.get("document_id", "")
    evidence = cited.get("exact_text", "")
    if doc_id.startswith("matter-"):
        if not doc_id.startswith(matter + "-"):
            return "unsupported", "Cited evidence is not available in this client's folder."
        docs = [d for d in matter_docs(matter).values()
                if d["document_id"] == doc_id and d["version"] == cited.get("version_id")]
        if not docs or norm(evidence) not in norm(docs[0]["text"]):
            return "needs review", "Cited text was not found in that document version."
    c, e = norm(claim).lower(), norm(evidence).lower()
    if re.search(r"court (found|held|ruled)|establishes|proves|parties agree", c):
        if not re.search(r"court (found|held|ruled)|parties agree", e):
            return "unsupported", "The claim states a finding, proof or agreement; the passage records only one side's account."
    for kind in ("AMOUNT", "DATE"):
        missing = _found(kind, claim) - _found(kind, evidence)
        if missing:
            return "unsupported", f"{kind.lower()} {', '.join(sorted(missing))} is not in the cited passage."
    if re.search(r"\b(paid|received)\b", c) and not re.search(r"says|states|asserts|according to", c):
        if re.search(r"says|states", e):
            return "unsupported", "The claim states payment as fact; the passage is only a party's assertion."
    words = set(re.findall(r"[a-z]+", c)) - STOP
    overlap = len(words & set(re.findall(r"[a-z]+", e))) / max(len(words), 1)
    if overlap < 0.3:
        return "needs review", f"Low word overlap ({overlap:.0%}); rules cannot decide."
    return "supported", "Amounts and dates match and the claim is attributed as an assertion (not proof of payment)."
