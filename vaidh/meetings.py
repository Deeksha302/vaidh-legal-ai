"""Task 4b: meeting role inputs (shared by training and app) and minutes."""
import re
from .common import PACK, DATA, ROOT, jsonl

MODEL_DIR = ROOT / "models" / "meeting"
LABELS = ["OTHER", "FACT", "LEGAL_REFERENCE", "LEGAL_INTERPRETATION", "DOCUMENT_STATUS", "ACTION_ITEM",
          "DECISION", "RECOMMENDATION", "OPEN_QUESTION", "RISK", "SCHEDULED_EVENT", "DEADLINE"]

def pairs(meeting):
    """(current span, previous two spans) for every span. No gold labels in inputs."""
    spans = meeting["spans"]
    for i, s in enumerate(spans):
        context = " ".join(f"{p['speaker']}: {p['text']}" for p in spans[max(0, i - 2):i])
        yield f"{s['speaker']}: {s['text']}", context

def client_meeting():
    for split in ("train", "dev", "public_eval"):
        for m in jsonl(DATA / "meetings" / f"{split}.jsonl"):
            if m["source_file"].endswith("client_a_meeting.txt"):
                return m

def predict(meeting, model_dir=MODEL_DIR):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).eval()
    texts, contexts = zip(*pairs(meeting))
    preds = []
    with torch.no_grad():
        for i in range(0, len(texts), 32):
            x = tok(list(texts[i:i+32]), list(contexts[i:i+32]), truncation="only_second",
                    max_length=192, padding=True, return_tensors="pt")
            preds += model(**x).logits.argmax(-1).tolist()
    return [dict(s, role=LABELS[p]) for s, p in zip(meeting["spans"], preds)]

def minutes(spans):
    """Group predicted roles. Owner/deadline only when the sentence states them."""
    out = {}
    for s in spans:
        if s["role"] == "OTHER":
            continue
        item = {"text": s["text"], "speaker": s["speaker"], "source": f"{s['turn_id']} [{s['offset_start']}:{s['offset_end']}]"}
        if s["role"] == "ACTION_ITEM":
            named = re.match(r"([A-Z][a-z]+), please", s["text"])
            date = re.search(r"\bby (\d{1,2} \w+ \d{4})", s["text"])
            item["owner"] = named.group(1) if named else (s["speaker"] if re.match(r"I (will|accept)", s["text"]) else "not stated")
            item["deadline"] = date.group(1) if date else "not stated"
        if re.search(r"cancel|no longer|instead|not agreed|withdraw|revis", s["text"], re.I):
            item["note"] = "may revise or cancel earlier work - check later context"
        out.setdefault(s["role"], []).append(item)
    return out
