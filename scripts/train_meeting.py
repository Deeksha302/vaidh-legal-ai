"""Fine-tune the 12-role classifier. Colab (GPU) or laptop CPU.
Run from the project folder:  python scripts/train_meeting.py"""
import json, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np, torch
from sklearn.metrics import classification_report, f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from vaidh.common import DATA, ROOT, jsonl
from vaidh.meetings import LABELS, MODEL_DIR, pairs

BASE, EPOCHS, LR, BATCH, SEED = "distilbert-base-uncased", 4, 3e-5, 16, 13
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
device = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(BASE)
model = AutoModelForSequenceClassification.from_pretrained(BASE, num_labels=len(LABELS)).to(device)

def load(split):
    return [(t, c, LABELS.index(s["label"])) for m in jsonl(DATA / "meetings" / f"{split}.jsonl")
            for (t, c), s in zip(pairs(m), m["spans"])]

def batch(rows):
    t, c, y = zip(*rows)
    x = tok(list(t), list(c), truncation="only_second", max_length=192, padding=True, return_tensors="pt")
    return x.to(device), torch.tensor(y, device=device)

def evaluate(rows):
    model.eval(); preds = []
    with torch.no_grad():
        for i in range(0, len(rows), 64):
            preds += model(**batch(rows[i:i+64])[0]).logits.argmax(-1).tolist()
    gold = [r[2] for r in rows]
    ids = list(range(len(LABELS)))
    return (f1_score(gold, preds, labels=ids, average="macro", zero_division=0), preds,
            classification_report(gold, preds, labels=ids, target_names=LABELS, output_dict=True, zero_division=0))

train, dev, test = load("train"), load("dev"), load("public_eval")
out = ROOT / "results"; out.mkdir(exist_ok=True); MODEL_DIR.mkdir(parents=True, exist_ok=True)
log = {"settings": {"base": BASE, "epochs": EPOCHS, "lr": LR, "batch": BATCH, "seed": SEED, "context": "previous 2 spans"}, "epochs": []}

def save_eval(name):
    f1, preds, report = evaluate(test)
    log[name] = {"public_eval_macro_f1": f1, "per_class": report}
    (out / f"meeting_predictions_{name}.jsonl").write_text(
        "\n".join(json.dumps({"text": r[0], "gold": LABELS[r[2]], "pred": LABELS[p]}) for r, p in zip(test, preds)))
    print(name, "public_eval macro-F1:", round(f1, 4))

save_eval("initial")
opt = torch.optim.AdamW(model.parameters(), lr=LR)
best = -1
for epoch in range(EPOCHS):
    model.train(); random.shuffle(train); total = 0
    for i in range(0, len(train), BATCH):
        x, y = batch(train[i:i+BATCH])
        loss = model(**x, labels=y).loss
        loss.backward(); opt.step(); opt.zero_grad(); total += loss.item()
    dev_f1 = evaluate(dev)[0]
    log["epochs"].append({"epoch": epoch + 1, "loss": total / (len(train) / BATCH), "dev_macro_f1": dev_f1})
    print(log["epochs"][-1])
    if dev_f1 > best:  # choose on dev only
        best = dev_f1; model.save_pretrained(MODEL_DIR); tok.save_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).to(device)
save_eval("finetuned")
(out / "meeting_training_log.json").write_text(json.dumps(log, indent=2))
