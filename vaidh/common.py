import json, os, re, unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PACK = Path(os.environ.get("VAIDH_PACK", ROOT / "Applied_AI_Student_Pack"))
DATA = PACK / "data"

def jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

def norm(text):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).strip()

def sentences(text):
    """(start, end, sentence) with offsets into the original text."""
    out = []
    for m in re.finditer(r"\S.*?(?:(?<!\bNo)(?<!\bRs)(?<!\bv)(?<!\bM/s)[.?!](?=\s|$)|$)", text, re.S):
        out.append((m.start(), m.end(), m.group()))
    return out
