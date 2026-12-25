"""Task 1: extraction, OCR, entities, file identity and versions."""
import hashlib, io, json, os, re, shutil
import pymupdf
from .common import DATA, ROOT, norm

REGISTRY = ROOT / "storage" / "registry.json"


def _configure_tesseract(pytesseract_mod):
    if os.name == "nt":
        win_exe = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
        if os.path.exists(win_exe):
            pytesseract_mod.pytesseract.tesseract_cmd = win_exe
            return True
    found = shutil.which("tesseract")
    if found:
        pytesseract_mod.pytesseract.tesseract_cmd = found
        return True
    return False


def extract(pdf_bytes, page=1, method="auto", lang="eng+hin"):
    """Return (text, method_used). page starts at 1 (PDF viewer count)."""
    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    pg = doc[page - 1]
    native = pg.get_text()
    if method == "native" or (method == "auto" and len(native.strip()) > 50):
        return native, "native"

    import pytesseract
    from PIL import Image

    if not _configure_tesseract(pytesseract):
        raise RuntimeError(
            "Tesseract OCR is not installed. Add `tesseract-ocr` (and `tesseract-ocr-hin`) "
            "to packages.txt on Streamlit Cloud, or install Tesseract locally."
        )

    img = Image.open(io.BytesIO(pg.get_pixmap(dpi=300).tobytes("png")))
    try:
        return pytesseract.image_to_string(img, lang=lang), "ocr"
    except pytesseract.TesseractError:
        if "hin" in lang:
            return pytesseract.image_to_string(img, lang="eng"), "ocr-eng-fallback"
        raise


def page_image(pdf_bytes, page=1):
    return pymupdf.open(stream=pdf_bytes, filetype="pdf")[page - 1].get_pixmap(dpi=110).tobytes("png")


MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"
PATTERNS = {
    "AMOUNT": r"(?:INR|Rs\.?|₹)\s?\d[\d,]*(?:\.\d+)?(?:/-)?",
    "DATE": rf"\b\d{{1,2}}\s+(?:{MONTHS})\s+\d{{4}}\b|\b\d{{1,2}}[./-]\d{{1,2}}[./-]\d{{4}}\b",
    "LAW_REF": r"\b[Ss]ection\s+\d+[A-Z]?(?:\(\d+\))?|\b[A-Z][a-z]+(?:\s+(?:and\s+)?[A-Z][a-z]+)*\s+Act(?:,\s*\d{4})?|धारा\s*\d+",
    "REFERENCE_ID": r"\b(?:INV|PO|TXN)-[A-Z0-9-]+\b",
    "ORGANISATION": r"\b(?:Aster Components|Horizon Assemblies|Malabar Trading|Coastal Devices)\b",
}


def entities(text):
    """Rule-based NER. Offsets point into text."""
    found = [
        {"label": label, "text": m.group(), "start": m.start(), "end": m.end()}
        for label, pat in PATTERNS.items()
        for m in re.finditer(pat, text)
    ]
    return sorted(found, key=lambda e: e["start"])


def cer(prediction, reference):
    a, b = norm(prediction), norm(reference)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1] / max(len(b), 1)


def load_registry():
    return json.loads(REGISTRY.read_text()) if REGISTRY.exists() else {}


def register(data, filename, scope):
    """Identical bytes -> same record with an extra alias. scope: shared / matter-a / matter-b.
    Records are keyed by (scope, hash) so one client never sees another client's filenames."""
    reg = load_registry()
    digest = hashlib.sha256(data).hexdigest()
    key = f"{scope}:{digest}"
    duplicate = key in reg
    rec = reg.setdefault(key, {"sha256": digest, "scope": scope, "aliases": []})
    if filename not in rec["aliases"]:
        rec["aliases"].append(filename)
    REGISTRY.parent.mkdir(parents=True, exist_ok=True)
    REGISTRY.write_text(json.dumps(reg, indent=2))
    return rec, duplicate


MATTER_FILES = {
    "matter-a": {
        "petition": ("matter-a-petition", "v1"),
        "response_v1": ("matter-a-response", "v1"),
        "response_v2": ("matter-a-response", "v2"),
    },
    "matter-b": {
        "private_note": ("matter-b-note", "v1"),
        "response": ("matter-b-response", "v1"),
    },
}


def matter_docs(matter):
    """Only this client's folder is ever read."""
    docs = {}
    for name, (doc_id, version) in MATTER_FILES[matter].items():
        path = DATA / "matters" / matter / f"{name}.pdf"
        text, _ = extract(path.read_bytes())
        docs[name] = {
            "document_id": doc_id,
            "version": version,
            "path": path,
            "text": text,
            "matter": matter,
        }
    return docs