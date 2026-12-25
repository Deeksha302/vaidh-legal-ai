import pytesseract
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
import json, traceback
import pandas as pd
import streamlit as st
from vaidh.common import DATA, ROOT, jsonl, norm
from vaidh import ingest, claims, search, meetings

st.set_page_config(page_title="Vaidh", layout="wide")
st.title("Vaidh")
matter = st.sidebar.selectbox("Client", ["matter-a", "matter-b"])
page = st.sidebar.radio("Screen", ["Documents", "Search", "Compare & claims", "Meeting"])

@st.cache_resource(show_spinner="Indexing the library (first run takes several minutes)...")
def get_index():
    return search.Index()

def show_source(text, start, end):
    st.markdown("**Source**")
    st.text(text[max(0, start-300):start] + " >>> " + text[start:end] + " <<< " + text[end:end+300])

def documents():
    up = st.file_uploader("Upload PDF", type="pdf", key=matter)
    files = sorted((DATA / "raw_pdfs").glob("*.pdf")) + sorted((DATA / "matters" / matter).glob("*.pdf"))
    choice = st.selectbox("Or open a supplied file", files, format_func=lambda p: p.name)
    if not up and choice is None:
        st.warning("Koi file nahi mili. Kripya PDF upload karein ya Applied_AI_Student_Pack/data folder check karein.")
        return
    data, name = (up.getvalue(), up.name) if up else (choice.read_bytes(), choice.name)
    public = st.checkbox("This is public law (shared)", value=not up and choice.parent.name == "raw_pdfs", key=name)
    defaults = {"statute-contract_source_en.pdf": 31, "statute_contract_source_hi.pdf": 2}
    number = st.number_input("Page (viewer count)", 1, value=defaults.get(name, 1), key="p" + name)
    method = st.radio("Method", ["auto", "native", "ocr"], horizontal=True)
    try:
        rec, dup = ingest.register(data, name, "shared" if public else matter)
        if dup and len(rec["aliases"]) > 1:
            st.info(f"Identical content. Same SHA-256 {rec['sha256'][:12]}..., names: {', '.join(rec['aliases'])}")
        lang = "hin" if "_hi" in name else "eng"
        text, used = ingest.extract(data, number, method, lang)
        left, right = st.columns(2)
        left.image(ingest.page_image(data, number))
        right.caption(f"Method: {used}"); right.text_area("Extracted text", text, height=400)
        for ref in jsonl(DATA / "references" / "ocr_ground_truth.jsonl"):
            if name in json.dumps(ref):
                truth = ref.get("text") or ref.get("reference_text")
                if truth and used == "ocr":
                    right.metric("Character error rate", f"{ingest.cer(text, truth):.2%}")
        ents = ingest.entities(text)
        if ents:
            i = st.selectbox("Entity (select to open its source)", range(len(ents)),
                             format_func=lambda i: f"{ents[i]['label']}: {ents[i]['text']}")
            show_source(text, ents[i]["start"], ents[i]["end"])
    except Exception as err:
        st.error(f"Could not process {name}. Failed step: extraction ({type(err).__name__}).")
        st.code(traceback.format_exc())

def searching():
    idx = get_index()
    if idx.dense_error:
        st.warning("Dense search unavailable, showing Sparse only. " + idx.dense_error)
    st.caption(f"Coverage: {idx.coverage()}")
    docs = ingest.matter_docs(matter)
    default = ""
    if "petition" in docs and st.button("Use this client's petition"):
        st.session_state["q_" + matter] = search.petition_question(docs["petition"]["text"])
    q = st.text_input("Question", key="q_" + matter)
    method = st.radio("Method", ["hybrid", "sparse", "dense"], horizontal=True)
    before = st.text_input("Only decisions up to (YYYY-MM-DD, optional)")
    if q:
        hits = idx.search(q, method, 5, {"decision_date_to": before} if before else {})
        st.subheader("Answer (source sentences)")
        for line in search.answer(q, hits):
            st.write("- " + line)
        for n, h in enumerate(hits, 1):
            with st.expander(f"[{n}] {h['title']} | {h['document_id']} | chars {h['start']}-{h['end']}"):
                st.write(h["text"])
                if st.checkbox("Open full record", key=f"full{n}"):
                    show_source(idx.docs[h["document_id"]]["text"], h["start"], h["end"])
    if st.button("Run 10-case evaluation"):
        rows = pd.DataFrame(search.evaluate(idx))
        (ROOT / "results").mkdir(exist_ok=True); rows.to_csv(ROOT / "results" / "retrieval_scores.csv", index=False)
        st.dataframe(rows.groupby("method")[["recall@5", "mrr@5"]].mean()); st.dataframe(rows)

def comparing():
    docs = ingest.matter_docs(matter)
    if matter != "matter-a":
        for name, d in docs.items():
            st.subheader(name); st.text(d["text"])
        return
    reply = st.radio("Reply to use now", ["response_v1", "response_v2"], horizontal=True)
    cols = st.columns(2)
    for col, name in zip(cols, ["petition", reply]):
        col.subheader(name)
        for field, v in claims.payment_fields(docs[name]["text"]).items():
            col.write(f"**{field}**: {v['value']}")
            if v["sentence"]:
                with col.expander("Evidence (page 1)"):
                    st.caption(f"Party assertion, not a court finding. chars {v['start']}-{v['end']}")
                    st.write(norm(v["sentence"]))
    a, b = (claims.payment_fields(docs[n]["text"])["amount"]["value"] for n in ("petition", reply))
    if a != b:
        st.error(f"The two accounts disagree on amount paid: {a} vs {b}")
    st.subheader("Old citation check")
    old = claims.payment_fields(docs["response_v1"]["text"])["amount"]
    st.write("Saved citation (response v1): " + norm(old["sentence"]))
    if reply == "response_v2":
        st.warning("A newer copy (v2) exists. This link still opens the original v1 text.")
    st.subheader("Claim checks C01-C09")
    if st.button("Run all checks"):
        rows = []
        for c in jsonl(DATA / "references" / "claim_checks.jsonl"):
            got, why = claims.check(c["claim"], c["cited_evidence"], c["matter_id"])
            expected = "supported" if c["reference_status"] == "supported_as_party_assertion" else "unsupported"
            rows.append({"id": c["claim_id"], "decision": got, "expected": expected, "reason": why})
        df = pd.DataFrame(rows)
        st.metric("Accuracy", f"{(df.decision == df.expected).mean():.0%}")
        st.write(df.decision.value_counts().to_dict()); st.dataframe(df)
        st.caption("Limitation: hand-written rules developed on these examples; new wording may fail.")

def meeting():
    if matter != "matter-a":
        st.info("No meeting is stored for this client."); return
    if not (meetings.MODEL_DIR / "config.json").exists():
        st.error("Failed step: load meeting model. Run scripts/train_meeting.py first (models/meeting is missing).")
        return
    spans = meetings.predict(meetings.client_meeting())
    st.subheader("Minutes (from predicted roles)")
    for role, items in meetings.minutes(spans).items():
        st.markdown(f"**{role}**"); st.dataframe(pd.DataFrame(items))
    st.subheader("All predicted roles")
    st.dataframe(pd.DataFrame(spans)[["turn_id", "speaker", "role", "text"]])

{"Documents": documents, "Search": searching, "Compare & claims": comparing, "Meeting": meeting}[page]()
