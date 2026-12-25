# Vaidh (stage 1)
Put the supplied `Applied_AI_Student_Pack` folder inside this folder. Python 3.11; install Tesseract with Hindi data.

    python -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt
    python scripts/train_meeting.py
    streamlit run app.py

Windows: if Tesseract is not on PATH, add `C:\Program Files\Tesseract-OCR` to PATH.
Reset demo: delete `storage/`. First start downloads the embedding model and builds the index.

Done: Task 1, Task 2 search, Task 4, client separation, dense-failure message.
Not yet done: knowledge graph, reranker (Task 3), Task 5 measurements, entity score, report.
Limitations: claim checker is rule-based and was developed on the supplied cases; NER organisation list is fixed.
AI help: code written with Claude.
