https://domainragchatbot-74u9lfl49xgbuzybpcfios.streamlit.app/
<img width="1470" height="956" alt="Screenshot 2026-12-03 at 6 27 01 PM" src="https://github.com/user-attachments/assets/c41657c9-fff2-4f71-acc5-e59dec54f675" />

# Domain-Specific RAG Chatbot for PDF Question Answering

A Streamlit chatbot that answers questions **only from PDFs you upload** (course notes, policies,
manuals, legal or training documents). It retrieves the most relevant passages, asks Google Gemini
to answer from them, and shows the **source document and page number** for every answer. When the
answer is not in the documents it refuses instead of guessing.

> AI answers can be wrong. Verify important or high-stakes information in the source document.

## Features
- Upload one or more PDFs (type and 10 MB size checks); process, clear or replace documents
- Page-by-page text extraction with `pypdf`, keeping document name and page number; empty pages skipped
- Sentence-aware chunking (800 characters, 120 overlap by default)
- Embeddings with Sentence Transformers `all-MiniLM-L6-v2` and a FAISS cosine-similarity index
- Top-k retrieval plus a **relevance threshold**: unrelated questions are refused without calling the LLM
- Strict grounding prompt with a fixed fallback message and protection against instructions hidden in documents
- Chat history, expandable sources, Clear Chat, adjustable top-k and threshold

## Architecture / workflow

```mermaid
flowchart TD
    A[Upload PDF files] --> B[Validate type and size]
    B --> C[Extract text per page<br/>pypdf + page metadata]
    C --> D[Split into overlapping chunks]
    D --> E[Embed chunks<br/>all-MiniLM-L6-v2]
    E --> F[(FAISS vector index)]
    Q[User question] --> G[Embed question]
    G --> H[Retrieve top-k similar chunks]
    F --> H
    H --> I{Score above<br/>threshold?}
    I -- No --> R[Refuse: not found in documents]
    I -- Yes --> J[Build grounded prompt<br/>context + question]
    J --> K[Gemini generates answer]
    K --> L[Show answer + source document and page]
```

## Setup
1. Get a free Gemini API key at https://aistudio.google.com/apikey
2. Install and run:
```bash
cd domain_rag_chatbot
python3 -m venv venv && source venv/bin/activate     # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                  # then edit .env and paste your key
streamlit run app.py
```
The first run downloads the embedding model (about 90 MB), so it starts slowly once.

**Model name:** the default is `gemini-flash-latest`. If Google renames models or you get a
"model not found" error, set `GEMINI_MODEL` in `.env` to a current name listed in AI Studio.

## Usage
1. Upload PDFs in the sidebar (try `documents/sample.pdf`) and click **Process Documents**.
2. Ask a question, for example *"How many days of paid annual leave do employees get?"*
3. Open **Sources** under the answer to see the document, page and matching text.
4. Try an unavailable question such as *"Who is the company CEO?"* to see the refusal message.

## Testing and evaluation
- `python -m pytest tests` runs 17 automated tests (chunking, PDF loading, validation, retrieval,
  refusal, prompt guardrails, persistence). They use offline stand-ins for the embedding model and
  Gemini, so no key or download is needed.
- `python evaluation.py` runs the 22 questions in `tests/test_questions.csv` against `documents/sample.pdf`
  with the real embedding model and writes `evaluation_results.csv` (retrieval correctness).
  Add `--with-llm` to also check the generated answers (needs your API key).
- Copy the results into your testing sheet (the spec asks for at least 15 questions).

## Project structure
```
app.py             Streamlit interface
document_loader.py PDF validation and page extraction
text_splitter.py   Chunking with overlap
vector_store.py    Embeddings, FAISS index, save/load
prompt.py          Grounding prompt and fallback message
llm_client.py      Gemini client (key read from environment)
rag_pipeline.py    Ingest, retrieve, answer
evaluation.py      Testing-sheet runner
documents/         sample.pdf (fictional company handbook)
tests/             test_rag.py, fakes.py, test_questions.csv
```

## Deployment (Streamlit Community Cloud)
1. Push to GitHub (`.env` is git-ignored, so your key is not uploaded).
2. On share.streamlit.io choose the repo and `app.py`.
3. In **App settings → Secrets** add: `GEMINI_API_KEY = "your_key"`
4. Deploy. If the free tier runs out of memory because of PyTorch, deploy on Render or Docker instead.

## Tuning
- **Relevance threshold** (default 0.25): raise it to refuse more, lower it if good questions get refused.
- **Top-k** (default 4) and chunk size/overlap (`text_splitter.py`) change what context the model sees.

## Limitations
- Scanned or image-only PDFs have no text (OCR is an optional extension).
- Retrieval can miss answers spread across many pages, and tables may extract poorly.
- The language model can still misread correct context, so answers need human checking.
- No conversation memory: each question is answered independently.

## Responsible AI and security
API keys live in `.env` or Secrets and never in code; PDFs are processed in memory and not saved;
file type and size are limited; text inside documents is treated as data, and the prompt tells the
model to ignore instructions found there; the app reminds users to verify high-stakes answers;
do not upload confidential documents without permission.
