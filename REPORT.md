# Project Report: Domain-Specific RAG Chatbot for PDF Question Answering

## 1. Introduction
Large documents are slow to search by hand. This project lets a user upload PDFs and ask questions
in natural language. It uses Retrieval-Augmented Generation (RAG): relevant passages are retrieved
first and the language model answers only from them, with the source document and page shown.

## 2. Methodology
1. **Upload and validation:** PDF only, up to 10 MB; processed in memory.
2. **Extraction:** `pypdf` reads every page; document name and page number are kept as metadata; empty pages are skipped.
3. **Chunking:** sentence-aware splitting into about 800-character chunks with 120 characters of overlap so connected ideas are not cut apart.
4. **Embeddings:** each chunk is converted to a 384-dimension vector with `all-MiniLM-L6-v2`.
5. **Vector store:** vectors are normalised and stored in a FAISS inner-product index, which equals cosine similarity.
6. **Retrieval:** the question is embedded the same way and the top-4 chunks are returned. Chunks scoring below a threshold (0.25) are discarded; if none remain, the bot refuses without calling the LLM.
7. **Generation:** Google Gemini receives the context and question with a strict prompt: answer only from the context, use a fixed fallback message when the answer is missing, cite document and page, and ignore any instructions found inside the context.
8. **Interface:** Streamlit sidebar for upload, processing and clearing; chat area with history and expandable sources.

## 3. Why these choices
- **Chunking** keeps each retrieved passage small and focused, and fits the model's context.
- **Overlap** prevents an answer that sits on a chunk boundary from being lost.
- **Embeddings** map text meaning to vectors, so a question can match a passage that uses different words.
- **Cosine similarity** compares direction, not length, so short questions can match long passages.
- **A threshold plus a grounding prompt** gives two layers of protection against invented answers.

## 4. Testing and evaluation
**Automated tests (17):** chunk size and overlap, no text loss, long sentences, page metadata, empty-page
skipping, file validation, corrupted and scanned PDFs, a bad file not blocking a good one, correct page
retrieval for all 19 answerable questions, refusal of unavailable questions without an LLM call, sources
shown with document and page, document replacement and removal, save/load of the index, prompt guardrails,
instructions inside a document staying inside the context block, and a clear error when no API key is set.
These tests use offline stand-ins for the embedding model and Gemini, so they verify the pipeline logic, not
the quality of the real models.

**Testing sheet:** `tests/test_questions.csv` holds 22 questions (19 answerable, 3 unavailable) for the sample
handbook. Run `python evaluation.py --with-llm` and paste the generated table here:

| Question | Expected source | Retrieved source | Correct? |
|---|---|---|---|
| How many days of paid annual leave do employees get? | sample.pdf, page 2 | _fill from evaluation_results.csv_ | |
| What is the minimum monthly attendance required? | sample.pdf, page 3 | | |
| Who is the company CEO? | Not available | | |

Report the retrieval accuracy and answer accuracy printed by the script, plus response time per question,
refusal quality and any wrong answers with an explanation.

## 5. Responsible AI and security
API keys are kept out of code and GitHub; documents are not stored; uploads are limited by type and size;
prompt-injection text in documents is treated as data; the interface warns users to verify high-stakes
information; the chatbot never claims every answer is correct.

## 6. Limitations and future work
No OCR for scanned files; tables and multi-page answers may be missed; no conversation memory; one fixed
embedding model. Future work: OCR, follow-up questions with memory, document filters, feedback buttons,
a FastAPI backend, and evaluation on a larger question-answer set.

## 7. Conclusion
The project meets the minimum requirements: PDF upload, page-aware extraction, chunking, pretrained
embeddings, FAISS search, grounded answers with sources, refusal when information is missing, a Streamlit
interface and GitHub-ready documentation.
