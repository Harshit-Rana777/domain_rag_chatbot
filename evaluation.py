"""Testing sheet helper: run the question set and record retrieval / answer correctness."""
import csv

from llm_client import LLMError
from prompt import is_fallback


def load_questions(path: str) -> list:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def evaluate(pipeline, rows: list, use_llm: bool = False) -> list:
    """Return one result dict per question. Retrieval is always checked; answers only if use_llm."""
    out = []
    for row in rows:
        expected_doc, expected_page = row["expected_source"], row["expected_page"]
        unavailable = expected_doc.strip().lower() == "not available"
        hits = pipeline.retrieve(row["question"])
        top = f"{hits[0].chunk.doc}, page {hits[0].chunk.page}" if hits else "Not available"
        retrieved = {(h.chunk.doc, str(h.chunk.page)) for h in hits}
        if unavailable:
            retrieval_ok = not hits
        else:
            retrieval_ok = (expected_doc, str(expected_page)) in retrieved
        result = {
            "question": row["question"],
            "expected_source": "Not available" if unavailable else f"{expected_doc}, page {expected_page}",
            "retrieved_source": top,
            "retrieval_correct": "Yes" if retrieval_ok else "No",
            "answer": "", "answer_correct": "",
        }
        if use_llm:
            try:
                ans = pipeline.ask(row["question"]).text
            except LLMError as exc:
                ans = f"ERROR: {exc}"
            result["answer"] = ans
            if unavailable:
                ok = is_fallback(ans)
            else:
                ok = row["expected_keyword"].lower() in ans.lower()
            result["answer_correct"] = "Yes" if ok else "No"
        out.append(result)
    return out


def summary(results: list) -> dict:
    n = len(results)
    r = sum(x["retrieval_correct"] == "Yes" for x in results)
    answered = [x for x in results if x["answer_correct"]]
    a = sum(x["answer_correct"] == "Yes" for x in answered)
    return {"questions": n, "retrieval_accuracy": r / n if n else 0.0,
            "answer_accuracy": (a / len(answered)) if answered else None}


def save_results(results: list, path: str) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)


if __name__ == "__main__":
    # Real run:  python evaluation.py            (retrieval only, no API key needed)
    #            python evaluation.py --with-llm (also checks generated answers; needs GEMINI_API_KEY)
    import sys
    from pathlib import Path
    from dotenv import load_dotenv
    from rag_pipeline import RAGPipeline

    load_dotenv()
    use_llm = "--with-llm" in sys.argv
    pipe = RAGPipeline()
    sample = Path(__file__).parent / "documents" / "sample.pdf"
    res = pipe.add_documents([(sample.name, sample.read_bytes())])
    print("Indexed:", res.indexed, res.errors)
    results = evaluate(pipe, load_questions(str(Path(__file__).parent / "tests" / "test_questions.csv")), use_llm)
    save_results(results, "evaluation_results.csv")
    print(summary(results))
    print("Saved evaluation_results.csv (copy it into your testing sheet).")
