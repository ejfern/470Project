import json
import pickle
from pathlib import Path
from scipy.sparse import save_npz
from bm25 import build_index
from knn.build_vectors import REQ_WEIGHT, requirements_text


DATA_DIR = Path(__file__).resolve().parent / "knn" / "data"
SOURCE_FILE = DATA_DIR / "cleaned_jobs.jsonl"
INDEX_DIR = DATA_DIR / "search_index"


def make_snippet(text):
    for line in text.splitlines():
        line = line.strip(" -•\t")
        if len(line) >= 40 and not line.isupper():
            return line
    return ""


def read_search_texts(jobs):
    with SOURCE_FILE.open("r", encoding="utf-8") as source:
        for line in source:
            job = json.loads(line)
            requirements = requirements_text(job.get("descriptionPlain") or "")

            job_info = {
                "id": job.get("id"),
                "title": job.get("title"),
                "location": job.get("location"),
                "jobUrl": job.get("jobUrl"),
                "company": job.get("company") or "",
                "employmentType": job.get("employmentType") or "",
                "isRemote": job.get("isRemote"),
                "snippet": make_snippet(job.get("descriptionPlain") or ""),
            }
            jobs.append(job_info)

            search_text = job["description"]
            for _ in range(REQ_WEIGHT - 1):
                search_text += " " + requirements

            yield search_text


def main():
    jobs = []
    search_texts = read_search_texts(jobs)
    vectorizer, matrix = build_index(search_texts)

    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    with (INDEX_DIR / "jobs.json").open("w", encoding="utf-8") as output:
        json.dump(jobs, output)
    with (INDEX_DIR / "vectorizer.pkl").open("wb") as output:
        pickle.dump(vectorizer, output)
    save_npz(INDEX_DIR / "matrix.npz", matrix)

    print(f"Indexed {len(jobs)} jobs in {INDEX_DIR}")


if __name__ == "__main__":
    main()
