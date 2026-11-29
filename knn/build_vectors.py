import json
from pathlib import Path
import re

REQ_WEIGHT = 3
REQ_HEADING = re.compile(
    r"qualification|requirement|what we.?re looking for|about you|who you are|what you.?ll need|must have",
    re.I,
)

def requirements_text(plain):
    out, inside = [], False
    for line in plain.splitlines():
        raw = line.strip()
        s = raw.strip(" -•*\t")
        if not s:
            continue
        is_bullet = raw[:1] in "-•*"
        if not is_bullet and len(s) < 60 and (s.isupper() or s.endswith(":") or REQ_HEADING.search(s)):
            inside = bool(REQ_HEADING.search(s))   
            continue
        if inside:
            out.append(s)
    return " ".join(out).lower()

INPUT_FILE = Path(__file__).resolve().parent / "data" / "jobs_5000.jsonl"
NUMBER_OF_JOBS = 5000


def build_vectors():
    bow_vectors = []
    with INPUT_FILE.open("r", encoding="utf-8") as input_file:
        for line in input_file:
            job = json.loads(line)
            word_counts = {}

            for word in job["description"].split():
                word_counts[word] = word_counts.get(word, 0) + 1

            for word in requirements_text(job.get("descriptionPlain") or "").split():
                word_counts[word] = word_counts.get(word, 0) + (REQ_WEIGHT - 1)

            bow_vectors.append(
                {
                    "id": job.get("id"),
                    "title": job.get("title"),
                    "location": job.get("location"),
                    "jobUrl": job.get("jobUrl"),
                    "word_counts": word_counts,
                }
            )

            if len(bow_vectors) == NUMBER_OF_JOBS:
                break

    return bow_vectors


if __name__ == "__main__":
    bow_vectors = build_vectors()
    print("Jobs:", len(bow_vectors))
