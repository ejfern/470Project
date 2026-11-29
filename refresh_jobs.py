import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from knn.preprocess import clean_description

DATA_DIR = Path(__file__).resolve().parent / "knn" / "data"
FULL_FILE = DATA_DIR / "cleaned_jobs.jsonl"
JOBS_FILE = DATA_DIR / "jobs_5000.jsonl"
NEW_FILE = DATA_DIR / "jobs_5000.new.jsonl"
BACKUP_FILE = DATA_DIR / "jobs_5000.backup.jsonl"

API_URL = "https://api.ashbyhq.com/posting-api/job-board/{}"
MAX_JOBS = 5000
DELAY_SECONDS = 0.5


def company_order():
    source = FULL_FILE if FULL_FILE.exists() else JOBS_FILE
    companies = []
    seen = set()
    with source.open("r", encoding="utf-8") as f:
        for line in f:
            job = json.loads(line)
            company = job.get("company") or urllib.parse.unquote(job["jobUrl"].split("/")[3])
            if company not in seen:
                seen.add(company)
                companies.append(company)
    return companies


def fetch_jobs(company):
    request = urllib.request.Request(
        API_URL.format(urllib.parse.quote(company)),
        headers={"User-Agent": "Mozilla/5.0 (compatible; job-search-class-project)"},
    )
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                return "ok", json.load(response).get("jobs", [])
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return "gone", []
            if e.code != 429 and e.code < 500:
                return "failed", []
        except (urllib.error.URLError, TimeoutError):
            pass
        time.sleep(5 * 2 ** attempt)
    return "failed", []


def clean_job(job, company):
    description = clean_description(job.get("descriptionHtml") or "")
    if not description or job.get("isListed") is False:
        return None
    job["company"] = company
    job["ats"] = "ashby"
    job["description"] = description
    job.pop("descriptionHtml", None)
    return job


def main():
    companies = company_order()
    written = 0
    used, gone, failed = [], [], []

    with NEW_FILE.open("w", encoding="utf-8") as out:
        for company in companies:
            status, jobs = fetch_jobs(company)
            if status == "gone":
                gone.append(company)
            elif status == "failed":
                failed.append(company)
            else:
                used.append(company)
                for job in jobs:
                    job = clean_job(job, company)
                    if job is None:
                        continue
                    out.write(json.dumps(job) + "\n")
                    written += 1
                    if written >= MAX_JOBS:
                        break
            print(f"{len(used) + len(gone) + len(failed):>4} companies checked | {written:>4} jobs | {company}: {status}")
            if written >= MAX_JOBS:
                break
            time.sleep(DELAY_SECONDS)

    print()
    print(f"jobs written:            {written}")
    print(f"companies used:          {len(used)}")
    print(f"companies with no board: {len(gone)}")
    print(f"companies that failed:   {len(failed)} {failed[:10]}")

    if failed or written == 0:
        print(f"\nNot replacing {JOBS_FILE.name}. New data left in {NEW_FILE.name} to inspect.")
        return

    if JOBS_FILE.exists():
        os.replace(JOBS_FILE, BACKUP_FILE)
    os.replace(NEW_FILE, JOBS_FILE)
    print(f"\nUpdated {JOBS_FILE.name}. Old version saved as {BACKUP_FILE.name}.")


if __name__ == "__main__":
    main()
