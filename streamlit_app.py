import html
import json
import pickle
import string
import urllib.parse
from pathlib import Path
import streamlit as st
from scipy.sparse import load_npz
from bm25 import make_query_vector
from dot_product import dot_product, rank_jobs

INDEX_DIR = Path(__file__).resolve().parent / "knn" / "data" / "search_index"


def counts_to_text(word_counts):
    words = []
    for word, n in word_counts.items():
        words.extend([word] * n)
    return " ".join(words)


def find_jobs(user_query, jobs, vectorizer, job_matrix, selected_locations=None, selected_type=None):
    rows = list(range(len(jobs)))
    
    if selected_locations:
        rows = [i for i, job in enumerate(jobs) if (job.get("location") or "").strip() in selected_locations]
    if selected_type:
        rows = [i for i in rows if jobs[i]["remoteLabel"] in selected_type]
    if not rows:
        return []

    query = user_query.replace(",", " ").lower()
    query_vector = make_query_vector(vectorizer, query)
    scores = dot_product(query_vector, job_matrix)

    ranked = rank_jobs(rows, scores[rows])

    return [(score, jobs[i]) for i, score in ranked if score > 0]


EMPLOYMENT_TYPES = {
    "FullTime": "Full-time",
    "PartTime": "Part-time",
    "Contract": "Contract",
    "Intern": "Internship",
    "Temporary": "Temporary",
}

def remote_label(value):
    if value is True:
        return "Remote"
    if value is False:
        return "On-Site"
    return "Not specified"


def company_from_url(url):
    try:
        slug = url.split("jobs.ashbyhq.com/")[1].split("/")[0]
    except (AttributeError, IndexError):
        return ""
    name = urllib.parse.unquote(slug).replace("-", " ")
    return name if name != name.lower() else string.capwords(name)


def make_snippet(text, max_len=120):
    for line in text.splitlines():
        line = line.strip(" -•\t")
        if len(line) >= 40 and not line.isupper():
            if len(line) <= max_len:
                return line
            return line[:max_len].rsplit(" ", 1)[0] + "…"
    return ""


@st.cache_resource(show_spinner=False)
def load_jobs():
    with (INDEX_DIR / "jobs.json").open(encoding="utf-8") as source:
        jobs = json.load(source)
    with (INDEX_DIR / "vectorizer.pkl").open("rb") as source:
        vectorizer = pickle.load(source)
    job_matrix = load_npz(INDEX_DIR / "matrix.npz")

    for job in jobs:
        job["company"] = company_from_url(job.get("jobUrl"))
        employment_type = job["employmentType"]
        job["employmentType"] = EMPLOYMENT_TYPES.get(employment_type, employment_type)
        job["remoteLabel"] = remote_label(job.get("isRemote"))

    locations = sorted({(job.get("location") or "").strip() for job in jobs} - {""})
    types = sorted({job["remoteLabel"] for job in jobs})

    return jobs, locations, types, vectorizer, job_matrix


def job_card(job):
    meta = " · ".join(p for p in [job["company"], job.get("location"), job["employmentType"]] if p)
    url = html.escape(job.get("jobUrl") or "#", quote=True)
    return (
        '<div class="job">'
        '<div class="job-top">'
        f'<span class="job-title">{html.escape(job.get("title") or "Untitled")}</span>'
        f'<a class="job-link" href="{url}" target="_blank" rel="noopener">View posting ↗</a>'
        "</div>"
        f'<div class="job-meta">{html.escape(meta)}</div>'
        f'<div class="job-desc">{html.escape(job["snippet"])}</div>'
        "</div>"
    )



st.set_page_config(page_title="Joblinks", page_icon="🔗", layout="centered")

st.markdown(
    """
<style>
header[data-testid="stHeader"] { display: none; }
[data-testid="stMainBlockContainer"], .block-container { padding-top: 1.5rem; max-width: 760px; }

.topbar { display: flex; justify-content: space-between; align-items: center;
          background: #fff; border: 1px solid #E5E7EB; border-radius: 8px;
          padding: 18px 24px; margin-bottom: 40px; }
.brand { font-size: 18px; font-weight: 700; color: #1A1F2B; }
.tagline { font-size: 13px; color: #6B7280; }

.page-title { font-size: 30px; font-weight: 700; color: #1A1F2B; margin-bottom: 6px; }
.subtitle { color: #6B7280; margin-bottom: 20px; }

.results-header { display: flex; justify-content: space-between; align-items: baseline; margin: 12px 0 10px 0; }
.results-title { font-size: 18px; font-weight: 700; color: #1A1F2B; }
.results-count { font-size: 13px; color: #6B7280; }

.job-list { background: #fff; border: 1px solid #E5E7EB; border-radius: 8px; }
.job { padding: 18px 20px; border-bottom: 1px solid #E5E7EB; }
.job:last-child { border-bottom: none; }
.job-top { display: flex; justify-content: space-between; align-items: baseline; gap: 16px; }
.job-title { font-size: 15px; font-weight: 600; color: #1A1F2B; }
.job-link { font-size: 14px; color: #2F55D4 !important; text-decoration: none !important; white-space: nowrap; }
.job-link:hover { text-decoration: underline !important; }
.job-meta { font-size: 13px; color: #6B7280; margin-top: 4px; }
.job-desc { font-size: 13px; color: #4B5563; margin-top: 6px; }
.empty { padding: 24px 20px; color: #6B7280; font-size: 14px; }
</style>
""",
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="topbar"><span class="brand">Joblinks</span>'
    '<span class="tagline">A simpler way to find your next role</span></div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="page-title">Find your next job</div>'
    '<div class="subtitle">Tell us what you\'re looking for. Get links to relevant job postings.</div>',
    unsafe_allow_html=True,
)

with st.spinner("Running jobs..."):
    jobs, locations, types, vectorizer, job_matrix = load_jobs()

with st.form("search_form", border=False):
    col_input, col_button = st.columns([4, 1], vertical_alignment="bottom")
    query = col_input.text_input("Your search", placeholder="python, sql, machine learning")
    submitted = col_button.form_submit_button("Search jobs", type="primary", width="stretch")
    st.caption("Enter skills separated by commas.")

if submitted:
    st.session_state.query = query


loc_col, type_col, _ = st.columns([1, 1, 1])
location = loc_col.selectbox("Location", ["All locations"] + locations)
type = type_col.selectbox("Job Type", ["All"] + types)


current_query = st.session_state.get("query", "").strip()
if current_query:
    sel_loc = None if location == "All locations" else {location}
    sel_type = None if type == "All" else {type}
    results = find_jobs(current_query, jobs, vectorizer, job_matrix, sel_loc, sel_type)

    count = len(results)
    count_label = f"{count} result" + ("" if count == 1 else "s")
    header = (
        '<div class="results-header"><span class="results-title">Job postings</span>'
        f'<span class="results-count">{count_label}</span></div>'
    )
    if results:
        body = '<div class="job-list">' + "".join(job_card(job) for _, job in results) + "</div>"
    else:
        body = '<div class="job-list empty">No matching jobs. Try different skills or another location.</div>'

    st.markdown(header + body, unsafe_allow_html=True)
