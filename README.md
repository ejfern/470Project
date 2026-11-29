This is the Requirement-Based Job Search Engine project

streamlit_app.py

deployed using streamlit: https://requirementjobsearch.streamlit.app/

uses functions from knn/build_vectors.py, bm25.py, and dot_product.py

info retreival and ranking function that takes a list of job dictionaries, takes each job description and transforms it into a plain text string to be weighted using BM25. the then weighted job vector is compared against user query vector to find a similarity score using a dot product function. the score is used to rank job based on relevance to user's skills. filters also applied to job outputs to narrow down location and job type (remote, onsite).

to refresh all active jobs and rebuild the search index:
python refresh_jobs.py
python build_search_index.py