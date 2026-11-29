#basic BM25

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
# from sklearn.feature_extraction.text import TfidfVectorizer
# from sklearn.metrics.pairwise import cosine_similarity

# term-freq saturation
K1 = 1.5
# doc length normalization
B = 0.75

def build_index(jobs):
    # vectorizer = TfidfVectorizer()
    # job_vectors = vectorizer.fit_transform(jobs)
    # query_vector = vectorizer.transform([query])

    # start from raw term counts (allow for bigrams)
    vectorizer = CountVectorizer(ngram_range=(1,2))
    tf = vectorizer.fit_transform(jobs).tocsr().astype(float)

    # number of jobs (rows)
    n_docs = tf.shape[0]
    # total doc length
    doc_len = np.asarray(tf.sum(axis=1)).ravel()
    # average doc length
    avgdl = doc_len.mean()
    # doc frequency
    df = np.asarray((tf > 0).sum(axis=0)).ravel()

    # IDF bm25 version
    # result - one IDF per vocab term
    idf = np.log((n_docs - df + 0.5) / (df + 0.5) + 1)

    rows = np.repeat(np.arange(n_docs), np.diff(tf.indptr))
    cols = tf.indices
    counts = tf.data
    norm = K1 * (1 - B + B * doc_len[rows] / avgdl)
    # formula, tf no longer count matrix -> each entry w full bm25 weight
    tf.data = idf[cols] * (counts * (K1 + 1)) / (counts + norm)

    return vectorizer, tf


def make_query_vector(vectorizer, query):
    # query vector - binary rep
    query_vector = vectorizer.transform([query])
    query_vector.data = np.ones_like(query_vector.data)
    return query_vector


def transform_vector(jobs, query):
    vectorizer, tf = build_index(jobs)
    return tf, make_query_vector(vectorizer, query)

# def getSimilarityScore(query_vector, job_vector):
#     similarities = cosine_similarity(query_vector, job_vector)[0]
#     return similarities

# def main():
#     jobs = [
#         "Software Engineer Python Java AWS backend development",
#         "Data Scientist Python machine learning SQL statistics",
#         "Frontend Engineer JavaScript React HTML CSS",
#         "Backend Software Engineer Python Django REST APIs",
#     ]

#     query = "Python software engineer backend"
#     job_vectors, query_vector = transform_vector(jobs, query)
#     similarities = getSimilarityScore(query_vector, job_vectors)
#     ranked_jobs = sorted(
#         enumerate(similarities),
#         key=lambda x: x[1],
#         reverse=True
#     )
#     for index, score in ranked_jobs:
#         print(f"Score: {score:.4f}")
#         print(f"Job: {jobs[index]}")
#         print()

# if __name__ == "__main__":
#     main()