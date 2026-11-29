#basic BM25

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer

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