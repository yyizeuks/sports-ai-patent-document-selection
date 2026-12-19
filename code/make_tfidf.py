# -*- coding: utf-8 -*-
"""make_tfidf.py - writes work/X_tfidf.npz, the base-corpus TF-IDF matrix (11,407 x 7,199) read by
ksweep_base_nmf.py, base5_k8.py, shortlists_norm.py, and hardq_k8.py.
Same construction as in recompute_base.py: scikit-learn TfidfVectorizer over the prepared tokens,
with the gensim dictionary of stage_v15_prep.py as the vocabulary."""
import sys, os, pickle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import WORK
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer

d = pickle.load(open(f'{WORK}/inputs.pkl', 'rb'))
tokens, dic = d['tokens'], d['dic']
joined = [' '.join(t) for t in tokens]
VOCAB = [dic[i] for i in range(len(dic))]
tfidf = TfidfVectorizer(vocabulary=VOCAB, tokenizer=str.split, preprocessor=lambda x: x, token_pattern=None)
X = tfidf.fit_transform(joined)
sp.save_npz(f'{WORK}/X_tfidf.npz', X)
print('X_tfidf', X.shape, '->', f'{WORK}/X_tfidf.npz')
