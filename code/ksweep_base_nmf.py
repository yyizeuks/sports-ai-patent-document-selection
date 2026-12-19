# -*- coding: utf-8 -*-
"""Topic-count sweep of the base-corpus NMF configuration (Table III): K = 5..20, 5 seeds per K.
Outputs mean Cv, NPMI and seed-pair ARI (argmax W / argmax q) -> results/ksweep_base_nmf.json"""
import sys as _sys, os as _os; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import WORK, RESULTS, S0_PKL, PRELIM_DIR, CODE_DIR
import pickle, json, time, sys, itertools, numpy as np, scipy.sparse as sp
from sklearn.decomposition import NMF
from sklearn.metrics import adjusted_rand_score as ari
from gensim.models.coherencemodel import CoherenceModel
V=WORK
inp=pickle.load(open(f'{V}/inputs.pkl','rb')); tokens,corpus,dic=inp['tokens'],inp['corpus'],inp['dic']
X=sp.load_npz(f'{V}/X_tfidf.npz').tocsr()
KS=[5,6,7,8,9,10,12,14,16,20]
out_path=f'{V}/ksweep_base_nmf.json'
try: OUT=json.load(open(out_path))
except Exception: OUT={'NMF':{}, 'settings':{}}
OUT['settings']={'NMF':'init=nndsvda, max_iter=400, tol=1e-4, seeds 0-4, TF-IDF matrix (11407 x 7199)',
                 'coherence':'gensim CoherenceModel c_v (window 110) and c_npmi (window 10), top-10 words, full prepared texts and dictionary'}
def save(): json.dump(OUT,open(out_path,'w'),indent=1)
def coh(topic_lists):
    """topic_lists: list (per seed) of list of top-10 word lists -> per-seed mean Cv, NPMI (one batched call each)"""
    flat=[t for tl in topic_lists for t in tl]
    cv=CoherenceModel(topics=flat,texts=tokens,dictionary=dic,coherence='c_v',topn=10).get_coherence_per_topic()
    np_=CoherenceModel(topics=flat,texts=tokens,dictionary=dic,coherence='c_npmi',topn=10).get_coherence_per_topic()
    res=[]; i=0
    for tl in topic_lists:
        n=len(tl); res.append((float(np.mean(cv[i:i+n])), float(np.mean(np_[i:i+n])))); i+=n
    return res
stage='nmf'

if True:
    for K in KS:
        if str(K) in OUT['NMF']: continue
        t0=time.time(); aW=[]; aQ=[]; TL=[]
        for s in range(5):
            m=NMF(n_components=K,random_state=s,init='nndsvda',max_iter=400,tol=1e-4); W=m.fit_transform(X); H=m.components_
            sk=H.sum(axis=1); Q=W*sk; Q=Q/(Q.sum(axis=1,keepdims=True)+1e-12)
            aW.append(W.argmax(axis=1)); aQ.append(Q.argmax(axis=1))
            TL.append([[dic[i] for i in np.argsort(-H[k])[:10]] for k in range(K)])
        c=coh(TL)
        pw=[ari(aW[i],aW[j]) for i,j in itertools.combinations(range(5),2)]; pq=[ari(aQ[i],aQ[j]) for i,j in itertools.combinations(range(5),2)]
        OUT['NMF'][str(K)]={'K':K,'cv_mean':round(float(np.mean([x[0] for x in c])),4),'cv_sd':round(float(np.std([x[0] for x in c],ddof=1)),4),
                            'npmi_mean':round(float(np.mean([x[1] for x in c])),4),'npmi_sd':round(float(np.std([x[1] for x in c],ddof=1)),4),
                            'ari_W':round(float(np.mean(pw)),4),'ari_W_sd':round(float(np.std(pw,ddof=1)),4),'ari_q':round(float(np.mean(pq)),4),'ari_q_sd':round(float(np.std(pq,ddof=1)),4),
                            'topics_identical_across_seeds': all(TL[0]==TL[s] for s in range(1,5)),'sec':round(time.time()-t0,1)}
        save(); print('NMF K=%d'%K, OUT['NMF'][str(K)], flush=True)
print('done')
