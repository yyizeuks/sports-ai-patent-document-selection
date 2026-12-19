# -*- coding: utf-8 -*-
"""Five corpus-trained configurations on the 11,407-document base corpus at K = 8, seeds 0-4
(LDA, NMF, KMeans-TFIDF, Doc2Vec-KMeans, BERTopic-Doc2Vec) with the manuscript's recorded settings.
Outputs: work/base5_k8.json (Cv, NPMI mean/SD; seed-pair ARI; cross-configuration ARI; integrity checks)"""
import sys as _sys, os as _os; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import WORK, RESULTS, S0_PKL, PRELIM_DIR, CODE_DIR
import pickle, json, time, sys, os, itertools, re, numpy as np, scipy.sparse as sp
from sklearn.metrics import adjusted_rand_score as ari
V=WORK; K=8; SEEDS=range(5)
inp=pickle.load(open(f'{V}/inputs.pkl','rb')); tokens,corpus,dic,df=inp['tokens'],inp['corpus'],inp['dic'],inp['df']
VOCAB=[dic[i] for i in range(len(dic))]; joined=[' '.join(t) for t in tokens]; N=len(tokens)
X=sp.load_npz(f'{V}/X_tfidf.npz').tocsr()
from sklearn.feature_extraction.text import TfidfVectorizer
feat=np.array(TfidfVectorizer(vocabulary=VOCAB,tokenizer=str.split,preprocessor=lambda x:x,token_pattern=None).fit(joined).get_feature_names_out())
store_path=f'{V}/base5_k8_fits.pkl'
S=pickle.load(open(store_path,'rb')) if os.path.exists(store_path) else {}
def save(): pickle.dump(S,open(store_path,'wb'))
stage=sys.argv[1]
def log(*a): print(*a,flush=True)
if stage=='lda':
    from gensim.models import LdaModel
    S.setdefault('LDA',{'topics':{},'assign':{},'sec':{}})
    for s in SEEDS:
        if s in S['LDA']['assign']: continue
        t0=time.time(); lda=LdaModel(corpus=corpus,id2word=dic,num_topics=K,random_state=s,passes=8,iterations=300,alpha='auto',eta='auto',eval_every=None)
        S['LDA']['topics'][s]=[[w for w,_ in lda.show_topic(i,topn=10)] for i in range(K)]
        S['LDA']['assign'][s]=np.array([max(lda.get_document_topics(c,minimum_probability=0),key=lambda x:x[1])[0] for c in corpus])
        S['LDA']['sec'][s]=time.time()-t0; save(); log('LDA seed',s,'%.0fs'%S['LDA']['sec'][s])
if stage=='classic':
    from sklearn.decomposition import NMF
    from sklearn.cluster import KMeans
    S.setdefault('NMF',{'topics':{},'assign':{},'sec':{}}); S.setdefault('KMeans-TFIDF',{'topics':{},'assign':{},'sec':{}})
    for s in SEEDS:
        t0=time.time(); m=NMF(n_components=K,random_state=s,init='nndsvda',max_iter=400,tol=1e-4); W=m.fit_transform(X); H=m.components_
        S['NMF']['topics'][s]=[list(feat[np.argsort(-H[i])[:10]]) for i in range(K)]; S['NMF']['assign'][s]=W.argmax(axis=1); S['NMF']['sec'][s]=time.time()-t0
        t0=time.time(); km=KMeans(n_clusters=K,random_state=s,n_init=10).fit(X)
        order=np.argsort(-km.cluster_centers_,axis=1); S['KMeans-TFIDF']['topics'][s]=[list(feat[order[i][:10]]) for i in range(K)]; S['KMeans-TFIDF']['assign'][s]=km.labels_; S['KMeans-TFIDF']['sec'][s]=time.time()-t0
        save(); log('classic seed',s)
if stage.startswith('d2v'):
    from gensim.models.doc2vec import Doc2Vec, TaggedDocument
    from sklearn.cluster import KMeans
    S.setdefault('Doc2Vec-KMeans',{'topics':{},'assign':{},'sec':{},'emb':{}})
    tagged=[TaggedDocument(t,[i]) for i,t in enumerate(tokens)]
    seeds=[int(x) for x in stage.split(':')[1].split(',')] if ':' in stage else list(SEEDS)
    for s in seeds:
        if s in S['Doc2Vec-KMeans']['assign']: continue
        t0=time.time(); dv=Doc2Vec(tagged,vector_size=100,window=5,min_count=5,workers=1,epochs=40,seed=s,dm=1)
        Vm=np.vstack([dv.dv[i] for i in range(N)]).astype('float32'); lab=KMeans(n_clusters=K,random_state=s,n_init=10).fit_predict(Vm)
        tp=[]
        for c in range(K):
            idx=np.where(lab==c)[0]; cen=np.asarray(X[idx].mean(axis=0)).ravel() if len(idx) else np.zeros(X.shape[1]); tp.append(list(feat[np.argsort(-cen)[:10]]))
        S['Doc2Vec-KMeans']['topics'][s]=tp; S['Doc2Vec-KMeans']['assign'][s]=lab; S['Doc2Vec-KMeans']['emb'][s]=Vm; S['Doc2Vec-KMeans']['sec'][s]=time.time()-t0
        save(); log('Doc2Vec seed',s,'%.0fs'%S['Doc2Vec-KMeans']['sec'][s])
if stage=='bd2v':
    from bertopic import BERTopic
    BERTopic._save_representative_docs=lambda self,documents: None
    from umap import UMAP
    from sklearn.cluster import KMeans
    from sklearn.feature_extraction.text import CountVectorizer
    S.setdefault('BERTopic-Doc2Vec',{'topics':{},'assign':{},'sec':{}})
    vec=CountVectorizer(vocabulary=VOCAB,tokenizer=str.split,preprocessor=lambda x:x,token_pattern=None)
    for s in SEEDS:
        if s in S['BERTopic-Doc2Vec']['assign']: continue
        E=S['Doc2Vec-KMeans']['emb'][s]; E=E/(np.linalg.norm(E,axis=1,keepdims=True)+1e-9)
        t0=time.time(); um=UMAP(n_neighbors=15,n_components=5,min_dist=0.0,metric='cosine',random_state=s,init='random')
        tm=BERTopic(language='multilingual',umap_model=um,hdbscan_model=KMeans(n_clusters=K,random_state=s,n_init=10),vectorizer_model=vec,calculate_probabilities=False,verbose=False)
        tps,_=tm.fit_transform(joined,embeddings=E); info=tm.get_topics()
        S['BERTopic-Doc2Vec']['topics'][s]=[[w for w,_ in info[t][:10]] for t in sorted(k for k in info if k!=-1)][:K]; S['BERTopic-Doc2Vec']['assign'][s]=np.array(tps); S['BERTopic-Doc2Vec']['sec'][s]=time.time()-t0
        save(); log('BERTopic-Doc2Vec seed',s,'%.0fs'%S['BERTopic-Doc2Vec']['sec'][s], 'n topics',len(info))
if stage=='stats':
    from gensim.models.coherencemodel import CoherenceModel
    OUT={'settings':'K = 8, seeds 0-4, base corpus 11,407 docs; Cv window 110, NPMI window 10, top-10 words; ARI = mean of 10 seed pairs'}
    names=['LDA','NMF','KMeans-TFIDF','Doc2Vec-KMeans','BERTopic-Doc2Vec']
    for n in names:
        TL=[S[n]['topics'][s] for s in SEEDS]; flat=[t for tl in TL for t in tl]
        cv=CoherenceModel(topics=flat,texts=tokens,dictionary=dic,coherence='c_v',topn=10).get_coherence_per_topic()
        npmi=CoherenceModel(topics=flat,texts=tokens,dictionary=dic,coherence='c_npmi',topn=10).get_coherence_per_topic()
        cvs=[float(np.mean(cv[i*K:(i+1)*K])) for i in range(5)]; nps=[float(np.mean(npmi[i*K:(i+1)*K])) for i in range(5)]
        pw=[ari(S[n]['assign'][i],S[n]['assign'][j]) for i,j in itertools.combinations(range(5),2)]
        chk=dict(row_order=all(len(S[n]['assign'][s])==N for s in SEEDS),requested_topics=all(len(S[n]['topics'][s])==K for s in SEEDS),
                 in_vocab=all(w in dic.token2id for s in SEEDS for t in S[n]['topics'][s] for w in t),finite=True)
        OUT[n]={'cv_mean':round(float(np.mean(cvs)),4),'cv_sd':round(float(np.std(cvs,ddof=1)),4),'npmi_mean':round(float(np.mean(nps)),4),'npmi_sd':round(float(np.std(nps,ddof=1)),4),
                'ari_mean':round(float(np.mean(pw)),4),'ari_sd':round(float(np.std(pw,ddof=1)),4),'cv_per_seed':[round(x,4) for x in cvs],'npmi_per_seed':[round(x,4) for x in nps],
                'sec_mean':round(float(np.mean([S[n]['sec'][s] for s in SEEDS])),1),'checks':chk,'topics_seed0':S[n]['topics'][0]}
        log(n,OUT[n]['cv_mean'],OUT[n]['npmi_mean'],OUT[n]['ari_mean'],chk)
    cross={f'{a}~{b}':round(float(ari(S[a]['assign'][0],S[b]['assign'][0])),4) for a,b in itertools.combinations(names,2)}
    OUT['cross_config_ari_seed0']=cross; OUT['cross_mean']=round(float(np.mean(list(cross.values()))),4)
    json.dump(OUT,open(f'{V}/base5_k8.json','w'),indent=1); log('cross',cross,'mean',OUT['cross_mean'])
log('done',stage)
