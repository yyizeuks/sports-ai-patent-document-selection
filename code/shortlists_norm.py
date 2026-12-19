# -*- coding: utf-8 -*-
"""Normalized-W shortlists (size & growth top-3) for base corpus and S2, all three conventions, seeds 0-4
(cross-seed labels aligned to seed 0 by maximum mass-assignment overlap); S2 seed-0 top-ten keywords; sweep integrity checks."""
import sys as _sys, os as _os; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import WORK, RESULTS, S0_PKL, PRELIM_DIR, CODE_DIR
import json, pickle, re, warnings, itertools; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import NMF
from gensim.corpora import Dictionary
from gensim.models import Phrases
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from scipy.optimize import linear_sum_assignment
V=WORK; K=8
def cagr(a,b,y=7): return ((b/a)**(1/y)-1)*100 if a>0 else float('nan')
def conv(W,H):
    sk=H.sum(axis=1); Q=W*sk; Q=Q/(Q.sum(axis=1,keepdims=True)+1e-12); Wn=W/(W.sum(axis=1,keepdims=True)+1e-12)
    return Q,Wn
def align(aQ0,aQs):
    """map seed-s topic ids -> seed-0 ids by maximum overlap of mass assignments (Hungarian on overlap counts)"""
    C=np.zeros((K,K),int)
    for a,b in zip(aQ0,aQs): C[a,b]+=1
    r,c=linear_sum_assignment(-C); m={int(cc):int(rr) for rr,cc in zip(r,c)}; return m
def shortlists(W,H,yrs,mp):
    Q,Wn=conv(W,H); aW=W.argmax(axis=1); hard=np.eye(K)[aW]
    m18=yrs==2018; m25=yrs==2025; out={}
    for name,A in (('hard',hard),('norm',Wn),('mass',Q)):
        size=A.sum(axis=0); gr=np.array([cagr(A[m18,k].sum(),A[m25,k].sum()) for k in range(K)])
        # relabel to seed-0 ids
        size0=np.zeros(K); gr0=np.zeros(K)
        for k in range(K): size0[mp[k]]=size[k]; gr0[mp[k]]=gr[k]
        def top3(v):
            order=np.argsort(-v); thr=v[order[2]]; return sorted(int(i) for i in range(K) if v[i]>=thr)   # ties at cutoff included
        out[name]={'size':top3(size0),'growth':top3(gr0),'size_vals':size0.round(3).tolist(),'growth_vals':gr0.round(3).tolist()}
    return out,Q.argmax(axis=1)
RES={}
# ---------------- base corpus ----------------
inp=pickle.load(open(f'{V}/inputs.pkl','rb')); df=inp['df']; X=sp.load_npz(f'{V}/X_tfidf.npz').tocsr(); yrs=df['year'].astype(int).values; dic=inp['dic']
fits=[]
for s in range(5):
    m=NMF(n_components=K,random_state=s,init='nndsvda',max_iter=400,tol=1e-4); W=m.fit_transform(X); H=m.components_; fits.append((W,H))
Q0,_=conv(*fits[0]); aQ0=Q0.argmax(axis=1); base={}
for s,(W,H) in enumerate(fits):
    Q,_=conv(W,H); mp=align(aQ0,Q.argmax(axis=1)) if s>0 else {k:k for k in range(K)}
    base[s],_=shortlists(W,H,yrs,mp)
RES['base']=base
# ---------------- S2 ----------------
S0=pd.read_pickle(S0_PKL)
STOP=set(stopwords.words('english'))
PATENT_STOP={'invention','method','methods','system','systems','device','devices','apparatus','comprising','comprises','comprise','according','embodiment','embodiments','present','plurality','configured','wherein','means','unit','units','include','includes','including','included','based','provide','provided','providing','first','second','third','said','thereof','use','used','using','one','two','data','information','module','may','also','via','further','respectively','step','steps','process','associated','predetermined','corresponding','relates','field','technical','disclosed','disclosure','herein','can','value','values','signal','signals','obtain','obtained','generate','generated','generating','result','results','set','number','high','low','time','part','portion','area','within','user','users'}
lem=WordNetLemmatizer(); tok_re=re.compile(r'[a-z]+')
def tokenize(t):
    xs=[w for w in tok_re.findall(t.lower()) if len(w)>2 and w not in STOP and w not in PATENT_STOP]
    xs=[lem.lemmatize(w) for w in xs]; return [w for w in xs if w not in STOP and w not in PATENT_STOP]
sub=S0[(S0['in_S2_DUAL_TEXT']==True)&(S0['in_S1_PERIOD']==True)].sort_values('analysis_order').copy()
sub['doc']=(sub['patent_title'].fillna('').astype(str)+'. '+sub['patent_content'].fillna('').astype(str)).str.strip()
toks=[tokenize(d) for d in sub['doc']]; bg=Phrases(toks,min_count=20,threshold=15); toks=[bg[t] for t in toks]
d2=Dictionary(toks); d2.filter_extremes(no_below=5,no_above=0.5)
corpus=[d2.doc2bow(t) for t in toks]; keep=[i for i,c in enumerate(corpus) if len(c)>=3]
toks=[toks[i] for i in keep]; sub=sub.iloc[keep].reset_index(drop=True); assert len(sub)==1602 and len(d2)==2439
vocab=[d2[i] for i in range(len(d2))]
X2=TfidfVectorizer(vocabulary=vocab,tokenizer=str.split,preprocessor=lambda x:x,token_pattern=None).fit_transform([' '.join(t) for t in toks])
feat=np.array(vocab); yrs2=sub['year'].astype(int).values
fits2=[]
for s in range(5):
    m=NMF(n_components=K,random_state=s,init='nndsvda',max_iter=400,tol=1e-4); W=m.fit_transform(X2); H=m.components_; fits2.append((W,H))
W,H=fits2[0]; Q,Wn=conv(W,H); aW=W.argmax(axis=1)
RES['S2_seed0_topics']=[{'id':f'T{k}','kw10':list(feat[np.argsort(-H[k])[:10]]),'hard_count':int((aW==k).sum()),'hard_pct':round(float((aW==k).mean()*100),2),
                         'norm_pct':round(float(Wn[:,k].sum()/len(sub)*100),2),'mass_pct':round(float(Q[:,k].sum()/len(sub)*100),2)} for k in range(K)]
aQ0=Q.argmax(axis=1); s2={}
for s,(W,H) in enumerate(fits2):
    Qs,_=conv(W,H); mp=align(aQ0,Qs.argmax(axis=1)) if s>0 else {k:k for k in range(K)}
    s2[s],_=shortlists(W,H,yrs2,mp)
RES['S2']=s2
RES['S2_n2018']=int((yrs2==2018).sum()); RES['S2_n2025']=int((yrs2==2025).sum())
# ---------------- sweep integrity checks (NMF, K=5..20, 5 seeds) ----------------
chk={'all_finite':True,'row_order':True,'requested_topics':True,'in_vocab':True,'n_fits':0}
for Kk in [5,6,7,8,9,10,12,14,16,20]:
    for s in range(5):
        m=NMF(n_components=Kk,random_state=s,init='nndsvda',max_iter=400,tol=1e-4); Wk=m.fit_transform(X); Hk=m.components_
        chk['n_fits']+=1
        chk['all_finite']&=bool(np.isfinite(Wk).all() and np.isfinite(Hk).all()); chk['row_order']&=(Wk.shape[0]==11407); chk['requested_topics']&=(Hk.shape[0]==Kk)
        chk['in_vocab']&=all(dic[i] in dic.token2id for k in range(Kk) for i in np.argsort(-Hk[k])[:10])
RES['sweep_checks']=chk
json.dump(RES,open(f'{V}/shortlists_norm.json','w'),indent=1)
for coh in ('base','S2'):
    print('==',coh)
    for s in range(5):
        r=RES[coh][s]; print(' seed',s,{n:(r[n]['size'],r[n]['growth']) for n in ('hard','norm','mass')})
print('S2 topics:'); [print(' ',t['id'],t['hard_pct'],t['norm_pct'],t['mass_pct'],', '.join(t['kw10'])) for t in RES['S2_seed0_topics']]
print('S2 n2018/n2025',RES['S2_n2018'],RES['S2_n2025']); print('sweep checks',chk)
