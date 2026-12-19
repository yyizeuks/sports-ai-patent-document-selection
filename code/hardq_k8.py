# -*- coding: utf-8 -*-
"""hardq_k8.py — fourth aggregation convention 'hard-q' (argmax q counts) for the base corpus and S2 (NMF, K = 8, seeds 0-4):
per-topic counts/shares, 2018->2025 CAGR, T0 share change, top-3 size/growth shortlists per seed (labels aligned to seed 0 by
maximum mass-assignment overlap), capacity agreement across the four conventions (seed 0)."""
import sys as _sys, os as _os; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import WORK, RESULTS, S0_PKL, PRELIM_DIR, CODE_DIR
import json, pickle, re, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import NMF
from gensim.corpora import Dictionary
from gensim.models import Phrases
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from scipy.optimize import linear_sum_assignment
V=WORK; K=8; SEEDS=range(5)
def cagr(a,b,y=7): return ((b/a)**(1/y)-1)*100 if a>0 else float('nan')
def conv(W,H):
    sk=H.sum(axis=1); Q=W*sk; Q=Q/(Q.sum(axis=1,keepdims=True)+1e-12); Wn=W/(W.sum(axis=1,keepdims=True)+1e-12); return Q,Wn
def align(aQ0,aQs):
    C=np.zeros((K,K),int)
    for a,b in zip(aQ0,aQs): C[a,b]+=1
    r,c=linear_sum_assignment(-C); return {int(cc):int(rr) for rr,cc in zip(r,c)}
def top_n(v,n):
    order=np.argsort(-v); thr=v[order[n-1]]; return sorted(int(i) for i in range(K) if v[i]>=thr)
def conventions(W,H,yrs,mp):
    Q,Wn=conv(W,H); aW=W.argmax(axis=1); aQ=Q.argmax(axis=1)
    A={'hard':np.eye(K)[aW],'hardq':np.eye(K)[aQ],'norm':Wn,'mass':Q}
    m18=yrs==2018; m25=yrs==2025; out={}
    for name,M in A.items():
        size=M.sum(axis=0); gr=np.array([cagr(M[m18,k].sum(),M[m25,k].sum()) for k in range(K)])
        size0=np.zeros(K); gr0=np.zeros(K)
        for k in range(K): size0[mp[k]]=size[k]; gr0[mp[k]]=gr[k]
        out[name]={'size_vals':size0.round(5).tolist(),'growth_vals':gr0.round(5).tolist(),
                   'size_top3':top_n(size0,3),'growth_top3':top_n(gr0,3),
                   'size_by_capacity':{c:top_n(size0,c) for c in range(1,8)},'growth_by_capacity':{c:top_n(gr0,c) for c in range(1,8)},
                   'n2018':float(M[m18].sum()),'n2025':float(M[m25].sum())}
    return out,aW,aQ,Q
RES={}
# ---------------- base corpus ----------------
inp=pickle.load(open(f'{V}/inputs.pkl','rb')); df=inp['df']; X=sp.load_npz(f'{V}/X_tfidf.npz').tocsr(); yrs=df['year'].astype(int).values
fits=[]
for s in SEEDS:
    m=NMF(n_components=K,random_state=s,init='nndsvda',max_iter=400,tol=1e-4); W=m.fit_transform(X); H=m.components_; fits.append((W,H))
Q0,_=conv(*fits[0]); aQ0=Q0.argmax(axis=1); base={}
for s,(W,H) in enumerate(fits):
    Q,_=conv(W,H); mp=align(aQ0,Q.argmax(axis=1)) if s>0 else {k:k for k in range(K)}
    base[s],aW,aQ,Q=conventions(W,H,yrs,mp)
    # per-seed T0 (aligned to seed-0 index 0) share change under hard-q
    inv={v:k for k,v in mp.items()}; k0=inv[0]
    idx18=yrs==2018; idx25=yrs==2025
    sh18=(aQ[idx18]==k0).mean()*100; sh25=(aQ[idx25]==k0).mean()*100
    RES.setdefault('base_T0_share_hardq_by_seed',[]).append({'seed':s,'share2018_pct':round(float(sh18),4),'share2025_pct':round(float(sh25),4),'annualized_pct':round(float(cagr(sh18,sh25)),2)})
    if s==0:
        N=len(yrs)
        RES['base_seed0_hardq']={'counts':[int((aQ==k).sum()) for k in range(K)],'shares_pct':[round(float((aQ==k).mean()*100),2) for k in range(K)],
                                'disagree_W_vs_q':int((aW!=aQ).sum()),'disagree_pct':round(float((aW!=aQ).mean()*100),2)}
        # T0 share change (hard-q)
        idx18=yrs==2018; idx25=yrs==2025
        sh18=(aQ[idx18]==0).mean()*100; sh25=(aQ[idx25]==0).mean()*100
        RES['base_seed0_T0_share_hardq']={'share2018_pct':round(float(sh18),4),'share2025_pct':round(float(sh25),4),'annualized_pct':round(float(cagr(sh18,sh25)),2)}
RES['base']={str(s):base[s] for s in base}
# preservation across seeds (top-3 sets) under each convention
pres={}
for name in ['hard','hardq','norm','mass']:
    pres[name]={'size_preserved_seeds':sum(1 for s in base if base[s][name]['size_top3']==base[0][name]['size_top3']),
                'growth_preserved_seeds':sum(1 for s in base if base[s][name]['growth_top3']==base[0][name]['growth_top3'])}
RES['base_preservation']=pres
# capacity agreement across the four conventions (seed 0)
b0=base[0]
RES['base_capacity_agree']={'size':[c for c in range(1,8) if len({tuple(b0[n]['size_by_capacity'][c]) for n in ['hard','hardq','norm','mass']})==1],
                            'growth':[c for c in range(1,8) if len({tuple(b0[n]['growth_by_capacity'][c]) for n in ['hard','hardq','norm','mass']})==1]}
RES['base_capacity_agree_three']={'size':[c for c in range(1,8) if len({tuple(b0[n]['size_by_capacity'][c]) for n in ['hard','norm','mass']})==1],
                            'growth':[c for c in range(1,8) if len({tuple(b0[n]['growth_by_capacity'][c]) for n in ['hard','norm','mass']})==1]}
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
yrs2=sub['year'].astype(int).values
fits2=[]
for s in SEEDS:
    m=NMF(n_components=K,random_state=s,init='nndsvda',max_iter=400,tol=1e-4); W=m.fit_transform(X2); H=m.components_; fits2.append((W,H))
Q0,_=conv(*fits2[0]); aQ0=Q0.argmax(axis=1); s2={}
for s,(W,H) in enumerate(fits2):
    Qs,_=conv(W,H); mp=align(aQ0,Qs.argmax(axis=1)) if s>0 else {k:k for k in range(K)}
    s2[s],aW,aQ,Q=conventions(W,H,yrs2,mp)
    if s==0:
        RES['S2_seed0_hardq']={'counts':[int((aQ==k).sum()) for k in range(K)],'shares_pct':[round(float((aQ==k).mean()*100),2) for k in range(K)],
                              'hard_counts':[int((aW==k).sum()) for k in range(K)],'disagree_W_vs_q':int((aW!=aQ).sum()),'disagree_pct':round(float((aW!=aQ).mean()*100),2)}
RES['S2']={str(s):s2[s] for s in s2}
chg={}
for name in ['hard','hardq','norm','mass']:
    chg[name]={'size_top3_by_seed':[s2[s][name]['size_top3'] for s in s2],'growth_top3_by_seed':[s2[s][name]['growth_top3'] for s in s2]}
RES['S2_sets_by_seed']=chg
# S2 seed-0 comparisons between conventions
s0=s2[0]
RES['S2_seed0_sets']={n:{'size':s0[n]['size_top3'],'growth':s0[n]['growth_top3']} for n in ['hard','hardq','norm','mass']}
# review-set sizes hard-q (argmax q) seed 0 at capacity 3 (size rule) — union of records assigned (by argmax q) to the hard-q size top-3
W,H=fits2[0]; Q,_=conv(W,H); aW=W.argmax(axis=1); aQ=Q.argmax(axis=1)
setW=set(np.where(np.isin(aW,s0['hard']['size_top3']))[0]); setQ=set(np.where(np.isin(aQ,s0['mass']['size_top3']))[0]); setQQ=set(np.where(np.isin(aQ,s0['hardq']['size_top3']))[0])
RES['S2_seed0_review_sets']={'hardW_top3_set':len(setW),'mass_top3_set_argmaxq':len(setQ),'hardq_top3_set_argmaxq':len(setQQ),'hardq_vs_mass_topics_equal':s0['hardq']['size_top3']==s0['mass']['size_top3']}
json.dump(RES,open(f'{V}/hardq_k8.json','w'),indent=1)
print(json.dumps({k:RES[k] for k in ['base_seed0_hardq','base_seed0_T0_share_hardq','base_preservation','base_capacity_agree','base_capacity_agree_three','S2_seed0_hardq','S2_seed0_sets','S2_sets_by_seed','S2_seed0_review_sets']},indent=1))
print('base seed0 hardq growth:',RES['base']['0']['hardq']['growth_vals'])
print('base seed0 hard growth:',RES['base']['0']['hard']['growth_vals'])
print('S2 seed0 hardq growth:',RES['S2']['0']['hardq']['growth_vals'],'n2018/n2025',RES['S2']['0']['hardq']['n2018'],RES['S2']['0']['hardq']['n2025'])
print('S2 seed0 hard growth:',RES['S2']['0']['hard']['growth_vals'])
print('S2 seed0 mass growth:',RES['S2']['0']['mass']['growth_vals'])
