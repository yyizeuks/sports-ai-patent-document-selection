# -*- coding: utf-8 -*-
"""restrict_refit_seeds.py — restriction-vs-refit ARI for seeds 0-4 (S2, S3): base-corpus NMF seed s (argmax W)
restricted to the subset documents vs. NMF refitted on the subset with seed s (argmax W). Extends recompute_subsets.py (seed 0)."""
import sys as _sys, os as _os; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import WORK, RESULTS, S0_PKL, PRELIM_DIR, CODE_DIR
import json, pickle, re, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import NMF
from sklearn.metrics import adjusted_rand_score as ARI
from gensim.corpora import Dictionary
from gensim.models import Phrases
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
V=WORK; K=8; SEEDS=[0,1,2,3,4]
S0=pd.read_pickle(S0_PKL)
base=pickle.load(open(f'{V}/base_k8_fits.pkl','rb')); bdf=pickle.load(open(f'{V}/inputs.pkl','rb'))['df']
base_assign={s:dict(zip(bdf['patent_number'].astype(str),base[s]['aW'])) for s in SEEDS}
STOP=set(stopwords.words('english'))
PATENT_STOP={'invention','method','methods','system','systems','device','devices','apparatus','comprising','comprises','comprise','according','embodiment','embodiments','present','plurality','configured','wherein','means','unit','units','include','includes','including','included','based','provide','provided','providing','first','second','third','said','thereof','use','used','using','one','two','data','information','module','may','also','via','further','respectively','step','steps','process','associated','predetermined','corresponding','relates','field','technical','disclosed','disclosure','herein','can','value','values','signal','signals','obtain','obtained','generate','generated','generating','result','results','set','number','high','low','time','part','portion','area','within','user','users'}
lem=WordNetLemmatizer(); tok_re=re.compile(r'[a-z]+')
def tokenize(t):
    xs=[w for w in tok_re.findall(t.lower()) if len(w)>2 and w not in STOP and w not in PATENT_STOP]
    xs=[lem.lemmatize(w) for w in xs]; return [w for w in xs if w not in STOP and w not in PATENT_STOP]
out={}
for name,flag,expect in [('S2','in_S2_DUAL_TEXT',2439),('S3','in_S3_TITLE',1577)]:
    sub=S0[(S0[flag]==True)&(S0['in_S1_PERIOD']==True)].sort_values('analysis_order').copy()
    sub['doc']=(sub['patent_title'].fillna('').astype(str)+'. '+sub['patent_content'].fillna('').astype(str)).str.strip()
    toks=[tokenize(d) for d in sub['doc']]; bg=Phrases(toks,min_count=20,threshold=15); toks=[bg[t] for t in toks]
    dic=Dictionary(toks); dic.filter_extremes(no_below=5,no_above=0.5)
    corpus=[dic.doc2bow(t) for t in toks]; keep=[i for i,c in enumerate(corpus) if len(c)>=3]
    toks=[toks[i] for i in keep]; sub=sub.iloc[keep].reset_index(drop=True)
    vocab=[dic[i] for i in range(len(dic))]
    X=TfidfVectorizer(vocabulary=vocab,tokenizer=str.split,preprocessor=lambda x:x,token_pattern=None).fit_transform([' '.join(t) for t in toks])
    pn=sub['patent_number'].astype(str).tolist()
    res={}
    refits={}
    for s in SEEDS:
        m=NMF(n_components=K,random_state=s,init='nndsvda',max_iter=400,tol=1e-4); W=m.fit_transform(X)
        aW=W.argmax(axis=1); refits[s]=aW
        common=[i for i,p in enumerate(pn) if p in base_assign[s]]
        res[s]=round(float(ARI([base_assign[s][pn[i]] for i in common],[int(aW[i]) for i in common])),4)
    # cross: base seed 0 restricted vs each subset refit seed (same-seed pairing is the primary; also report all-pairs range)
    allpairs=[]
    for sb in SEEDS:
        for sr in SEEDS:
            common=[i for i,p in enumerate(pn) if p in base_assign[sb]]
            allpairs.append(round(float(ARI([base_assign[sb][pn[i]] for i in common],[int(refits[sr][i]) for i in common])),4))
    refit_pairs_full=[float(ARI(refits[a],refits[b])) for a in SEEDS for b in SEEDS if a<b]   # full precision; rounded only once below
    refit_pairs=[round(x,4) for x in refit_pairs_full]
    out[name]=dict(docs=int(len(sub)),vocab=int(len(dic)),vocab_match=len(dic)==expect,
                   restrict_refit_ari_same_seed={str(s):res[s] for s in SEEDS},
                   same_seed_min=min(res.values()),same_seed_max=max(res.values()),same_seed_mean=round(float(np.mean(list(res.values()))),4),
                   all_pairs_min=min(allpairs),all_pairs_max=max(allpairs),
                   subset_refit_seed_pair_ari_mean=round(float(np.mean(refit_pairs_full)),4),subset_refit_seed_pair_ari_mean_full=float(np.mean(refit_pairs_full)),subset_refit_seed_pair_ari_min=min(refit_pairs),subset_refit_seed_pair_ari_max=max(refit_pairs))
    print(name,out[name])
json.dump(out,open(f'{V}/restrict_refit_seeds.json','w'),indent=1)
