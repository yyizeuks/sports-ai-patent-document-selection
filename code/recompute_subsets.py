# -*- coding: utf-8 -*-
"""recompute_subsets.py - S2/S3 refits with cohort-specific preprocessing and restriction-versus-refit ARI against the
base-corpus (11,407) partition; S2 seed-0 NMF."""
import sys as _sys, os as _os; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import WORK, RESULTS, S0_PKL, PRELIM_DIR, CODE_DIR
import json, pickle, re, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import NMF
from sklearn.metrics import adjusted_rand_score as ARI
from gensim.corpora import Dictionary
from gensim.models import Phrases
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
V=WORK; K=8
S0=pd.read_pickle(S0_PKL)
base=pickle.load(open(f'{V}/base_k8_fits.pkl','rb')); bdf=pickle.load(open(f'{V}/inputs.pkl','rb'))['df']
base_assign=dict(zip(bdf['patent_number'].astype(str),base[0]['aW']))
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
    feat=np.array(vocab)
    m=NMF(n_components=K,random_state=0,init='nndsvda',max_iter=400,tol=1e-4); W=m.fit_transform(X); H=m.components_
    sk=H.sum(axis=1); Q=W*sk; Q=Q/(Q.sum(axis=1,keepdims=True)+1e-12)
    aW=W.argmax(axis=1); aQ=Q.argmax(axis=1)
    pn=sub['patent_number'].astype(str).tolist(); common=[i for i,p in enumerate(pn) if p in base_assign]
    ari=ARI([base_assign[pn[i]] for i in common],[int(aW[i]) for i in common])
    hard_pct={i:round(float((aW==i).mean()*100),2) for i in range(K)}; mass_pct={i:round(float(Q[:,i].sum()/len(sub)*100),2) for i in range(K)}
    out[name]=dict(docs=int(len(sub)),vocab=int(len(dic)),vocab_expected=expect,vocab_match=len(dic)==expect,
                   common_with_base=len(common),restrict_refit_ari=round(float(ari),4),
                   topics=[list(feat[H[i].argsort()[::-1][:5]]) for i in range(K)],hard_pct=hard_pct,mass_pct=mass_pct,
                   disagree=int((aW!=aQ).sum()))
    print(name,'docs',len(sub),'vocab',len(dic),'(expect',expect,')','| ARI restrict-vs-refit %.4f'%ari,'| common',len(common))
    for i in range(K): print('   T%d'%i,hard_pct[i],mass_pct[i],'|',', '.join(out[name]['topics'][i]))
json.dump(out,open(f'{V}/subsets_k8.json','w'),indent=1)
