# -*- coding: utf-8 -*-
"""recompute_base.py - base-corpus NMF on the 11,407 documents with the recorded settings
(K=8, nndsvda, max_iter 400, tol 1e-4, seeds 0-4); hard W / normalized W / reconstructed mass; CAGR 2018->2025."""
import sys as _sys, os as _os; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import WORK, RESULTS, S0_PKL, PRELIM_DIR, CODE_DIR
import json, pickle, itertools, re, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import NMF
from sklearn.metrics import adjusted_rand_score as ARI
from gensim.models.coherencemodel import CoherenceModel
V=WORK; K=8; SEEDS=[0,1,2,3,4]
d=pickle.load(open(f'{V}/inputs.pkl','rb')); tokens,dic,df=d['tokens'],d['dic'],d['df'].copy()
joined=[' '.join(t) for t in tokens]; N=len(tokens); VOCAB=[dic[i] for i in range(len(dic))]
tfidf=TfidfVectorizer(vocabulary=VOCAB,tokenizer=str.split,preprocessor=lambda x:x,token_pattern=None)
X=tfidf.fit_transform(joined); feat=np.array(tfidf.get_feature_names_out())
yrs=df['year'].values; R={}

fits={}
for s in SEEDS:
    m=NMF(n_components=K,random_state=s,init='nndsvda',max_iter=400,tol=1e-4); W=m.fit_transform(X); H=m.components_
    sk=H.sum(axis=1); Q=W*sk; Q=Q/(Q.sum(axis=1,keepdims=True)+1e-12)   # mass share q_dk
    Wn=W/(W.sum(axis=1,keepdims=True)+1e-12)
    fits[s]=dict(W=W,H=H,Q=Q,Wn=Wn,aW=W.argmax(axis=1),aQ=Q.argmax(axis=1),
                 topics=[list(feat[H[i].argsort()[::-1][:10]]) for i in range(K)])
R['topics_identical']=all(fits[0]['topics']==fits[s]['topics'] for s in SEEDS[1:])
R['ari_W']=round(float(np.mean([ARI(fits[a]['aW'],fits[b]['aW']) for a,b in itertools.combinations(SEEDS,2)])),4)
R['ari_Q']=round(float(np.mean([ARI(fits[a]['aQ'],fits[b]['aQ']) for a,b in itertools.combinations(SEEDS,2)])),4)
cv=[CoherenceModel(topics=fits[s]['topics'],texts=tokens,dictionary=dic,coherence='c_v',topn=10).get_coherence() for s in SEEDS]
npmi=[CoherenceModel(topics=fits[s]['topics'],texts=tokens,dictionary=dic,coherence='c_npmi',topn=10).get_coherence() for s in SEEDS]
R['cv_mean']=round(float(np.mean(cv)),4); R['npmi_mean']=round(float(np.mean(npmi)),4)
f0=fits[0]
R['disagree_W_vs_Q']=int((f0['aW']!=f0['aQ']).sum()); R['disagree_pct']=round(R['disagree_W_vs_Q']/N*100,2)
# Table (NMF topics): leading 3 keywords, hard W count, mass share
hardcnt=np.bincount(f0['aW'],minlength=K); mass_share=f0['Q'].sum(axis=0)/N*100
R['table_topics']=[dict(id=f'T{i}',kw=', '.join(f0['topics'][i][:3]),kw10=f0['topics'][i],hard=int(hardcnt[i]),mass_pct=round(float(mass_share[i]),2)) for i in range(K)]
# growth under 3 conventions (seed 0), 2018->2025
def cagr(a,b,yrs_=7): return ((b/a)**(1/yrs_)-1)*100 if a>0 else float('nan')
def endpoints(f):
    out={}
    for i in range(K):
        h18=int(((f['aW']==i)&(yrs==2018)).sum()); h25=int(((f['aW']==i)&(yrs==2025)).sum())
        n18=float(f['Wn'][yrs==2018,i].sum()); n25=float(f['Wn'][yrs==2025,i].sum())
        m18=float(f['Q'][yrs==2018,i].sum()); m25=float(f['Q'][yrs==2025,i].sum())
        out[i]=dict(hard=(h18,h25,cagr(h18,h25)),norm=(n18,n25,cagr(n18,n25)),mass=(m18,m25,cagr(m18,m25)))
    return out
E0=endpoints(f0)
R['growth_seed0']={f'T{i}':{c:[round(x,3) for x in E0[i][c]] for c in ('hard','norm','mass')} for i in range(K)}
# shortlists per seed: size top3 (hard count / mass sum), growth top3 (hard CAGR / mass CAGR), ties included
def topk(scores,k):
    srt=sorted(scores.items(),key=lambda kv:-kv[1]); cut=srt[k-1][1]; return sorted([t for t,v in srt if v>=cut])
R['shortlists']={}
for s in SEEDS:
    f=fits[s]; E=endpoints(f)
    size_h={i:int((f['aW']==i).sum()) for i in range(K)}; size_m={i:float(f['Q'][:,i].sum()) for i in range(K)}
    gr_h={i:E[i]['hard'][2] for i in range(K)}; gr_m={i:E[i]['mass'][2] for i in range(K)}
    R['shortlists'][s]=dict(size_hard=topk(size_h,3),size_mass=topk(size_m,3),growth_hard=topk(gr_h,3),growth_mass=topk(gr_m,3))
R['size_preserved_seeds']=sum(1 for s in SEEDS if R['shortlists'][s]['size_hard']==R['shortlists'][s]['size_mass'])
R['growth_preserved_seeds']=sum(1 for s in SEEDS if R['shortlists'][s]['growth_hard']==R['shortlists'][s]['growth_mass'])
# capacity 1..7 agreement, seed 0
E=E0; size_h={i:int((f0['aW']==i).sum()) for i in range(K)}; size_m={i:float(f0['Q'][:,i].sum()) for i in range(K)}
gr_h={i:E[i]['hard'][2] for i in range(K)}; gr_m={i:E[i]['mass'][2] for i in range(K)}
R['capacity_agree']={c:dict(size=topk(size_h,c)==topk(size_m,c),growth=topk(gr_h,c)==topk(gr_m,c)) for c in range(1,8)}
R['mass_growth_rank_seed0']=sorted([(f'T{i}',round(gr_m[i],2)) for i in range(K)],key=lambda x:-x[1])
R['hard_growth_rank_seed0']=sorted([(f'T{i}',round(gr_h[i],2)) for i in range(K)],key=lambda x:-x[1])
# T0 illustration: topic whose leading word is 'image' (v14 T0); shares of corpus per convention, annualized share change
t_img=[i for i in range(K) if f0['topics'][i][0]=='image']; R['image_topic']=t_img
n18=int((yrs==2018).sum()); n25=int((yrs==2025).sum()); R['n2018']=n18; R['n2025']=n25
def share_change(f,i):
    E=endpoints(f); out={}
    for c in ('hard','norm','mass'):
        a,b,_=E[i][c]; s18=a/n18*100; s25=b/n25*100; out[c]=dict(share18=round(s18,4),share25=round(s25,4),annualized=round(((s25/s18)**(1/7)-1)*100,2) if s18>0 else None)
    return out
if t_img:
    i=t_img[0]; R['T_image_share_seed0']=share_change(f0,i)
    signs=[]
    for s in SEEDS:
        ii=[j for j in range(K) if fits[s]['topics'][j][0]=='image'][0]; sc=share_change(fits[s],ii)
        signs.append(dict(seed=s,hard=np.sign(sc['hard']['annualized']),mass=np.sign(sc['mass']['annualized']),norm=np.sign(sc['norm']['annualized'])))
    R['T_image_signs']=signs
# ARI vs previous 4,768-document partition (K=8 NMF seed 0) on common documents
try:
    prev=pickle.load(open(f'{PRELIM_DIR}/NMF.pkl','rb')); pin=pickle.load(open(f'{PRELIM_DIR}/inputs.pkl','rb'))['df']
    pmap=dict(zip(pin['patent_number'].astype(str),prev['assign'][0]))
    cur=dict(zip(df['patent_number'].astype(str),f0['aW']))
    common=[p for p in cur if p in pmap]
    R['prev_common_n']=len(common); R['prev_common_ari']=round(ARI([pmap[p] for p in common],[int(cur[p]) for p in common]),4)
except Exception as e: R['prev_common_err']=str(e)
R['underscore_features']=int(sum('_' in w for w in VOCAB))
pickle.dump({s:{k:v for k,v in fits[s].items() if k in ('aW','aQ','topics')} for s in SEEDS}|{'W0':f0['W'],'H0':f0['H'],'Q0':f0['Q']},open(f'{V}/base_k8_fits.pkl','wb'))
json.dump(R,open(f'{V}/base_k8.json','w'),indent=1,default=lambda o:int(o) if isinstance(o,(np.integer,)) else float(o))
print(json.dumps({k:v for k,v in R.items() if k not in ('shortlists','growth_seed0','table_topics','T_image_signs','capacity_agree')},indent=1,default=str))
print('TOPICS:'); [print(' ',t['id'],t['hard'],t['mass_pct'],'|',', '.join(t['kw10'])) for t in R['table_topics']]
print('growth seed0:',{k:{c:v[c][2] for c in v} for k,v in R['growth_seed0'].items()})
print('shortlists seed0:',R['shortlists'][0]); print('capacity:',R['capacity_agree']); print('signs:',R['T_image_signs'])
