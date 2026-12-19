# -*- coding: utf-8 -*-
"""window_endpoints.py — (i) per-topic 2018 and 2025 endpoint totals behind the growth shortlists (base corpus and S2, NMF K = 8,
seed 0, four conventions) and zero-endpoint occurrences across seeds 0-4; (ii) the 2018-2022 sensitivity window: top-three growth
sets under the four conventions (seed 0) and their preservation across seeds. Reuses the fits and alignment of hardq_k8.py."""
import sys as _sys, os as _os; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import WORK, RESULTS, S0_PKL, PRELIM_DIR, CODE_DIR
import json, numpy as np
src=open(f'{CODE_DIR}/hardq_k8.py',encoding='utf-8').read()
# run hardq_k8.py up to (and including) the S2 fits, without rewriting its JSON
exec(src[:src.index("json.dump(RES")])
def endpoints(W,H,yrs,mp,y0,y1):
    Q,Wn=conv(W,H); aW=W.argmax(axis=1); aQ=Q.argmax(axis=1)
    A={'hard':np.eye(K)[aW],'hardq':np.eye(K)[aQ],'norm':Wn,'mass':Q}
    out={}
    for name,M in A.items():
        e0=np.zeros(K); e1=np.zeros(K)
        for k in range(K): e0[mp[k]]=M[yrs==y0,k].sum(); e1[mp[k]]=M[yrs==y1,k].sum()
        gr=np.array([cagr(e0[k],e1[k],y1-y0) for k in range(K)])
        out[name]={f'n{y0}':e0.round(5).tolist(),f'n{y1}':e1.round(5).tolist(),'growth_vals':[None if np.isnan(g) else round(float(g),5) for g in gr],
                   'growth_top3':top_n(np.nan_to_num(gr,nan=-1e9),3),'zero_start_topics':[int(k) for k in range(K) if e0[k]==0]}
    return out
OUT={}
for label,FITS,YRS in [('base',fits,yrs),('S2',fits2,yrs2)]:
    Q0,_=conv(*FITS[0]); aQ0=Q0.argmax(axis=1)
    per={}
    for s,(W,H) in enumerate(FITS):
        Qs,_=conv(W,H); mp=align(aQ0,Qs.argmax(axis=1)) if s>0 else {k:k for k in range(K)}
        per[s]={'2018_2025':endpoints(W,H,YRS,mp,2018,2025),'2018_2022':endpoints(W,H,YRS,mp,2018,2022)}
    OUT[label]={'seed0':per[0],
                'records_2018':int((YRS==2018).sum()),'records_2022':int((YRS==2022).sum()),'records_2025':int((YRS==2025).sum()),
                'zero_2018_endpoints_by_seed':{n:{str(s):per[s]['2018_2025'][n]['zero_start_topics'] for s in per} for n in ['hard','hardq','norm','mass']},
                'window_2018_2022_growth_top3_by_seed':{n:[per[s]['2018_2022'][n]['growth_top3'] for s in per] for n in ['hard','hardq','norm','mass']},
                'window_2018_2022_preserved_seeds':{n:sum(1 for s in per if per[s]['2018_2022'][n]['growth_top3']==per[0]['2018_2022'][n]['growth_top3']) for n in ['hard','hardq','norm','mass']},
                'primary_2018_2025_growth_top3_seed0':{n:per[0]['2018_2025'][n]['growth_top3'] for n in ['hard','hardq','norm','mass']}}
    # hard-W / hard-q 2018 endpoint ranges (integer counts) in seed 0
    for n in ['hard','hardq']:
        e=per[0]['2018_2025'][n]['n2018']; OUT[label][f'{n}_2018_counts_seed0']=[int(round(x)) for x in e]
        e=per[0]['2018_2025'][n]['n2025']; OUT[label][f'{n}_2025_counts_seed0']=[int(round(x)) for x in e]
json.dump(OUT,open(f'{V}/window_endpoints.json','w'),indent=1)
for label in OUT:
    o=OUT[label]
    print('==',label,'records 2018/2022/2025:',o['records_2018'],o['records_2022'],o['records_2025'])
    print(' hard-W 2018 counts seed0:',o['hard_2018_counts_seed0'],' 2025:',o['hard_2025_counts_seed0'])
    print(' hard-q 2018 counts seed0:',o['hardq_2018_counts_seed0'],' 2025:',o['hardq_2025_counts_seed0'])
    print(' norm 2018:',[round(x,2) for x in o['seed0']['2018_2025']['norm']['n2018']],' mass 2018:',[round(x,2) for x in o['seed0']['2018_2025']['mass']['n2018']])
    print(' zero 2018 endpoints by seed:',o['zero_2018_endpoints_by_seed'])
    print(' primary growth top3 seed0:',o['primary_2018_2025_growth_top3_seed0'])
    print(' window 2018-2022 growth top3 by seed:',o['window_2018_2022_growth_top3_by_seed'])
    print(' window preserved seeds:',o['window_2018_2022_preserved_seeds'])
    print(' window seed0 growth vals:',{n:o['seed0']['2018_2022'][n]['growth_vals'] for n in ['hard','hardq','norm','mass']})
