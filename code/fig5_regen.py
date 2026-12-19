# -*- coding: utf-8 -*-
"""fig5_regen.py — Figure 5: (a) base-corpus T0 share annualized change under four conventions (hard-W, hard-q, normalized W, mass), (b) S2 seed-0 size ranks (hard-W vs mass)"""
import sys as _sys, os as _os; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import WORK, RESULTS, S0_PKL, PRELIM_DIR, CODE_DIR
import json, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R=json.load(open(f'{WORK}/base_k8.json')); S=json.load(open(f'{WORK}/subsets_k8.json'))['S2']; HQ=json.load(open(f'{WORK}/hardq_k8.json'))['base_seed0_T0_share_hardq']
sc=R['T_image_share_seed0']; vals=[('Hard-W',sc['hard']['annualized'],'#5f6368'),('Hard-q',HQ['annualized_pct'],'#8c8c8c'),('Normalized W',sc['norm']['annualized'],'#6a9fb5'),('Mass',sc['mass']['annualized'],'#1f6a9a')]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11})
fig=plt.figure(figsize=(5.0,6.4),dpi=300)
gs=fig.add_gridspec(2,1,height_ratios=[1.15,1.6],hspace=0.45)
# (a)
ax=fig.add_subplot(gs[0]); ax.set_title('(a) Base-corpus T0: composition, 2018\u20132025',loc='left',fontweight='bold',fontsize=11,pad=22)
ax.text(0,1.03,'Seed 0; share of the retrieved corpus',transform=ax.transAxes,fontsize=9,va='bottom')
ys=[3,2,1,0]
for (lab,v,col),y in zip(vals,ys):
    ax.barh(y,v,color=col,height=0.6); ax.text(v+(0.015 if v>=0 else -0.015),y,f'{v:+.2f}',va='center',ha='left' if v>=0 else 'right',fontsize=10)
ax.set_yticks(ys); ax.set_yticklabels([v[0] for v in vals]); ax.axvline(0,color='#333',lw=1)
lim=max(abs(v[1]) for v in vals)*1.45; ax.set_xlim(-lim,lim); ax.set_xlabel('Annualized share change (%)',fontsize=10)
for s in ('top','right','left'): ax.spines[s].set_visible(False)
# (b)
ax=fig.add_subplot(gs[1]); ax.set_title('(b) S2: topic-size ranks in seed 0',loc='left',fontweight='bold',fontsize=11,pad=4)
hard={int(k):v for k,v in S['hard_pct'].items()}; mass={int(k):v for k,v in S['mass_pct'].items()}
def ranks(dct):
    srt=sorted(dct.items(),key=lambda kv:-kv[1]); out={}; r=0; prev=None
    for idx,(t,v) in enumerate(srt):
        if v!=prev: r=idx+1; prev=v
        out[t]=r
    return out
rh,rm=ranks(hard),ranks(mass)
ax.set_xlim(0,1); ax.set_ylim(9.9,-0.9); ax.axis('off')
ax.axhspan(0.5,3.5,color='#e8f1f6',zorder=0); ax.axhline(3.5,color='#777',ls='--',lw=1)
ax.text(0.22,-0.25,'Hard-W',ha='center',fontsize=11); ax.text(0.78,-0.25,'Mass',ha='center',fontsize=11)
top3=lambda r:{t for t,v in r.items() if v<=3}
for t in range(8):
    a,b=rh[t],rm[t]; changed=(t in top3(rh))!=(t in top3(rm))
    col='#c55a11' if changed else ('#999' if a==b else '#1f6a9a'); lw=2.6 if changed else 1.6
    ax.plot([0.27,0.73],[a,b],color=col,lw=lw,marker='o',ms=6,zorder=3)
# labels (group ties)
from collections import defaultdict
L=defaultdict(list); Rr=defaultdict(list)
for t in range(8): L[rh[t]].append(f'T{t}'); Rr[rm[t]].append(f'T{t}')
for r,ts in L.items(): ax.text(0.20,r,f"{','.join(ts)}  {r}",ha='right',va='center',fontsize=10)
for r,ts in Rr.items(): ax.text(0.80,r,f"{r}  {','.join(ts)}",ha='left',va='center',fontsize=10)
ax.text(0.0,9.2,'Shaded region: three largest topics\nTopic IDs refer only to the S2 cohort.',fontsize=9.5,va='top')
plt.savefig(f'{WORK}/fig5_regen_v2.png',bbox_inches='tight',dpi=300); print('fig5 regenerated; ranks hard',rh,'mass',rm)
from PIL import Image; im=Image.open(f'{WORK}/fig5_regen_v2.png'); print(im.size); im.convert('RGB').resize((im.width//2,im.height//2)).save(f'{WORK}/fig5_preview.png')
