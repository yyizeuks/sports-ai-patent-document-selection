# -*- coding: utf-8 -*-
"""Fig. 1 (v2): the verification workflow — five stages, larger type (body 7 pt, titles 8 pt), bracket marking stages 3-5 as verifiable outputs."""
import sys as _sys, os as _os; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import WORK, RESULTS, S0_PKL, PRELIM_DIR, CODE_DIR
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams.update({'font.family':'DejaVu Sans'})
W,H=3.34,4.55
fig=plt.figure(figsize=(W,H),dpi=450); ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,W); ax.set_ylim(0,H); ax.axis('off')
D='·'
stages=[
 ("1  Source records and cohorts", "PATENTSCOPE export (11,937) → base corpus (11,407)\nLexical subsets S2 (1,602) and S3 (874)\nEvery exclusion logged; source identifiers preserved", '#eef3f9'),
 ("2  Representations and fits", "TF-IDF, counts, Doc2Vec, MiniLM (head / full coverage)\n7 configurations × K ∈ {5, 8, 10, 12} × seeds 0–4 on S2\n205 primary fits + 65 additional fits", '#eef3f9'),
 ("3  Integrity checks", f"Finite factors {D} row order {D} requested K {D} in-vocabulary words\nFeature identity (737 / 67 multiword features)\nIndependent-process reproduction", '#e8f1ea'),
 ("4  Sensitivity comparisons", f"Seed stability {D} restriction vs. refit {D} head vs. full coverage\nAggregation conventions: hard-W / hard-q / normalized W / mass\nTopic-count sweep {D} cross-corpus configuration comparison", '#e8f1ea'),
 ("5  Document-level outputs", f"Topic shortlists under each convention\nReview-set entries and exits {D} transition cases\nTechnology map, all linked to source rows", '#e8f1ea'),
]
n=len(stages); top=H-0.10; bh=0.66; gap=0.13; x0=0.08; bw=W-0.08-0.34
ys=[]
for i,(title,body,col) in enumerate(stages):
    y=top-bh-i*(bh+gap); ys.append(y)
    ax.add_patch(FancyBboxPatch((x0,y),bw,bh,boxstyle='round,pad=0.02,rounding_size=0.06',fc=col,ec='#5a6b7c',lw=0.8))
    ax.text(x0+0.09,y+bh-0.08,title,fontsize=7.8,fontweight='bold',va='top',ha='left',color='#1f2d3d')
    ax.text(x0+0.09,y+bh-0.235,body,fontsize=6.2,va='top',ha='left',color='#222222',linespacing=1.32)
    if i<n-1:
        ax.add_patch(FancyArrowPatch((x0+bw/2,y),(x0+bw/2,y-gap+0.02),arrowstyle='-|>',mutation_scale=7,lw=0.9,color='#5a6b7c'))
yf=ys[-1]-gap-0.30
ax.add_patch(FancyArrowPatch((x0+bw/2,ys[-1]),(x0+bw/2,yf+0.32),arrowstyle='-|>',mutation_scale=7,lw=0.9,color='#5a6b7c'))
ax.add_patch(FancyBboxPatch((x0+0.05,yf),bw-0.1,0.30,boxstyle='round,pad=0.02,rounding_size=0.06',fc='#1f3a5f',ec='#1f3a5f',lw=0.8))
ax.text(x0+bw/2,yf+0.15,"Specialist technical review of inspectable records",fontsize=6.6,fontweight='bold',color='white',ha='center',va='center')
# bracket spanning stages 3-5 with label
xb=x0+bw+0.07; ytop=ys[2]+bh; ybot=ys[4]
ax.plot([xb,xb+0.05,xb+0.05,xb],[ytop,ytop,ybot,ybot],color='#5a6b7c',lw=0.8,solid_capstyle='butt')
ax.text(xb+0.17,(ytop+ybot)/2,"verifiable outputs (stages 3–5)",fontsize=6.6,rotation=90,va='center',ha='center',color='#5a6b7c')
fig.savefig(f'{WORK}/fig1_workflow_v2.png'); print('saved')
from PIL import Image; im=Image.open(f'{WORK}/fig1_workflow_v2.png'); print(im.size)
im.convert('RGB').resize((im.width//2,im.height//2)).save(f'{WORK}/fig1_preview.png')
