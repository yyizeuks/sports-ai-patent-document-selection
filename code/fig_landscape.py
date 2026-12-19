# -*- coding: utf-8 -*-
"""New Fig. 3: base-corpus topic landscape (NMF K = 8, seed 0, reconstructed-mass aggregation)
(a) annual mass totals per topic, 2014-2025 (stacked); (b) within-year mass share, 2018-2025 (lines, direct labels)."""
import sys as _sys, os as _os; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import WORK, RESULTS, S0_PKL, PRELIM_DIR, CODE_DIR
import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
L=json.load(open(f'{WORK}/landscape_k8_seed0.json')); R=json.load(open(f'{WORK}/base_k8.json'))
LAB={t['id']:t['id']+' '+'/'.join(t['kw'].split(', ')[:2]) for t in R['table_topics']}
COL=['#2a78d6','#eb6834','#1baf7a','#eda100','#e87ba4','#008300','#4a3aa7','#e34948']   # validated 8-slot categorical palette, fixed order T0..T7
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7.5,'axes.titlesize':7.6,'axes.titleweight':'bold'})
fig,(ax,bx)=plt.subplots(2,1,figsize=(3.34,4.9),dpi=450,gridspec_kw={'height_ratios':[1,1.15],'hspace':0.95})
years=list(range(2014,2026)); M=np.array([L['M'][str(y)] for y in years]); S=np.array([L['S'][str(y)] for y in years])
bottom=np.zeros(len(years))
for k in range(8):
    ax.bar(years,M[:,k],bottom=bottom,color=COL[k],width=0.78,edgecolor='white',linewidth=0.4,label=LAB[f'T{k}']); bottom+=M[:,k]
ax.set_title('(a) Reconstructed mass per topic and year',loc='left'); ax.set_ylabel('Equivalent documents'); ax.set_xlabel('Publication year'); ax.set_xticks(years[1::2]); ax.set_xticklabels(years[1::2],fontsize=6.8)
ax.spines[['top','right']].set_visible(False); ax.grid(axis='y',color='#dddddd',linewidth=0.5); ax.set_axisbelow(True)
h,l=ax.get_legend_handles_labels(); fig.legend(h,l,fontsize=6.3,ncol=2,frameon=False,loc='center',bbox_to_anchor=(0.56,0.505),handlelength=1.0,columnspacing=0.9,labelspacing=0.3,handletextpad=0.5)
ax.set_ylim(0,bottom.max()*1.06)
# (b) shares 2018-2025
yrs2=list(range(2018,2026)); i0=years.index(2018); S2=S[i0:,:]
for k in range(8): bx.plot(yrs2,S2[:,k],color=COL[k],lw=1.6,marker='o',ms=2.6,mec='white',mew=0.4)
bx.set_title('(b) Within-year mass share, 2018–2025',loc='left'); bx.set_ylabel('Share of annual mass (%)'); bx.set_xlabel('Publication year'); bx.set_xticks(yrs2); bx.set_xticklabels([str(y) for y in yrs2],fontsize=6.5)
bx.spines[['top','right']].set_visible(False); bx.grid(axis='y',color='#dddddd',linewidth=0.5); bx.set_axisbelow(True)
bx.set_xlim(2017.7,2027.5); bx.set_ylim(0,56)
# direct labels, staggered to avoid collisions
ends=sorted([(S2[-1,k],k) for k in range(8)])[-4:]; minsep=3.4; pos=[]
for v,k in ends:
    y=v
    if pos and y-pos[-1][0]<minsep: y=pos[-1][0]+minsep
    pos.append((y,k,v))
for y,k,v in pos:
    bx.text(2025.25,y,f'T{k} {v:.1f}%',fontsize=6.3,va='center',ha='left',color=COL[k],fontweight='bold')
fig.subplots_adjust(left=0.165,right=0.985,top=0.955,bottom=0.085)
fig.savefig(f'{WORK}/fig4_landscape_v2.png'); print('saved')
from PIL import Image; im=Image.open(f'{WORK}/fig4_landscape_v2.png'); print(im.size); im.convert('RGB').resize((im.width//2,im.height//2)).save(f'{WORK}/fig4_preview.png')
