# -*- coding: utf-8 -*-
"""Fig. 2 (corpus overview), portrait, column width 3.34 in, 450 dpi: (a) base-corpus publications per year (2026 partial), (b) eight leading jurisdictions."""
import sys as _sys, os as _os; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import WORK, RESULTS, S0_PKL, PRELIM_DIR, CODE_DIR
import json, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
e=json.load(open(f'{RESULTS}/eda_summary.json'))
years=[int(y) for y in e['years']]; counts=[e['years'][str(y)] for y in years]
nat=list(e['nations_top12'].items())[:8]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7.5,'axes.titlesize':7.8,'axes.titleweight':'bold'})
fig,(ax,bx)=plt.subplots(2,1,figsize=(3.34,4.2),dpi=450,gridspec_kw={'height_ratios':[1.05,1],'hspace':0.55})
cols=['#2a78d6' if y<2026 else '#a9c7ec' for y in years]
ax.bar(years,counts,color=cols,width=0.78,edgecolor='white',linewidth=0.4)
for y,c in zip(years,counts):
    ax.text(y,c+35,f'{c:,}',ha='center',va='bottom',fontsize=5.6,color='#333333',rotation=90)
ax.set_title('(a) Base-corpus publications per year',loc='left'); ax.set_ylabel('Publications'); ax.set_xlabel('Publication year')
ax.set_xticks(years[::2]); ax.set_xticklabels([str(y) for y in years[::2]],fontsize=6.8)
ax.set_ylim(0,max(counts)*1.32); ax.spines[['top','right']].set_visible(False); ax.grid(axis='y',color='#dddddd',linewidth=0.5); ax.set_axisbelow(True)
ax.text(2026,counts[-1]+620,'partial\n(Jan.–May)',fontsize=5.8,ha='center',va='bottom',color='#444444')
ax.set_xlim(2013.3,2026.9)
labels=[k for k,_ in nat][::-1]; vals=[v for _,v in nat][::-1]
bx.barh(range(8),vals,color='#2a78d6',height=0.7,edgecolor='white',linewidth=0.4)
bx.set_yticks(range(8)); bx.set_yticklabels(labels,fontsize=7.2)
for i,v in enumerate(vals): bx.text(v+90,i,f'{v:,}',va='center',fontsize=6.6,color='#333333')
bx.set_title('(b) Leading jurisdictions (office code)',loc='left'); bx.set_xlabel('Publications'); bx.set_xlim(0,max(vals)*1.2)
bx.spines[['top','right']].set_visible(False); bx.grid(axis='x',color='#dddddd',linewidth=0.5); bx.set_axisbelow(True)
fig.subplots_adjust(left=0.17,right=0.985,top=0.955,bottom=0.085)
fig.savefig(f'{WORK}/fig2_corpus_v2.png'); print('saved')
from PIL import Image; im=Image.open(f'{WORK}/fig2_corpus_v2.png'); print(im.size, im.mode)
