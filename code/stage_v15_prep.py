# -*- coding: utf-8 -*-
"""stage_v15_prep.py - selects the 11,407 base-corpus documents (in_S1_PERIOD) from the 11,669-document S0 table and
applies the recorded tokenization, phrase detection, and dictionary filtering (target vocabulary: 7,199 terms)."""
import sys as _sys, os as _os; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import WORK, RESULTS, S0_PKL, PRELIM_DIR, CODE_DIR
import os, re, json, time, pickle, warnings
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
OUT=WORK; os.makedirs(OUT, exist_ok=True)

df=pd.read_pickle(S0_PKL)
audit={'S0_rows':int(len(df))}
df=df[df['in_S1_PERIOD']==True].copy()
audit['S1_rows']=int(len(df))
df['patent_title']=df['patent_title'].fillna('').astype(str)
df['patent_content']=df['patent_content'].fillna('').astype(str)
df['doc']=(df['patent_title']+'. '+df['patent_content']).str.strip()
df['doc_len']=df['doc'].str.split().apply(len)
df['year']=pd.to_datetime(df['date']).dt.year.astype(int)
df['patent_nation']=df['patent_nation'].fillna('UNK').astype(str).str.strip().str.upper()
df['patent_number']=df['patent_number'].astype(str)
df=df.sort_values('analysis_order').reset_index(drop=True)
print('S1 docs:', len(df), '| years', df['year'].min(), '-', df['year'].max())

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from gensim.corpora import Dictionary
from gensim.models import Phrases
STOP=set(stopwords.words('english'))
PATENT_STOP={'invention','method','methods','system','systems','device','devices','apparatus',
 'comprising','comprises','comprise','according','embodiment','embodiments','present',
 'plurality','configured','wherein','means','unit','units','include','includes','including',
 'included','based','provide','provided','providing','first','second','third','said','thereof',
 'use','used','using','one','two','data','information','module','may','also','via','further',
 'respectively','step','steps','process','associated','predetermined','corresponding',
 'relates','field','technical','disclosed','disclosure','herein','can',
 'value','values','signal','signals','obtain','obtained','generate','generated','generating',
 'result','results','set','number','high','low','time','part','portion','area','within','user','users'}
lem=WordNetLemmatizer(); tok_re=re.compile(r'[a-z]+')
def tokenize(t):
    xs=[w for w in tok_re.findall(t.lower()) if len(w)>2 and w not in STOP and w not in PATENT_STOP]
    xs=[lem.lemmatize(w) for w in xs]
    return [w for w in xs if w not in STOP and w not in PATENT_STOP]
t0=time.time(); tokens=[tokenize(d) for d in df['doc']]
bigram=Phrases(tokens,min_count=20,threshold=15); tokens=[bigram[t] for t in tokens]
dic=Dictionary(tokens); dic.filter_extremes(no_below=5,no_above=0.5)
corpus=[dic.doc2bow(t) for t in tokens]
keep=[i for i,c in enumerate(corpus) if len(c)>=3]
audit['lt3_terms_dropped']=int(len(corpus)-len(keep))
tokens=[tokens[i] for i in keep]; corpus=[corpus[i] for i in keep]; df=df.iloc[keep].reset_index(drop=True)
audit.update(modeled_docs=int(len(tokens)), vocab=int(len(dic)),
             median_len=float(df['doc_len'].median()), mean_len=round(float(df['doc_len'].mean()),1),
             years={int(k):int(v) for k,v in df['year'].value_counts().sort_index().items()},
             nations_top12={k:int(v) for k,v in df['patent_nation'].value_counts().head(12).items()},
             batches={k:int(v) for k,v in df['source_batch'].value_counts().items()},
             target_check={'docs_match':len(tokens)==11407,'vocab_match':len(dic)==7199,'vocab':len(dic)})
print('tokenized %.1fs | modeled %d | vocab %d'%(time.time()-t0,len(tokens),len(dic)))
print('TARGET:', audit['target_check'])
pickle.dump({'tokens':tokens,'corpus':corpus,'dic':dic,
             'df':df[['patent_number','patent_title','year','patent_nation','source_batch','doc','doc_len']]},
            open(f'{OUT}/inputs.pkl','wb'))
json.dump(audit,open(f'{OUT}/eda_summary.json','w'),indent=1,ensure_ascii=False)
print('years:', audit['years']); print('nations:', audit['nations_top12']); print('batches:', audit['batches'])
