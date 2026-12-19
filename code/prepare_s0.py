# -*- coding: utf-8 -*-
"""prepare_s0.py - builds work/S0.pkl, the 11,669-document table read by the other scripts.

Input: a workbook (sheet 'S0_11669') or CSV with the columns of data/record_index_S0_11669.csv plus
patent_title and patent_content (the supplied title and abstract/body text of each record).
Default input: data/Sport_AI_Merged_S0_11669.xlsx; override with the first argument or SPORTAI_S0_XLSX.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import S0_PKL, S0_XLSX
import pandas as pd

src = sys.argv[1] if len(sys.argv) > 1 else S0_XLSX
dtypes = {'patent_number': str, 'patent_date': str, 'source_row': str, 'record_uid': str}
if src.lower().endswith(('.xlsx', '.xls')):
    df = pd.read_excel(src, sheet_name='S0_11669', dtype=dtypes)
else:
    df = pd.read_csv(src, dtype=dtypes)
need = ['analysis_order', 'patent_number', 'patent_nation', 'patent_title', 'patent_content', 'date',
        'source_batch', 'in_S1_PERIOD', 'in_S2_DUAL_TEXT', 'in_S3_TITLE']
missing = [c for c in need if c not in df.columns]
if missing:
    sys.exit(f'missing columns: {missing}')
for c in ('in_S1_PERIOD', 'in_S2_DUAL_TEXT', 'in_S3_TITLE'):
    df[c] = df[c].astype(str).str.upper().eq('TRUE')
df['date'] = pd.to_datetime(df['date'])
df = df.sort_values('analysis_order').reset_index(drop=True)
assert len(df) == 11669, len(df)
df.to_pickle(S0_PKL)
print('S0 rows', len(df), '| base corpus', int(df.in_S1_PERIOD.sum()), '| S2', int(df.in_S2_DUAL_TEXT.sum()),
      '| S3', int(df.in_S3_TITLE.sum()), '->', S0_PKL)
