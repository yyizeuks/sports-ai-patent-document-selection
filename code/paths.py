# -*- coding: utf-8 -*-
"""Repository-relative locations used by all scripts.

work/     intermediate files written and read by the scripts (created on first use)
results/  archived outputs of the scripts, for comparison with a new run
data/     record index; place the full S0 workbook here to run the scripts (see README)

Environment overrides: SPORTAI_WORK, SPORTAI_S0_XLSX, SPORTAI_PRELIM_DIR.
"""
import os

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(CODE_DIR)
WORK = os.environ.get('SPORTAI_WORK', os.path.join(ROOT, 'work'))
RESULTS = os.path.join(ROOT, 'results')
DATA = os.path.join(ROOT, 'data')
S0_XLSX = os.environ.get('SPORTAI_S0_XLSX', os.path.join(DATA, 'Sport_AI_Merged_S0_11669.xlsx'))
S0_PKL = os.path.join(WORK, 'S0.pkl')
# outputs of the preliminary 4,768-document analysis (not included); used only for one optional comparison
PRELIM_DIR = os.environ.get('SPORTAI_PRELIM_DIR', os.path.join(WORK, 'preliminary'))
os.makedirs(WORK, exist_ok=True)
