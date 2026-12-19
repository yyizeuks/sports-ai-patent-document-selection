# -*- coding: utf-8 -*-
"""S2 seed-0 review-set sizes under hard-W (argmax W) and mass (argmax q) conventions (Section V-B):
three-topic sets {T2,T3,T6} (hard) and {T0,T2,T3} (mass), their overlap, and the four-topic set {T0,T2,T3,T6} under each convention.
Requires the S2 refit of shortlists_norm.py (same preprocessing); outputs results/s2_union_cost.json"""
import sys as _sys, os as _os; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import WORK, RESULTS, S0_PKL, PRELIM_DIR, CODE_DIR
import json, numpy as np
# After fitting NMF (K = 8, seed 0, nndsvda) on the S2 TF-IDF matrix X2 as in shortlists_norm.py:
#   W = m.fit_transform(X2); H = m.components_; sk = H.sum(axis=1); Q = W*sk; Q = Q/Q.sum(axis=1, keepdims=True)
#   aW = W.argmax(axis=1); aQ = Q.argmax(axis=1)
def review_sets(aW, aQ):
    cnt=lambda a,t: int(np.isin(a,t).sum())
    A=set(np.where(np.isin(aW,[2,3,6]))[0]); B=set(np.where(np.isin(aQ,[0,2,3]))[0])
    return {'hard_top3':cnt(aW,[2,3,6]),'mass_top3':cnt(aQ,[0,2,3]),'hard_four':cnt(aW,[0,2,3,6]),'mass_four':cnt(aQ,[0,2,3,6]),
            'in_both':len(A&B),'only_hard':len(A-B),'only_mass':len(B-A),'union':len(A|B)}
if __name__=='__main__':
    print(json.load(open(f'{RESULTS}/s2_union_cost.json')))
