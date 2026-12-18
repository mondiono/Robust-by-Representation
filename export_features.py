"""Export the three feature representations used in the paper as CSV files, for inspection.

Usage (after `python build.py data` and `python check1.py`):
    python export_features.py                # all features      -> features/all/
    python export_features.py --dynamic      # techniques removed -> features/dynamic/

Writes, for the 949 samples with a behavioural trace (the paper's setting):
    flat.csv      asserted, most specific facts only            (one 0/1 column per concept)
    full.csv      every lattice level (facts closed under the TBox hierarchy)
    coarse.csv    only concepts a sibling substitution cannot change (the proposed representation)
    concepts.csv  one row per concept: id, description-logic expression, family, level flags, #samples
Each feature file has the columns: sample_id, label (1 = malware), then one column per concept.
Column names are short concept ids (e.g. T:maec:T1057); concepts.csv maps them to readable DL expressions.
"""
import copy, os, pickle, sys
import numpy as np
import pandas as pd
from lattice import Lattice

DYNAMIC = '--dynamic' in sys.argv
OUT = os.path.join('features', 'dynamic' if DYNAMIC else 'all')
os.makedirs(OUT, exist_ok=True)

d = pickle.load(open('data/clean.pkl', 'rb'))
keep = np.where(np.array(d['trace']) == 1)[0]                     # samples with any behaviour (949)
facts = [copy.deepcopy(d['facts'][i]) for i in keep]
if DYNAMIC:
    for f in facts: f['techs'] = set()
L = Lattice(dict(d, facts=facts))
ids = [d['samples'][i].lstrip('#') for i in keep]
y = np.array(d['y'])[keep]

# coarse = concepts whose filler is not a substitutable class (same definition as run4.py / make_assets.py)
fam = np.array([n[0] for n in L.names])
cls = [n.split(':', 2)[-1] if n[0] in 'RF' else n.split(':', 1)[-1] for n in L.names]
coarse = np.array([L.allowed[j] and (fam[j] in 'RFP' or (fam[j] == 'A' and not L.leaf[j] and cls[j] != 'maec:Action')
                                     or (fam[j] == 'T' and '.' not in cls[j])) for j in range(len(L.names))])

M_full = L.member(facts).astype(np.uint8)              # closed under subsumption
M_flat = L.member(facts, flat=True).astype(np.uint8)   # asserted facts only


def write(name, M, cols):
    df = pd.DataFrame(M[:, cols], columns=[L.names[j] for j in cols])
    df.insert(0, 'label', y); df.insert(0, 'sample_id', ids)
    df.to_csv(os.path.join(OUT, name), index=False)
    return df.shape


family = {'A': 'action', 'T': 'technique', 'F': 'file', 'R': 'registry', 'P': 'child process'}
pd.DataFrame({'concept_id': L.names, 'dl_expression': [L.pretty(j) for j in range(len(L.names))],
              'family': [family[f] for f in fam], 'in_flat': L.leaf.astype(int), 'in_full': 1,
              'in_coarse': coarse.astype(int), 'n_samples': M_full.sum(0)}).to_csv(os.path.join(OUT, 'concepts.csv'), index=False)
print('flat  ', write('flat.csv', M_flat, np.where(L.leaf)[0]))
print('full  ', write('full.csv', M_full, np.arange(len(L.names))))
print('coarse', write('coarse.csv', M_full, np.where(coarse)[0]))
print('written to', OUT)
