"""Write the certified covering rules of one fold in the format verify.py expects, with coverage computed by lattice.py
on all trace-present samples; verify.py then asks HermiT for the instances of each rule."""
import json, pickle, sys, numpy as np
from lattice import Lattice
FEATS, FOLD = sys.argv[1], int(sys.argv[2])
d = pickle.load(open('data/clean.pkl', 'rb')); keep = np.where(np.array(d['trace']) == 1)[0]
facts = [d['facts'][i] for i in keep]
if FEATS == 'dynamic':
    import copy; facts = [dict(copy.deepcopy(f), techs=set()) for f in facts]
L = Lattice(dict(d, facts=facts)); y = np.array(d['y'])[keep]; M = L.member(facts).astype(bool)
inv = {L.pretty(j): j for j in range(len(L.names))}
r = next(x for x in json.load(open(f'results6_{FEATS}.json'))['results'] if x['fold'] == FOLD and x['pool'] == 'certified' and abs(x['theta'] - 0.6) < 1e-9)
out = []
for rule in r['rules']:
    idx = [inv[s] for s in rule]; fire = M[:, idx].all(1)
    out.append(dict(concepts=[L.names[c] for c in idx], dl=' ⊓ '.join(rule), covered_malware=int((fire & (y == 1)).sum()), covered_benign=int((fire & (y == 0)).sum())))
json.dump(dict(rules=out, sample_ids=[d['samples'][i] for i in keep]), open('final_rules.json', 'w'), indent=1, ensure_ascii=False)
print(len(out), 'rules written')
