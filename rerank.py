"""Post-process the already-extracted certified rules (results5b, theta=0.6): subsumption check + greedy re-ranking."""
import json, pickle, copy, sys, numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score, precision_score, recall_score
from lattice import Lattice
FEATS = sys.argv[1]; PREC_FLOOR = float(sys.argv[2]) if len(sys.argv) > 2 else 0.8; SRC = sys.argv[3] if len(sys.argv) > 3 else 'results5b'
d = pickle.load(open('data/clean.pkl', 'rb')); groups_all = np.array(pickle.load(open('groups.pkl', 'rb')))
keep = np.where(np.array(d['trace']) == 1)[0]; facts = [copy.deepcopy(d['facts'][i]) for i in keep]
if FEATS == 'dynamic':
    for f in facts: f['techs'] = set()
L = Lattice(dict(d, facts=facts)); y = np.array(d['y'])[keep]; groups = groups_all[keep]; M = L.member(facts).astype(bool)
inv = {L.pretty(j): j for j in range(len(L.names))}
res = [r for r in json.load(open(f'{SRC}_{FEATS}.json'))['results'] if r['pool'] == 'certified' and abs(r['theta'] - 0.6) < 1e-9]
res = {r['fold']: [[inv[s] for s in rule] for rule in r['rules']] for r in res}

def subsumes(A, B):  # A ⊒ B  (every literal of A is implied by some literal of B)  -> B redundant given A
    return all(any(a == b or a in L.anc[b] for b in B) for a in A)

rows, curves, out_rules = [], [], {}
for fold, (tr, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(np.zeros(len(y)), y, groups)):
    rules = res[fold]; Mtr, Mte, ytr, yte = M[tr], M[te], y[tr], y[te]
    fire = lambda r, X: X[:, r].all(1)
    # 1) logical subsumption (DL, via the TBox lattice) and 2) extensional redundancy on ALL samples
    logic = [(i, j) for i in range(len(rules)) for j in range(len(rules)) if i != j and subsumes(rules[i], rules[j])]
    ext = [(i, j) for i in range(len(rules)) for j in range(len(rules)) if i != j and not (fire(rules[j], M) & ~fire(rules[i], M)).any() and fire(rules[j], M).any()]
    # 3) greedy ranking on TRAIN: pick the rule with the largest number of NEW malware covered, among rules with train precision >= floor
    prec_tr = [ytr[fire(r, Mtr)].mean() if fire(r, Mtr).any() else 0 for r in rules]
    cand = [i for i in range(len(rules)) if prec_tr[i] >= PREC_FLOOR]; covered = np.zeros(len(tr), bool); order = []
    while cand:
        gains = [(int((fire(rules[i], Mtr) & (ytr == 1) & ~covered).sum()), i) for i in cand]
        g, best = max(gains)
        if g == 0: break
        order.append(best); covered |= fire(rules[best], Mtr); cand.remove(best)
    for k in range(1, len(order) + 1):
        p = np.any([fire(rules[i], Mte) for i in order[:k]], axis=0).astype(int)
        newtest = int((fire(rules[order[k-1]], Mte) & (yte == 1) & ~np.any([fire(rules[i], Mte) for i in order[:k-1]] or [np.zeros(len(te), bool)], axis=0)).sum())
        curves.append(dict(fold=fold, k=k, prec=precision_score(yte, p, zero_division=0), rec=recall_score(yte, p), f1=f1_score(yte, p), new_test_malware=newtest))
    full = np.any([fire(r, Mte) for r in rules], axis=0).astype(int)
    rows.append(dict(fold=fold, n_rules=len(rules), logically_subsumed=len({j for _, j in logic}), extensionally_redundant=len({j for _, j in ext}),
                     below_floor=len(rules) - len([i for i in range(len(rules)) if prec_tr[i] >= PREC_FLOOR]), ranked_useful=len(order),
                     f1_all=f1_score(yte, full)))
    out_rules[fold] = [dict(rank=n + 1, rule=' ⊓ '.join(L.pretty(c) for c in rules[i]), train_prec=round(float(prec_tr[i]), 3),
                            new_train_malware=None) for n, i in enumerate(order)]
    if fold == 0:
        print('FOLD 0 subsumption pairs (logical):', [(' ⊓ '.join(L.pretty(c) for c in rules[i]), '⊒', ' ⊓ '.join(L.pretty(c) for c in rules[j])) for i, j in logic])
        print('FOLD 0 extensional (A covers everything B covers):', [(i, j) for i, j in ext])
pd.set_option('display.width', 250, 'display.precision', 3)
print(pd.DataFrame(rows).to_string(index=False))
cv = pd.DataFrame(curves); print(cv.groupby('k')[['prec', 'rec', 'f1', 'new_test_malware']].mean().round(3).T.to_string())
json.dump(dict(summary=rows, curves=curves, ranked=out_rules), open(f'rerank_{SRC}_{FEATS}.json', 'w'), indent=1, ensure_ascii=False)
for n, r in enumerate(out_rules[0]): print(f"  {r['rank']:>2}. {r['rule']}   (train precision {r['train_prec']})")
