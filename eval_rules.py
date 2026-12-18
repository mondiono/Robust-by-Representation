"""Score the saved covering rules (run6, trained on true labels, theta=0.6) on exactly the perturbations of run4
(same seeds): clean, swap_any, swap_seen, dropout30. Also per-rule held-out stats for the ranked rules of fold 0."""
import json, pickle, copy, random, sys, numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score, precision_score, recall_score
from lattice import Lattice, sample_atoms
from models import rules_predict
from rules import perturb

FEATS = sys.argv[1]
d = pickle.load(open('data/clean.pkl', 'rb')); groups_all = np.array(pickle.load(open('groups.pkl', 'rb')))
keep = np.where(np.array(d['trace']) == 1)[0]; facts = [copy.deepcopy(d['facts'][i]) for i in keep]
if FEATS == 'dynamic':
    for f in facts: f['techs'] = set()
L = Lattice(dict(d, facts=facts)); y = np.array(d['y'])[keep]; groups = groups_all[keep]
inv = {L.pretty(j): j for j in range(len(L.names))}
saved = json.load(open(f'results6_{FEATS}.json'))['results']
POOLS = {'certified': False, 'lattice': False, 'flat': True}


def dropout(fs, p, seed):
    rng = random.Random(seed); out = []
    for f in fs:
        f = copy.deepcopy(f); f['techs'] = {t for t in sorted(f['techs']) if rng.random() > p}  # sorted: independent of set order
        for pr in f['procs']: pr['actions'] = {a for a in sorted(pr['actions']) if rng.random() > p}
        out.append(f)
    return out


rows = []
for fold, (tr, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(np.zeros(len(y)), y, groups)):
    ftr = [facts[i] for i in tr]; fte = [facts[i] for i in te]
    seen = {x[2] for f in ftr for x in sample_atoms(f, d['ent_class'])}
    views = {('clean', 0): fte}
    for s in range(3):  # identical seeds to run4.py
        views[('swap_any', s)] = perturb(fte, d['parent'], 'both', p=1.0, seed=100 * fold + s)
        views[('swap_seen', s)] = perturb(fte, d['parent'], 'both', p=1.0, seed=100 * fold + s, pool=seen)
        views[('dropout30', s)] = dropout(fte, 0.3, 100 * fold + s)
    for pool, flat in POOLS.items():
        r = next(x for x in saved if x['fold'] == fold and x['pool'] == pool and abs(x['theta'] - 0.6) < 1e-9)
        rules = [[inv[s] for s in rule] for rule in r['rules']]
        for (view, s), fs in views.items():
            yp = rules_predict(rules, L.member(fs, flat=flat))
            rows.append(dict(feats=FEATS, fold=fold, pool=pool, view=view, seed=s, f1=f1_score(y[te], yp, zero_division=0),
                             prec=precision_score(y[te], yp, zero_division=0), rec=recall_score(y[te], yp, zero_division=0)))
json.dump(rows, open(f'eval_rules_{FEATS}.json', 'w'), indent=1)

# per-rule held-out stats of the ranked certified rules, fold 0
rk = json.load(open(f'rerank_results6_{FEATS}.json'))['ranked']['0']
tr, te = next(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(np.zeros(len(y)), y, groups))
Mte = L.member([facts[i] for i in te]).astype(bool); yte = y[te]; covered = np.zeros(len(te), bool); out = []
for r in rk:
    lits = [inv[s.strip()] for s in r['rule'].split(' ⊓ ')]
    fire = Mte[:, lits].all(1)
    out.append(dict(rank=r['rank'], rule=r['rule'], train_prec=r['train_prec'], test_fires=int(fire.sum()),
                    test_prec=float(yte[fire].mean()) if fire.any() else None, new_test_malware=int((fire & (yte == 1) & ~covered).sum())))
    covered |= fire
json.dump(out, open(f'ranked_fold0_{FEATS}.json', 'w'), indent=1, ensure_ascii=False)
for o in out[:6]: print(o)
