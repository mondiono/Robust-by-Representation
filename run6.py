"""[run6: trained on TRUE LABELS, independent of any model]
Precision-guided sequential covering over EL concept literals, as an explanation layer of the swap-augmented R-GCN.
A literal is added to a rule only if it raises the rule's (Laplace) training precision; a rule is accepted once its training
precision >= theta with >= MIN_COV newly covered positives; covered positives are removed and the next rule starts.
Literal pools:  certified = coarse concepts only (provably invariant to TBox-sibling substitution),
                lattice   = every allowed lattice concept (may specialise down the hierarchy),
                flat      = asserted (leaf) facts only.
Targets = the R-GCN's decisions on the training fold (explanation), scored on the test fold against the R-GCN and the labels."""
import pickle, sys, json, time, copy, random, numpy as np, torch
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score, precision_score, recall_score
from lattice import Lattice
from models import GraphSpace, train_rgcn, rgcn_proba, rules_predict
from rules import perturb

torch.set_num_threads(1)
FEATS = sys.argv[1]; MIN_COV, MAX_LEN, MAX_RULES, BEAM = 5, 4, 40, 5
THETAS = [0.60, 0.70, 0.80, 0.85, 0.90, 0.95]
d = pickle.load(open('data/clean.pkl', 'rb')); groups_all = np.array(pickle.load(open('groups.pkl', 'rb')))
keep = np.where(np.array(d['trace']) == 1)[0]
facts = [copy.deepcopy(d['facts'][i]) for i in keep]
if FEATS == 'dynamic':
    for f in facts: f['techs'] = set()
d2 = dict(d, facts=facts); L = Lattice(d2); space = GraphSpace(d2)
y = np.array(d['y'])[keep]; groups = groups_all[keep]
fam = np.array([n[0] for n in L.names]); cls = [n.split(':', 2)[-1] if n[0] in 'RF' else n.split(':', 1)[-1] for n in L.names]
coarse = np.array([L.allowed[j] and (fam[j] in 'RFP' or (fam[j] == 'A' and not L.leaf[j] and cls[j] != 'maec:Action')
                                     or (fam[j] == 'T' and '.' not in cls[j])) for j in range(len(L.names))])
POOLS = {'certified': (False, np.where(coarse)[0]), 'lattice': (False, np.where(L.allowed)[0]), 'flat': (True, np.where(L.leaf & L.allowed)[0])}


def lap(p, n): return (p + 1) / (p + n + 2)


def learn_rule(X, pos, neg, cand, theta):
    """Beam search; each added literal must strictly raise Laplace precision. Returns (literals, train precision) or None."""
    beam = [((), np.ones(len(X), bool), 0.0)]; best = None
    for _ in range(MAX_LEN):
        nxt = []
        for lits, cov, prec in beam:
            for c in cand:
                if c in lits or any(c in L.anc[x] or x in L.anc[c] for x in lits): continue  # no redundant ancestor/descendant pairs
                nc = cov & X[:, c]; p, n = int((nc & pos).sum()), int((nc & neg).sum())
                if p < MIN_COV: continue
                pr = lap(p, n)
                if pr > prec + 1e-9: nxt.append((lits + (c,), nc, pr, p))
        if not nxt: break
        nxt.sort(key=lambda t: (t[2], t[3]), reverse=True)
        beam = [(a, b, c) for a, b, c, _ in nxt[:BEAM]]
        for lits, cov, pr, p in nxt[:BEAM]:
            pp, nn = int((cov & pos).sum()), int((cov & neg).sum()); raw = pp / max(pp + nn, 1)  # already-covered positives excluded
            if raw >= theta and (best is None or (raw, p) > (best[1], best[2])): best = (lits, raw, p)
        if best is not None: break  # shortest rule meeting theta
    return best


def covering(X, z, cand, theta):
    pos, neg = z == 1, z == 0; rules = []
    while len(rules) < MAX_RULES:
        r = learn_rule(X, pos, neg, cand, theta)
        if r is None: break
        rules.append(list(r[0])); pos = pos & ~X[:, list(r[0])].all(1)
    return rules


def dropout(fs, p, seed):
    rng = random.Random(seed); out = []
    for f in fs:
        f = copy.deepcopy(f); f['techs'] = {t for t in sorted(f['techs']) if rng.random() > p}  # sorted: independent of set order
        for pr in f['procs']: pr['actions'] = {a for a in sorted(pr['actions']) if rng.random() > p}
        out.append(f)
    return out


def expl(rules, X):
    return [frozenset(c for r in rules if X[i, r].all() for c in r) for i in range(len(X))]


def jac(a, b): return len(a & b) / len(a | b) if (a or b) else 1.0


res = []; curves = []
cv = StratifiedGroupKFold(5, shuffle=True, random_state=0)
for fold, (tr, te) in enumerate(cv.split(np.zeros(len(y)), y, groups)):
    t0 = time.time(); ftr = [facts[i] for i in tr]; fte = [facts[i] for i in te]
    ztr = y[tr]  # TRUE LABELS: no model involved
    views = {'clean': [fte]}
    views['swap'] = [perturb(fte, d['parent'], 'both', p=1.0, seed=100 * fold + s) for s in range(3)]
    views['dropout30'] = [dropout(fte, 0.3, 100 * fold + s) for s in range(3)]
    Z = {k: [y[te] for fs in v] for k, v in views.items()}  # stability over true-malware samples
    MV = {flat: {k: [L.member(fs, flat=flat).astype(bool) for fs in v] for k, v in views.items()} for flat in (False, True)}
    for pool, (flat, cand) in POOLS.items():
        Xtr = L.member(ftr, flat=flat).astype(bool)
        for theta in THETAS:
            rules = covering(Xtr, ztr, cand, theta)
            if pool == 'certified': assert all(coarse[c] for r in rules for c in r)  # certificate: every literal at/above swap level
            row = dict(feats=FEATS, fold=fold, pool=pool, theta=theta, n_rules=len(rules),
                       lits=float(np.mean([len(r) for r in rules])) if rules else 0.0,
                       rules=[[L.pretty(c) for c in r] for r in rules])
            X0, z0 = MV[flat]['clean'][0], Z['clean'][0]; p0 = rules_predict(rules, X0); e0 = expl(rules, X0)
            row.update(prec=precision_score(y[te], p0, zero_division=0), rec=recall_score(y[te], p0, zero_division=0),
                       f1=f1_score(y[te], p0, zero_division=0), fid_acc=float((p0 == z0).mean()), fid_f1=f1_score(z0, p0, zero_division=0),
                       prec_vs_model=precision_score(z0, p0, zero_division=0))
            for k in ['swap', 'dropout30']:
                f1s, stab = [], []
                for X1, z1 in zip(MV[flat][k], Z[k]):
                    p1 = rules_predict(rules, X1); e1 = expl(rules, X1); f1s.append(f1_score(y[te], p1, zero_division=0))
                    idx = [i for i in range(len(te)) if z0[i] == 1 and z1[i] == 1 and e0[i] and e1[i]]
                    stab.append(np.mean([jac(e0[i], e1[i]) for i in idx]) if idx else np.nan)
                row[f'f1_{k}'] = float(np.mean(f1s)); row[f'stab_{k}'] = float(np.nanmean(stab))
            res.append(row)
            if theta == 0.70:  # cumulative curve as rules are added (test fold)
                for k in range(1, len(rules) + 1):
                    pk = rules_predict(rules[:k], X0)
                    curves.append(dict(feats=FEATS, fold=fold, pool=pool, k=k, prec=precision_score(y[te], pk, zero_division=0),
                                       rec=recall_score(y[te], pk, zero_division=0), fid_f1=f1_score(z0, pk, zero_division=0)))
    print(f'fold {fold} {time.time() - t0:.0f}s', flush=True)
json.dump(dict(results=res, curves=curves), open(f'results6_{FEATS}.json', 'w'), indent=1, ensure_ascii=False,
          default=lambda o: o.item() if hasattr(o, 'item') else str(o))
