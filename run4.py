"""Representation x model robustness grid (grouped 5-fold CV, 949 trace-present samples).
Representations: flat binary (asserted facts only), lattice-all (closure over TBox, all levels),
lattice-coarse (category / parent-technique / tactic level), knowledge graph (R-GCN with/without TBox edges).
Perturbations: swap_any (any TBox sibling), swap_seen (only siblings observed in training), dropout30."""
import pickle, sys, json, time, copy, random, numpy as np, torch, warnings
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score, recall_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from lattice import Lattice, sample_atoms
from models import GraphSpace, train_rgcn, rgcn_proba, rules_predict
from rules import perturb
import run_helpers as H

warnings.filterwarnings('ignore'); torch.set_num_threads(1)
FEATS = sys.argv[1]
d = pickle.load(open('data/clean.pkl', 'rb')); groups_all = np.array(pickle.load(open('groups.pkl', 'rb')))
keep = np.where(np.array(d['trace']) == 1)[0]
facts = [copy.deepcopy(d['facts'][i]) for i in keep]
if FEATS == 'dynamic':
    for f in facts: f['techs'] = set()
d2 = dict(d, facts=facts); L = Lattice(d2); space = GraphSpace(d2)
space_noT = GraphSpace(d2); space_noT.schema_edges = dict(space.schema_edges, sub=[], super=[])  # graph without TBox subsumption
y = np.array(d['y'])[keep]; groups = groups_all[keep]
fam = np.array([n[0] for n in L.names]); cls = [n.split(':', 2)[-1] if n[0] in 'RF' else n.split(':', 1)[-1] for n in L.names]
coarse = np.array([L.allowed[j] and (fam[j] in 'RFP' or (fam[j] == 'A' and not L.leaf[j] and cls[j] != 'maec:Action')
                                     or (fam[j] == 'T' and '.' not in cls[j])) for j in range(len(L.names))])
REP = {'flat': (True, np.where(L.leaf)[0]), 'lattice_all': (False, np.arange(len(L.names))), 'lattice_coarse': (False, np.where(coarse)[0])}


def dropout(fs, p, seed):
    rng = random.Random(seed); out = []
    for f in fs:
        f = copy.deepcopy(f); f['techs'] = {t for t in sorted(f['techs']) if rng.random() > p}  # sorted: independent of set order
        for pr in f['procs']: pr['actions'] = {a for a in sorted(pr['actions']) if rng.random() > p}
        out.append(f)
    return out


def X(fs, rep):
    flat, c = REP[rep]; return L.member(fs, flat=flat)[:, c]


def tab_models():
    return {'LR': LogisticRegression(C=0.5, max_iter=3000), 'tree': DecisionTreeClassifier(max_depth=5, random_state=0),
            'MLP': MLPClassifier((128, 64), alpha=1e-3, max_iter=300, early_stopping=True, random_state=0)}


res = []
cv = StratifiedGroupKFold(5, shuffle=True, random_state=0)
for fold, (tr, te) in enumerate(cv.split(np.zeros(len(y)), y, groups)):
    t0 = time.time(); ftr = [facts[i] for i in tr]; fte = [facts[i] for i in te]
    seen = {a for f in ftr for a in [x[2] for x in sample_atoms(f, d['ent_class'])]}
    views = {('clean', 0): fte}
    for s in range(3):
        views[('swap_any', s)] = perturb(fte, d['parent'], 'both', p=1.0, seed=100 * fold + s)
        views[('swap_seen', s)] = perturb(fte, d['parent'], 'both', p=1.0, seed=100 * fold + s, pool=seen)
        views[('dropout30', s)] = dropout(fte, 0.3, 100 * fold + s)
    aug = ftr + perturb(ftr, d['parent'], 'both', p=0.5, seed=fold + 1) + perturb(ftr, d['parent'], 'both', p=0.5, seed=fold + 2)
    yaug = np.concatenate([y[tr]] * 3)
    P = {}
    for rep in REP:
        Xtr = X(ftr, rep)
        for mname, m in tab_models().items():
            m.fit(Xtr, y[tr]); P[(rep, mname)] = (lambda m, rep: lambda fs: m.predict(X(fs, rep)))(m, rep)
    mlp_aug = MLPClassifier((128, 64), alpha=1e-3, max_iter=300, early_stopping=True, random_state=0).fit(X(aug, 'flat'), yaug)
    P[('flat', 'MLP + swap-aug')] = lambda fs: mlp_aug.predict(X(fs, 'flat'))
    g = train_rgcn(space, ftr, y[tr], epochs=150, seed=fold); P[('graph', 'R-GCN')] = lambda fs: (rgcn_proba(g, space, fs) > .5).astype(int)
    gn = train_rgcn(space_noT, ftr, y[tr], epochs=150, seed=fold); P[('graph', 'R-GCN − TBox edges')] = lambda fs: (rgcn_proba(gn, space_noT, fs) > .5).astype(int)
    ga = train_rgcn(space, aug, yaug, epochs=150, seed=fold); P[('graph', 'R-GCN + swap-aug')] = lambda fs: (rgcn_proba(ga, space, fs) > .5).astype(int)
    pt = rgcn_proba(g, space, ftr); E = H.concept_emb(g, space, L, ftr); Mtr = L.member(ftr)
    rules = H.fit_rules(L, Mtr, y[tr], pt, E, 0.003, L.allowed, True, fold)
    P[('lattice_all', 'lattice rules (proposed)')] = lambda fs: rules_predict(rules, L.member(fs))
    for (view, s), fs in views.items():
        for (rep, mname), f in P.items():
            yp = f(fs)
            res.append(dict(feats=FEATS, fold=fold, view=view, seed=s, rep=rep, model=mname, f1=f1_score(y[te], yp, zero_division=0),
                            rec=recall_score(y[te], yp, zero_division=0), fpr=float(((yp == 1) & (y[te] == 0)).sum() / (y[te] == 0).sum())))
    print(f'fold {fold} {time.time() - t0:.0f}s', flush=True)
json.dump(res, open(f'results4_{FEATS}.json', 'w'), indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
