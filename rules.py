"""Rule post-processing (redundancy removal, lattice lifting, pruning) and the sibling-substitution attack."""
import copy, random, numpy as np
from sklearn.metrics import f1_score
from models import rules_predict


def clean(rules, L, M, y):
    out = []
    for r in rules:
        rs = set(r)
        rs -= {a for c in r for a in L.anc[c]}  # C ⊑ D both selected -> D is implied
        rs = sorted(rs)
        if rs and M[:, rs].all(1).sum() > 0: out.append(rs)
    # drop duplicate rules
    return [list(x) for x in dict.fromkeys(tuple(r) for r in out)]


def _f1(rules, M, y): return f1_score(y, rules_predict(rules, M), zero_division=0)


def prune(rules, M, y, tol=0.005):
    rules = [list(r) for r in rules]; base = _f1(rules, M, y)
    changed = True
    while changed:
        changed = False
        for k in range(len(rules)):
            for c in list(rules[k]):
                cand = [r if i != k else [x for x in r if x != c] for i, r in enumerate(rules)]
                cand = [r for r in cand if r]
                f = _f1(cand, M, y)
                if f >= base - tol:
                    rules, base, changed = cand, max(base, f) if f > base else f, True
                    break
            if changed: break
        if not changed:  # try dropping whole rules
            for k in range(len(rules)):
                cand = rules[:k] + rules[k + 1:]
                f = _f1(cand, M, y)
                if f >= base - tol: rules, base, changed = cand, f, True; break
    return rules


def lift(rules, L, M, y, tol=0.01):
    """Replace a literal by a parent concept while the clause's train precision and the rule set's F1 hold."""
    rules = [list(r) for r in rules]; base = _f1(rules, M, y)
    def prec(r):
        fire = M[:, r].all(1); return (y[fire] == 1).mean() if fire.any() else 0
    changed = True
    while changed:
        changed = False
        for k, r in enumerate(rules):
            for c in r:
                for p in [q for q in L.par[c] if L.allowed[q]]:
                    nr = sorted(set(x for x in r if x != c) | {p})
                    cand = rules[:k] + [nr] + rules[k + 1:]
                    f = _f1(cand, M, y)
                    if prec(nr) >= prec(r) - tol and f >= base - tol / 2:
                        rules, base, changed = cand, f, True; break
                if changed: break
            if changed: break
    return rules


# ---------------------------------------------------------------- substitution attack
def children_map(parent):
    ch = {}
    for c, ps in parent.items():
        for p in ps: ch.setdefault(p, set()).add(c)
    return ch


def is_subtechnique(c): return '.' in c.split(':')[-1]


def perturb(facts, parent, mode, p=1.0, seed=0, pool=None):
    """mode: 'tech' swaps each sub-technique for a sibling sub-technique (same parent technique);
             'action' swaps each leaf action for a sibling action in the same MAEC behaviour category;
             'both'. Swaps are consistent within a sample and never collide with already-present facts."""
    rng = random.Random(seed); ch = children_map(parent); out = []
    for f in facts:
        f = copy.deepcopy(f)
        if mode in ('tech', 'both'):
            new = set(f['techs'])
            for t in sorted(f['techs']):
                if not is_subtechnique(t) or rng.random() > p: continue
                sib = sorted((ch.get(parent[t][0], set()) & pool if pool is not None else ch.get(parent[t][0], set())) - new - {t})
                if sib: new.discard(t); new.add(rng.choice(sib))
            f['techs'] = new
        if mode in ('action', 'both'):
            present = {a for pr in f['procs'] for a in pr['actions']}; swap = {}
            for a in sorted(present):
                if rng.random() > p: continue
                sib = sorted({s for s in ch.get(parent[a][0], set()) if not ch.get(s) and (pool is None or s in pool)} - present - set(swap.values()) - {a})
                if sib: swap[a] = rng.choice(sib)
            for pr in f['procs']: pr['actions'] = {swap.get(a, a) for a in pr['actions']}
        out.append(f)
    return out
