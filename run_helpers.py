import numpy as np
from models import train_dnf, discretize
from rules import clean, prune, lift


def concept_emb(m, space, L, facts):
    _, h = m(space.build(facts[:1]), return_h=True)
    h = h.detach().numpy(); E = np.zeros((len(L.names), h.shape[1]), dtype=np.float32)
    for j, n in enumerate(L.names):
        c = n.split(':', 2)[-1] if n[0] in 'RF' else n.split(':', 1)[-1]
        if c in space.sid: E[j] = h[space.sid[c]]
    return E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-6)


def fit_rules(L, Mtr, ytr, teacher, E, lam_g, allowed, use_lift, seed):
    dn = train_dnf(Mtr, ytr, L.cost, teacher=teacher, concept_emb=E, allowed=allowed, lam_g=lam_g, seed=seed, epochs=400)
    r = clean(discretize(dn), L, Mtr, ytr); r = prune(r, Mtr, ytr)
    if use_lift: r = clean(lift(r, L, Mtr, ytr), L, Mtr, ytr)
    return r
