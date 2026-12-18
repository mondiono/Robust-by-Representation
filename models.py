"""R-GCN over TBox+ABox (inductive, schema->instance message direction) and a subsumption-aware neural DNF head."""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from lattice import sample_atoms

REL = ['sub', 'super', 'action', 'tech', 'reg_queried', 'reg_opened', 'file_created', 'file_opened', 'file_written',
       'etype', 'ran', 'child_up', 'child_down']


class GraphSpace:
    """Fixed vocabulary of shared (schema + frequent entity) nodes; builds per-batch instance graphs."""

    def __init__(self, data, min_ent_freq=5):
        parent = data['parent']
        classes = set(parent) | {p for ps in parent.values() for p in ps}
        freq = {}
        for f in data['facts']:
            ents = {k for p in f['procs'] for _, k in p['reg'] | p['files']}
            for k in ents: freq[k] = freq.get(k, 0) + 1
        ents = sorted(k for k, c in freq.items() if c >= min_ent_freq)  # rare entities collapse to their class node
        self.shared = sorted(classes) + ents
        self.sid = {n: i for i, n in enumerate(self.shared)}
        self.data = data
        e = {r: [] for r in REL}
        for c, ps in parent.items():
            for p in ps:
                e['sub'].append((self.sid[c], self.sid[p])); e['super'].append((self.sid[p], self.sid[c]))
        for k in ents:
            for c in data['ent_class'].get(k, []): e['etype'].append((self.sid[c], self.sid[k]))
        self.schema_edges = e

    def ent_node(self, k, kind):
        if k in self.sid: return self.sid[k]
        cs = self.data['ent_class'].get(k, ['maec:WindowsRegistryKey' if kind == 'reg' else 'maec:File'])
        return self.sid[cs[0]]

    def build(self, facts):
        S = len(self.shared); n_s = len(facts)
        sample_node = list(range(S, S + n_s)); nxt = S + n_s
        e = {r: list(v) for r, v in self.schema_edges.items()}
        proc_nodes = []
        for i, f in enumerate(facts):
            base = nxt; nxt += len(f['procs'])
            for j, p in enumerate(f['procs']):
                pn = base + j; proc_nodes.append(pn)
                e['ran'].append((pn, sample_node[i]))
                for a in sorted(p['actions']): e['action'].append((self.sid[a], pn))
                for role, k in sorted(p['reg']): e['reg_' + role].append((self.ent_node(k, 'reg'), pn))
                for role, k in sorted(p['files']): e['file_' + role].append((self.ent_node(k, 'file'), pn))
            for a, b in sorted(f['children']):
                e['child_down'].append((base + a, base + b)); e['child_up'].append((base + b, base + a))
            for t in sorted(f['techs']): e['tech'].append((self.sid[t], sample_node[i]))
        ntype = torch.zeros(nxt, dtype=torch.long); ntype[S:S + n_s] = 1; ntype[S + n_s:] = 2
        edges = {r: torch.tensor(v, dtype=torch.long).T if v else torch.zeros(2, 0, dtype=torch.long) for r, v in e.items()}
        return dict(n=nxt, S=S, ntype=ntype, edges=edges, sample_idx=torch.tensor(sample_node))


class RGCN(nn.Module):
    def __init__(self, n_shared, dim=64, layers=3, dropout=0.2):
        super().__init__()
        self.emb = nn.Embedding(n_shared, dim); self.temb = nn.Embedding(3, dim)
        self.layers = nn.ModuleList([nn.ModuleDict({r: nn.Linear(dim, dim, bias=False) for r in REL} | {'self': nn.Linear(dim, dim)})
                                     for _ in range(layers)])
        self.drop = dropout; self.out = nn.Linear(dim, 1)

    def forward(self, g, return_h=False):
        S = g['S']
        h = torch.cat([self.emb.weight, self.temb(g['ntype'][S:])])
        for L in self.layers:
            agg = L['self'](h)
            for r, ei in g['edges'].items():
                if ei.shape[1] == 0: continue
                src, dst = ei
                deg = torch.zeros(g['n']).index_add_(0, dst, torch.ones_like(dst, dtype=torch.float))
                m = L[r](h[src]) / deg[dst].clamp(min=1).sqrt()[:, None]  # sqrt-normalised sum: keeps count signal
                agg = agg.index_add(0, dst, m)
            h = F.dropout(F.relu(agg), self.drop, self.training)
        logit = self.out(h[g['sample_idx']]).squeeze(-1)
        return (logit, h) if return_h else logit


def train_rgcn(space, facts_tr, y_tr, epochs=150, seed=0, lr=5e-3):
    torch.manual_seed(seed)
    g = space.build(facts_tr); y = torch.tensor(y_tr, dtype=torch.float)
    m = RGCN(len(space.shared)); opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=1e-4)
    for _ in range(epochs):
        m.train(); opt.zero_grad(); F.binary_cross_entropy_with_logits(m(g), y).backward(); opt.step()
    m.eval(); return m


@torch.no_grad()
def rgcn_proba(m, space, facts):
    return torch.sigmoid(m(space.build(facts))).numpy()


# ---------------------------------------------------------------- neural DNF over EL concepts
class LatticeDNF(nn.Module):
    """y = OR_k [ gate_k AND_{c selected in k} member(s, c) ];  literals are positive EL concepts (OWA-safe)."""

    def __init__(self, n_concepts, K=10, concept_emb=None, dim=32, seed=0, allowed=None):
        super().__init__()
        self.register_buffer('allowed', torch.ones(n_concepts) if allowed is None else torch.tensor(allowed, dtype=torch.float))
        g = torch.Generator().manual_seed(seed)
        self.b = nn.Parameter(torch.randn(K, n_concepts, generator=g) * 0.5 - 3.0)
        self.gate = nn.Parameter(torch.zeros(K))
        self.use_emb = concept_emb is not None
        if self.use_emb:
            self.register_buffer('E', torch.tensor(concept_emb, dtype=torch.float))
            self.q = nn.Parameter(torch.randn(K, dim, generator=g) * 0.1)
            self.W = nn.Linear(self.E.shape[1], dim, bias=False)

    def sel(self):
        logit = self.b
        if self.use_emb: logit = logit + self.q @ self.W(self.E).T  # GNN concept embeddings tie selections across the lattice
        return torch.sigmoid(logit) * self.allowed

    def forward(self, M):
        s = self.sel()  # K x C
        # soft AND in log space: prod_c (1 - s_kc (1 - m_c))
        log_clause = torch.log1p(-(s[None] * (1 - M[:, None, :])).clamp(max=1 - 1e-6)).sum(-1)  # N x K
        clause = torch.exp(log_clause) * torch.sigmoid(self.gate)[None]
        return 1 - torch.prod(1 - clause, dim=1).clamp(min=1e-6, max=1 - 1e-6)


def train_dnf(M, y, cost, teacher=None, concept_emb=None, allowed=None, K=10, epochs=600, lam_s=1e-3, lam_g=0.0, alpha=0.5, seed=0, lr=0.05):
    M = torch.tensor(M); y = torch.tensor(y, dtype=torch.float); cost = torch.tensor(cost, dtype=torch.float)
    m = LatticeDNF(M.shape[1], K, concept_emb, seed=seed, allowed=allowed); opt = torch.optim.Adam(m.parameters(), lr=lr)
    t = torch.tensor(teacher, dtype=torch.float) if teacher is not None else None
    for _ in range(epochs):
        opt.zero_grad(); p = m(M)
        loss = F.binary_cross_entropy(p, y)
        if t is not None: loss = loss + alpha * F.binary_cross_entropy(p, t)
        s = m.sel(); loss = loss + lam_s * s.sum() + lam_g * (s * cost[None]).sum()
        loss.backward(); opt.step()
    return m


def discretize(m, thr=0.5):
    s = m.sel().detach().numpy(); g = torch.sigmoid(m.gate).detach().numpy()
    return [sorted(np.where(s[k] > thr)[0].tolist()) for k in range(len(g)) if g[k] > thr and (s[k] > thr).any()]


def rules_predict(rules, M):
    if not rules: return np.zeros(len(M), dtype=int)
    return np.any([M[:, r].all(1) for r in rules], axis=0).astype(int)
