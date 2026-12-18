"""EL concept lattice over the MAECO-Lite TBox and exact (closed under subsumption) membership.

Every candidate literal is a positive EL class expression about a Sample:
  A:<C>          ∃ran.∃performedAction.C          (ran = executedIn ∘ hadChild*)
  T:<C>          ∃performedTechnique.C
  R:<role>:<C>   ∃ran.∃<role>RegistryKey.C        (role ∈ queried, opened ⊑ accessed)
  F:<role>:<C>   ∃ran.∃<role>File.C               (role ∈ created, opened, written ⊑ accessed)
  P:spawnsChild  ∃ran.∃hadChild.Process
Membership of a sample in a lattice concept is computed exactly by upward closure, which is what an
EL reasoner entails for these expressions (verified separately with HermiT in verify.py).
"""
import numpy as np

TOP = {'A': 'maec:Action', 'T': 'maec:Technique'}


def ancestors(c, parent):
    out, stack = set(), [c]
    while stack:
        x = stack.pop()
        if x in out: continue
        out.add(x); stack.extend(parent.get(x, []))
    return out


def depth(c, parent):
    ps = parent.get(c, [])
    return 0 if not ps else 1 + min(depth(p, parent) for p in ps)


def sample_atoms(f, ent_class):
    """Asserted (most specific) atoms of one sample: list of (family, role, class)."""
    atoms = set()
    for p in f['procs']:
        for a in p['actions']: atoms.add(('A', None, a))
        for role, k in p['reg']:
            for c in ent_class.get(k, ['maec:WindowsRegistryKey']): atoms.add(('R', role, c))
        for role, k in p['files']:
            for c in ent_class.get(k, ['maec:File']): atoms.add(('F', role, c))
    for t in f['techs']: atoms.add(('T', None, t))
    if f['children']: atoms.add(('P', None, 'spawnsChild'))
    return atoms


def closure(atom, parent):
    fam, role, c = atom
    if fam == 'P': return {'P:spawnsChild'}
    cs = ancestors(c, parent)
    if fam in 'AT': return {f'{fam}:{x}' for x in cs}
    roles = [role, 'accessed']
    return {f'{fam}:{r}:{x}' for r in roles for x in cs}


class Lattice:
    def __init__(self, data):
        self.parent, self.ent = data['parent'], data['ent_class']
        names, leaf = set(), set()
        for f in data['facts']:
            for a in sample_atoms(f, self.ent):
                names |= closure(a, self.parent); leaf.add(self.atom_name(a))
        # drop trivial tops (Action/Technique are 'has any trace' literals; kept as they are positive EL)
        self.names = sorted(names); self.idx = {n: i for i, n in enumerate(self.names)}
        self.leaf = np.array([n in leaf for n in self.names])
        self.cost = np.array([self._cost(n) for n in self.names])
        # concept-level subsumption: anc[i] = indices of strict ancestors of concept i
        self.anc = [sorted(self.idx[x] for x in self._concept_anc(n) if x in self.idx and x != n) for n in self.names]
        self.par = [sorted(self.idx[x] for x in self._concept_par(n) if x in self.idx) for n in self.names]
        # family tops ('has any action/technique/file/registry access') only measure trace volume -> excluded from rules
        TOPS = ('maec:Action', 'maec:Technique', 'maec:File', 'maec:WindowsRegistryKey')
        self.allowed = np.array([not n.endswith(TOPS) for n in self.names])

    def atom_name(self, a):
        fam, role, c = a
        return 'P:spawnsChild' if fam == 'P' else (f'{fam}:{c}' if fam in 'AT' else f'{fam}:{role}:{c}')

    def _split(self, n):
        parts = n.split(':', 1); fam = parts[0]
        if fam == 'P': return fam, None, None
        if fam in 'AT': return fam, None, parts[1]
        role, c = parts[1].split(':', 1); return fam, role, c

    def _concept_par(self, n):
        fam, role, c = self._split(n)
        if fam == 'P': return set()
        ps = set(self.parent.get(c, []))
        if fam in 'AT': return {f'{fam}:{p}' for p in ps}
        out = {f'{fam}:{role}:{p}' for p in ps}
        if role != 'accessed': out.add(f'{fam}:accessed:{c}')
        return out

    def _concept_anc(self, n):
        out, stack = set(), [n]
        while stack:
            x = stack.pop()
            if x in out: continue
            out.add(x); stack.extend(self._concept_par(x))
        return out

    def _cost(self, n):
        """Specificity cost in [0,1]: 0 = most general (top of its family), 1 = deepest."""
        fam, role, c = self._split(n)
        if fam == 'P': return 0.5
        dep = depth(c, self.parent)
        maxd = {'A': 2, 'T': 3}.get(fam, 3)
        base = min(dep / maxd, 1.0)
        return base if fam in 'AT' else 0.5 * base + (0.5 if role != 'accessed' else 0.0)

    def member(self, facts, flat=False):
        """Exact membership matrix (n_samples x n_concepts). flat=True -> asserted atoms only (no subsumption)."""
        M = np.zeros((len(facts), len(self.names)), dtype=np.float32)
        for i, f in enumerate(facts):
            for a in sample_atoms(f, self.ent):
                ns = {self.atom_name(a)} if flat else closure(a, self.parent)
                for x in ns:
                    j = self.idx.get(x)
                    if j is not None: M[i, j] = 1
        return M

    def pretty(self, j):
        fam, role, c = self._split(self.names[j])
        c = c.replace('maec:', '') if c else c
        if fam == 'A': return f'∃ran.∃performedAction.{c}'
        if fam == 'T': return f'∃performedTechnique.{c}'
        if fam == 'R': return f'∃ran.∃{role}RegistryKey.{c}'
        if fam == 'F': return f'∃ran.∃{role}File.{c}'
        return '∃ran.∃hadChild.Process'
