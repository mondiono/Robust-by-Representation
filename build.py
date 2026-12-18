"""Build a cleaned, name-agnostic representation of the MAECO-Lite dynamic KG.

Outputs data/clean.pkl with
  samples, y                       -- 1000 sample ids, 1 = malware (from examples.json)
  facts[i]                         -- per-sample facts (anonymous processes):
        procs: list of dict(actions=set(leaf action classes), reg=set(regkey ids), files=set(file ids))
        children: list of (parent_idx, child_idx) inside the sample (self-loops removed)
        techs: set(leaf technique classes asserted)
  tbox: parent map (named SubClassOf), class assertions for files / regkeys
"""
import json, sys, pickle, collections, xml.etree.ElementTree as ET

d = sys.argv[1]
NS = '{http://www.w3.org/2002/07/owl#}'
root = ET.parse(d + '/dataset.owl').getroot()
n = lambda x: x.get('abbreviatedIRI') or x.get('IRI')

cls = collections.defaultdict(set); T = []; parent = collections.defaultdict(set)
for c in root:
    t = c.tag[len(NS):]
    if t == 'ClassAssertion': cls[n(c[1])].add(n(c[0]))
    elif t == 'ObjectPropertyAssertion': T.append((n(c[1]), n(c[0]), n(c[2])))
    elif t == 'SubClassOf' and c[0].tag == NS + 'Class' and c[1].tag == NS + 'Class':
        parent[n(c[0])].add(n(c[1]))

ex = json.load(open(d + '/examples.json'))
samples = ['#' + s for s in ex['positive_examples']] + ['#' + s for s in ex['negative_examples']]
y = [1] * len(ex['positive_examples']) + [0] * len(ex['negative_examples'])
assert all('maec:Sample' in cls[s] for s in samples)

out = collections.defaultdict(lambda: collections.defaultdict(set))
for s, p, o in T: out[s][p].add(o)

def typ(ind):  # punned action / technique individual -> its class
    cs = cls.get(ind, set()); assert len(cs) == 1, (ind, cs); return next(iter(cs))

stats = collections.Counter(); facts = []
for s in samples:
    # process closure: executedIn, then hadChild*
    roots = sorted(out[s]['maec:executedIn']); seen = []; idx = {}; children = []
    stack = list(roots)
    while stack:
        p = stack.pop()
        if p in idx: continue
        idx[p] = len(seen); seen.append(p)
        stack.extend(sorted(out[p]['maec:hadChild']))
    for p in seen:
        for c in out[p]['maec:hadChild']:
            if c == p: stats['self_loops_removed'] += 1; continue
            children.append((idx[p], idx[c]))
    procs = []
    for p in seen:
        procs.append(dict(
            actions={typ(a) for a in out[p]['maec:performedAction']},
            reg={('queried', k) for k in out[p]['maec:queriedRegistryKey']} | {('opened', k) for k in out[p]['maec:openedRegistryKey']},
            files={('created', f) for f in out[p]['maec:createdFile']} | {('opened', f) for f in out[p]['maec:openedFile']}
                  | {('written', f) for f in out[p]['maec:writtenToFile']}))
    techs = {typ(t) for t in out[s]['maec:performedTechnique']}
    facts.append(dict(procs=procs, children=children, techs=techs))
    stats['procs'] += len(procs)

ent_class = {}
for (k, cs) in cls.items():
    if k.startswith('#C__') or k.startswith('#HK'): ent_class[k] = sorted(cs)

trace = [int(any(p['actions'] for p in f['procs']) or bool(f['techs'])) for f in facts]
print(dict(stats), '| trace-present: mal', sum(t for t, l in zip(trace, y) if l), 'ben', sum(t for t, l in zip(trace, y) if not l))
pickle.dump(dict(samples=samples, y=y, facts=facts, parent={k: sorted(v) for k, v in parent.items()},
                 ent_class=ent_class, trace=trace), open(d + '/clean.pkl', 'wb'))
