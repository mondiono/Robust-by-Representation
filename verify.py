"""Independent check: encode each extracted rule as an OWL class and let HermiT retrieve its instances.

The verification ontology = original MAECO-Lite ABox+TBox, plus
  ran ⊒ executedIn,  ran ∘ hadChild ⊑ ran        (process-tree reachability)
  Rule_k ≡ Sample ⊓ <rule k body>
The reasoner's inferred members of Rule_k are compared with the coverage computed by the Python lattice.
"""
import json, sys, types
from owlready2 import get_ontology, ObjectProperty, Thing, sync_reasoner, default_world, PropertyChain

onto = get_ontology('file://' + sys.argv[1]).load()
fr = json.load(open('final_rules.json'))
MAEC = 'https://orbis-security.com/maeco#'
ns = onto.get_namespace(MAEC)
C = lambda name: default_world[MAEC + name.replace('maec:', '')]
P = lambda name: default_world[MAEC + name]
assert C('Sample') is not None and P('executedIn') is not None

with onto:
    class ran(ObjectProperty): pass
    P('executedIn').is_a.append(ran)
    ran.property_chain.append(PropertyChain([ran, P('hadChild')]))

    def lit(n):
        fam, rest = n.split(':', 1)
        if fam == 'A': return ran.some(P('performedAction').some(C(rest)))
        if fam == 'T': return P('performedTechnique').some(C(rest))
        if fam == 'P': return ran.some(P('hadChild').some(C('Process')))
        role, cls = rest.split(':', 1)
        prop = f'{role}RegistryKey' if fam == 'R' else f'{role}File'
        return ran.some(P(prop).some(C(cls)))

    rule_classes = []
    for k, r in enumerate(fr['rules']):
        rc = types.new_class(f'Rule_{k}', (Thing,))
        body = C('Sample')
        for n in r['concepts']: body = body & lit(n)
        rc.equivalent_to.append(body); rule_classes.append(rc)

sync_reasoner(infer_property_values=False, debug=0)
keep = set(s.lstrip('#') for s in fr['sample_ids'])
for k, (rc, r) in enumerate(zip(rule_classes, fr['rules'])):
    inst = {i.name for i in rc.instances()} & keep
    expected = r['covered_malware'] + r['covered_benign']
    print(f'Rule_{k}: HermiT instances={len(inst)}  python coverage={expected}  {"MATCH" if len(inst) == expected else "MISMATCH"}')
