import pickle, numpy as np, collections
from lattice import sample_atoms
d = pickle.load(open('data/clean.pkl','rb')); y=np.array(d['y']); F=d['facts']
noproc = [len(f['procs'])==0 for f in F]; noact=[not any(p['actions'] for p in f['procs']) for f in F]; hast=[bool(f['techs']) for f in F]
for lab in [1,0]:
    m=y==lab
    print('label',lab,'| techniques but NO process:',sum(a and b for a,b,l in zip(noproc,hast,y) if l==lab),
          '| techniques but no actions:',sum(a and b for a,b,l in zip(noact,hast,y) if l==lab))
# which techniques appear in samples with no process at all?
c=collections.Counter(t for f,n in zip(F,noproc) if n for t in f['techs']); print('top techs in no-process samples',c.most_common(12))
# technique counts with vs without process
for lab in [1,0]:
    a=[len(f['techs']) for f,n,l in zip(F,noproc,y) if n and l==lab]; b=[len(f['techs']) for f,n,l in zip(F,noproc,y) if not n and l==lab]
    print('label',lab,'mean #techs no-proc',np.mean(a) if a else None,'with-proc',np.mean(b))
# near duplicates
ent=d['ent_class']; S=[frozenset(sample_atoms(f,ent)) for f in F]
par=list(range(len(F)))
def find(i):
    while par[i]!=i: par[i]=par[par[i]]; i=par[i]
    return i
for i in range(len(F)):
    for j in range(i+1,len(F)):
        a,b=S[i],S[j]
        if a and b and len(a&b)/len(a|b)>=0.9: par[find(i)]=find(j)
g=[find(i) for i in range(len(F))]; cnt=collections.Counter(g)
big=[k for k,v in cnt.items() if v>1]
print('samples in near-dup clusters (Jaccard>=0.9):',sum(cnt[k] for k in big),'clusters',len(big),'largest',sorted(cnt.values())[-8:])
mixed=[k for k in big if len({y[i] for i in range(len(F)) if g[i]==k})>1]
print('clusters mixing malware+benign:',len(mixed),'samples in them',sum(cnt[k] for k in mixed))
print('identical atom sets:',sum(v for v in collections.Counter(S).values() if v>1))
pickle.dump(g,open('groups.pkl','wb'))
