import json, sys, pandas as pd, numpy as np
for feats in sys.argv[1:]:
    j = json.load(open(f'rerank_{feats}.json')); cv = pd.DataFrame(j['curves'])
    K = int(cv.k.max()); rows = []
    for f, g in cv.groupby('fold'):
        g = g.set_index('k').reindex(range(1, K + 1)).ffill(); g['fold'] = f; rows.append(g.reset_index())
    cv = pd.concat(rows)
    print('=====', feats); print(cv.groupby('k')[['prec', 'rec', 'f1']].mean().round(3).T.to_string())
    s = pd.DataFrame(j['summary']); last = cv.groupby('fold').last()
    s['f1_ranked_subset'] = last['f1'].values; print(s.to_string(index=False)); print('mean', s[['n_rules', 'ranked_useful', 'f1_all', 'f1_ranked_subset']].mean().round(3).to_dict())
