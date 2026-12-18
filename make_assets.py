"""Build every figure and table of the paper directly from the experiment result files.
Usage: python make_assets.py <out_dir>   (writes <out_dir>/figures/*.pdf and <out_dir>/tables/*.tex)"""
import json, os, sys, numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = sys.argv[1]; os.makedirs(f'{OUT}/figures', exist_ok=True); os.makedirs(f'{OUT}/tables', exist_ok=True)
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Liberation Serif', 'TeX Gyre Termes', 'DejaVu Serif'], 'mathtext.fontset': 'stix',
                     'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8, 'legend.fontsize': 7.5,
                     'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'pdf.fonttype': 42, 'ps.fonttype': 42,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#52514e',
                     'axes.linewidth': 0.6, 'grid.color': '#e4e3df', 'grid.linewidth': 0.5})
# validated categorical slots (fixed order) + text tokens
C = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100']; INK = '#0b0b0b'; INK2 = '#52514e'
HATCH = ['', '////', '....']
FEATS = {'all': 'All features', 'dynamic': 'Dynamic-only (techniques removed)'}
numbers = {}

# ------------------------------------------------------------------ representation x model grid
ROWS = [('flat', 'LR', 'Flat binary', 'LR'), ('flat', 'MLP', 'Flat binary', 'MLP'), ('flat', 'tree', 'Flat binary', 'Tree'),
        ('flat', 'MLP + swap-aug', 'Flat binary', 'MLP + swap aug.'),
        ('lattice_all', 'LR', 'Full lattice', 'LR'), ('lattice_all', 'MLP', 'Full lattice', 'MLP'), ('lattice_all', 'tree', 'Full lattice', 'Tree'),
        ('lattice_coarse', 'LR', 'Coarse lattice', 'LR'), ('lattice_coarse', 'MLP', 'Coarse lattice', 'MLP'), ('lattice_coarse', 'tree', 'Coarse lattice', 'Tree'),
        ('graph', 'R-GCN', 'KG (graph)', 'R-GCN'), ('graph', 'R-GCN − TBox edges', 'KG (graph)', 'R-GCN w/o TBox edges'),
        ('graph', 'R-GCN + swap-aug', 'KG (graph)', 'R-GCN + swap aug.'),
        ('certified', 'rules', 'Coarse lattice', 'Certified rules (ours)')]
VIEWS = ['clean', 'swap_any', 'swap_seen', 'dropout30']


def grid(feats):
    df = pd.DataFrame(json.load(open(f'results4_{feats}.json')))
    df = df[df.model != 'lattice rules (proposed)']  # neural-DNF variant is not part of this paper
    er = pd.DataFrame(json.load(open(f'eval_rules_{feats}.json')))
    er = er[er.pool == 'certified'].assign(rep='certified', model='rules')
    df = pd.concat([df[['rep', 'model', 'view', 'fold', 'f1']], er[['rep', 'model', 'view', 'fold', 'f1']]])
    pf = df.groupby(['rep', 'model', 'view', 'fold']).f1.mean().reset_index()
    mean = pf.groupby(['rep', 'model', 'view']).f1.mean().unstack('view')
    sd = pf[pf.view == 'clean'].groupby(['rep', 'model']).f1.std()
    return mean, sd


G = {f: grid(f) for f in FEATS}
numbers['grid'] = {f: {f'{r}|{m}': {v: round(float(G[f][0].loc[(r, m), v]), 3) for v in VIEWS} for r, m, _, _ in ROWS} for f in FEATS}

fig, axes = plt.subplots(1, 2, figsize=(7.16, 3.55), sharey=True)
ylab = [f'{a} · {b}' for _, _, a, b in ROWS]; yy = np.arange(len(ROWS))[::-1]; h = 0.26
for ax, f in zip(axes, FEATS):
    mean = G[f][0]
    for k, (v, name) in enumerate([('swap_any', 'Swap to any sibling'), ('swap_seen', 'Swap to seen sibling'), ('dropout30', 'Delete 30% of facts')]):
        d = [mean.loc[(r, m), v] - mean.loc[(r, m), 'clean'] for r, m, _, _ in ROWS]
        ax.barh(yy + (1 - k) * h, d, height=h * 0.92, color=C[k], hatch=HATCH[k], edgecolor='white', linewidth=0.4, label=name)
        z = [i for i, x in enumerate(d) if abs(x) < 5e-4]  # exact zero: draw a marker so 'no change' is visible
        ax.plot([0] * len(z), yy[z] + (1 - k) * h, marker='|', ls='none', color=C[k], ms=5, mew=1.6)
    ax.axvline(0, color=INK2, lw=0.6)
    for i, (r, m, _, _) in enumerate(ROWS):
        ax.text(0.012, yy[i], f"{mean.loc[(r, m), 'clean']:.3f}", va='center', ha='left', fontsize=6.8, color=INK2)
    for sep in [3.5, 6.5, 9.5, 12.5]:
        ax.axhline(len(ROWS) - 1 - sep, color='#d6d5d0', lw=0.5, ls='-')
    ax.set_xlim(-0.33, 0.07); ax.set_xticks([-0.3, -0.2, -0.1, 0]); ax.grid(axis='x')
    ax.set_title(FEATS[f], color=INK, loc='left'); ax.set_xlabel('Change in F1 relative to clean test data')
axes[0].set_yticks(yy); axes[0].set_yticklabels(ylab)
axes[1].text(0.012, len(ROWS) - 0.35, 'clean F1', fontsize=6.5, color=INK2, ha='left')
axes[0].text(0.012, len(ROWS) - 0.35, 'clean F1', fontsize=6.5, color=INK2, ha='left')
h1, l1 = axes[0].get_legend_handles_labels()
fig.legend(h1, l1, loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(0.6, -0.01))
fig.tight_layout(rect=(0, 0.05, 1, 1)); fig.savefig(f'{OUT}/figures/robustness.pdf', bbox_inches='tight'); plt.close(fig)


def fmt_d(x):
    return '$0.000$' if abs(x) < 5e-4 else f'${x:+.3f}$'.replace('+', '{+}').replace('-', '{-}')


lines = []
for r, m, a, b in ROWS:
    cells = []
    for f in FEATS:
        mean, sd = G[f]
        row = mean.loc[(r, m)]
        cells.append(f"{row['clean']:.3f} & {fmt_d(row['swap_any'] - row['clean'])} & {fmt_d(row['swap_seen'] - row['clean'])} & {fmt_d(row['dropout30'] - row['clean'])}")
    lines.append(f"{a} & {b} & " + ' & '.join(cells) + r' \\')
    if (r, m) in [('flat', 'MLP + swap-aug'), ('lattice_all', 'tree'), ('lattice_coarse', 'tree'), ('graph', 'R-GCN + swap-aug')]:
        lines.append(r'\midrule')
open(f'{OUT}/tables/grid.tex', 'w').write('\n'.join(lines) + '\n\\bottomrule\n')

# ------------------------------------------------------------------ certified covering vs other literal pools (theta = 0.6)
pool_name = {'certified': 'Certified (coarse)', 'lattice': 'Full lattice', 'flat': 'Flat'}
lines = []
for f in FEATS:
    r6 = pd.DataFrame(json.load(open(f'results6_{f}.json'))['results'])
    er = pd.DataFrame(json.load(open(f'eval_rules_{f}.json')))
    erm = er.groupby(['pool', 'view', 'fold']).f1.mean().groupby(['pool', 'view']).mean().unstack('view')
    lines.append(r'\multicolumn{9}{l}{\emph{' + FEATS[f] + r'}}\\')
    for p in ['flat', 'lattice', 'certified']:
        s = r6[(r6.pool == p) & (abs(r6.theta - 0.6) < 1e-9)].mean(numeric_only=True)
        name = pool_name[p] if p != 'certified' else r'\textbf{Certified (coarse)}'
        lines.append(f"{name} & {s.n_rules:.1f} & {s.prec:.3f} & {s.rec:.3f} & {s.f1:.3f} & {erm.loc[p, 'swap_any']:.3f} & {erm.loc[p, 'swap_seen']:.3f} & {s.stab_swap:.3f} & {s.stab_dropout30:.3f}" + r' \\')
        numbers.setdefault('covering', {}).setdefault(f, {})[p] = dict(rules=round(s.n_rules, 1), prec=round(s.prec, 3), rec=round(s.rec, 3), f1=round(s.f1, 3),
                                                                     f1_swap_any=round(erm.loc[p, 'swap_any'], 3), f1_swap_seen=round(erm.loc[p, 'swap_seen'], 3),
                                                                     f1_drop=round(erm.loc[p, 'dropout30'], 3), stab_swap=round(s.stab_swap, 3), stab_drop=round(s.stab_dropout30, 3))
    if f == 'all': lines.append(r'\midrule')
open(f'{OUT}/tables/covering.tex', 'w').write('\n'.join(lines) + '\n\\bottomrule\n')

# ------------------------------------------------------------------ theta dial
fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.1), sharey=True)
for ax, f in zip(axes, FEATS):
    r6 = pd.DataFrame(json.load(open(f'results6_{f}.json'))['results'])
    t = r6[r6.pool == 'certified'].groupby('theta')[['prec', 'rec', 'f1']].mean()
    numbers.setdefault('theta', {})[f] = t.round(3).to_dict()
    for k, (col, name, mk) in enumerate([('prec', 'Precision', 'o'), ('rec', 'Recall', 's'), ('f1', 'F1', '^')]):
        ax.plot(t.index, t[col], color=C[k], lw=2, marker=mk, ms=4.5, mec='white', mew=0.8, label=name)
        ax.text(t.index[-1] + 0.006, t[col].iloc[-1], name, color=INK2, va='center', fontsize=7)
    ax.set_xlim(0.58, 1.0); ax.set_ylim(0, 1); ax.grid(axis='y')
    ax.set_xlabel(r'Precision threshold $\theta$ (training)'); ax.set_title(FEATS[f], loc='left', color=INK)
axes[0].set_ylabel('Held-out score'); axes[0].legend(loc='lower left', frameon=False, ncol=3)
fig.tight_layout(); fig.savefig(f'{OUT}/figures/theta.pdf', bbox_inches='tight'); plt.close(fig)

# ------------------------------------------------------------------ rule budget curve (greedy marginal-recall ranking)
fig, ax = plt.subplots(figsize=(3.45, 2.2))
j = json.load(open('rerank_results6_all.json')); cv = pd.DataFrame(j['curves']); K = int(cv.k.max()); rows = []
for fo, g in cv.groupby('fold'):
    g = g.set_index('k').reindex(range(1, K + 1)).ffill(); g['fold'] = fo; rows.append(g.reset_index())
cv = pd.concat(rows).groupby('k')[['prec', 'rec', 'f1']].mean()
numbers['budget'] = cv.round(3).to_dict()
for k, (col, name, mk) in enumerate([('prec', 'Precision', 'o'), ('rec', 'Recall', 's'), ('f1', 'F1', '^')]):
    ax.plot(cv.index, cv[col], color=C[k], lw=2, marker=mk, ms=4, mec='white', mew=0.8, label=name)
ax.axvline(4, color=INK2, lw=0.7, ls='--'); ax.text(4.2, 0.08, 'top-4 rules', color=INK2, fontsize=7)
ax.set_ylim(0, 1); ax.set_xlim(0.5, K + 0.5); ax.set_xticks(range(1, K + 1)); ax.grid(axis='y')
ax.set_xlabel('Number of ranked rules kept'); ax.set_ylabel('Held-out score'); ax.legend(loc='lower right', frameon=False)
fig.tight_layout(); fig.savefig(f'{OUT}/figures/budget.pdf', bbox_inches='tight'); plt.close(fig)

# ------------------------------------------------------------------ ranked rules, fold 0
def tex_rule(s):
    s = s.replace('∃', r'\exists ').replace('⊓', r'\sqcap')
    s = s.replace('performedTechnique', r'\mathit{performedTechnique}').replace('performedAction', r'\mathit{performedAction}')
    for r in ['accessedRegistryKey', 'openedRegistryKey', 'queriedRegistryKey', 'accessedFile', 'openedFile', 'createdFile']:
        s = s.replace(r, r'\mathit{' + r + '}')
    s = s.replace('ran.', r'\mathit{ran}.')
    for c in ['ExecutionHijackingRegistryKey', 'SystemCoreFile', 'PublicUserDataFile', 'ThreadHandling', 'LibraryHandling',
              'SynchronizationPrimitivesHandling', 'DiskManagement']:
        s = s.replace(c, r'\mathsf{' + c + '}')
    import re
    s = re.sub(r'(T\d{4}(\.\d{3})?|TA\d{4}Technique)', lambda m: r'\mathsf{' + m.group(1) + '}', s)
    return '$' + s + '$'


lines = []
for f in FEATS:
    rk = json.load(open(f'ranked_fold0_{f}.json'))[:4]
    lines.append(r'\multicolumn{5}{l}{\emph{' + FEATS[f] + r'}}\\')
    for r in rk:
        tp = '--' if r['test_prec'] is None else f"{r['test_prec']:.2f}"
        lines.append(f"{r['rank']} & {tex_rule(r['rule'])} & {r['train_prec']:.2f} & {r['test_fires']} ({r['new_test_malware']}) & {tp}" + r' \\')
    if f == 'all': lines.append(r'\midrule')
open(f'{OUT}/tables/toprules.tex', 'w').write('\n'.join(lines) + '\n\\bottomrule\n')
json.dump(numbers, open(f'{OUT}/numbers.json', 'w'), indent=1, default=float)
print('ok')
