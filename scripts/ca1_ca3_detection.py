"""Is CA1↔CA3 synap detection low for its pair count? Rates per region pair, stratified by expected coincidences and shank, plus peak lags."""
import numpy as np, pandas as pd
from neuropy.analyses.ms_connectivity import open_project

REGIONS = ('CA1', 'CA3')
WINDOW = 2e-3   # the synap window (1–3 ms): expected chance coincidences scale with it

nd, cd, sd = open_project('001695')
synap = {(str(k.session), k.type_label()): p for k, p in sd.rule_set_pairs('synap').items()}
screened = {(str(k.session), k.type_label()): k for k in cd.ptr}
rows = []
for k in nd.session_keys:
    s, n = str(k.session), nd.neurons_for(k)
    area, ntype, shank = n.metadata['cell_area'], np.asarray(n.neuron_type), np.asarray(n.shank_ids)
    rate, T = np.asarray(n.firing_rate, dtype=float), float(n.t_stop - n.t_start)
    for ct, tt in (('E PYR→PYR', 'pyr'), ('E PYR→INT', 'inter')):
        ptr_key = screened.get((s, ct))
        passed = synap.get((s, ct), set())
        on_ptr = cd.ptr[ptr_key].pair_set if ptr_key is not None else set()
        refs = np.flatnonzero((ntype == 'pyr') & np.isin(area, REGIONS))
        tgts = np.flatnonzero((ntype == tt) & np.isin(area, REGIONS))
        lo = cd.ccg_for(ptr_key) if passed else None
        for r in refs:
            for t in tgts:
                if r == t:
                    continue
                lag = np.nan
                if (r, t) in passed:
                    c = lo.ccg[0][r, t]
                    mid = len(c) // 2
                    lag = float(np.argmax(c[mid + 1: mid + 9]) + 1)   # ms, +1..+8
                rows.append(dict(session=s, type=ct[2:], pair=f'{area[r]}→{area[t]}',
                                 same_shank=bool(shank[r] == shank[t]),
                                 expected=rate[r] * rate[t] * T * WINDOW,
                                 screened=(r, t) in on_ptr, synap=(r, t) in passed, lag=lag))
df = pd.DataFrame(rows)
df.to_csv('data/project_001695/synap_tally/ca1_ca3_pair_detail.csv', index=False)

pct = lambda x: f'{100 * x.mean():.2f}%'
print('## detection by region pair\n')
print(df.groupby(['type', 'pair']).agg(pairs=('synap', 'size'), synap=('synap', 'sum'), rate=('synap', pct),
                                       screened=('screened', pct), median_expected=('expected', 'median')).to_markdown())
df['exp_bin'] = pd.qcut(df.expected, 5, labels=['q1 low', 'q2', 'q3', 'q4', 'q5 high'])
print('\n## rate vs expected coincidences (firing-rate control)\n')
print(df.pivot_table(index='exp_bin', columns=['type', 'pair'], values='synap', aggfunc=pct, observed=True).to_markdown())
print('\n## rate by shank\n')
print(df.pivot_table(index='same_shank', columns=['type', 'pair'], values='synap', aggfunc=pct).to_markdown())
print('\n## cross-region pairs per session\n')
print(df[df.pair.isin(['CA1→CA3', 'CA3→CA1'])].groupby('session').size().describe().round(0).to_markdown())
print('\n## peak lag of synap pairs (ms, lo-res)\n')
print(df[df.synap].groupby(['type', 'pair']).lag.describe()[['count', '25%', '50%', '75%']].to_markdown())

print('\n## population CCG excess, mean (ccg-null)/sqrt(null) per lag (lo-res, all pairs)\n')
acc = {}
for k in nd.session_keys:
    n = nd.neurons_for(k)
    area, ntype = n.metadata['cell_area'], np.asarray(n.neuron_type)
    for ct, tt in (('E PYR→PYR', 'pyr'), ('E PYR→INT', 'inter')):
        ptr_key = screened.get((str(k.session), ct))
        if ptr_key is None:
            continue
        d = cd.ccg_for(ptr_key)
        for a in REGIONS:
            for b in REGIONS:
                r = np.flatnonzero((ntype == 'pyr') & (area == a))
                t = np.flatnonzero((ntype == tt) & (area == b))
                c, nl = np.asarray(d.ccg[0][np.ix_(r, t)], float), np.asarray(d.ccg_null[0][np.ix_(r, t)], float)
                z = ((c - nl) / np.sqrt(np.maximum(nl, 1)))[r[:, None] != t[None, :]]
                s, m = acc.get((ct[2:], f'{a}→{b}'), (0, 0))
                acc[(ct[2:], f'{a}→{b}')] = (s + z.sum(0), m + len(z))
nb = len(next(iter(acc.values()))[0])
lags = np.arange(nb) - nb // 2
pop = pd.DataFrame({k: s / m for k, (s, m) in acc.items()}, index=lags).T
print(pop[[l for l in lags if -6 <= l <= 8]].round(3).to_markdown())
