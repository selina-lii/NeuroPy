"""Are CA3→CA1 synap_late hits sharp (synapse-like) or broad (shared drive)? Peak fits on a sample vs the CA1→CA3 control."""
import numpy as np, pandas as pd
from neuropy.analyses.ms_connectivity import open_project
from neuropy.analyses.peak_fit import fit_peaks

N = 400
nd, cd, sd = open_project('001695')
hits = []
for k in cd.ptr:
    if not k.type_label().startswith('E'):
        continue
    n = nd.neurons_for(k); area, nt = n.metadata['cell_area'], np.asarray(n.neuron_type)
    a = sd.rule_results(k, 'all').arrays
    passed = np.asarray(a['synap_late.passed']) & ~np.isnan(a['synap_late.value'])
    for r, t in zip(*np.nonzero(passed)):
        if r != t and nt[r] == 'pyr' and {area[r], area[t]} <= {'CA1', 'CA3'}:
            hits.append((k, int(r), int(t), f'{area[r]}→{area[t]}'))
rng = np.random.default_rng(0)
rows = []
for pair in ('CA3→CA1', 'CA1→CA3', 'CA1→CA1', 'CA3→CA3'):
    pool = [h for h in hits if h[3] == pair]
    for i in rng.choice(len(pool), min(N, len(pool)), replace=False):
        k, r, t, _ = pool[i]
        d = cd.ccg_for(k.change(resolution='highres'))
        f = fit_peaks(d.ccg[0][r, t], d.ccg_null[0][r, t], d.conf.duration / (d.ccg.shape[-1] - 1))
        m = next((p for p in f.mono if p.confident), None) if f else None
        rows.append(dict(pair=pair, type=k.type_label()[2:], fitted=f is not None, confident=m is not None,
                         center=m.center if m else np.nan, fwhm=m.fwhm if m else np.nan))
    print(pair, 'done', flush=True)
df = pd.DataFrame(rows)
df.to_csv('data/project_001695/synap_tally/ca3_ca1_peak_width.csv', index=False)
c = df[df.confident]
print(df.groupby('pair')[['fitted', 'confident']].mean().round(3).to_markdown())
print(c.groupby('pair').agg(n=('fwhm', 'size'), lat_med=('center', 'median'), fwhm_med=('fwhm', 'median'),
                            sharp_lt1ms=('fwhm', lambda x: (x < 1).mean())).round(3).to_markdown())
