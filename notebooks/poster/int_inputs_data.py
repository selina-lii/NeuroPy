"""Per-interneuron counts of 1111-labelled PYR inputs and its first→last quarter rate change, plus each session's labelled network, for NSD and SD."""
import json
import pathlib
import urllib.request

import numpy as np
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests

HERE = pathlib.Path(__file__).parent
BAPUN = pathlib.Path('~/Documents/ms_synchrony/bapun').expanduser()
CONDITIONS = {
    '': (('post_quarter01', 'post_quarter04'), {'RatK_Day2': 'RatK/Day2', 'RatN_Day2': 'RatN/Day2', 'RatR_Day1NSD': 'RatR/Day1NSD', 'RatS_Day2NSD': 'RatS/Day2NSD',
                                                'RatU_Day2NSD': 'RatU/RatUDay2NSD', 'RatV_Day1NSD': 'RatV/RatVDay1NSD', 'RatV_Day3NSD': 'RatV/RatVDay3NSD'}),
    '_sd': (('sd01', 'rs02'), {'RatJ_Day1': 'RatJ/Day1', 'RatK_Day1': 'RatK/Day1', 'RatN_Day1': 'RatN/Day1', 'RatR_Day2SD': 'RatR/Day2SD', 'RatS_Day3SD': 'RatS/Day3SD',
                                'RatU_Day1SD': 'RatU/RatUDay1SD', 'RatU_Day4SD': 'RatU/RatUDay4SD', 'RatV_Day2SD': 'RatV/RatVDay2SD'})}
LABELS = {'1111-increase': 'inc', '1111-decrease': 'dec', '1111-control': 'ctrl'}
BIN = 300.0
get = lambda u: json.load(urllib.request.urlopen('http://127.0.0.1:8765/api' + u, timeout=600))

for tag, ((first, last), files) in CONDITIONS.items():
    rows, nets = [], {}
    for s, sub in files.items():
        d = get(f'/session/{s}')
        nets[s] = dict(neurons=[dict(x=n['x'], y=n['y'], type=n['type'], id=n['id']) for n in d['neurons']], shanks=d['shanks'],
                       links=[dict(ref=l['ref'], tgt=l['tgt'], label=next(v for g, v in LABELS.items() if g in l['groups']))
                              for l in d['links'] if any(g in LABELS for g in l['groups'])])
        seg = {x['name']: x for x in get(f'/segments/{s}')['segments']}
        q1, q4 = seg[first], seg[last]
        nf = np.load(next((BAPUN / sub).glob('*.neurons.npy')), allow_pickle=True).item()
        train = dict(zip(nf['neuron_ids'].tolist(), nf['spiketrains']))
        counts = {}
        for l in d['links']:
            lab = next((v for g, v in LABELS.items() if g in l['groups']), None)   # inc/dec win over control
            if lab:
                counts.setdefault(l['tgt'], dict(inc=0, dec=0, ctrl=0))[lab] += 1
        for t, c in counts.items():
            n = d['neurons'][t]
            st = train[n['id']]
            bins = lambda q: np.histogram(st, np.arange(q['start'], q['stop'] + 1e-9, BIN))[0] / BIN
            a, b = bins(q1), bins(q4)
            rows.append(dict(session=s, id=n['id'], **c, r1=float(a.mean()), r4=float(b.mean()), p=float(mannwhitneyu(a, b).pvalue)))
    q = multipletests([r['p'] for r in rows], method='fdr_bh')[1]
    for r, x in zip(rows, q):
        r['q'] = float(x)
        r['rate'] = '' if x >= 0.05 else '+' if r['r4'] > r['r1'] else '-'
    (HERE / f'int_inputs{tag}.json').write_text(json.dumps(rows, indent=1))
    (HERE / f'int_network{tag}.json').write_text(json.dumps(nets))
    print(tag or 'nsd', len(rows), 'INTs;', sum(r['rate'] == '+' for r in rows), 'rate up,', sum(r['rate'] == '-' for r in rows), 'rate down')
