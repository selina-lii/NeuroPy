"""Region × region tally of 'synap' pairs in 001695, per conn type and per session; writes CSVs."""
import os
import numpy as np, pandas as pd
from neuropy.analyses.ms_connectivity import open_project

OUT = 'data/project_001695/synap_tally'
TGT = {'E PYR→PYR': 'pyr', 'E PYR→INT': 'inter'}

nd, cd, sd = open_project('001695')
passed = sd.rule_set_pairs('synap')
rows, neurons = [], []
for k in nd.session_keys:
    n = nd.neurons_for(k)
    area, ntype = n.metadata['cell_area'], np.asarray(n.neuron_type)
    for a in sorted(set(area)):
        neurons.append(dict(session=k.session, region=a, pyr=int(((area == a) & (ntype == 'pyr')).sum()),
                            inter=int(((area == a) & (ntype == 'inter')).sum())))
    for ct, tt in TGT.items():
        pairs = next((p for pk, p in passed.items() if str(pk.session) == str(k.session) and pk.type_label() == ct), set())
        for a in sorted(set(area)):
            for b in sorted(set(area)):
                ref, tgt = (area == a) & (ntype == 'pyr'), (area == b) & (ntype == tt)
                rows.append(dict(session=k.session, conn_type=ct, ref=a, tgt=b,
                                 count=sum(area[r] == a and area[t] == b for r, t in pairs),
                                 possible=int(ref.sum() * tgt.sum() - (ref & tgt).sum())))
df, nr = pd.DataFrame(rows), pd.DataFrame(neurons)
os.makedirs(OUT, exist_ok=True)
df.to_csv(f'{OUT}/per_session_region_pairs.csv', index=False)
nr.to_csv(f'{OUT}/per_session_region_neurons.csv', index=False)

for ct in TGT:
    d = df[df.conn_type == ct].groupby(['ref', 'tgt'])[['count', 'possible']].sum()
    cnt, pos = d['count'].unstack(fill_value=0), d['possible'].unstack(fill_value=0)
    pct = (100 * cnt / pos.replace(0, np.nan)).round(2)
    cnt.to_csv(f'{OUT}/{ct[2:5]}-{ct[-3:]}_count.csv'.lower()); pct.to_csv(f'{OUT}/{ct[2:5]}-{ct[-3:]}_pct.csv'.lower())
    print(f'\n## {ct}  (total {int(cnt.values.sum())})\n'); print(cnt.to_markdown()); print(); print(pct.fillna('–').to_markdown())

print('\n## per session\n')
tot = df.groupby(['session', 'conn_type'])['count'].sum().unstack()
reg = nr.assign(n=nr.pyr + nr.inter).pivot(index='session', columns='region', values='n').fillna(0).astype(int)
print(tot.join(reg).to_markdown())
print('\n## sessions per region\n')
print(nr.groupby('region').session.nunique().to_markdown())
