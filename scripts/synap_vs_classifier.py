"""CA1/CA3 pair counts in 001695: 'synap' vs classifier test2_9-14 best/good vs both, per conn type, per session and pooled."""
import os
import pandas as pd
from neuropy.analyses.ms_connectivity import open_project
from neuropy.classifier.run import apply_model

OUT = 'data/project_001695/synap_tally'
CLF, CLF_LABELS = 'test2_9-14', {'best', 'good'}
REGIONS = ('CA1', 'CA3')
TYPES = {'E PYR→PYR': 'pyr-pyr', 'E PYR→INT': 'pyr-int'}

nd, cd, sd = open_project('001695')
synap = {(str(k.session), k.type_label()): p for k, p in sd.rule_set_pairs('synap').items()}
out = apply_model(cd, CLF)
clf = {}
for r in out['rows']:
    if CLF_LABELS & set(r['labels']):
        clf.setdefault((str(r['key'].session), r['key'].type_label()), set()).add((int(r['ref']), int(r['tgt'])))

rows = []
for k in nd.session_keys:
    s = str(k.session)
    area = nd.neurons_for(k).metadata['cell_area']
    for ct, short in TYPES.items():
        sy, cl = synap.get((s, ct), set()), clf.get((s, ct))
        for a in REGIONS:
            for b in REGIONS:
                region = lambda ps: {p for p in ps if area[p[0]] == a and area[p[1]] == b}
                rs = region(sy)
                rows.append(dict(session=s, conn_type=short, pair=f'{a}→{b}', synap=len(rs),
                                 clf_best_good=None if cl is None else len(region(cl)),
                                 both=None if cl is None else len(rs & region(cl))))
df = pd.DataFrame(rows)
pooled = df.dropna().groupby(['conn_type', 'pair'])[['synap', 'clf_best_good', 'both']].sum().astype(int).reset_index()
pooled.insert(0, 'session', 'ALL sessions')
os.makedirs(OUT, exist_ok=True)
pd.concat([df, pooled]).to_csv(f'{OUT}/ca1_ca3_synap_vs_classifier.csv', index=False)

md = [f"# CA1/CA3: synap vs classifier {CLF} (best|good)\n",
      f"Classifier skipped (no readable hi-res): {', '.join(out['skipped']) or 'none'}\n"]
for sess, d in [*((s, df[df.session == s]) for s in df.session.unique()), ('ALL sessions', pooled)]:
    md.append(f"\n## {sess}\n")
    for short in TYPES.values():
        t = d[d.conn_type == short].set_index('pair')[['synap', 'clf_best_good', 'both']]
        md.append(f"\n**{short}**\n\n{t.astype('Int64').astype(str).replace('<NA>', '–').to_markdown()}\n")
open(f'{OUT}/ca1_ca3_synap_vs_classifier.md', 'w').write(''.join(md))
print(''.join(md[:2] + md[-3:]))
