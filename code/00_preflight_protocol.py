from pathlib import Path
import json
import numpy as np
import pandas as pd

from enb110d_common import load_config, load_dataset, internal_indices, external_indices, fit_scaler, make_external_partition, sha256

cfg = load_config()
b = load_dataset(cfg, mmap=True, verify_sha=True)
out = cfg['output_path'] / '00_preflight'
out.mkdir(parents=True, exist_ok=True)

expected_splits = {'train':34465,'val':6709,'test':6997,'external_test':609,'gap':9704}
actual = b.meta['strict_split'].value_counts().to_dict()
if actual != expected_splits:
    raise RuntimeError(f'Split mismatch: {actual}')

cross_group = int(b.meta.groupby('group_id')['strict_split'].nunique().gt(1).sum())
if cross_group != 0:
    raise RuntimeError(f'{cross_group} groups cross frozen splits')

train_idx = internal_indices(b,cfg,'train')
val_idx = internal_indices(b,cfg,'val')
test_idx = internal_indices(b,cfg,'test')
mean,std = fit_scaler(b.X, train_idx)
np.savez(out/'internal_train_only_scaler.npz', mean=mean, std=std, n_train=len(train_idx))

rows=[]
for d in cfg['external_domains']:
    for frac in cfg['support_fractions']:
        p=make_external_partition(b,d,frac,cfg['external_gap_windows'])
        p.to_csv(out/f"partition__{d.replace('/','_')}__support_{int(frac*100):02d}.csv",index=False)
        rec={'domain':d,'support_fraction':frac}
        for role in ['support','gap','query']:
            q=p[p.external_role==role]
            rec[f'n_{role}']=len(q)
            if 'binary_label' in q.columns:
                rec[f'normal_{role}']=int((q.binary_label==0).sum())
                rec[f'fault_{role}']=int((q.binary_label==1).sum())
        rows.append(rec)
pd.DataFrame(rows).to_csv(out/'external_partition_summary.csv',index=False)

summary={
 'status':'PASS',
 'X_shape':list(b.X.shape),
 'X_dtype':str(b.X.dtype),
 'y_shape':list(b.y.shape),
 'y_dtype':str(b.y.dtype),
 'split_counts':actual,
 'cross_split_group_count':cross_group,
 'internal_train_n':len(train_idx),'internal_val_n':len(val_idx),'internal_test_n':len(test_idx),
 'external_counts':{d:int(len(external_indices(b,d))) for d in cfg['external_domains']},
 'scaler_fit_rule':'internal domains AND strict_split=train only',
 'support_selection_rule':'within each already-held-out external file/run, deterministic earliest windows are support; at least one intervening window is embargoed and enlarged if required for raw-row disjointness; no target labels are used for partitioning',
 'primary_support_fraction':cfg['primary_support_fraction'],
 'support_fractions':cfg['support_fractions'],
 'review_budgets':cfg['review_budgets'],
 'seeds':cfg['seeds']
}
(out/'FROZEN_REVISION_PROTOCOL.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
print(json.dumps(summary,indent=2))
print('PRE-FLIGHT PASS')
