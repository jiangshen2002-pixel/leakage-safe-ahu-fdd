from __future__ import annotations
import json
import numpy as np
import pandas as pd
from enb110d_common import load_config, load_dataset, make_external_partition

cfg=load_config(); b=load_dataset(cfg,mmap=True,verify_sha=True)
out=cfg['output_path']/'00b_external_partition_audit'; out.mkdir(parents=True,exist_ok=True)

# Historical sample-count evidence from the recovered legacy Cyber/HIL adapter tables.
# Used only as a lineage cross-check; class labels are NOT used by the partitioner.
legacy_ref={
 ('07_G36-Cyber',0.10):(40,8,328), ('07_G36-Cyber',0.20):(72,8,296),
 ('07_G36-Cyber',0.30):(112,8,256),('07_G36-Cyber',0.40):(152,8,216),
 ('07_G36-Cyber',0.50):(192,8,176),('08_G36-HIL',0.10):(24,5,204),
 ('08_G36-HIL',0.20):(45,5,183), ('08_G36-HIL',0.30):(70,5,158),
 ('08_G36-HIL',0.40):(94,5,134), ('08_G36-HIL',0.50):(118,5,110),
}

rows=[]; fail=[]
for domain in cfg['external_domains']:
    for frac in cfg['support_fractions']:
        frac=float(frac)
        part=make_external_partition(b,domain,frac,cfg['external_gap_windows'])
        sup=part[part.external_role=='support']; gap=part[part.external_role=='gap']; qry=part[part.external_role=='query']
        ys=np.asarray(b.y[sup.global_index.to_numpy(int)],int) if len(sup) else np.array([],int)
        yq=np.asarray(b.y[qry.global_index.to_numpy(int)],int) if len(qry) else np.array([],int)
        sn,sf=int((ys==0).sum()),int((ys==1).sum()); qn,qf=int((yq==0).sum()),int((yq==1).sum())

        raw_overlap=0; order_viol=0; missing_gap=0; role_file_viol=0
        for rel,g in part.groupby('relative_path',sort=False):
            s=g[g.external_role=='support']; e=g[g.external_role=='gap']; q=g[g.external_role=='query']
            if len(s):
                if not len(q): role_file_viol += 1
                if not len(e): missing_gap += 1
            if len(s) and len(q):
                if float(q.row_start.min()) <= float(s.row_end.max()): raw_overlap += 1
                if len(e) and not (float(s.row_start.max()) < float(e.row_start.min()) < float(q.row_start.min())):
                    order_viol += 1

        status='PASS'; reasons=[]
        if len(sup)==0: reasons.append('no_support')
        if len(qry)==0: reasons.append('no_query')
        if frac>0 and len(np.unique(ys))<2: reasons.append('support_single_class')
        if len(np.unique(yq))<2: reasons.append('query_single_class')
        if raw_overlap: reasons.append('raw_row_overlap')
        if order_viol: reasons.append('chronology_violation')
        if missing_gap: reasons.append('missing_embargo')
        if role_file_viol: reasons.append('support_episode_without_query')
        if reasons: status='FAIL'; fail.append((domain,frac,reasons))

        shared_groups=int(set(sup.group_id.astype(str)).intersection(set(qry.group_id.astype(str))).__len__()) if len(sup) and len(qry) else 0
        ref=legacy_ref.get((domain,round(frac,2)))
        legacy_match=(len(sup),len(gap),len(qry))==ref if ref is not None else np.nan
        rows.append({
            'domain':domain,'support_fraction_requested':frac,'support_fraction_actual':len(sup)/max(len(part),1),
            'support_n':len(sup),'gap_n':len(gap),'query_n':len(qry),
            'support_normal_n':sn,'support_fault_n':sf,'query_normal_n':qn,'query_fault_n':qf,
            'support_file_n':sup.relative_path.astype(str).nunique(),'gap_file_n':gap.relative_path.astype(str).nunique(),
            'query_file_n':qry.relative_path.astype(str).nunique(),'external_file_n':part.relative_path.astype(str).nunique(),
            'shared_frozen_group_n_expected':shared_groups,
            'raw_overlap_file_n':raw_overlap,'chronology_violation_file_n':order_viol,
            'missing_embargo_file_n':missing_gap,'support_episode_without_query_n':role_file_viol,
            'historical_count_reference_match':legacy_match,'status':status,'reason':'|'.join(reasons) if reasons else 'ok'
        })

df=pd.DataFrame(rows)
df.to_csv(out/'external_partition_audit.csv',index=False)
(out/'external_partition_protocol.json').write_text(json.dumps({
    'protocol':'within_file_chronological_window_embargo_v1_2',
    'label_blind_partition':True,
    'why_not_group_disjoint_inside_external_test':'In the recovered Cyber/HIL metadata, each independent external file is one frozen group. Requiring a second group-disjoint split would assign whole single-condition files to one role and collapse class support. Frozen group-disjointness is retained between internal development and external_test; commissioning support/query are instead separated within each already-held-out external episode by raw-row-safe temporal embargo.',
    'rule':'Within each independent relative_path: round(n_windows * support_fraction) earliest windows -> support; at least one following window -> embargo; remaining later windows -> query. Embargo expands automatically if needed until support/query raw rows are disjoint.',
    'window_len':cfg.get('window_len',12),'stride':cfg.get('stride',6),
    'minimum_embargo_windows':cfg['external_gap_windows'],
    'pass_requirement':'For every nonzero support fraction, aggregated support and query contain both classes; every support-bearing episode has an embargo and later query; support/query raw rows do not overlap; chronological ordering is preserved.'
},indent=2),encoding='utf-8')
print(df.to_string(index=False))
if fail: raise RuntimeError('EXTERNAL PARTITION AUDIT FAILED: '+repr(fail))
print('EXTERNAL PARTITION AUDIT PASS')
