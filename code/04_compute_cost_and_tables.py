from __future__ import annotations

import argparse,time,json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression

from enb110d_common import load_config,load_dataset,internal_indices,fit_scaler,transform,make_external_partition,temporal_median
from enb110d_models import Classifier,build_encoder


def parse_args():
    p=argparse.ArgumentParser()
    p.add_argument('--smoke',action='store_true')
    return p.parse_args()


def load_model(path,device,cfg):
    obj=torch.load(path,map_location=device,weights_only=False)
    m=Classifier(build_encoder('gru',110,cfg['hidden_dim'],cfg['dropout']),cfg['hidden_dim']).to(device)
    m.load_state_dict(obj['state_dict']); m.eval(); return m

@torch.no_grad()
def infer(model,X,device,batch=512):
    ps=[]; zs=[]
    for i in range(0,len(X),batch):
        xb=torch.from_numpy(np.asarray(X[i:i+batch],dtype=np.float32)).to(device)
        lg,z=model(xb); ps.append(torch.softmax(lg,1)[:,1].cpu().numpy()); zs.append(z.cpu().numpy())
    return np.concatenate(ps),np.concatenate(zs)


def main():
    args=parse_args(); cfg=load_config(); b=load_dataset(cfg,mmap=True,verify_sha=True)
    out=cfg['output_path']/'04_cost_and_tables'; out.mkdir(parents=True,exist_ok=True)
    core=cfg['output_path']/'02_core_models'; supdir=cfg['output_path']/'03_support_ablation'
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tri=internal_indices(b,cfg,'train'); mean,std=fit_scaler(b.X,tri)
    frac=float(cfg['primary_support_fraction']); rows=[]
    seeds=cfg['seeds'][:1] if args.smoke else cfg['seeds']
    for d in cfg['external_domains']:
        part=make_external_partition(b,d,frac,cfg['external_gap_windows'])
        s=part[part.external_role=='support']; q=part[part.external_role=='query']
        si=s.global_index.to_numpy(int); qi=q.global_index.to_numpy(int)
        Xs=transform(b.X,si,mean,std); Xq=transform(b.X,qi,mean,std); ys=np.asarray(b.y[si],int)
        adapt_times=[]; infer_times=[]; smooth_times=[]; model_sizes=[]; probs=[]
        for seed in seeds:
            ck=core/f'checkpoint__gru__seed{seed}.pt'
            if not ck.exists():
                raise FileNotFoundError(f'Missing GRU checkpoint for requested mode: {ck}')
            model_sizes.append(ck.stat().st_size/1024**2)
            m=load_model(ck,device,cfg)
            # warmup
            if len(Xq): infer(m,Xq[:min(64,len(Xq))],device,64)
            if device.type=='cuda': torch.cuda.synchronize()
            t0=time.perf_counter(); ps,zs=infer(m,Xs,device); pq,zq=infer(m,Xq,device)
            if device.type=='cuda': torch.cuda.synchronize()
            infer_times.append(time.perf_counter()-t0)
            t1=time.perf_counter()
            if len(np.unique(ys))>=2:
                ad=LogisticRegression(C=.2,max_iter=2000,class_weight='balanced',solver='liblinear').fit(zs,ys)
                pa=ad.predict_proba(zq)[:,1]
            else: pa=pq
            adapt_times.append(time.perf_counter()-t1); probs.append(pa)
        p=np.mean(np.vstack(probs),axis=0)
        t2=time.perf_counter(); _=temporal_median(p,q.reset_index(drop=True),cfg['temporal_median_window']); smooth_times.append(time.perf_counter()-t2)
        rows.append({'domain':d,'support_fraction':frac,'support_n':len(si),'query_n':len(qi),
            'n_seed_models':len(seeds),'mean_model_size_mb':float(np.mean(model_sizes)),
            'mean_support_plus_query_encoder_inference_sec_per_seed':float(np.mean(infer_times)),
            'mean_target_adapter_fit_plus_query_sec_per_seed':float(np.mean(adapt_times)),
            'ensemble_temporal_smoothing_sec':float(np.mean(smooth_times)),
            'approx_query_latency_ms_per_window_per_seed':float(np.mean(infer_times)/max(len(si)+len(qi),1)*1000),
            'hardware':torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU'})
    pd.DataFrame(rows).to_csv(out/'deployment_computational_cost.csv',index=False)

    # Manuscript-ready summaries assembled from prior stages.
    core_csv=core/'core_model_results_long.csv'
    if core_csv.exists():
        df=pd.read_csv(core_csv)
        num=['macro_f1','normal_f1','fault_f1','balanced_accuracy','pr_auc','brier','ece']
        tab=df.groupby(['method','domain','support_fraction'])[num].agg(['mean','std','count'])
        tab.columns=['__'.join(x) for x in tab.columns]; tab.reset_index().to_csv(out/'TABLE_core_models_mean_sd.csv',index=False)
    ab=supdir/'support_fraction_and_ablation_results.csv'
    if ab.exists():
        adf=pd.read_csv(ab); adf.to_csv(out/'TABLE_support_sensitivity_ablation.csv',index=False)
    rv=supdir/'fixed_review_budget_results.csv'
    if rv.exists(): pd.read_csv(rv).to_csv(out/'TABLE_fixed_review_budgets.csv',index=False)

    protocol={
      'primary_claim_rule':'No query labels are used for preprocessing, model selection, support selection, calibration fitting, or review-budget selection.',
      'external_support_rule':'Cyber/HIL are first held out as frozen external domains. Within each independent external file/run, earliest windows are support, at least one subsequent window is embargoed (expanded if needed to eliminate raw-row overlap), and later windows are query. Partitioning is label-blind; support labels are revealed only for the declared limited-target adapter.',
      'uda_rule':'CORAL/MMD/DANN/CCAlign use target support features without target labels.',
      'review_rule':'Review budgets are pre-specified (0/10/20/30%); lowest-confidence windows from the adapter and smoothed probabilities are routed to review. No best-on-query review point is selected.',
      'ensemble_rule':'Mean probability across the five pre-declared random-seed GRU models.',
      'calibration_rule':'Calibration is audited with Brier score, ECE and reliability-bin tables. V1.3 does not fit a target-query calibration transform; the unstable support-only Platt stage from V1.2 is excluded from the primary pipeline.',
      'digital_twin_note':'These experiments validate a deployment-oriented FDD decision layer; they do not by themselves establish a continuously synchronized digital twin.'
    }
    (out/'REPORTING_PROTOCOL.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    print(pd.DataFrame(rows).to_string(index=False)); print('COST/TABLE STAGE COMPLETE')

if __name__=='__main__': main()
