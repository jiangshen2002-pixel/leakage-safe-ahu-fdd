from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, wasserstein_distance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.decomposition import PCA

from enb110d_common import load_config, load_dataset, internal_indices, external_indices, fit_scaler, transform

cfg=load_config(); b=load_dataset(cfg,mmap=True,verify_sha=True)
out=cfg['output_path']/'01_domain_shift'; out.mkdir(parents=True,exist_ok=True)
train_idx=internal_indices(b,cfg,'train'); test_idx=internal_indices(b,cfg,'test')
mean,std=fit_scaler(b.X,train_idx)
X_src=transform(b.X,test_idx,mean,std)
y_src=np.asarray(b.y[test_idx],dtype=int)
meta_src=b.meta.iloc[test_idx].reset_index(drop=True)

# Window-level summaries avoid treating 12 within-window time steps as independent samples.
def summarize(X):
    return np.concatenate([X.mean(1),X.std(1)],axis=1)
S_src=summarize(X_src)

all_feature_rows=[]; domain_rows=[]; pca_rows=[]
for domain in cfg['external_domains']:
    idx=external_indices(b,domain)
    Xt=transform(b.X,idx,mean,std); yt=np.asarray(b.y[idx],dtype=int); mt=b.meta.iloc[idx].reset_index(drop=True)
    St=summarize(Xt)

    # Feature drift uses window mean for each of 110 features.
    sm=X_src.mean(1); tm=Xt.mean(1)
    for j,name in enumerate(b.features):
        a=sm[:,j]; c=tm[:,j]
        sd=np.sqrt((np.var(a,ddof=1)+np.var(c,ddof=1))/2.0)
        smd=float((np.mean(c)-np.mean(a))/sd) if sd>1e-12 else 0.0
        rec={'domain':domain,'feature':name,'wasserstein':float(wasserstein_distance(a,c)),
             'ks_stat':float(ks_2samp(a,c,method='auto').statistic),'smd':smd}
        for lab,labelname in [(0,'normal'),(1,'fault')]:
            aa=sm[y_src==lab,j]; cc=tm[yt==lab,j]
            rec[f'wasserstein_{labelname}']=float(wasserstein_distance(aa,cc)) if len(aa) and len(cc) else np.nan
            rec[f'ks_{labelname}']=float(ks_2samp(aa,cc).statistic) if len(aa) and len(cc) else np.nan
        all_feature_rows.append(rec)

    # Domain-classifier AUC with group-disjoint *and stratified* folds.
    # The previous GroupShuffleSplit could create a test fold containing only one
    # domain, yielding undefined AUC (the HIL smoke-run NaN).  We now determine the
    # largest feasible number of stratified group folds and reject invalid folds.
    Xd=np.vstack([S_src,St]); yd=np.r_[np.zeros(len(S_src),dtype=int),np.ones(len(St),dtype=int)]
    groups=np.r_[meta_src['group_id'].astype(str).to_numpy(), mt['group_id'].astype(str).to_numpy()]
    n_src_groups=len(np.unique(groups[yd==0])); n_tgt_groups=len(np.unique(groups[yd==1]))
    n_splits=min(5,n_src_groups,n_tgt_groups)
    aucs=[]; valid_folds=0
    if n_splits>=2:
        splitter=StratifiedGroupKFold(n_splits=n_splits,shuffle=True,random_state=2026)
        for tr,te in splitter.split(Xd,yd,groups):
            if len(np.unique(yd[tr]))<2 or len(np.unique(yd[te]))<2:
                continue
            clf=LogisticRegression(max_iter=2000,class_weight='balanced',solver='liblinear')
            clf.fit(Xd[tr],yd[tr])
            aucs.append(float(roc_auc_score(yd[te],clf.predict_proba(Xd[te])[:,1])))
            valid_folds += 1
    auc_mean=float(np.mean(aucs)) if aucs else np.nan
    auc_sd=float(np.std(aucs,ddof=1)) if len(aucs)>=2 else np.nan
    auc_status='ok' if aucs else 'not_estimable_group_disjoint'

    domain_rows.append({
        'domain':domain,'n':len(idx),'fault_prevalence':float(yt.mean()),
        'source_test_fault_prevalence':float(y_src.mean()),
        'label_shift_abs':float(abs(yt.mean()-y_src.mean())),
        'domain_classifier_auc_mean':auc_mean,
        'domain_classifier_auc_sd':auc_sd,
        'domain_classifier_valid_folds':valid_folds,
        'domain_classifier_n_splits_requested':n_splits,
        'domain_classifier_status':auc_status,
        'source_group_n':n_src_groups,'target_group_n':n_tgt_groups,
        'nonfinite_rate':float((~np.isfinite(Xt)).mean()),
        'extreme_abs_z_gt6_rate':float((np.abs(Xt)>6).mean()),
        'near_flat_window_feature_rate':float((Xt.std(1)<1e-6).mean())
    })

    # PCA coordinates for a transparent visualization; labels are not used to fit PCA.
    cap=min(4000,len(S_src)); rng=np.random.default_rng(2026)
    sidx=rng.choice(len(S_src),size=cap,replace=False) if len(S_src)>cap else np.arange(len(S_src))
    Z=np.vstack([S_src[sidx],St]); dom=np.array(['internal_test']*len(sidx)+[domain]*len(St))
    pc=PCA(n_components=2,random_state=2026).fit_transform(Z)
    for i in range(len(pc)):
        pca_rows.append({'domain':dom[i],'pc1':float(pc[i,0]),'pc2':float(pc[i,1]),'comparison_target':domain})

pd.DataFrame(all_feature_rows).to_csv(out/'feature_drift_110d.csv',index=False)
pd.DataFrame(domain_rows).to_csv(out/'domain_shift_summary.csv',index=False)
pd.DataFrame(pca_rows).to_csv(out/'pca_domain_coordinates.csv',index=False)

df=pd.DataFrame(all_feature_rows)
top=(df.assign(abs_smd=df.smd.abs()).sort_values(['domain','wasserstein'],ascending=[True,False]).groupby('domain').head(20))
top.to_csv(out/'top20_drift_features.csv',index=False)
print(pd.DataFrame(domain_rows).to_string(index=False))
print('DOMAIN SHIFT AUDIT PASS')
