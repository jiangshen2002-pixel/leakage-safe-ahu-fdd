from __future__ import annotations

import argparse, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.linear_model import LogisticRegression

from enb110d_common import (load_config, load_dataset, internal_indices, external_indices,
    fit_scaler, transform, make_external_partition, binary_metrics, expected_calibration_error, set_seed)
from enb110d_models import (Classifier, DomainHead, build_encoder, coral_loss, mmd_loss,
    grad_reverse, class_conditional_alignment)


def parse_args():
    p=argparse.ArgumentParser()
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--methods',default='lr,mlp,cnn1d,gru,coral,mmd,dann,ccalign,corrgcn_coral')
    return p.parse_args()


def build_adjacency(X_train, top_k=8):
    # Source-train only graph. Window-level means reduce temporal pseudo-replication.
    z=np.asarray(X_train,dtype=np.float32).mean(1)
    C=np.corrcoef(z,rowvar=False)
    C=np.nan_to_num(np.abs(C),nan=0.0,posinf=0.0,neginf=0.0)
    np.fill_diagonal(C,0.0)
    A=np.zeros_like(C,dtype=np.float32)
    for i in range(C.shape[0]):
        idx=np.argpartition(C[i],-top_k)[-top_k:]
        A[i,idx]=C[i,idx]
    A=np.maximum(A,A.T); A+=np.eye(A.shape[0],dtype=np.float32)
    d=A.sum(1); inv=np.power(np.maximum(d,1e-8),-0.5)
    A=(inv[:,None]*A)*inv[None,:]
    return torch.tensor(A,dtype=torch.float32)


def make_loader(X,y=None,batch=256,shuffle=False):
    tx=torch.from_numpy(np.asarray(X,dtype=np.float32))
    if y is None:
        ds=TensorDataset(tx)
    else:
        ds=TensorDataset(tx,torch.from_numpy(np.asarray(y,dtype=np.int64)))
    return DataLoader(ds,batch_size=batch,shuffle=shuffle,num_workers=0,pin_memory=True)


@torch.no_grad()
def predict(model,X,device,batch=512,return_embedding=False):
    model.eval(); ps=[]; zs=[]
    for (xb,) in make_loader(X,None,batch,False):
        xb=xb.to(device,non_blocking=True); logits,z=model(xb)
        ps.append(torch.softmax(logits,1)[:,1].cpu().numpy())
        if return_embedding: zs.append(z.cpu().numpy())
    p=np.concatenate(ps)
    return (p,np.concatenate(zs)) if return_embedding else p


def choose_threshold(y,p):
    grid=np.linspace(0.1,0.9,161)
    vals=[binary_metrics(y,p,t)['macro_f1'] for t in grid]
    return float(grid[int(np.argmax(vals))])


def train_source(model,Xtr,ytr,Xv,yv,device,epochs,batch,lr):
    counts=np.bincount(ytr,minlength=2).astype(float)
    w=counts.sum()/np.maximum(2*counts,1)
    crit=nn.CrossEntropyLoss(weight=torch.tensor(w,dtype=torch.float32,device=device))
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=1e-4)
    loader=make_loader(Xtr,ytr,batch,True)
    best=None; best_f=-1; patience=8; bad=0
    t0=time.perf_counter(); torch.cuda.reset_peak_memory_stats() if device.type=='cuda' else None
    for ep in range(epochs):
        model.train()
        for xb,yb in loader:
            xb=xb.to(device,non_blocking=True); yb=yb.to(device,non_blocking=True)
            opt.zero_grad(set_to_none=True); logits,_=model(xb); loss=crit(logits,yb); loss.backward(); opt.step()
        pv=predict(model,Xv,device,batch*2); f=binary_metrics(yv,pv)['macro_f1']
        if f>best_f+1e-5:
            best_f=f; best={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}; bad=0
        else:
            bad+=1
            if bad>=patience and epochs>10: break
    if best is not None: model.load_state_dict(best)
    sec=time.perf_counter()-t0
    peak=(torch.cuda.max_memory_allocated()/1024**2) if device.type=='cuda' else 0.0
    return model,sec,peak


def train_uda(method,model,Xs,ys,Xt,Xv,yv,device,epochs,batch,lr,weight,pseudo_conf):
    counts=np.bincount(ys,minlength=2).astype(float); w=counts.sum()/np.maximum(2*counts,1)
    crit=nn.CrossEntropyLoss(weight=torch.tensor(w,dtype=torch.float32,device=device))
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=1e-4)
    dh=DomainHead(model.head.in_features).to(device) if method=='dann' else None
    if dh is not None: opt=torch.optim.AdamW(list(model.parameters())+list(dh.parameters()),lr=lr,weight_decay=1e-4)
    ls=make_loader(Xs,ys,batch,True); lt=make_loader(Xt,None,batch,True)
    best=None; best_f=-1; bad=0; patience=8
    t0=time.perf_counter(); torch.cuda.reset_peak_memory_stats() if device.type=='cuda' else None
    for ep in range(epochs):
        model.train(); it_t=iter(lt)
        for xb,yb in ls:
            try: (xt,)=next(it_t)
            except StopIteration: it_t=iter(lt); (xt,)=next(it_t)
            xb=xb.to(device,non_blocking=True); yb=yb.to(device,non_blocking=True); xt=xt.to(device,non_blocking=True)
            opt.zero_grad(set_to_none=True)
            lslog,zs=model(xb); ltlog,zt=model(xt); loss=crit(lslog,yb)
            if method=='coral': loss=loss+weight*coral_loss(zs,zt)
            elif method=='mmd': loss=loss+weight*mmd_loss(zs,zt)
            elif method=='dann':
                alpha=2/(1+np.exp(-10*(ep+1)/epochs))-1
                ds=dh(grad_reverse(zs,float(alpha))); dt=dh(grad_reverse(zt,float(alpha)))
                dlab_s=torch.zeros(len(zs),dtype=torch.long,device=device); dlab_t=torch.ones(len(zt),dtype=torch.long,device=device)
                loss=loss+weight*(nn.functional.cross_entropy(ds,dlab_s)+nn.functional.cross_entropy(dt,dlab_t))/2
            elif method=='ccalign': loss=loss+weight*class_conditional_alignment(zs,yb,zt,ltlog,pseudo_conf)
            else: raise ValueError(method)
            loss.backward(); opt.step()
        pv=predict(model,Xv,device,batch*2); f=binary_metrics(yv,pv)['macro_f1']
        if f>best_f+1e-5:
            best_f=f; best={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}; bad=0
        else:
            bad+=1
            if bad>=patience and epochs>10: break
    if best is not None: model.load_state_dict(best)
    sec=time.perf_counter()-t0; peak=(torch.cuda.max_memory_allocated()/1024**2) if device.type=='cuda' else 0.0
    return model,sec,peak


def save_prediction(outpath,idx,meta,y,p,seed,method,threshold,role):
    d=meta.iloc[idx].copy().reset_index(drop=True)
    d['global_index']=idx; d['y_true']=np.asarray(y[idx],dtype=int); d['prob_fault']=p
    d['pred']=(p>=threshold).astype(int); d['seed']=seed; d['method']=method; d['threshold']=threshold; d['evaluation_role']=role
    d.to_csv(outpath,index=False)


def main():
    args=parse_args(); cfg=load_config(); b=load_dataset(cfg,mmap=True,verify_sha=True)
    out=cfg['output_path']/'02_core_models'; out.mkdir(parents=True,exist_ok=True)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    epochs=cfg['epochs_smoke'] if args.smoke else cfg['epochs_full']; seeds=cfg['seeds'][:1] if args.smoke else cfg['seeds']
    methods=[m.strip() for m in args.methods.split(',') if m.strip()]
    tri=internal_indices(b,cfg,'train'); vai=internal_indices(b,cfg,'val'); tei=internal_indices(b,cfg,'test')
    mean,std=fit_scaler(b.X,tri); np.savez(out/'scaler_internal_train_only.npz',mean=mean,std=std)
    Xtr=transform(b.X,tri,mean,std); Xv=transform(b.X,vai,mean,std); Xte=transform(b.X,tei,mean,std)
    ytr=np.asarray(b.y[tri],dtype=int); yv=np.asarray(b.y[vai],dtype=int); yte=np.asarray(b.y[tei],dtype=int)
    adjacency=build_adjacency(Xtr,cfg['graph_top_k'])
    torch.save(adjacency,out/'source_train_corr_graph.pt')
    rows=[]

    # Logistic baseline once; deterministic and source-only.
    if 'lr' in methods:
        clf=LogisticRegression(max_iter=3000,class_weight='balanced',solver='liblinear',C=1.0)
        t0=time.perf_counter(); clf.fit(Xtr.reshape(len(Xtr),-1),ytr); sec=time.perf_counter()-t0
        pv=clf.predict_proba(Xv.reshape(len(Xv),-1))[:,1]; thr=choose_threshold(yv,pv)
        pt=clf.predict_proba(Xte.reshape(len(Xte),-1))[:,1]; m=binary_metrics(yte,pt,thr); m['ece']=expected_calibration_error(yte,pt)
        rows.append({'seed':-1,'method':'lr','domain':'internal_test','support_fraction':0.0,'train_sec':sec,'peak_gpu_mb':0.0,'threshold':thr,**m})
        save_prediction(out/'pred__lr__internal_test.csv',tei,b.meta,b.y,pt,-1,'lr',thr,'internal_test')
        for d in cfg['external_domains']:
            ei=external_indices(b,d); Xe=transform(b.X,ei,mean,std); pe=clf.predict_proba(Xe.reshape(len(Xe),-1))[:,1]; me=binary_metrics(np.asarray(b.y[ei],int),pe,thr); me['ece']=expected_calibration_error(np.asarray(b.y[ei],int),pe)
            rows.append({'seed':-1,'method':'lr','domain':d,'support_fraction':0.0,'train_sec':sec,'peak_gpu_mb':0.0,'threshold':thr,**me})
            save_prediction(out/f'pred__lr__{d}.csv',ei,b.meta,b.y,pe,-1,'lr',thr,'zero_shot_external')

    # Deep source-only baselines.
    for model_name in [m for m in ['mlp','cnn1d','gru'] if m in methods]:
        for seed in seeds:
            set_seed(seed)
            enc=build_encoder(model_name,110,cfg['hidden_dim'],cfg['dropout']).to(device); model=Classifier(enc,cfg['hidden_dim']).to(device)
            model,sec,peak=train_source(model,Xtr,ytr,Xv,yv,device,epochs,cfg['batch_size'],cfg['learning_rate'])
            pv=predict(model,Xv,device); thr=choose_threshold(yv,pv)
            pt=predict(model,Xte,device); mm=binary_metrics(yte,pt,thr); mm['ece']=expected_calibration_error(yte,pt)
            rows.append({'seed':seed,'method':model_name,'domain':'internal_test','support_fraction':0.0,'train_sec':sec,'peak_gpu_mb':peak,'threshold':thr,**mm})
            save_prediction(out/f'pred__{model_name}__seed{seed}__internal_test.csv',tei,b.meta,b.y,pt,seed,model_name,thr,'internal_test')
            if model_name=='gru':
                torch.save({'state_dict':model.state_dict(),'threshold':thr,'seed':seed,'mean':mean,'std':std,'config':cfg},out/f'checkpoint__gru__seed{seed}.pt')
            for d in cfg['external_domains']:
                ei=external_indices(b,d); Xe=transform(b.X,ei,mean,std); pe=predict(model,Xe,device); me=binary_metrics(np.asarray(b.y[ei],int),pe,thr); me['ece']=expected_calibration_error(np.asarray(b.y[ei],int),pe)
                rows.append({'seed':seed,'method':model_name,'domain':d,'support_fraction':0.0,'train_sec':sec,'peak_gpu_mb':peak,'threshold':thr,**me})
                save_prediction(out/f'pred__{model_name}__seed{seed}__{d}__zero_shot.csv',ei,b.meta,b.y,pe,seed,model_name,thr,'zero_shot_external')

    # UDA comparisons use ONLY unlabeled chronological target support; labels are hidden until query evaluation.
    uda_methods=[m for m in ['coral','mmd','dann','ccalign','corrgcn_coral'] if m in methods]
    frac=float(cfg['primary_support_fraction'])
    for domain in cfg['external_domains']:
        part=make_external_partition(b,domain,frac,cfg['external_gap_windows'])
        sup=part[part.external_role=='support']['global_index'].to_numpy(dtype=int)
        qry=part[part.external_role=='query']['global_index'].to_numpy(dtype=int)
        Xt=transform(b.X,sup,mean,std); Xq=transform(b.X,qry,mean,std); yq=np.asarray(b.y[qry],int)
        for method in uda_methods:
            for seed in seeds:
                set_seed(seed)
                if method=='corrgcn_coral':
                    enc=build_encoder('corrgcn',110,cfg['hidden_dim'],cfg['dropout'],adjacency.to(device)).to(device); train_method='coral'; report_name='corrgcn_coral'
                else:
                    enc=build_encoder('cnn1d',110,cfg['hidden_dim'],cfg['dropout']).to(device); train_method=method; report_name=method
                model=Classifier(enc,cfg['hidden_dim']).to(device)
                model,sec,peak=train_uda(train_method,model,Xtr,ytr,Xt,Xv,yv,device,epochs,cfg['batch_size'],cfg['learning_rate'],cfg['uda_weight'],cfg['pseudo_confidence'])
                pv=predict(model,Xv,device); thr=choose_threshold(yv,pv)
                pq=predict(model,Xq,device); mm=binary_metrics(yq,pq,thr); mm['ece']=expected_calibration_error(yq,pq)
                rows.append({'seed':seed,'method':report_name,'domain':domain,'support_fraction':frac,'support_n':len(sup),'query_n':len(qry),'train_sec':sec,'peak_gpu_mb':peak,'threshold':thr,**mm})
                save_prediction(out/f'pred__{report_name}__seed{seed}__{domain}__support{int(frac*100):02d}.csv',qry,b.meta,b.y,pq,seed,report_name,thr,'uda_query')

    df=pd.DataFrame(rows); df.to_csv(out/'core_model_results_long.csv',index=False)
    # Mean/SD across five deep seeds; LR remains a single deterministic row.
    num=[c for c in ['macro_f1','normal_f1','fault_f1','balanced_accuracy','pr_auc','roc_auc','brier','ece','train_sec','peak_gpu_mb'] if c in df]
    agg=df.groupby(['method','domain','support_fraction'],dropna=False)[num].agg(['mean','std','count'])
    agg.columns=['__'.join(c).strip('_') for c in agg.columns]; agg.reset_index().to_csv(out/'core_model_results_summary.csv',index=False)
    print(df.groupby(['method','domain'])['macro_f1'].agg(['mean','std','count']).to_string())
    print('CORE MODEL RUN COMPLETE')

if __name__=='__main__': main()
