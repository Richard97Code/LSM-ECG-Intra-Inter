"""Aggregate saved predictions into manuscript Tables 1 and 3–8 and figure data.
Inputs: ZIP archive or directory containing all 195 NPZ predictions.
Outputs: CSV summaries and supporting quantities in the output directory (default: analysis/).
"""

import argparse
import io
import re
import subprocess
import sys
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd

SEEDS = [11, 23, 42, 77, 101]
SPLITS = [7, 42, 123, 999, 2026]
LEVELS = [0., .005, .01, .02, .05, .1, .25, .5, 1.]
CLASSES = ['N', 'SVEB', 'VEB']
GLOBAL = ['accuracy','balanced_accuracy','macro_precision','macro_specificity','macro_f1','weighted_f1','mcc']
CLASSWISE = [f'{m}_{c}' for c in CLASSES for m in ['Se','P','Sp','F1']]
METRICS = GLOBAL + CLASSWISE
EXPECTED = {f'E0_inter_L{s}' for s in SEEDS} | {f'E0_intra_L{s}_S{k}' for s in SEEDS for k in SPLITS} | {f'E1_leak{p:g}_L{s}' for p in LEVELS for s in SEEDS} | {f'E3_{a}_L{s}_F{f}' for a in ['intra','inter'] for s in SEEDS for f in range(12)}


def load_predictions(source):

    data = {}
    def add(name, raw):
        key = Path(name).stem
        if key not in EXPECTED:
            return
        if key in data:
            raise ValueError(f'Duplicate prediction: {key}')
        with np.load(io.BytesIO(raw), allow_pickle=False) as f:
            y, p, r = (f[k] for k in ['y_true','y_pred','patient'])
        if y.ndim != 1 or p.shape != y.shape or r.shape != y.shape or not len(y) or not np.isin(y,[0,1,2]).all() or not np.isin(p,[0,1,2]).all():
            raise ValueError(f'Invalid arrays: {key}')
        data[key] = (y.astype(int),p.astype(int),r.astype(str))
    if source.is_dir():
        for path in source.rglob('*.npz'):
            if path.stem in EXPECTED:
                add(path.name,path.read_bytes())
    else:
        with zipfile.ZipFile(source) as z:
            for name in z.namelist():
                if name.endswith('.npz') and Path(name).stem in EXPECTED:
                    add(name,z.read(name))
    if set(data) != EXPECTED:
        raise ValueError(f'Missing predictions: {sorted(EXPECTED-set(data))}')
    return data


def confusion(y,p):
    return np.bincount(3*y+p,minlength=9).reshape(3,3).astype(float)


def divide(a,b):
    return np.divide(a,b,out=np.zeros_like(a,dtype=float),where=b!=0)


def metrics(cm):
    n=cm.sum(); tp=cm.diagonal(); sup=cm.sum(1); pred=cm.sum(0)
    se=divide(tp,sup); pp=divide(tp,pred); sp=divide(n-sup-pred+tp,n-sup); f1=divide(2*tp,sup+pred)
    den=np.sqrt(max(n*n-pred@pred,0))*np.sqrt(max(n*n-sup@sup,0))
    out=dict(accuracy=tp.sum()/n,balanced_accuracy=se.mean(),macro_precision=pp.mean(),macro_specificity=sp.mean(),macro_f1=f1.mean(),weighted_f1=f1@sup/n,mcc=(n*tp.sum()-sup@pred)/den if den else 0.)
    for name, values in [('Se',se),('P',pp),('Sp',sp),('F1',f1)]:
        out.update({f'{name}_{c}':v for c,v in zip(CLASSES,values)})
    return out


def match_evaluation(a,b,tag):
    if not (np.array_equal(a[0],b[0]) and np.array_equal(a[2],b[2])):
        raise ValueError(f'Evaluation labels or record IDs differ: {tag}')


def save(df,out,name):
    df.to_csv(out/(name+'.csv'),index=False)


def stratum_counts(run):
    y,_,r=run
    return pd.DataFrame({'record':r,'class':y}).value_counts().sort_index()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('--out',type=Path,default=Path('analysis'))
    args=parser.parse_args(); out=args.out; out.mkdir(parents=True,exist_ok=True)
    data=load_predictions(args.source)
    cm={k:confusion(y,p) for k,(y,p,r) in data.items()}
    sc={k:metrics(v) for k,v in cm.items()}

    ds2=data['E0_inter_L11']; eval1=data['E1_leak0_L11']
    for s in SEEDS:
        match_evaluation(ds2,data[f'E0_inter_L{s}'],'E0 inter')
        for p in LEVELS: match_evaluation(eval1,data[f'E1_leak{p:g}_L{s}'],'E1')
    for k in SPLITS:
        for s in SEEDS: match_evaluation(data[f'E0_intra_L11_S{k}'],data[f'E0_intra_L{s}_S{k}'],'E0 intra')
    pool=stratum_counts(ds2).subtract(stratum_counts(eval1),fill_value=0).astype(int)
    if (pool<0).any(): raise ValueError('E1 evaluation is not a subset by stratum of DS2')
    pool=pool[pool>0]
    leaked={p:0 if p==0 else int(pool.sum()) if p==1 else sum(max(1,round(p*int(n))) for n in pool) for p in LEVELS}

    intra=cm['E0_intra_L11_S7'].sum(1).astype(int); inter=cm['E0_inter_L11'].sum(1).astype(int)
    if any(not np.array_equal(cm[f'E0_intra_L{s}_S{k}'].sum(1),intra) for s in SEEDS for k in SPLITS):
        raise ValueError('Intra test class counts differ across runs')
    counts=[]
    for protocol,partition,v in [('intra','train',intra),('intra','test',intra),('inter','DS1',2*intra-inter),('inter','DS2',inter)]:
        counts.append(dict(protocol=protocol,partition=partition,**dict(zip(CLASSES,v)),total=int(v.sum())))
    save(pd.DataFrame(counts),out,'table1_counts')

    rows=[]
    for k in sorted(data):
        seed=int(re.search(r'_L(\d+)',k)[1]); exp='E2' if k.startswith('E3') else k[:2]
        protocol='intra' if '_intra' in k else 'inter' if '_inter' in k else 'leak'
        row=dict(run=k,experiment=exp,protocol=protocol,liquid_seed=seed,n_test=int(cm[k].sum()))
        if exp=='E0' and protocol=='intra': row['split_seed']=int(k.split('_S')[-1])
        if exp=='E1': row.update(leak=float(k.split('leak')[1].split('_')[0])); row['n_leaked']=leaked[row['leak']]
        if exp=='E2': row['fold']=int(k.split('_F')[-1])
        rows.append(dict(**row,**sc[k]))
    runs=pd.DataFrame(rows); save(runs,out,'all_runs')

    e0=runs[runs.experiment=='E0'].groupby(['protocol','liquid_seed'],as_index=False)[METRICS].mean()
    save(e0,out,'E0_by_liquid_seed')
    summ=[]
    for m in METRICS:
        a=e0.loc[e0.protocol=='intra',m]; b=e0.loc[e0.protocol=='inter',m]; gap=a.mean()-b.mean()
        summ.append(dict(metric=m,intra_mean=a.mean(),intra_sd=a.std(ddof=1),inter_mean=b.mean(),inter_sd=b.std(ddof=1),delta=gap,relative_decrease_pct=100*gap/a.mean() if a.mean() else np.nan))
    summ=pd.DataFrame(summ)
    save(summ[summ.metric.isin(GLOBAL)],out,'table3_global')
    save(summ[summ.metric.isin(CLASSWISE)],out,'table4_classwise')

    for protocol in ['intra','inter']:
        agg=sum(v for k,v in cm.items() if k.startswith('E0_'+protocol))
        for suffix,mat in [('counts',agg),('row_normalised',divide(agg,agg.sum(1,keepdims=True)))]:
            save(pd.DataFrame(mat,columns=CLASSES).assign(reference=CLASSES)[['reference']+CLASSES],out,f'figure4_{protocol}_{suffix}')

    prior=inter/inter.sum(); adjusted=[]
    for k,v in cm.items():
        if k.startswith('E0_intra'):
            w=divide(v,v.sum(1,keepdims=True))*prior[:,None]*v.sum()
            adjusted.append(metrics(w))
    adj=pd.DataFrame(adjusted).mean(); ix=summ.set_index('metric'); selected=['accuracy','balanced_accuracy','macro_f1','mcc','Se_SVEB','P_SVEB','F1_SVEB','F1_VEB']
    save(pd.DataFrame([dict(metric=m,intra_observed=ix.loc[m,'intra_mean'],intra_DS2_priors=adj[m],inter=ix.loc[m,'inter_mean']) for m in selected]),out,'table5_prevalence')

    e1=runs[runs.experiment=='E1']; rr=[]
    for p in LEVELS:
        group=e1[e1.leak==p]; row=dict(leak=p,nominal_pct=p*100,n_leaked=leaked[p])
        for m in METRICS: row.update({m+'_mean':group[m].mean(),m+'_sd':group[m].std(ddof=1)})
        rr.append(row)
    e1=pd.DataFrame(rr); f=e1.F1_SVEB_mean; e1['gap_recovered_pct']=100*(f-f.iloc[0])/(f.iloc[-1]-f.iloc[0]); save(e1,out,'table6_leakage')

    subprocess.run([sys.executable,str(Path(__file__).with_name('analyse_paired_results.py')),str(args.source),'--out',str(out)],check=True)

    records=[]
    for s in SEEDS:
        y,p,r=data[f'E0_inter_L{s}']
        for record in np.unique(r):
            mask=r==record; v=confusion(y[mask],p[mask]); n=int(v[1].sum()); row=metrics(v)
            records.append(dict(liquid_seed=s,record=record,n=int(v.sum()),n_SVEB=n,n_VEB=int(v[2].sum()),tp_SVEB=int(v[1,1]),**row))
    rec=pd.DataFrame(records); save(rec,out,'per_record_metrics')
    per=rec.groupby('record',as_index=False).agg(n_SVEB=('n_SVEB','first'),sensitivity_mean=('Se_SVEB','mean'),sensitivity_sd=('Se_SVEB','std'))
    per.loc[per.n_SVEB==0,['sensitivity_mean','sensitivity_sd']]=np.nan
    per['share_pct']=100*per.n_SVEB/inter[1]
    per=per.sort_values(['n_SVEB','record'],ascending=[False,False]); save(per,out,'figure7_per_record')
    positive=per[per.n_SVEB>0]; top=positive.head(8); other=positive.iloc[8:]
    table=top.copy()
    for name,subset in [(f'Others ({len(other)} records)',rec[rec.record.isin(other.record)]),('Pooled',rec),('Pooled excluding 232',rec[rec.record!='232'])]:
        pooled=subset.groupby('liquid_seed')[['n_SVEB','tp_SVEB']].sum(); values=pooled.tp_SVEB/pooled.n_SVEB; support=int(pooled.n_SVEB.iloc[0]);
        row=dict(record=name,n_SVEB=support,share_pct=100*support/inter[1],sensitivity_mean=values.mean(),sensitivity_sd=values.std(ddof=1))
        table=pd.concat([table,pd.DataFrame([row])],ignore_index=True)
    save(table,out,'table8_per_record')

    extras={
        'E1_F1_SVEB_change_0_to_5pct':float(e1.loc[e1.leak==.05,'F1_SVEB_mean'].iloc[0]-f.iloc[0]),
        'E1_accuracy_change_0_to_5pct':float(e1.loc[e1.leak==.05,'accuracy_mean'].iloc[0]-e1.accuracy_mean.iloc[0]),
        'E1_F1_N_change_0_to_5pct':float(e1.loc[e1.leak==.05,'F1_N_mean'].iloc[0]-e1.F1_N_mean.iloc[0]),
        'DS2_top3_SVEB_share_pct':float(positive.head(3).share_pct.sum()),
        'DS2_records_no_SVEB':int((per.n_SVEB==0).sum()),
        'DS2_records_1_to_3_SVEB':int(per.n_SVEB.between(1,3).sum())}
    for a in ['intra','inter']:
        v=sum(x for k,x in cm.items() if k.startswith('E0_'+a)); extras[f'E0_{a}_SVEB_predicted_reference_ratio']=v[:,1].sum()/v[1,:].sum(); extras[f'E0_{a}_SVEB_errors_predicted_normal_pct']=100*v[1,0]/(v[1,:].sum()-v[1,1])
    save(pd.DataFrame(extras.items(),columns=['quantity','value']),out,'supporting_quantities')
    print(f'Analysed {len(data)} predictions. CSV files saved to {out}')

if __name__=='__main__':
    main()
