#!/usr/bin/env python3
"""Reproducible *observation-level* tabular RF-quality pilot.

Runs only classifiers compatible with the supplied CSV of aggregated feature__...
statistics. Raw-I/Q models (InceptionTime, MultiROCKET, convolutional AE)
require real time-series recordings and are intentionally not run here.

Label semantics: target_usable=1 means usable; internal y_bad = 1-target_usable.
Station/site groups are entirely held out from training for the primary pilot.
All feature selection, imputation and normalization are fit on TRAIN only.
Model parameters and F1 threshold are selected on VALIDATION only.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, platform, re, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score,
    balanced_accuracy_score, f1_score, precision_score, recall_score,
    roc_auc_score, confusion_matrix)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
import sklearn, xgboost

FEATURE_PREFIX = 'feature__'
SEEDS = list(range(42,62))

def group_site(station: str) -> str:
    """Conservatively group KD1LE's three frequency nodes as one location."""
    s = str(station).strip()
    return 'KD1LE (three nodes)' if s.lower().startswith('kd1le') else s

def threshold_on_validation(y, score):
    # score high = poor
    candidates = np.r_[np.unique(score), np.nextafter(np.max(score), np.inf)]
    scored=[]
    for th in candidates:
        pred=(score>=th).astype(int)
        scored.append((f1_score(y,pred,zero_division=0), balanced_accuracy_score(y,pred), float(th)))
    return max(scored, key=lambda a:(a[0],a[1]))[2]

def metrics(y, scores, cutoff):
    pred=(scores>=cutoff).astype(int)
    tp=int(((pred==1)&(y==1)).sum());fp=int(((pred==1)&(y==0)).sum())
    tn=int(((pred==0)&(y==0)).sum());fn=int(((pred==0)&(y==1)).sum())
    return dict(n=len(y),bad=int(y.sum()),accuracy=float(accuracy_score(y,pred)),
        balanced_accuracy=float(balanced_accuracy_score(y,pred)),
        f1_poor=float(f1_score(y,pred,zero_division=0)),
        precision_poor=float(precision_score(y,pred,zero_division=0)),
        recall_poor=float(recall_score(y,pred,zero_division=0)),
        average_precision=float(average_precision_score(y,scores)) if len(set(y))>1 else None,
        roc_auc=float(roc_auc_score(y,scores)) if len(set(y))>1 else None,
        tp=tp,fp=fp,tn=tn,fn=fn)

def split_groups(y, groups, seed):
    ids=np.arange(len(y))
    for attempt in range(500):
        a,b=next(GroupShuffleSplit(n_splits=1,test_size=0.25,random_state=seed*1000+attempt).split(ids,y,groups))
        ta,va=next(GroupShuffleSplit(n_splits=1,test_size=0.25,random_state=seed*2000+attempt).split(a,y[a],groups[a]))
        train,val,test=a[ta],a[va],b
        if all(set(y[k])=={0,1} for k in (train,val,test)):
            assert not (set(groups[train]) & set(groups[val]) or set(groups[train]) & set(groups[test]) or set(groups[val]) & set(groups[test]))
            return train,val,test
    raise ValueError('Could not create class-diverse held-out site splits')

def score_model(name, Xtr, ytr, Xval, yval, Xtest, seed):
    t=time.perf_counter()
    if name=='majority':
        score_val=np.repeat(float(ytr.mean()),len(Xval))
        score_test=np.repeat(float(ytr.mean()),len(Xtest))
        threshold=0.5
        return score_test,threshold,time.perf_counter()-t,None
    if name=='logistic':
        m=make_pipeline(SimpleImputer(strategy='median', add_indicator=False),
                        StandardScaler(),LogisticRegression(class_weight='balanced',
                            max_iter=500, C=0.1, random_state=seed))
        m.fit(Xtr,ytr)
        sv=m.predict_proba(Xval)[:,1]
        st=m.predict_proba(Xtest)[:,1]
        importance=None
    elif name=='xgboost':
        pos=ytr.sum();neg=len(ytr)-pos
        m=XGBClassifier(n_estimators=120,max_depth=2,learning_rate=0.05,
            subsample=0.85,colsample_bytree=0.9,n_jobs=1,reg_lambda=5,
            scale_pos_weight=float(neg/max(1,pos)), objective='binary:logistic',
            eval_metric='logloss', random_state=seed)
        m.fit(Xtr,ytr)
        sv=m.predict_proba(Xval)[:,1];st=m.predict_proba(Xtest)[:,1]
        importance=np.asarray(m.feature_importances_)
    elif name=='isolation_forest':
        clean=Xtr[ytr==0]
        if len(clean)<3: raise ValueError('Not enough acceptable examples for Isolation Forest')
        im=SimpleImputer(strategy='median'); msc=StandardScaler()
        clean=msc.fit_transform(im.fit_transform(clean))
        m=IsolationForest(n_estimators=160, contamination='auto',random_state=seed,n_jobs=1)
        m.fit(clean)
        sv=-m.decision_function(msc.transform(im.transform(Xval)))
        st=-m.decision_function(msc.transform(im.transform(Xtest)))
        importance=None
    else: raise ValueError(name)
    threshold=threshold_on_validation(yval,sv)
    return st,threshold,time.perf_counter()-t,importance

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--csv',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--seeds',type=int,default=20)
    args=ap.parse_args()
    out=args.out;out.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(args.csv)
    if not {'target_usable','station','label_source','start'}.issubset(df.columns):
        raise ValueError('CSV missing target_usable, station, label_source or start')
    label=df.target_usable.astype(int)
    if not set(label.unique())<={0,1}: raise ValueError('Bad target values')
    y=(1-label).to_numpy(dtype=int)
    groups=df.station.astype(str).map(group_site).to_numpy()
    feat=[c for c in df.columns if c.startswith(FEATURE_PREFIX)]
    if not feat: raise ValueError('No feature__ columns found')
    for c in feat:
        if not pd.api.types.is_numeric_dtype(df[c]): raise ValueError('Non-numeric RF feature: '+c)
    Xall=df[feat].to_numpy(float)
    nonconstant=np.array([np.nanmax(Xall[:,j])>np.nanmin(Xall[:,j]) for j in range(len(feat))])
    # Mean summaries and worst-case missingness: compact model removes most redundant quantiles.
    compact=np.array([c.endswith('_mean') or c.endswith('_worst') or c=='feature__signal_presence_fraction_valid_min_channel' for c in feat])
    compact &= nonconstant
    Xcompact=Xall[:,compact]; names=np.array(feat)[compact]
    models=['majority','logistic','xgboost','isolation_forest']
    all_rows=[];pred_rows=[]; splits=[];imps=[]
    for si,seed in enumerate(SEEDS[:args.seeds]):
        tr,va,te=split_groups(y,groups,seed)
        splits.append({'seed':seed,'train_observation_ids':df.observation_id.iloc[tr].astype(str).tolist(),
            'validation_observation_ids':df.observation_id.iloc[va].astype(str).tolist(),
            'test_observation_ids':df.observation_id.iloc[te].astype(str).tolist(),
            'train_sites':sorted(set(groups[tr])),'validation_sites':sorted(set(groups[va])),
            'test_sites':sorted(set(groups[te]))})
        for name in models:
            st,th,fit_s,importance=score_model(name,Xcompact[tr],y[tr],Xcompact[va],y[va],Xcompact[te],seed)
            res=metrics(y[te],st,th)
            all_rows.append(dict(model=name,seed=seed,threshold=th,fit_seconds=fit_s,
                train_n=len(tr),validation_n=len(va),test_n=len(te),**res))
            for idx,score in zip(te,st):pred_rows.append(dict(model=name,seed=seed,
               observation_id=int(df.observation_id.iloc[idx]),station=str(df.station.iloc[idx]),
               site=groups[idx],label_source=str(df.label_source.iloc[idx]),
               y_poor=int(y[idx]),score=float(score),pred_poor=int(score>=th)))
            if name=='xgboost' and importance is not None:imps.append(importance)
    results=pd.DataFrame(all_rows);results.to_csv(out/'metrics_by_split.csv',index=False)
    preds=pd.DataFrame(pred_rows);preds.to_csv(out/'predictions_by_split.csv',index=False)
    (out/'splits.json').write_text(json.dumps(splits,indent=2))
    summary=results.groupby('model').agg(runs=('seed','count'),f1_mean=('f1_poor','mean'),f1_std=('f1_poor','std'),
        ap_mean=('average_precision','mean'),ap_std=('average_precision','std'),
        recall_mean=('recall_poor','mean'),precision_mean=('precision_poor','mean'),
        accuracy_mean=('accuracy','mean'),balanced_accuracy_mean=('balanced_accuracy','mean'),
        fit_seconds_mean=('fit_seconds','mean')).reset_index()
    summary.to_csv(out/'model_summary.csv',index=False)
    if imps:pd.DataFrame({'feature':names,'importance_mean':np.mean(imps,axis=0)}).sort_values('importance_mean',ascending=False).to_csv(out/'xgboost_feature_importance.csv',index=False)
    # Distinct chronological experiment: train Oct1-3, validate Oct4, test Oct5-6. Same-site
    # temporal generalization, not site-disjoint. No station labels/notes included in X.
    days=pd.to_datetime(df.start).dt.date
    tr=np.flatnonzero(days <= pd.to_datetime('2026-10-03').date())
    va=np.flatnonzero(days == pd.to_datetime('2026-10-04').date())
    te=np.flatnonzero(days >= pd.to_datetime('2026-10-05').date())
    chronological=[]
    if all(set(y[z])=={0,1} for z in (tr,va,te)):
        for name in models:
            st,th,sec,_=score_model(name,Xcompact[tr],y[tr],Xcompact[va],y[va],Xcompact[te],42)
            chronological.append(dict(model=name,split='Oct 1-3 train / Oct 4 validation / Oct 5-6 test',threshold=th,
                                      fit_seconds=sec,train_n=len(tr),val_n=len(va),test_n=len(te),**metrics(y[te],st,th)))
    pd.DataFrame(chronological).to_csv(out/'chronological_results.csv',index=False)
    # Label provenance sensitivity: assistant-reviewed all positive, reported rather than ignored.
    label_source=pd.crosstab(df.label_source,df.label).reset_index()
    label_source.to_csv(out/'label_source_balance.csv',index=False)
    station_class=pd.crosstab(df.station,df.label).reset_index()
    station_class.to_csv(out/'station_class_balance.csv',index=False)
    # Data profile
    profile={'source_file':str(args.csv),'sha256':hashlib.sha256(args.csv.read_bytes()).hexdigest(),
      'rows':len(df),'columns':len(df.columns),'feature_columns':len(feat),
      'feature_columns_nonconstant':int(nonconstant.sum()),'feature_columns_compact':int(compact.sum()),
      'total_missing_feature_cells':int(df[feat].isna().sum().sum()),'observations_unique':int(df.observation_id.nunique()),
      'station_names':int(df.station.nunique()),'site_groups':int(len(set(groups))),
      'date_min':str(days.min()),'date_max':str(days.max()),
      'labels_usable':int(label.sum()),'labels_poor':int((1-label).sum()),
      'label_source_counts':df.label_source.value_counts().to_dict(),
      'class_by_label_source':pd.crosstab(df.label_source,df.label).to_dict(),
      'python':platform.python_version(),'pandas':pd.__version__,'scikit_learn':sklearn.__version__,
      'xgboost':xgboost.__version__,'seeds':SEEDS[:args.seeds],
      'model_input_note':'Aggregated feature__ fields only. Excludes labels, labels provenance, station, metadata, notes.',
      'site_group_note':'KD1LE node 43-1/43-2/43-3 grouped to prevent obvious same-site cross-frequency leakage.',
      'independence_limitation':'Small label set and selection/label-source bias; no claim of generalization to all PSWS stations.'}
    (out/'dataset_profile.json').write_text(json.dumps(profile,indent=2))
    # Figures
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'figure.dpi':130})
    fig,ax=plt.subplots(figsize=(8,4.8))
    order=['majority','logistic','xgboost','isolation_forest'];tmp=summary.set_index('model').loc[order]
    ax.bar(np.arange(len(order)),tmp.f1_mean,yerr=tmp.f1_std,capsize=4)
    ax.set_xticks(np.arange(len(order)),['Majority','Logistic','XGBoost','Isolation Forest'])
    ax.set(ylabel='F1 for poor-quality class',ylim=(0,1.03),title='Held-out-site evaluation across seeds')
    ax.grid(axis='y',alpha=.2);fig.tight_layout();fig.savefig(out/'station_holdout_f1.png');plt.close(fig)
    if imps:
        imp=pd.DataFrame({'feature':names,'importance':np.mean(imps,axis=0)}).sort_values('importance',ascending=False).head(12).iloc[::-1]
        fig,ax=plt.subplots(figsize=(10,6))
        ax.barh(imp.feature.str.replace('feature__','',regex=False),imp.importance)
        ax.set(xlabel='Mean XGBoost feature importance (split-level fits)',title='RF feature ranking — descriptive, not causal')
        fig.tight_layout();fig.savefig(out/'xgboost_importance.png');plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4))
    source= pd.crosstab(df.label_source,df.label).reindex(index=['human','human-retained','assistant-review'],fill_value=0)
    idx=np.arange(len(source));a=source.get('usable',pd.Series(0,index=source.index));b=source.get('not-usable',pd.Series(0,index=source.index))
    ax.bar(idx,a,label='Usable');ax.bar(idx,b,bottom=a,label='Not usable')
    ax.set_xticks(idx,source.index);ax.set(ylabel='Observation count',title='Label provenance and outcome distribution')
    ax.legend();fig.tight_layout();fig.savefig(out/'label_sources.png');plt.close(fig)
    # Report
    bymodel={r.model:r for r in summary.itertuples(index=False)}
    if chronological:chrono={r['model']:r for r in chronological}
    else:chrono={}
    lines=["# PSWS RF observation quality — preliminary tabular pilot",'',
        '**Study scope:** '+str(profile['rows'])+' labeled station-day observations, '+str(profile['station_names'])+' stations / '+str(profile['site_groups'])+' grouped sites.',
        '**Important:** This is a small, selected and partially AI-reviewed dataset. Scores are exploratory; the results are not a production-ready estimate for the PSWS network.',
        '', '## Data and methodology',
        f'- Original CSV SHA-256: `{profile["sha256"]}`.',
        f'- {len(feat)} preaggregated RF features, {profile["feature_columns_nonconstant"]} nonconstant; '+str(len(names))+' compact mean/worst features used by all tabular models.',
        '- Internal label is `poor=1` (`target_usable=0`). No station/ID/date/label/reviewer/notes used as model inputs.',
        '- All KD1LE frequency nodes kept in the same site group. Random seed and exact IDs of train/validation/test stored in `splits.json`.',
        '- Twenty prespecified seeds (or supplied count); 3-way held-out-site splits require both classes in each partition. No test-based threshold tuning.',
        '- Dummy majority (reference), balanced logistic (simple supervised), XGBoost (nonlinear supervised), and Isolation Forest (normal-only training) compared.',
        '- Raw-I/Q time-series models cannot be honestly fitted from aggregated CSV statistics. They require matched raw recordings and the existing NPZ path.',
        '', '## Research question RQ1: Can quality be learned?',
        'Observed held-out-site metrics (mean ± between-split standard deviation; *not* independent confidence intervals):','',
        '| Model | Poor-quality F1 | Average precision | Poor-quality recall | Balanced accuracy | Mean fit seconds |',
        '|---|---:|---:|---:|---:|---:|']
    for name in order:
        r=bymodel[name]
        lines.append(f'| {name} | {r.f1_mean:.3f} ± {r.f1_std:.3f} | {r.ap_mean:.3f} | {r.recall_mean:.3f} | {r.balanced_accuracy_mean:.3f} | {r.fit_seconds_mean:.3f} |')
    lines.extend(['','![Held-out-site F1](station_holdout_f1.png)',
        'The differences above are preliminary. Multiple seeds change which sites are held out and do not prove future-station generalization.',
        '','## Additional chronological check (site overlap allowed)',
        'Train Oct 1–3; validation Oct 4; test Oct 5–6. Different from held-out-site evaluation; tests within-station future dates.','',
        '| Model | Poor-quality F1 | Average precision | Balanced accuracy | Test observations |','|---|---:|---:|---:|---:|'])
    for name in order:
        if name in chrono:
            r=chrono[name];lines.append(f'| {name} | {r["f1_poor"]:.3f} | {r["average_precision"]:.3f} | {r["balanced_accuracy"]:.3f} | {r["test_n"]} |')
    lines.extend(['','## RQ3: most predictive numerical features',
        'XGBoost training-set-derived feature importance (averaged over held-out-site splits). Rankings are **not causal** and can be unstable with highly correlated features.',
        '','![Feature importance](xgboost_importance.png)','',
        '## RQ5: labeled data and provenance',
        f'- Usable: {profile["labels_usable"]}; not usable: {profile["labels_poor"]}.',
        '- Assistant-review labels: 9/9 usable. This non-random source imbalance is a known limitation and should be human-reviewed for the final test set.',
        '- Most KD1LE node observations are poor across repeated dates; identity was excluded from model inputs and its nodes grouped in held-out evaluation.',
        '','![Label sources](label_sources.png)','',
        '## RQ2/RQ4: API, scalability, alerts',
        '- Current ml-rf-quality-model repository provides saved-model FastAPI and local SQLite station alerts. A live Vector contract is not yet verified.',
        '- This pilot measures training latency, not Dask throughput or online request latency. Those require a separate benchmark and real input windows.',
        '','## Caveats and next experiments',
        '1. Obtain raw Digital RF/HDF5 for these exact observation IDs and create I/Q windows, then train native InceptionTime, MultiROCKET and the convolutional autoencoder.',
        '2. Human-audit the assistant-review positives and establish a separately reviewed test set from new dates/sites.',
        '3. Compare with a reduced-feature ablation, and check labels against acquisition gaps and instrument calibration.',
        '4. Compare test-set results by station and defect type; collect many more representative stations and dates.',
        '5. Benchmark Dask scaling and FastAPI latency using real waveforms before any operational alerting.',
        '','**Do not use these pilot results as definitive scientific evidence or quote them without their small-data and provenance caveats.**',''])
    (out/'research_report.md').write_text('\n'.join(lines))
    print(summary.to_string(index=False))
    print('chronological:')
    print(pd.DataFrame(chronological)[['model','f1_poor','average_precision','balanced_accuracy']].to_string(index=False))
    print('results at',out)
if __name__=='__main__':main()
