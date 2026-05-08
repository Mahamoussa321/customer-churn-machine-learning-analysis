from pathlib import Path
import sys, shutil, zipfile, json
sys.path.insert(0, str(Path(__file__).parent))
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
import run_final_analysis_and_build_manuscript as m

ROOT=m.ROOT; OUT=m.OUT; TAB=m.TAB
print('Loading/building tasks...', flush=True)
churn_df, churn_meta=m.build_temporal_churn_snapshots(obs_days=365,horizon_days=270)
sess_df,event_df,sess_meta=m.build_early_session_dropoff(k=3)
Xc,yc,gc=m.feature_matrix_temporal(churn_df)
Xs,ys,gs=m.feature_matrix_session(sess_df)
train_c=churn_df.cutoff_date<='2024-12-31'
print('Fit main churn models', flush=True)
cperf,cprobs,cmodels=m.fit_eval_models('Temporal churn', Xc[train_c], Xc[~train_c], yc[train_c], yc[~train_c])
c_test_df=churn_df.loc[~train_c].copy()
print('Fit main session models', flush=True)
splitter=GroupShuffleSplit(n_splits=1,test_size=0.2,random_state=m.RANDOM_STATE)
train_s_idx,test_s_idx=next(splitter.split(Xs,ys,gs))
sperf,sprobs,smodels=m.fit_eval_models('Session drop-off', Xs.iloc[train_s_idx], Xs.iloc[test_s_idx], ys.iloc[train_s_idx], ys.iloc[test_s_idx])
s_test_df=sess_df.iloc[test_s_idx].copy()
main_perf=pd.concat([cperf,sperf],ignore_index=True)
main_perf.to_csv(TAB/'main_heldout_performance.csv',index=False)
print('Load repeated summary', flush=True)
rep_sum=pd.read_csv(TAB/'repeated_grouped_validation_summary.csv')
print('Compute importance', flush=True)
c_imp=m.compute_permutation('Temporal churn',cmodels['Random forest'],Xc.loc[~train_c],yc.loc[~train_c],n_repeats=1)
s_imp=m.compute_permutation('Session drop-off',smodels['Random forest'],Xs.iloc[test_s_idx],ys.iloc[test_s_idx],n_repeats=1)
c_imp.to_csv(TAB/'temporal_churn_grouped_permutation_importance.csv',index=False)
s_imp.to_csv(TAB/'session_dropoff_grouped_permutation_importance.csv',index=False)
print('Profit', flush=True)
fractions=[0.05,0.10,0.20,0.30,0.40,0.50]
c_profit=m.profit_curve('Temporal churn',yc.loc[~train_c],cprobs['Random forest'],c_test_df['spend_obs'],fractions,cost=5.0,margin=0.30,recovery=0.10)
s_profit=m.profit_curve('Session drop-off',ys.iloc[test_s_idx],sprobs['Random forest'],s_test_df['early_mean_price'],fractions,cost=0.10,margin=0.30,recovery=0.05)
profit=pd.concat([c_profit,s_profit],ignore_index=True)
profit.to_csv(TAB/'profit_targeting_simulation.csv',index=False)
c_heat=m.profit_heatmap('Temporal churn',yc.loc[~train_c],cprobs['Random forest'],c_test_df['spend_obs'],target_fraction=0.20,costs=[1,5,10,20],recoveries=[0.05,0.10,0.15,0.20],margin=0.30)
s_heat=m.profit_heatmap('Session drop-off',ys.iloc[test_s_idx],sprobs['Random forest'],s_test_df['early_mean_price'],target_fraction=0.20,costs=[0.05,0.10,0.25,0.50],recoveries=[0.01,0.03,0.05,0.10],margin=0.30)
heat=pd.concat([c_heat,s_heat],ignore_index=True)
heat.to_csv(TAB/'profit_sensitivity_heatmap_values.csv',index=False)
print('Figures', flush=True)
figs={}
figs['workflow']=m.fig_workflow(); figs['temporal_label']=m.fig_temporal_label(); figs['prevalence']=m.fig_prevalence(churn_meta,sess_meta)
figs['churn_roc'],figs['churn_pr']=m.fig_roc_pr('Temporal churn',yc.loc[~train_c],cprobs,'figure_04_temporal_churn')
figs['session_roc'],figs['session_pr']=m.fig_roc_pr('Early session drop-off',ys.iloc[test_s_idx],sprobs,'figure_06_session_dropoff')
figs['repeated']=m.fig_repeated_summary(rep_sum); figs['confusion']=m.fig_confusion(main_perf)
figs['calibration']=m.fig_calibration(yc.loc[~train_c],cprobs['Random forest'],ys.iloc[test_s_idx],sprobs['Random forest'])
figs['churn_imp']=m.fig_importance(c_imp,'figure_11_temporal_churn','Temporal churn: grouped permutation importance')
figs['session_imp']=m.fig_importance(s_imp,'figure_12_session_dropoff','Session drop-off: grouped permutation importance')
figs['profit_curves']=m.fig_profit_curves(profit)
figs['churn_heat']=m.fig_profit_heatmap(c_heat,'Temporal churn','figure_14_temporal_churn')
figs['session_heat']=m.fig_profit_heatmap(s_heat,'Session drop-off','figure_15_session_dropoff')
pd.DataFrame([{'figure':k,'path':v} for k,v in figs.items()]).to_csv(TAB/'figure_index.csv',index=False)
print('Manuscript', flush=True)
doc_path=m.create_manuscript(churn_meta,sess_meta,main_perf,rep_sum,profit,figs)
final_doc=doc_path
readme=f'''# Temporal E-commerce Churn and Session Drop-Off Benchmark

This final reproducibility package generated the submission-ready manuscript.

## Implemented strengthening analyses

1. Prospective temporal churn label: {churn_meta['obs_days']}-day observation window and {churn_meta['horizon_days']}-day future inactivity horizon.
2. Repeated grouped validation for customer/user leakage control.
3. Grouped raw-feature permutation importance.
4. Profit-sensitive targeting simulations.

## Reproduce

```bash
pip install -r requirements.txt
python scripts/run_final_analysis_and_build_manuscript.py
```

For a faster rebuild using the saved repeated-validation tables, run:

```bash
python scripts/finish_outputs_from_saved_repeats.py
```

## Main outputs

- outputs/customer_churn_submission_final.docx
- outputs/tables/main_heldout_performance.csv
- outputs/tables/repeated_grouped_validation_summary.csv
- outputs/tables/temporal_churn_grouped_permutation_importance.csv
- outputs/tables/session_dropoff_grouped_permutation_importance.csv
- outputs/tables/profit_targeting_simulation.csv
- outputs/figures/*.png

## Caution

The data are benchmark/synthetic-style, so the paper is framed as a methodology and decision-support benchmark, not real-retailer deployment evidence.
'''
(ROOT/'README.md').write_text(readme,encoding='utf-8')
(ROOT/'requirements.txt').write_text('numpy\npandas\nmatplotlib\nscikit-learn\npython-docx\n',encoding='utf-8')
with open(OUT/'task_metadata.json','w') as f: json.dump({'temporal_churn':churn_meta,'session_dropoff':sess_meta},f,indent=2)
zip_path=ROOT/'customer_churn_final_submission_package.zip'
if zip_path.exists(): zip_path.unlink()
with zipfile.ZipFile(zip_path,'w',zipfile.ZIP_DEFLATED) as z:
    for path in ROOT.rglob('*'):
        if path.is_file() and '__pycache__' not in str(path):
            z.write(path,path.relative_to(ROOT.parent))
print('\nMain performance:')
print(main_perf[['task','model','roc_auc','pr_auc','balanced_accuracy','precision','recall','f1','brier_score']].to_string(index=False))
print('Saved',final_doc)
print('Saved',zip_path)
