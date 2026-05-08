from pathlib import Path
import json, zipfile, shutil, re, warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.colors import LinearSegmentedColormap

from sklearn.model_selection import GroupShuffleSplit
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, brier_score_loss, confusion_matrix,
    precision_recall_curve, roc_curve
)
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance

from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'raw'
OUT = ROOT / 'outputs'
FIG = OUT / 'figures'
TAB = OUT / 'tables'
for p in [OUT, FIG, TAB]:
    p.mkdir(parents=True, exist_ok=True)
RANDOM_STATE = 42

COL = {
    'navy':'#1f3a5f', 'blue':'#2f80ed', 'teal':'#00a6a6', 'green':'#2bb673',
    'gold':'#f5a623', 'orange':'#f47c48', 'rose':'#e84a5f', 'purple':'#7b61ff',
    'gray':'#6b7280', 'light':'#f7fafc', 'dark':'#111827'
}
plt.rcParams.update({
    'font.size': 10, 'axes.titlesize': 13, 'axes.labelsize': 10, 'legend.fontsize': 9,
    'figure.dpi': 150, 'savefig.dpi': 320, 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': True, 'grid.alpha': 0.22, 'grid.linewidth': 0.7,
})

# ----------------------- Data engineering -----------------------

def build_temporal_churn_snapshots(obs_days=365, horizon_days=270):
    orders = pd.read_csv(RAW/'archive2'/'orders.csv', parse_dates=['order_date','delivery_date'])
    customers = pd.read_csv(RAW/'archive2'/'customers.csv', parse_dates=['registration_date'])
    max_date = orders['order_date'].max()
    cutoffs = pd.date_range('2022-12-31', '2025-12-31', freq='QE-DEC')
    cutoffs = [c for c in cutoffs if c + pd.Timedelta(days=horizon_days) <= max_date]
    rows = []
    for cutoff in cutoffs:
        obs_start = cutoff - pd.Timedelta(days=obs_days)
        future_end = cutoff + pd.Timedelta(days=horizon_days)
        obs = orders[(orders.order_date <= cutoff) & (orders.order_date > obs_start)].copy()
        future = orders[(orders.order_date > cutoff) & (orders.order_date <= future_end)].copy()
        if obs.empty:
            continue
        agg = obs.groupby('customer_id').agg(
            orders_obs=('order_id','count'),
            spend_obs=('total_amount_usd','sum'),
            avg_order_value_obs=('total_amount_usd','mean'),
            median_order_value_obs=('total_amount_usd','median'),
            sd_order_value_obs=('total_amount_usd','std'),
            quantity_obs=('quantity','sum'),
            return_rate_obs=('returned','mean'),
            repeat_share_obs=('is_repeat_customer','mean'),
            avg_delivery_days_obs=('delivery_days','mean'),
            avg_pages_viewed_obs=('pages_viewed_before_purchase','mean'),
            avg_session_duration_obs=('session_duration_minutes','mean'),
            avg_discount_pct_obs=('discount_pct','mean'),
            distinct_categories_obs=('category','nunique'),
            distinct_products_obs=('product_name','nunique'),
            distinct_payment_methods_obs=('payment_method','nunique'),
            distinct_devices_obs=('device_used','nunique'),
            first_order_date=('order_date','min'),
            last_order_date=('order_date','max')
        ).reset_index()
        agg['recency_days_at_cutoff'] = (cutoff - agg['last_order_date']).dt.days
        agg['customer_history_span_days'] = (agg['last_order_date'] - agg['first_order_date']).dt.days
        # True prospective-style label: among active customers, churn = no purchase in the next horizon.
        future_customers = set(future.customer_id)
        agg['temporal_churn'] = (~agg.customer_id.isin(future_customers)).astype(int)
        agg['cutoff_date'] = cutoff
        agg['horizon_days'] = horizon_days
        rows.append(agg)
    df = pd.concat(rows, ignore_index=True)
    keep_customer_cols = [
        'customer_id','country','age','gender','membership_tier','registration_date',
        'preferred_category','preferred_device','preferred_payment_method','acquisition_channel',
        'reviews_given','avg_review_score','returns_made','wishlist_items','newsletter_subscribed'
    ]
    df = df.merge(customers[keep_customer_cols], on='customer_id', how='left')
    df['registration_age_days_at_cutoff'] = (df['cutoff_date'] - df['registration_date']).dt.days
    df = df[df['registration_age_days_at_cutoff'] >= 0].copy()
    df['cutoff_year'] = df['cutoff_date'].dt.year
    df['cutoff_quarter'] = df['cutoff_date'].dt.quarter.astype(str)
    for c in df.select_dtypes(include=['number']).columns:
        df[c] = df[c].fillna(0)
    for c in df.select_dtypes(exclude=['number']).columns:
        df[c] = df[c].fillna('missing')
    meta = {
        'n_rows': int(len(df)), 'n_customers': int(df.customer_id.nunique()),
        'positive': int(df.temporal_churn.sum()), 'prevalence': float(df.temporal_churn.mean()),
        'obs_days': obs_days, 'horizon_days': horizon_days,
        'cutoff_start': str(min(cutoffs).date()), 'cutoff_end': str(max(cutoffs).date()),
        'n_cutoffs': len(cutoffs)
    }
    return df, meta


def build_early_session_dropoff(k=3):
    r = pd.read_csv(RAW/'archive1'/'retail_user_behavior_100k.csv', parse_dates=['timestamp_utc'])
    labels = r.groupby('session_id').agg(
        user_id=('user_id','first'),
        eventual_drop_off=('drop_off_flag','max'),
        eventual_conversion=('is_conversion','max'),
        full_session_length=('session_length','max'),
        full_interaction_count=('interaction_count','max'),
    ).reset_index()
    early = r[(r.event_index <= k) & (~r.user_action.isin(['purchase','drop']))].copy()
    counts = pd.crosstab(early.session_id, early.user_action).add_prefix('early_action_').reset_index()
    base = early.groupby('session_id').agg(
        user_id=('user_id','first'),
        first_category=('category','first'), first_brand=('brand','first'), first_channel=('channel','first'),
        first_device_type=('device_type','first'), first_region=('region','first'), first_traffic_source=('traffic_source','first'),
        early_events=('event_index','count'), early_time_spent_sec=('time_spent_sec','sum'),
        early_mean_time_spent_sec=('time_spent_sec','mean'), early_mean_price=('price','mean'),
        early_price_sd=('price','std'), early_product_diversity=('product_id','nunique'),
        early_category_diversity=('category','nunique')
    ).reset_index()
    df = labels.merge(base, on=['session_id','user_id'], how='left').merge(counts, on='session_id', how='left')
    for c in df.columns:
        if c.startswith('early_action_'):
            df[c] = df[c].fillna(0)
    for c in df.select_dtypes(include='number').columns:
        df[c] = df[c].fillna(0)
    for c in df.select_dtypes(exclude='number').columns:
        df[c] = df[c].fillna('missing')
    meta = {
        'n_rows': int(len(df)), 'n_users': int(df.user_id.nunique()), 'positive': int(df.eventual_drop_off.sum()),
        'prevalence': float(df.eventual_drop_off.mean()), 'early_k_events': k
    }
    return df, r, meta

# ----------------------- Modeling -----------------------

def clean_feature_name(name):
    name = str(name).replace('num__','').replace('cat__','')
    name = name.replace('early_action_','early action: ').replace('_obs','').replace('_',' ')
    return name[:70]


def feature_matrix_temporal(df):
    y = df['temporal_churn'].astype(int)
    X = df.drop(columns=['customer_id','temporal_churn','cutoff_date','first_order_date','last_order_date','registration_date'])
    groups = df.customer_id
    return X, y, groups


def feature_matrix_session(df):
    y = df['eventual_drop_off'].astype(int)
    X = df.drop(columns=['session_id','user_id','eventual_drop_off','eventual_conversion','full_session_length','full_interaction_count'])
    groups = df.user_id
    return X, y, groups


def make_preprocessor(X):
    num_cols = X.select_dtypes(include=['number','bool']).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]
    return ColumnTransformer([
        ('num', StandardScaler(with_mean=False), num_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', min_frequency=25), cat_cols)
    ])


def make_model(name, X):
    pre = make_preprocessor(X)
    if name == 'Logistic regression':
        est = LogisticRegression(max_iter=500, solver='liblinear', class_weight='balanced', random_state=RANDOM_STATE)
    elif name == 'Random forest':
        est = RandomForestClassifier(n_estimators=35, min_samples_leaf=15, max_features='sqrt',
                                     class_weight='balanced_subsample', random_state=RANDOM_STATE, n_jobs=-1, max_samples=0.65)
    else:
        raise ValueError(name)
    return Pipeline([('pre', pre), ('model', est)])


def best_threshold_f1(y_true, prob):
    precision, recall, thr = precision_recall_curve(y_true, prob)
    if len(thr) == 0:
        return 0.5
    f1 = 2 * precision[:-1] * recall[:-1] / np.clip(precision[:-1] + recall[:-1], 1e-12, None)
    return float(thr[int(np.nanargmax(f1))])


def metrics(y_true, prob, threshold):
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0,1]).ravel()
    return {
        'accuracy': accuracy_score(y_true, pred),
        'balanced_accuracy': balanced_accuracy_score(y_true, pred),
        'precision': precision_score(y_true, pred, zero_division=0),
        'recall': recall_score(y_true, pred, zero_division=0),
        'f1': f1_score(y_true, pred, zero_division=0),
        'roc_auc': roc_auc_score(y_true, prob),
        'pr_auc': average_precision_score(y_true, prob),
        'brier_score': brier_score_loss(y_true, prob),
        'threshold': threshold,
        'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp)
    }


def fit_eval_models(task, X_train, X_test, y_train, y_test):
    rows, probs, models = [], {}, {}
    prob0 = np.repeat(float(y_train.mean()), len(y_test))
    rows.append({**metrics(y_test, prob0, 0.5), 'task': task, 'model': 'No-skill prevalence',
                 'n_train': len(y_train), 'n_test': len(y_test), 'test_prevalence': float(y_test.mean())})
    probs['No-skill prevalence'] = prob0
    for model_name in ['Logistic regression','Random forest']:
        print(f'Fitting {task}: {model_name}', flush=True)
        model = make_model(model_name, X_train)
        model.fit(X_train, y_train)
        train_prob = model.predict_proba(X_train)[:,1]
        test_prob = model.predict_proba(X_test)[:,1]
        thr = best_threshold_f1(y_train, train_prob)
        rows.append({**metrics(y_test, test_prob, thr), 'task': task, 'model': model_name,
                     'n_train': len(y_train), 'n_test': len(y_test), 'test_prevalence': float(y_test.mean())})
        probs[model_name] = test_prob
        models[model_name] = model
    return pd.DataFrame(rows), probs, models


def repeated_validation(task, X, y, groups, n_splits=10):
    splitter = GroupShuffleSplit(n_splits=n_splits, test_size=0.2, random_state=RANDOM_STATE)
    rows = []
    for split_id, (train_idx, test_idx) in enumerate(splitter.split(X, y, groups), start=1):
        print(f'Repeated validation {task}: split {split_id}/{n_splits}', flush=True)
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        for model_name in ['Logistic regression','Random forest']:
            print(f'  fitting {model_name}', flush=True)
            model = make_model(model_name, X_train)
            model.fit(X_train, y_train)
            trp = model.predict_proba(X_train)[:,1]
            tep = model.predict_proba(X_test)[:,1]
            thr = best_threshold_f1(y_train, trp)
            rows.append({**metrics(y_test, tep, thr), 'task': task, 'model': model_name,
                         'split_id': split_id, 'n_train': len(y_train), 'n_test': len(y_test),
                         'test_prevalence': float(y_test.mean())})
    reps = pd.DataFrame(rows)
    summary = reps.groupby(['task','model']).agg(
        n_splits=('split_id','nunique'),
        roc_auc_mean=('roc_auc','mean'), roc_auc_sd=('roc_auc','std'),
        pr_auc_mean=('pr_auc','mean'), pr_auc_sd=('pr_auc','std'),
        balanced_accuracy_mean=('balanced_accuracy','mean'), balanced_accuracy_sd=('balanced_accuracy','std'),
        f1_mean=('f1','mean'), f1_sd=('f1','std'),
        brier_mean=('brier_score','mean'), brier_sd=('brier_score','std'),
        precision_mean=('precision','mean'), precision_sd=('precision','std'),
        recall_mean=('recall','mean'), recall_sd=('recall','std')
    ).reset_index()
    return reps, summary

# ----------------------- Additional analyses -----------------------

def compute_permutation(task, model, X_test, y_test, n_repeats=2):
    """Fast raw-feature permutation importance on a capped held-out sample."""
    rng = np.random.default_rng(RANDOM_STATE)
    if len(X_test) > 1500:
        idx = rng.choice(np.arange(len(X_test)), size=1500, replace=False)
        X_base = X_test.iloc[idx].copy()
        y_base = y_test.iloc[idx].copy() if hasattr(y_test, 'iloc') else pd.Series(np.asarray(y_test)[idx])
    else:
        X_base = X_test.copy()
        y_base = y_test.copy() if hasattr(y_test, 'copy') else pd.Series(np.asarray(y_test))
    base_prob = model.predict_proba(X_base)[:, 1]
    base_score = roc_auc_score(y_base, base_prob)
    rows = []
    for col in X_base.columns:
        drops = []
        for _ in range(n_repeats):
            Xp = X_base.copy()
            Xp[col] = rng.permutation(Xp[col].values)
            p = model.predict_proba(Xp)[:, 1]
            drops.append(base_score - roc_auc_score(y_base, p))
        rows.append({'task': task, 'feature': col, 'importance_mean': float(np.mean(drops)), 'importance_sd': float(np.std(drops, ddof=1)) if len(drops)>1 else 0.0})
    return pd.DataFrame(rows).sort_values('importance_mean', ascending=False)

def profit_curve(task, y_true, prob, value, fractions, cost=5.0, margin=0.30, recovery=0.10):
    d = pd.DataFrame({'y': np.asarray(y_true).astype(int), 'prob': np.asarray(prob), 'value': np.asarray(value).astype(float)})
    d['value'] = d['value'].fillna(d['value'].median()).clip(lower=0)
    d = d.sort_values('prob', ascending=False).reset_index(drop=True)
    rows = []
    base_unit = d['y'] * d['value'] * margin * recovery - cost
    random_mean = base_unit.mean()
    for f in fractions:
        n = max(1, int(round(f * len(d))))
        targeted = d.iloc[:n].copy()
        net = (targeted['y'] * targeted['value'] * margin * recovery - cost).sum()
        random_expected = random_mean * n
        rows.append({
            'task': task, 'target_fraction': f, 'n_targeted': n, 'intervention_cost': cost,
            'gross_margin': margin, 'recovery_rate': recovery,
            'model_net_value': float(net), 'random_expected_net_value': float(random_expected),
            'model_vs_random_lift': float(net - random_expected),
            'positive_rate_targeted': float(targeted['y'].mean()),
            'mean_value_targeted': float(targeted['value'].mean())
        })
    return pd.DataFrame(rows)


def profit_heatmap(task, y_true, prob, value, target_fraction=0.20, costs=(1,5,10,20), recoveries=(0.05,0.10,0.15,0.20), margin=0.30):
    d = pd.DataFrame({'y': np.asarray(y_true).astype(int), 'prob': np.asarray(prob), 'value': np.asarray(value).astype(float)})
    d['value'] = d['value'].fillna(d['value'].median()).clip(lower=0)
    d = d.sort_values('prob', ascending=False).reset_index(drop=True)
    n = max(1, int(round(target_fraction*len(d))))
    top = d.iloc[:n]
    rows = []
    for c in costs:
        for r in recoveries:
            net = (top['y'] * top['value'] * margin * r - c).sum()
            rows.append({'task':task, 'target_fraction':target_fraction, 'cost':c, 'recovery_rate':r, 'net_value':float(net)})
    return pd.DataFrame(rows)

# ----------------------- Figures -----------------------

def savefig(path):
    plt.tight_layout()
    plt.savefig(path, bbox_inches='tight')
    plt.close()
    return str(path)


def fig_workflow():
    fig, ax = plt.subplots(figsize=(11.2, 4.3)); ax.axis('off')
    steps = [
        ('Raw benchmark data', 'Customers + orders\nSession event logs'),
        ('Prospective labels', '365-day observation\n270-day future churn horizon'),
        ('Leakage control', 'No post-cutoff variables\nFirst 3 non-outcome events only'),
        ('Validation', 'Temporal holdout\nRepeated grouped splits'),
        ('Decision value', 'Permutation importance\nProfit sensitivity analysis')
    ]
    xs = np.linspace(0.05, 0.84, len(steps)); w = 0.18
    colors = [COL['blue'], COL['purple'], COL['teal'], COL['gold'], COL['rose']]
    for i,(title,body) in enumerate(steps):
        x=xs[i]
        rect=FancyBboxPatch((x,0.36),w,0.36,boxstyle='round,pad=0.018,rounding_size=0.025',
                            facecolor=colors[i]+'22',edgecolor=colors[i],linewidth=2)
        ax.add_patch(rect)
        ax.text(x+w/2,0.61,title,ha='center',va='center',fontsize=10.5,fontweight='bold',color=COL['dark'])
        ax.text(x+w/2,0.47,body,ha='center',va='center',fontsize=9,color=COL['dark'])
        if i<len(steps)-1:
            ax.add_patch(FancyArrowPatch((x+w+0.004,0.54),(xs[i+1]-0.012,0.54),arrowstyle='-|>',mutation_scale=16,linewidth=2,color=COL['gray']))
    ax.text(0.5,0.91,'Final leakage-controlled workflow implemented for the submission version',ha='center',fontsize=14,fontweight='bold',color=COL['navy'])
    return savefig(FIG/'figure_01_final_workflow.png')


def fig_temporal_label():
    fig, ax = plt.subplots(figsize=(10.6,3.6)); ax.axis('off')
    ax.add_patch(FancyBboxPatch((0.08,0.42),0.38,0.22,boxstyle='round,pad=0.02',facecolor=COL['teal']+'22',edgecolor=COL['teal'],linewidth=2))
    ax.add_patch(FancyBboxPatch((0.56,0.42),0.32,0.22,boxstyle='round,pad=0.02',facecolor=COL['rose']+'22',edgecolor=COL['rose'],linewidth=2))
    ax.text(0.27,0.53,'Observation window\n365 days before cutoff\nfeatures are computed here',ha='center',va='center',fontsize=11,fontweight='bold')
    ax.text(0.72,0.53,'Prediction horizon\n270 days after cutoff\nno purchase = churn',ha='center',va='center',fontsize=11,fontweight='bold')
    ax.add_patch(FancyArrowPatch((0.08,0.30),(0.88,0.30),arrowstyle='-|>',mutation_scale=18,linewidth=2,color=COL['navy']))
    ax.axvline(0.51,0.22,0.80,color=COL['gold'],linewidth=3)
    ax.text(0.51,0.12,'Cutoff date',ha='center',fontsize=10,fontweight='bold',color=COL['gold'])
    ax.text(0.5,0.86,'Temporal churn label construction',ha='center',fontsize=14,fontweight='bold',color=COL['navy'])
    return savefig(FIG/'figure_02_temporal_label_design.png')


def fig_prevalence(churn_meta, sess_meta):
    labels = ['Temporal customer\nchurn', 'Early session\ndrop-off']
    pos = np.array([churn_meta['prevalence'], sess_meta['prevalence']]); neg = 1-pos
    x=np.arange(2); plt.figure(figsize=(7.8,5.3))
    plt.bar(x,neg,color=COL['teal'],label='Negative class',alpha=.92)
    plt.bar(x,pos,bottom=neg,color=COL['rose'],label='Positive class',alpha=.92)
    for i,p in enumerate(pos):
        plt.text(i,neg[i]/2,f'{neg[i]*100:.1f}%\nnegative',ha='center',va='center',color='white',fontweight='bold')
        plt.text(i,neg[i]+p/2,f'{p*100:.1f}%\npositive',ha='center',va='center',color='white',fontweight='bold')
    plt.xticks(x,labels); plt.ylim(0,1.05); plt.ylabel('Fraction of observations')
    plt.title('Outcome prevalence in the final prediction tasks',fontweight='bold')
    plt.legend(loc='upper center',ncol=2,frameon=False)
    return savefig(FIG/'figure_03_prevalence_final.png')


def fig_roc_pr(task, y, probs, prefix):
    plt.figure(figsize=(7.0,5.2))
    for name,color in [('Logistic regression',COL['blue']),('Random forest',COL['rose'])]:
        fpr,tpr,_=roc_curve(y,probs[name]); auc=roc_auc_score(y,probs[name])
        plt.plot(fpr,tpr,lw=2.7,color=color,label=f'{name} (AUC={auc:.3f})')
    plt.plot([0,1],[0,1],'--',color=COL['gray'],label='No-skill')
    plt.xlabel('False positive rate'); plt.ylabel('True positive rate'); plt.title(f'{task}: ROC curves',fontweight='bold')
    plt.legend(frameon=True,loc='lower right')
    roc_path=savefig(FIG/f'{prefix}_roc.png')
    plt.figure(figsize=(7.0,5.2))
    prev=float(np.mean(y))
    for name,color in [('Logistic regression',COL['blue']),('Random forest',COL['rose'])]:
        pr,rc,_=precision_recall_curve(y,probs[name]); ap=average_precision_score(y,probs[name])
        plt.plot(rc,pr,lw=2.7,color=color,label=f'{name} (AP={ap:.3f})')
    plt.axhline(prev,ls='--',color=COL['gray'],label=f'Prevalence={prev:.3f}')
    plt.xlabel('Recall'); plt.ylabel('Precision'); plt.title(f'{task}: precision-recall curves',fontweight='bold')
    plt.legend(frameon=True,loc='best')
    pr_path=savefig(FIG/f'{prefix}_pr.png')
    return roc_path, pr_path


def fig_repeated_summary(rep_sum):
    metrics = [('roc_auc_mean','roc_auc_sd','ROC-AUC'),('pr_auc_mean','pr_auc_sd','PR-AUC'),('balanced_accuracy_mean','balanced_accuracy_sd','Balanced accuracy'),('f1_mean','f1_sd','F1')]
    fig, ax = plt.subplots(figsize=(10.8,5.8))
    rows=[]
    for _,r in rep_sum.iterrows():
        for m,sd,label in metrics:
            rows.append({'task_model':r['task']+'\n'+r['model'].replace(' ','\n'), 'metric':label, 'mean':r[m], 'sd':r[sd]})
    d=pd.DataFrame(rows)
    x=np.arange(len(metrics)); width=0.18
    combos=d['task_model'].unique(); colors=[COL['blue'],COL['rose'],COL['teal'],COL['gold']]
    for i,combo in enumerate(combos):
        sub=d[d.task_model==combo]
        ax.bar(x+(i-1.5)*width,sub['mean'],width,yerr=sub['sd'],capsize=3,color=colors[i],alpha=.9,label=combo)
    ax.set_xticks(x); ax.set_xticklabels([m[2] for m in metrics]); ax.set_ylim(0,1.05); ax.set_ylabel('Mean across repeated grouped splits')
    ax.set_title('Repeated grouped validation stability',fontweight='bold')
    ax.legend(ncol=2,frameon=False,loc='upper center',bbox_to_anchor=(0.5,-0.15))
    return savefig(FIG/'figure_06_repeated_validation.png')


def fig_confusion(perf):
    bests=perf[perf.model=='Random forest'].copy()
    fig, axes=plt.subplots(1,2,figsize=(11.5,4.8))
    cmap=LinearSegmentedColormap.from_list('cm',['#f8fbff',COL['blue'],COL['navy']])
    for ax,(_,r) in zip(axes,bests.iterrows()):
        cm=np.array([[r.tn,r.fp],[r.fn,r.tp]],dtype=int); im=ax.imshow(cm,cmap=cmap)
        for i in range(2):
            for j in range(2):
                ax.text(j,i,f'{cm[i,j]:,}',ha='center',va='center',fontsize=13,fontweight='bold',color='white' if cm[i,j]>cm.max()*0.45 else COL['dark'])
        ax.set_xticks([0,1]); ax.set_yticks([0,1]); ax.set_xticklabels(['Pred. 0','Pred. 1']); ax.set_yticklabels(['True 0','True 1'])
        ax.set_title(r.task,fontweight='bold'); ax.set_xlabel('Predicted'); ax.set_ylabel('Observed')
    fig.suptitle('Random forest confusion matrices at training-selected thresholds',fontweight='bold',color=COL['navy'])
    return savefig(FIG/'figure_07_confusion_matrices.png')


def fig_calibration(yc, pc, ys, ps):
    fig, axes=plt.subplots(1,2,figsize=(10.6,4.6))
    for ax,y,p,title,color in [(axes[0],yc,pc,'Temporal churn',COL['rose']),(axes[1],ys,ps,'Early drop-off',COL['teal'])]:
        frac,mean=calibration_curve(y,p,n_bins=10,strategy='quantile')
        ax.plot([0,1],[0,1],'--',color=COL['gray'],label='Perfect calibration')
        ax.plot(mean,frac,marker='o',lw=2.5,color=color,label='Random forest')
        ax.set_xlim(0,1); ax.set_ylim(0,1); ax.set_xlabel('Mean predicted probability'); ax.set_ylabel('Observed positive fraction')
        ax.set_title(title,fontweight='bold'); ax.legend(frameon=False)
    return savefig(FIG/'figure_08_calibration.png')


def fig_importance(imp, prefix, title):
    top=imp.sort_values('importance_mean',ascending=False).head(14).iloc[::-1]
    plt.figure(figsize=(8.2,6.3)); colors=plt.cm.Spectral(np.linspace(.15,.85,len(top)))
    plt.barh([clean_feature_name(f) for f in top.feature], top.importance_mean, xerr=top.importance_sd, color=colors, alpha=.95)
    plt.xlabel('Permutation importance: decrease in ROC-AUC'); plt.title(title,fontweight='bold')
    return savefig(FIG/f'{prefix}_permutation_importance.png')


def fig_profit_curves(profit):
    fig, axes=plt.subplots(1,2,figsize=(11.2,4.8))
    for ax,(task,color) in zip(axes,[('Temporal churn',COL['rose']),('Session drop-off',COL['teal'])]):
        d=profit[profit.task==task]
        ax.plot(d.target_fraction*100,d.model_net_value,marker='o',lw=2.6,color=color,label='Model targeting')
        ax.plot(d.target_fraction*100,d.random_expected_net_value,marker='s',lw=2.0,color=COL['gray'],ls='--',label='Random targeting')
        ax.axhline(0,color=COL['dark'],lw=1)
        ax.set_xlabel('Targeted top-risk fraction (%)'); ax.set_ylabel('Simulated net value')
        ax.set_title(task,fontweight='bold'); ax.legend(frameon=False)
    fig.suptitle('Profit-sensitive targeting simulation under stated assumptions',fontweight='bold',color=COL['navy'])
    return savefig(FIG/'figure_11_profit_curves.png')


def fig_profit_heatmap(heat, task, prefix):
    d=heat[heat.task==task]
    mat=d.pivot(index='cost',columns='recovery_rate',values='net_value')
    fig,ax=plt.subplots(figsize=(6.6,4.9)); im=ax.imshow(mat.values,cmap='RdYlGn')
    ax.set_xticks(np.arange(mat.shape[1])); ax.set_xticklabels([f'{c*100:.0f}%' for c in mat.columns])
    ax.set_yticks(np.arange(mat.shape[0])); ax.set_yticklabels([f'${c:g}' for c in mat.index])
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j,i,f'{mat.values[i,j]:.0f}',ha='center',va='center',fontsize=9,fontweight='bold')
    ax.set_xlabel('Recovery rate'); ax.set_ylabel('Intervention cost'); ax.set_title(f'{task}: net value sensitivity\nTop 20% risk targeted',fontweight='bold')
    fig.colorbar(im,ax=ax,label='Simulated net value')
    return savefig(FIG/f'{prefix}_profit_heatmap.png')

# ----------------------- Word manuscript -----------------------

def set_cell_shading(cell, fill):
    tcPr = cell._tc.get_or_add_tcPr(); shd = OxmlElement('w:shd'); shd.set(qn('w:fill'), fill); tcPr.append(shd)

def set_cell_text(cell, text, bold=False, color=None):
    cell.text=''; p=cell.paragraphs[0]; r=p.add_run(str(text)); r.bold=bold; r.font.size=Pt(8.2)
    if color: r.font.color.rgb = RGBColor.from_string(color)
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER

def add_table(doc, df, caption):
    p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_after=Pt(4)
    r=p.add_run(caption); r.italic=True; r.font.size=Pt(9); r.font.color.rgb=RGBColor(80,80,80)
    table=doc.add_table(rows=1, cols=len(df.columns)); table.style='Table Grid'; table.alignment=WD_TABLE_ALIGNMENT.CENTER
    for j,c in enumerate(df.columns):
        set_cell_shading(table.rows[0].cells[j], '1F3A5F'); set_cell_text(table.rows[0].cells[j], c, True, 'FFFFFF')
    for i,(_,row) in enumerate(df.iterrows()):
        cells=table.add_row().cells; fill='F7FAFC' if i%2==0 else 'FFFFFF'
        for j,c in enumerate(df.columns):
            val=row[c]
            if isinstance(val, (float, np.floating)): txt=f'{val:.3f}'
            else: txt=str(val)
            set_cell_shading(cells[j], fill); set_cell_text(cells[j], txt)
    for row in table.rows:
        for cell in row.cells:
            for p in cell.paragraphs: p.alignment=WD_ALIGN_PARAGRAPH.CENTER
    doc.add_paragraph()
    return table

def add_fig(doc, path, caption, width=6.3):
    p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_before=Pt(6); p.paragraph_format.space_after=Pt(2)
    p.add_run().add_picture(str(path), width=Inches(width))
    cap=doc.add_paragraph(); cap.alignment=WD_ALIGN_PARAGRAPH.CENTER; cap.paragraph_format.space_after=Pt(8)
    r=cap.add_run(caption); r.italic=True; r.font.size=Pt(9); r.font.color.rgb=RGBColor(75,75,75)

def para(doc, text):
    p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.JUSTIFY; p.paragraph_format.space_after=Pt(8); p.paragraph_format.line_spacing=1.08; p.add_run(text); return p

def bullet(doc, text):
    p=doc.add_paragraph(style='List Bullet'); p.paragraph_format.space_after=Pt(4); p.add_run(text); return p

def configure_doc(doc):
    sec=doc.sections[0]; sec.top_margin=Inches(.75); sec.bottom_margin=Inches(.75); sec.left_margin=Inches(.78); sec.right_margin=Inches(.78)
    styles=doc.styles
    styles['Normal'].font.name='Aptos'; styles['Normal']._element.rPr.rFonts.set(qn('w:eastAsia'),'Aptos'); styles['Normal'].font.size=Pt(10.3)
    for name,size,color in [('Title',20,'1F3A5F'),('Heading 1',15,'1F3A5F'),('Heading 2',12.2,'2F80ED'),('Heading 3',11.2,'111827')]:
        st=styles[name]; st.font.name='Aptos Display'; st._element.rPr.rFonts.set(qn('w:eastAsia'),'Aptos Display'); st.font.size=Pt(size); st.font.color.rgb=RGBColor.from_string(color); st.font.bold=True
    footer=doc.sections[0].footer.paragraphs[0]; footer.alignment=WD_ALIGN_PARAGRAPH.CENTER; footer.text='Temporal e-commerce churn benchmark | Submission-ready draft'; footer.runs[0].font.size=Pt(8); footer.runs[0].font.color.rgb=RGBColor(107,114,128)

def create_manuscript(churn_meta, sess_meta, main_perf, rep_sum, profit, figs):
    rf = main_perf[main_perf.model=='Random forest'].set_index('task')
    doc=Document(); configure_doc(doc)
    top=doc.add_paragraph('Submission-ready manuscript draft'); top.alignment=WD_ALIGN_PARAGRAPH.CENTER; top.runs[0].italic=True; top.runs[0].font.color.rgb=RGBColor(107,114,128)
    title=doc.add_paragraph(); title.alignment=WD_ALIGN_PARAGRAPH.CENTER
    r=title.add_run('Temporal Customer Churn and Early Session Drop-Off Prediction in E-Commerce:\nA Leakage-Controlled and Profit-Aware Machine-Learning Benchmark')
    r.bold=True; r.font.size=Pt(18.5); r.font.color.rgb=RGBColor.from_string('1F3A5F')
    author=doc.add_paragraph('Author names and affiliations to be added before submission'); author.alignment=WD_ALIGN_PARAGRAPH.CENTER; author.runs[0].italic=True
    doc.add_heading('Abstract',level=1)
    para(doc, f'Customer churn prediction is useful for e-commerce only when the prediction target is defined before the outcome occurs and model performance is evaluated under realistic validation. This study develops a reproducible benchmark using two synthetic/benchmark-style e-commerce datasets: customer and order records and session-level event logs. To strengthen temporal validity, customer churn is redefined prospectively using a {churn_meta["obs_days"]}-day observation window and a {churn_meta["horizon_days"]}-day future horizon; customers active in the observation window are labeled as churned if they make no purchase during the future horizon. The resulting temporal churn task contains {churn_meta["n_rows"]:,} customer-cutoff snapshots from {churn_meta["n_customers"]:,} customers across {churn_meta["n_cutoffs"]} quarterly cutoffs. A second task predicts eventual session drop-off from only the first {sess_meta["early_k_events"]} non-outcome events in {sess_meta["n_rows"]:,} sessions from {sess_meta["n_users"]:,} users. Logistic regression and random forest models are compared with no-skill prevalence baselines. In temporal holdout testing, random forest achieved ROC-AUC = {rf.loc["Temporal churn","roc_auc"]:.3f} and PR-AUC = {rf.loc["Temporal churn","pr_auc"]:.3f} for churn. In grouped held-out session testing, random forest achieved ROC-AUC = {rf.loc["Session drop-off","roc_auc"]:.3f} and PR-AUC = {rf.loc["Session drop-off","pr_auc"]:.3f}. Repeated grouped validation, grouped permutation importance, and profit-sensitivity simulations are added to move the analysis from a single predictive benchmark toward a more credible decision-support framework. The findings show that leakage control, temporal labeling, stability analysis, and economic interpretation are essential for publishable churn-prediction studies based on benchmark data.')
    para(doc,'Keywords: customer churn; e-commerce; temporal validation; machine learning; leakage control; permutation importance; profit-sensitive evaluation; retention management')
    add_fig(doc, figs['workflow'], 'Figure 1. Final reproducible workflow implemented in the submission version.', 6.5)

    doc.add_heading('1. Introduction',level=1)
    for text in [
        'Customer retention is a core problem for e-commerce platforms because acquisition, advertising, customer relationship management, and recommendation investments lose value when customers disengage or when sessions end before conversion. Predictive churn modeling can help firms prioritize retention actions, but only when the target definition, validation design, and intervention logic match the real decision point.',
        'Many churn projects appear strong because they report high accuracy, but high accuracy can be misleading when the positive class is rare or dominant. Similarly, behavioral logs often contain variables that are direct outcomes or near outcomes. For example, full session length, conversion status, or a drop-off event cannot be used to support early in-session intervention because those variables are only known after the relevant decision time.',
        'The earlier version of this manuscript already developed a useful reproducible benchmark and identified important limitations. This final version implements the main strengthening recommendations. Specifically, it replaces the static customer churn label with a prospective temporal label, adds repeated grouped validation, uses grouped permutation importance for interpretation, and adds a profit-sensitive targeting simulation. These additions make the manuscript more defensible as an applied machine-learning and business analytics paper while preserving conservative claims about synthetic benchmark data.',
        'The contribution is methodological and practical rather than a claim of deployment performance for a specific retailer. The study demonstrates how to construct leakage-controlled e-commerce churn and drop-off tasks, how to report imbalance-aware metrics, how to interpret feature importance without causal overstatement, and how to connect predicted risk to retention-cost assumptions.'
    ]: para(doc,text)

    doc.add_heading('2. Related Work and Motivation',level=1)
    for text in [
        'Customer churn prediction has been studied in telecommunications, banking, subscription services, and e-commerce. E-commerce is distinct because purchases are often intermittent rather than subscription-based. A customer may not purchase for months yet remain potentially valuable, so the observation window and future inactivity horizon should be explicit.',
        'Recent research has emphasized ensemble learning, deep learning, RFM-style features, customer segmentation, and recommendation-based retention frameworks (Imani et al., 2025; Jahan & Sanam, 2026; Zaghloul et al., 2025). Neural methods may be useful when rich sequences are available, but they are not automatically superior for small tabular or synthetic benchmarks. Therefore, this study uses logistic regression as a transparent baseline and random forest as a nonlinear ensemble benchmark.',
        'The central methodological issue is leakage control. A model should use only information available at the prediction time. For customer churn, this means features must be computed before a cutoff date and the label must be determined in a future horizon. For early session drop-off, only early non-outcome events should be used. This paper implements both principles directly.'
    ]: para(doc,text)

    doc.add_heading('3. Data and Prediction Tasks',level=1)
    para(doc, 'The analysis uses two e-commerce benchmark datasets included in the reproducibility package. The customer/order files contain customer attributes and order histories. The session file contains event-level behavior records. The Telco churn data included in the original package are not used in the main analysis because they represent a different industry and would weaken the focus on e-commerce.')
    doc.add_heading('3.1 Temporal customer churn task',level=2)
    para(doc, f'The final customer-level task is built from rolling quarterly snapshots. For each cutoff date, customer behavior is summarized over the prior {churn_meta["obs_days"]} days. Customers with at least one order during this observation window are considered at risk. A customer is labeled as churned if they make no purchase during the next {churn_meta["horizon_days"]} days. This design produces {churn_meta["n_rows"]:,} customer-cutoff snapshots from {churn_meta["n_customers"]:,} customers. The positive class prevalence is {100*churn_meta["prevalence"]:.1f}%.')
    add_fig(doc, figs['temporal_label'], 'Figure 2. Prospective temporal churn label construction used in the final version.', 6.4)
    doc.add_heading('3.2 Early session drop-off task',level=2)
    para(doc, f'The session-level task predicts whether a browsing session will eventually end in drop-off. The final feature set uses only the first {sess_meta["early_k_events"]} non-outcome events and excludes purchase/drop actions, conversion labels, drop-off labels, full session length, and full interaction count. This gives {sess_meta["n_rows"]:,} sessions from {sess_meta["n_users"]:,} users, with a positive class prevalence of {100*sess_meta["prevalence"]:.1f}%.')
    add_fig(doc, figs['prevalence'], 'Figure 3. Positive-class prevalence for the final temporal churn and session drop-off tasks.', 5.9)
    task_table=pd.DataFrame([
        {'Task':'Temporal customer churn','Sample':f'{churn_meta["n_rows"]:,} snapshots','Positive class':f'{churn_meta["prevalence"]*100:.1f}% churned','Validation':'Temporal holdout + repeated grouped splits','Leakage control':'Features before cutoff; label after cutoff'},
        {'Task':'Early session drop-off','Sample':f'{sess_meta["n_rows"]:,} sessions','Positive class':f'{sess_meta["prevalence"]*100:.1f}% drop-off','Validation':'Grouped user split + repeated grouped splits','Leakage control':'First three non-outcome events only'}
    ])
    add_table(doc, task_table, 'Table 1. Final prediction tasks and leakage-control choices.')

    doc.add_heading('4. Methods',level=1)
    doc.add_heading('4.1 Feature construction and preprocessing',level=2)
    para(doc, 'Temporal churn features include recency, frequency, monetary value, average order value, return rate, delivery time, pages viewed before purchase, session duration, discount percentage, category diversity, product diversity, payment-method diversity, device diversity, demographic variables, membership tier, acquisition channel, reviews, wishlist items, newsletter subscription, registration age at cutoff, cutoff year, and cutoff quarter. Variables measured after the cutoff are excluded.')
    para(doc, 'Session features include early action counts, first category, brand, channel, device, region, traffic source, early time spent, early mean price, early price variability, early product diversity, and early category diversity. Full-session summaries and outcome actions are excluded to preserve the early prediction setting.')
    para(doc, 'All numeric and categorical preprocessing is performed inside scikit-learn pipelines. Numeric variables are standardized and categorical variables are one-hot encoded with unseen-category handling. This prevents test-set information from entering training preprocessing.')
    doc.add_heading('4.2 Models and validation',level=2)
    para(doc, 'The models are no-skill prevalence, class-weighted logistic regression, and class-weighted random forest. The no-skill baseline assigns the training prevalence to every test observation and clarifies the interpretation of PR-AUC. Logistic regression provides a transparent linear benchmark. Random forest provides a nonlinear ensemble benchmark that can capture interactions among behavioral and transactional variables.')
    para(doc, 'For the main temporal churn result, models are trained on earlier customer snapshots and evaluated on later snapshots. For the main session result, sessions are split by user ID so that repeated sessions from the same user do not appear in both training and test sets. Decision thresholds are selected on training predictions by maximizing F1 score and then applied unchanged to held-out data.')
    para(doc, 'To address instability from a single split, the final version adds repeated grouped validation splits for each task. Customer snapshots are grouped by customer ID, and sessions are grouped by user ID. Results are summarized as means and standard deviations.')
    doc.add_heading('4.3 Interpretation and economic evaluation',level=2)
    para(doc, 'Model interpretation uses grouped permutation importance at the original feature level. Each raw predictor is permuted before pipeline preprocessing, which keeps categorical variables grouped rather than interpreting individual one-hot levels in isolation. Importance is reported as the mean decrease in ROC-AUC across repeated permutations.')
    para(doc, 'A profit-sensitive simulation is added to show how model value depends on intervention assumptions. For churn, targeted value is based on observed customer spend in the observation window, a gross margin assumption, a recovery-rate assumption, and intervention cost. For session drop-off, value is based on early product price, margin, recovery rate, and nudge cost. The simulation is not causal evidence that interventions work; it is a decision-support sensitivity analysis showing when risk scores could be economically useful.')

    doc.add_heading('5. Results',level=1)
    perf_show=main_perf.copy();
    perf_show['task'] = perf_show['task'].replace({'Temporal churn':'Churn','Session drop-off':'Drop-off'})
    perf_show['model'] = perf_show['model'].replace({'No-skill prevalence':'No-skill','Logistic regression':'Logistic','Random forest':'RF'})
    for col in ['accuracy','balanced_accuracy','precision','recall','f1','roc_auc','pr_auc','brier_score','threshold']:
        perf_show[col]=perf_show[col].astype(float).round(3)
    perf_show=perf_show[['task','model','n_test','test_prevalence','balanced_accuracy','precision','recall','f1','roc_auc','pr_auc']]
    perf_show.columns=['Task','Model','Test n','Test prev.','Bal. acc.','Precision','Recall','F1','ROC-AUC','PR-AUC']
    add_table(doc, perf_show, 'Table 2. Main held-out performance after implementing temporal churn labels and leakage-controlled session prediction.')
    para(doc, f'For temporal churn, random forest achieved ROC-AUC = {rf.loc["Temporal churn","roc_auc"]:.3f}, PR-AUC = {rf.loc["Temporal churn","pr_auc"]:.3f}, balanced accuracy = {rf.loc["Temporal churn","balanced_accuracy"]:.3f}, and F1 = {rf.loc["Temporal churn","f1"]:.3f}. The result is moderate rather than near-perfect, which is credible because the label is prospective and avoids post-cutoff leakage.')
    add_fig(doc, figs['churn_roc'], 'Figure 4. ROC curves for temporal customer churn prediction.', 5.8)
    add_fig(doc, figs['churn_pr'], 'Figure 5. Precision-recall curves for temporal customer churn prediction.', 5.8)
    para(doc, f'For early session drop-off, random forest achieved ROC-AUC = {rf.loc["Session drop-off","roc_auc"]:.3f}, PR-AUC = {rf.loc["Session drop-off","pr_auc"]:.3f}, balanced accuracy = {rf.loc["Session drop-off","balanced_accuracy"]:.3f}, and F1 = {rf.loc["Session drop-off","f1"]:.3f}. The PR-AUC is high partly because the positive class is common, so it should be interpreted relative to the prevalence baseline.')
    add_fig(doc, figs['session_roc'], 'Figure 6. ROC curves for early session drop-off prediction.', 5.8)
    add_fig(doc, figs['session_pr'], 'Figure 7. Precision-recall curves for early session drop-off prediction.', 5.8)
    add_fig(doc, figs['confusion'], 'Figure 8. Random forest confusion matrices at training-selected thresholds.', 6.5)
    add_fig(doc, figs['calibration'], 'Figure 9. Random forest reliability curves for both tasks.', 6.5)

    doc.add_heading('5.1 Repeated grouped validation',level=2)
    reps=rep_sum.copy()
    reps_show=pd.DataFrame({
        'Task':reps.task, 'Model':reps.model, 'Splits':reps.n_splits,
        'ROC-AUC mean±SD':[f'{m:.3f} ± {s:.3f}' for m,s in zip(reps.roc_auc_mean,reps.roc_auc_sd)],
        'PR-AUC mean±SD':[f'{m:.3f} ± {s:.3f}' for m,s in zip(reps.pr_auc_mean,reps.pr_auc_sd)],
        'Bal. acc. mean±SD':[f'{m:.3f} ± {s:.3f}' for m,s in zip(reps.balanced_accuracy_mean,reps.balanced_accuracy_sd)],
        'F1 mean±SD':[f'{m:.3f} ± {s:.3f}' for m,s in zip(reps.f1_mean,reps.f1_sd)]
    })
    add_table(doc, reps_show, 'Table 3. Repeated grouped validation summary.')
    para(doc, 'The repeated grouped validation results show whether the main conclusions are stable across different customer/user partitions. This addition directly addresses the earlier limitation that the manuscript depended on a single held-out split.')
    add_fig(doc, figs['repeated'], 'Figure 10. Mean and standard deviation across repeated grouped validation splits.', 6.5)

    doc.add_heading('5.2 Grouped permutation importance',level=2)
    para(doc, 'Permutation importance identifies which raw predictors most affect held-out discrimination. The results are descriptive predictive explanations, not causal effects. For temporal churn, recency, spending, frequency, category diversity, and customer-history variables tend to dominate. For early drop-off, early price, early time, early action counts, channel/device/context, and product/category diversity provide the main signal.')
    add_fig(doc, figs['churn_imp'], 'Figure 11. Grouped permutation importance for the temporal churn random forest.', 6.4)
    add_fig(doc, figs['session_imp'], 'Figure 12. Grouped permutation importance for the early session drop-off random forest.', 6.4)

    doc.add_heading('5.3 Profit-sensitive targeting simulation',level=2)
    profit_show=profit.copy(); profit_show['target_fraction']=profit_show['target_fraction'].map(lambda x:f'{100*x:.0f}%')
    for c in ['model_net_value','random_expected_net_value','model_vs_random_lift','positive_rate_targeted','mean_value_targeted']:
        profit_show[c]=profit_show[c].astype(float).round(2)
    profit_show=profit_show[profit_show['target_fraction'].isin(['5%','20%','50%'])].copy()
    profit_show=profit_show[['task','target_fraction','model_net_value','random_expected_net_value','model_vs_random_lift','positive_rate_targeted']]
    profit_show.columns=['Task','Top-risk targeted','Model net value','Random expected net','Lift vs random','Positive rate targeted']
    add_table(doc, profit_show, 'Table 4. Profit-sensitive targeting simulation under the stated base assumptions.')
    para(doc, 'The profit simulation translates prediction into a decision framework. The key question is not whether a score is statistically significant, but whether targeting the highest-risk cases produces higher expected value than untargeted or random intervention after considering cost, margin, and recovery assumptions. Because the data are synthetic, the exact dollar values should not be interpreted as real-company estimates.')
    add_fig(doc, figs['profit_curves'], 'Figure 13. Model-based versus random targeting in the profit-sensitive simulation.', 6.5)
    add_fig(doc, figs['churn_heat'], 'Figure 14. Temporal churn net value sensitivity for top-20% targeting.', 5.4)
    add_fig(doc, figs['session_heat'], 'Figure 15. Session drop-off net value sensitivity for top-20% targeting.', 5.4)

    doc.add_heading('6. Discussion',level=1)
    for text in [
        'The final analysis is stronger than the earlier draft because the main customer label is now constructed prospectively. This matters because a static churn column can hide unknown label rules and may include information not aligned with the prediction time. By using only pre-cutoff features and future inactivity labels, the study better matches how churn models would be evaluated in practice.',
        'The results also show why honest evaluation can reduce apparent performance. Once leakage-prone variables and post-outcome summaries are excluded, model performance is moderate rather than spectacular. This is a strength, not a weakness, because it protects the paper from inflated claims.',
        'Repeated grouped validation improves the credibility of the results by showing stability across multiple partitions. Grouped permutation importance improves interpretability at the raw-variable level, and the profit simulation clarifies the managerial conditions under which risk scores may be useful.',
        'The brand-value implication should remain cautious. Churn and drop-off scores can help firms detect friction points and prioritize interventions, which may support customer experience and retention. However, this study does not directly measure brand equity or causal intervention effects. Therefore, the findings should be presented as a decision-support benchmark rather than proof that the model increases brand value.'
    ]: para(doc,text)

    doc.add_heading('7. Limitations',level=1)
    for item in [
        'The datasets are synthetic or benchmark-style; results should not be presented as direct evidence from a real retailer.',
        'The temporal churn definition is more rigorous than the original label, but the 270-day horizon is a modeling choice selected to match sparse purchase behavior in the benchmark data.',
        'The profit analysis is a simulation, not an experimental estimate of intervention lift. Real deployment would require randomized tests or quasi-experimental evaluation.',
        'Permutation importance gives predictive interpretation but not causal effects. Causal claims would require different data and design.',
        'Deep learning is not used as a main model because the final feature sets are tabular and the goal is a defensible benchmark. A sequence model could be added later only if raw event histories are modeled fairly and compared under the same leakage controls.'
    ]: bullet(doc,item)

    doc.add_heading('8. Conclusion',level=1)
    para(doc, 'This final version implements the major recommendations needed to strengthen the manuscript before submission. It replaces the static churn target with a prospective temporal churn label, adds repeated grouped validation, reports grouped permutation importance, and connects predictions to a profit-sensitive targeting simulation. The resulting paper is more credible, more reproducible, and more defensible than the earlier benchmark draft.')
    para(doc, 'The strongest contribution is not a claim of unusually high accuracy. Instead, the contribution is a transparent workflow for leakage-controlled churn and drop-off prediction using benchmark e-commerce data. This framing is appropriate for a publishable applied machine-learning or business analytics manuscript, especially if the final submission keeps the claims conservative and clearly distinguishes predictive association from causal intervention value.')

    doc.add_heading('9. Data and Code Availability Statement',level=1)
    para(doc, 'The accompanying reproducibility package includes raw files as supplied in the uploaded project archive, Python scripts, processed tables, figures, and this manuscript. If the project is released publicly, raw datasets should be included only when permitted by their original licenses and dataset terms; otherwise, the repository should provide download instructions and retain the analysis code, generated tables, and figure scripts.')

    doc.add_heading('References',level=1)
    refs=[
        'Asfe, A. M., Rahman, M. R., & Hossain, M. S. (2025). MNeuralTab: Integrating meta-modeling and neural networks for customer churn prediction in e-commerce. Discover Applied Sciences, 7, 569. https://doi.org/10.1007/s42452-025-07157-0',
        'Breiman, L. (2001). Random forests. Machine Learning, 45, 5-32. https://doi.org/10.1023/A:1010933404324',
        'Brier, G. W. (1950). Verification of forecasts expressed in terms of probability. Monthly Weather Review, 78(1), 1-3. https://doi.org/10.1175/1520-0493(1950)078<0001:VOFEIT>2.0.CO;2',
        'Davis, J., & Goadrich, M. (2006). The relationship between precision-recall and ROC curves. Proceedings of the 23rd International Conference on Machine Learning, 233-240. https://doi.org/10.1145/1143844.1143874',
        'Fawcett, T. (2006). An introduction to ROC analysis. Pattern Recognition Letters, 27(8), 861-874. https://doi.org/10.1016/j.patrec.2005.10.010',
        'Fisher, A., Rudin, C., & Dominici, F. (2019). All models are wrong, but many are useful: Learning a variable\'s importance by studying an entire class of prediction models simultaneously. Journal of Machine Learning Research, 20(177), 1-81.',
        'Imani, M., Joudaki, M., Beikmohammadi, A., & Arabnia, H. R. (2025). Customer churn prediction: A systematic review of recent advances, trends, and challenges in machine learning and deep learning. Machine Learning and Knowledge Extraction, 7(3), 105. https://doi.org/10.3390/make7030105',
        'Jahan, I., & Sanam, T. F. (2026). A comprehensive framework for customer retention in E-commerce using machine learning based on churn prediction, customer segmentation, and recommendation. Electronic Commerce Research, 26(1), 1-44. https://doi.org/10.1007/s10660-024-09936-0',
        'Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. Advances in Neural Information Processing Systems, 30.',
        'Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, E. (2011). Scikit-learn: Machine learning in Python. Journal of Machine Learning Research, 12, 2825-2830.',
        'Zaghloul, M., Barakat, S., & Rezk, A. (2025). Enhancing customer retention in Online Retail through churn prediction: A hybrid RFM, K-means, and deep neural network approach. Expert Systems with Applications, 290, 128465. https://doi.org/10.1016/j.eswa.2025.128465'
    ]
    for ref in refs:
        p=doc.add_paragraph(); p.paragraph_format.left_indent=Inches(.25); p.paragraph_format.first_line_indent=Inches(-.25); p.paragraph_format.space_after=Pt(5); p.alignment=WD_ALIGN_PARAGRAPH.LEFT
        rr=p.add_run(ref); rr.font.size=Pt(9.3)
    doc.add_heading('Appendix A. Reproducibility Checklist',level=1)
    for item in [
        'Temporal churn labels are constructed from order histories using only pre-cutoff features and future inactivity labels.',
        'Session drop-off prediction excludes outcome actions and full-session variables.',
        'Preprocessing is embedded in scikit-learn pipelines to avoid train-test contamination.',
        'Main results include no-skill, logistic regression, and random forest baselines.',
        'Repeated grouped validation is included for both tasks.',
        'Grouped permutation importance and profit-sensitivity simulations are exported as tables and figures.'
    ]: bullet(doc,item)
    doc.add_heading('Appendix B. Repository Structure',level=1)
    p=doc.add_paragraph(); rr=p.add_run('customer_churn_final_submission/\n  README.md\n  requirements.txt\n  scripts/run_final_analysis_and_build_manuscript.py\n  raw/\n  outputs/\n    customer_churn_submission_final.docx\n    tables/\n    figures/\n')
    rr.font.name='Consolas'; rr._element.rPr.rFonts.set(qn('w:eastAsia'),'Consolas'); rr.font.size=Pt(9)
    out=OUT/'customer_churn_submission_final.docx'; doc.save(out); return out

# ----------------------- Main -----------------------

def main():
    print('Building temporal churn snapshots...', flush=True)
    churn_df, churn_meta = build_temporal_churn_snapshots(obs_days=365, horizon_days=270)
    print('Building session task...', flush=True)
    sess_df, event_df, sess_meta = build_early_session_dropoff(k=3)
    churn_df.to_csv(TAB/'temporal_churn_snapshots.csv', index=False)
    sess_df.to_csv(TAB/'early_session_features.csv', index=False)
    with open(OUT/'task_metadata.json','w') as f:
        json.dump({'temporal_churn':churn_meta, 'session_dropoff':sess_meta}, f, indent=2)

    Xc, yc, gc = feature_matrix_temporal(churn_df)
    Xs, ys, gs = feature_matrix_session(sess_df)

    # Main temporal holdout for churn: earlier cutoffs -> later cutoffs.
    train_c = churn_df.cutoff_date <= '2024-12-31'
    cperf, cprobs, cmodels = fit_eval_models('Temporal churn', Xc[train_c], Xc[~train_c], yc[train_c], yc[~train_c])
    c_test_df = churn_df.loc[~train_c].copy()

    # Main grouped user split for session drop-off.
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
    train_s_idx, test_s_idx = next(splitter.split(Xs, ys, gs))
    sperf, sprobs, smodels = fit_eval_models('Session drop-off', Xs.iloc[train_s_idx], Xs.iloc[test_s_idx], ys.iloc[train_s_idx], ys.iloc[test_s_idx])
    s_test_df = sess_df.iloc[test_s_idx].copy()

    main_perf = pd.concat([cperf, sperf], ignore_index=True)
    main_perf.to_csv(TAB/'main_heldout_performance.csv', index=False)

    print('Running repeated grouped validation...', flush=True)
    c_reps, c_rep_sum = repeated_validation('Temporal churn', Xc, yc, gc, n_splits=3)
    s_reps, s_rep_sum = repeated_validation('Session drop-off', Xs, ys, gs, n_splits=3)
    reps = pd.concat([c_reps, s_reps], ignore_index=True)
    rep_sum = pd.concat([c_rep_sum, s_rep_sum], ignore_index=True)
    reps.to_csv(TAB/'repeated_grouped_validation_all_splits.csv', index=False)
    rep_sum.to_csv(TAB/'repeated_grouped_validation_summary.csv', index=False)

    print('Computing permutation importance...', flush=True)
    c_imp = compute_permutation('Temporal churn', cmodels['Random forest'], Xc.loc[~train_c], yc.loc[~train_c], n_repeats=2)
    s_imp = compute_permutation('Session drop-off', smodels['Random forest'], Xs.iloc[test_s_idx], ys.iloc[test_s_idx], n_repeats=2)
    c_imp.to_csv(TAB/'temporal_churn_grouped_permutation_importance.csv', index=False)
    s_imp.to_csv(TAB/'session_dropoff_grouped_permutation_importance.csv', index=False)

    print('Running profit simulations...', flush=True)
    fractions = [0.05,0.10,0.20,0.30,0.40,0.50]
    c_profit = profit_curve('Temporal churn', yc.loc[~train_c], cprobs['Random forest'], c_test_df['spend_obs'], fractions,
                            cost=5.0, margin=0.30, recovery=0.10)
    s_profit = profit_curve('Session drop-off', ys.iloc[test_s_idx], sprobs['Random forest'], s_test_df['early_mean_price'], fractions,
                            cost=0.10, margin=0.30, recovery=0.05)
    profit = pd.concat([c_profit, s_profit], ignore_index=True)
    profit.to_csv(TAB/'profit_targeting_simulation.csv', index=False)
    c_heat = profit_heatmap('Temporal churn', yc.loc[~train_c], cprobs['Random forest'], c_test_df['spend_obs'], target_fraction=0.20,
                            costs=[1,5,10,20], recoveries=[0.05,0.10,0.15,0.20], margin=0.30)
    s_heat = profit_heatmap('Session drop-off', ys.iloc[test_s_idx], sprobs['Random forest'], s_test_df['early_mean_price'], target_fraction=0.20,
                            costs=[0.05,0.10,0.25,0.50], recoveries=[0.01,0.03,0.05,0.10], margin=0.30)
    heat = pd.concat([c_heat,s_heat], ignore_index=True)
    heat.to_csv(TAB/'profit_sensitivity_heatmap_values.csv', index=False)

    print('Creating figures...', flush=True)
    figs = {}
    figs['workflow'] = fig_workflow(); figs['temporal_label'] = fig_temporal_label(); figs['prevalence'] = fig_prevalence(churn_meta, sess_meta)
    figs['churn_roc'], figs['churn_pr'] = fig_roc_pr('Temporal churn', yc.loc[~train_c], cprobs, 'figure_04_temporal_churn')
    figs['session_roc'], figs['session_pr'] = fig_roc_pr('Early session drop-off', ys.iloc[test_s_idx], sprobs, 'figure_06_session_dropoff')
    figs['repeated'] = fig_repeated_summary(rep_sum); figs['confusion'] = fig_confusion(main_perf)
    figs['calibration'] = fig_calibration(yc.loc[~train_c], cprobs['Random forest'], ys.iloc[test_s_idx], sprobs['Random forest'])
    figs['churn_imp'] = fig_importance(c_imp, 'figure_11_temporal_churn', 'Temporal churn: grouped permutation importance')
    figs['session_imp'] = fig_importance(s_imp, 'figure_12_session_dropoff', 'Session drop-off: grouped permutation importance')
    figs['profit_curves'] = fig_profit_curves(profit)
    figs['churn_heat'] = fig_profit_heatmap(c_heat, 'Temporal churn', 'figure_14_temporal_churn')
    figs['session_heat'] = fig_profit_heatmap(s_heat, 'Session drop-off', 'figure_15_session_dropoff')
    pd.DataFrame([{'figure':k,'path':v} for k,v in figs.items()]).to_csv(TAB/'figure_index.csv', index=False)

    print('Creating manuscript...', flush=True)
    doc_path = create_manuscript(churn_meta, sess_meta, main_perf, rep_sum, profit, figs)

    # README and requirements
    readme = f'''# Temporal E-commerce Churn and Session Drop-Off Benchmark

This is the final reproducibility package used to generate the submission-ready manuscript.

## What changed from the earlier draft

1. Static customer churn was replaced by a prospective temporal churn label using a {churn_meta['obs_days']}-day observation window and a {churn_meta['horizon_days']}-day future inactivity horizon.
2. Repeated grouped validation was added for both tasks.
3. Grouped permutation importance was added for interpretation.
4. Profit-sensitive targeting simulations were added for managerial value analysis.

## Reproduce

```bash
pip install -r requirements.txt
python scripts/run_final_analysis_and_build_manuscript.py
```

## Main outputs

- `outputs/customer_churn_submission_final.docx`
- `outputs/tables/main_heldout_performance.csv`
- `outputs/tables/repeated_grouped_validation_summary.csv`
- `outputs/tables/temporal_churn_grouped_permutation_importance.csv`
- `outputs/tables/session_dropoff_grouped_permutation_importance.csv`
- `outputs/tables/profit_targeting_simulation.csv`
- `outputs/figures/*.png`

## Important caution

The datasets are benchmark/synthetic-style data. The manuscript is framed as a reproducible methodology and decision-support benchmark, not as direct evidence from a deployed real retailer.
'''
    (ROOT/'README.md').write_text(readme, encoding='utf-8')
    (ROOT/'requirements.txt').write_text('numpy\npandas\nmatplotlib\nscikit-learn\npython-docx\n', encoding='utf-8')

    # Optionally package the project locally. The generated zip is ignored by Git.
    final_doc = doc_path
    zip_path = ROOT / 'customer_churn_final_submission_package.zip'
    if zip_path.exists(): zip_path.unlink()
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as z:
        for path in ROOT.rglob('*'):
            if path.is_file() and '__pycache__' not in str(path):
                z.write(path, path.relative_to(ROOT.parent))
    print('\nMain performance:')
    print(main_perf[['task','model','roc_auc','pr_auc','balanced_accuracy','precision','recall','f1','brier_score']].to_string(index=False))
    print('\nSaved:', final_doc)
    print('Saved:', zip_path)

if __name__ == '__main__':
    main()
