
"""
XGBoost + eMPA Optimizer — Multi-Dataset Pipeline
===================================================
Supports:
  • Any number of CSV datasets in DATASETS_DIR
  • Auto-detects binary vs multiclass from the 'target' column
  • Creates one output folder per dataset under RESULTS_ROOT
  • Saves CSVs, plots, and trained models per dataset

Dataset format expected:
  - First row  : column headers (gene IDs + 'target')
  - Last column: 'target' (class label — string or numeric)
  - All other columns: numeric feature values
  
Paper "Golden Section-Based Weighted Average Fusion and Modified Marine Predator Optimization for High-Dimensional Data Classification and Global Optimization"
Rafal Abdulhameed Saeed a, Nazar K. Hussein a  , David Guinovart b , and Mohammed Qaraad b*  
a Department of Mathematics, College of Computer Sciences and Mathematics, Tikrit University, Iraq, ra230036pcm@st.tu.edu.iq, and nazar.dikhil@tu.edu.iq
b The Hormel Institute, University of Minnesota, 801 16th Ave NE, Austin, 55912, MN, USA, guino001@umn.edu, and qaraa001@umn.edu
* Corresponding author: Mohammed Qaraad, qaraa001@umn.edu

"""

# ============================================================
# IMPORTS
# ============================================================
import numpy
import numpy as np
import pandas as pd
import random
import math
import time
import os
import warnings
import joblib
import traceback

import matplotlib
matplotlib.use('Agg')          # non-interactive backend — safe for batch runs
import matplotlib.pyplot as plt
import seaborn as sns
import xgboost as xgb

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder, label_binarize
from sklearn.metrics import (
    accuracy_score, f1_score, recall_score, precision_score,
    roc_auc_score, confusion_matrix,
    roc_curve, auc
)

warnings.filterwarnings("ignore")

# ============================================================
# ╔══════════════════════════════════════════════════════════╗
# ║               USER CONFIGURATION                        ║
# ╚══════════════════════════════════════════════════════════╝
# ============================================================

# Directory that contains all dataset CSV files
DATASETS_DIR = "."                      # change to your folder path

# List of dataset filenames to process (fix the typo in Breastcan.scv → .csv)
DATASET_FILES = [
    'alon.csv',
    #'Breastcan.csv',   # NOTE: original had typo '.scv' — corrected to '.csv'
    'bur.csv',
    'chin.csv',
    #'Endocan.csv',
    'Golub.csv',
    #'Gravier.csv',
    'Procan.csv',
    'sun.csv',
    #'west.csv',
]

# Root folder where all per-dataset result folders will be created
RESULTS_ROOT = "eMPA_results"

# Name of the label column in every CSV
LABEL_COLUMN = "target"

# Cross-validation & run settings
KFOLD_NUMBER = 5
N_RUNS       = 20

# eMPA settings
EMPA_AGENTS  = 20
EMPA_ITERS   = 20

# Global random seed
RANDOM_SEED  = 100
np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)


# ============================================================
# SOLUTION CLASS  (required by eMPA)
# ============================================================
class solution:
    def __init__(self):
        self.best           = float("inf")
        self.bestIndividual = None
        self.convergence    = None
        self.optimizer      = ""
        self.objfname       = ""
        self.startTime      = ""
        self.endTime        = ""
        self.executionTime  = 0


# ============================================================
# OBJECTIVE FUNCTION WRAPPER
# ============================================================
class ObjectiveFunctionWrapper:
    """Wraps a plain callable → objf.evaluate(x_array) interface for eMPA."""
    def __init__(self, func):
        self._func = func

    def evaluate(self, x):
        return self._func(*x)


# ============================================================
# LEVY FLIGHT  (2-D matrix, used by eMPA)
# ============================================================
def levy(SearchAgents_no, dim, beta=1.5):
    sigma = (
        math.gamma(1 + beta) * math.sin(math.pi * beta / 2) /
        (math.gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2))
    ) ** (1 / beta)
    u    = 0.01 * numpy.random.randn(SearchAgents_no, dim) * sigma
    v    = numpy.random.randn(SearchAgents_no, dim)
    step = u / numpy.abs(v) ** (1 / beta)
    return step


# ============================================================
# MUTATION HELPER
# ============================================================
def _mutation__(current_pos, new_pos, dim, crossover_ratio, lb, ub):
    pos_new = numpy.where(
        numpy.random.uniform(0, 1, dim) < crossover_ratio,
        current_pos, new_pos
    )
    return pos_new


# ============================================================
# eMPA OPTIMIZER
# ============================================================
def eMPA(objf, lb, ub, dim, SearchAgents_no, Max_iter, function_name):
    """Enhanced Marine Predators Algorithm with modified Lévy flight."""
    if not isinstance(lb, list):
        lb = [lb] * dim
    if not isinstance(ub, list):
        ub = [ub] * dim

    Top_predator_pos = numpy.zeros(dim)
    Top_predator_fit = float("inf")
    Fitness          = numpy.full(SearchAgents_no, float("inf"))

    Prey = numpy.zeros((SearchAgents_no, dim))
    for i in range(dim):
        Prey[:, i] = numpy.random.uniform(0, 1, SearchAgents_no) * (ub[i] - lb[i]) + lb[i]

    for i in range(SearchAgents_no):
        Fitness[i] = objf.evaluate(Prey[i, :])
        if Fitness[i] < Top_predator_fit:
            Top_predator_fit = Fitness[i]
            Top_predator_pos = Prey[i, :].copy()

    convergence_curve = numpy.zeros(Max_iter)

    s = solution()
    print(f'  [eMPA] Optimising "{function_name}"')
    timerStart  = time.time()
    s.startTime = time.strftime("%Y-%m-%d-%H-%M-%S")

    FADs = 0.2
    P    = 0.5
    t    = 0

    while t < Max_iter:
        CF = (1 - t / Max_iter) ** (2 * t / Max_iter)
        k  = round(SearchAgents_no - t * ((SearchAgents_no - 1) / Max_iter))

        for i in range(SearchAgents_no):
            RL   = 0.05 * levy(SearchAgents_no, dim, 1.5)
            Xnew = numpy.zeros(dim)

            ids_except = [_ for _ in range(SearchAgents_no) if _ != i]
            id_1, id_2 = random.sample(ids_except, 2)

            if i < k:                                                   # Phase 1
                Xnew = Top_predator_pos + RL[i, :] * (Prey[id_1, :] - Prey[id_2, :]) / 2
            else:                                                        # Phase 2
                alpha3 = RL[i, :] * (RL[i, :] * Top_predator_pos - Prey[i, :])
                Xnew   = Top_predator_pos + P * CF * alpha3

            # FADs effect
            r1     = numpy.random.rand()
            alpha4 = (FADs * (1 - r1) + r1) * (Top_predator_pos - Prey[id_2, :])
            Xnew   = Xnew + alpha4

            # Golden-ratio crossover (20 % probability)
            if numpy.random.rand() < 0.2:
                ids_except = [_ for _ in range(SearchAgents_no) if _ != i]
                id_1, id_2 = random.sample(ids_except, 2)
                Xnew1 = Top_predator_pos + 0.618 * (Prey[id_1, :] - Prey[id_2, :])
                Xnew2 = Prey[i, :]       - 0.618 * (Prey[id_1, :] - Prey[id_2, :])
                Xnew  = 0.7 * Xnew1 + 0.3 * Xnew2

            Xnew      = _mutation__(Prey[i, :], Xnew, dim, 0.1, lb, ub)
            Xnew      = numpy.clip(Xnew, lb, ub)
            Xnew_Cost = objf.evaluate(Xnew)

            if Fitness[i] > Xnew_Cost:
                Fitness[i]  = Xnew_Cost
                Prey[i, :]  = Xnew
                if Fitness[i] < Top_predator_fit:
                    Top_predator_pos = Prey[i, :].copy()
                    Top_predator_fit = Fitness[i]

        convergence_curve[t] = Top_predator_fit
        print(f"    Iter {t+1:>3}/{Max_iter} | Best = {Top_predator_fit:.6f}")
        t += 1

    timerEnd           = time.time()
    s.endTime          = time.strftime("%Y-%m-%d-%H-%M-%S")
    s.executionTime    = timerEnd - timerStart
    s.convergence      = convergence_curve
    s.optimizer        = "eMPA"
    s.objfname         = function_name
    s.best             = Top_predator_fit
    s.bestIndividual   = Top_predator_pos
    return s


# ============================================================
# TASK-TYPE AUTO-DETECTION
# ============================================================
def detect_task(y):
    """Returns ('binary', 2) or ('multiclass', N) depending on unique labels."""
    n_classes = len(np.unique(y))
    task      = 'binary' if n_classes == 2 else 'multiclass'
    return task, n_classes


# ============================================================
# XGBoost PARAMETER BUILDER  — switches on task automatically
# ============================================================
def build_xgb_params(task, n_classes, learning_rate, max_depth,
                     colsample_bytree, reg_alpha, reg_lambda, gamma=0.0):
    base = {
        'max_depth':        int(max_depth),
        'learning_rate':    learning_rate,
        'gamma':            gamma,
        'colsample_bytree': colsample_bytree,
        'reg_alpha':        reg_alpha,
        'reg_lambda':       reg_lambda,
        'random_state':     RANDOM_SEED,
    }
    if task == 'binary':
        base.update({'objective': 'binary:logistic', 'eval_metric': 'logloss'})
    else:
        base.update({'objective': 'multi:softprob',
                     'num_class': n_classes,
                     'eval_metric': 'mlogloss'})
    return base


# ============================================================
# PREDICTION HELPER
# ============================================================
def predict_from_proba(task, y_pred_proba):
    """binary → threshold 0.5;  multiclass → argmax."""
    if task == 'binary':
        return (y_pred_proba >= 0.5).astype(int)
    return np.argmax(y_pred_proba, axis=1)


# ============================================================
# ROC-AUC HELPER
# ============================================================
def compute_roc_auc(task, y_true, y_pred_proba):
    if task == 'binary':
        return roc_auc_score(y_true, y_pred_proba)
    return roc_auc_score(y_true, y_pred_proba, multi_class='ovr', average='weighted')


# ============================================================
# SPECIFICITY HELPER
# ============================================================
def compute_specificity(task, cm, n_classes):
    if task == 'binary':
        tn, fp, fn, tp = cm.ravel()
        return tn / (tn + fp) if (tn + fp) > 0 else 0.0
    specs = []
    for c in range(n_classes):
        tp = cm[c, c];  fn = cm[c, :].sum() - tp
        fp = cm[:, c].sum() - tp;  tn = cm.sum() - tp - fn - fp
        specs.append(tn / (tn + fp) if (tn + fp) > 0 else 0.0)
    return float(np.mean(specs))


# ============================================================
# LOAD & VALIDATE DATASET
# ============================================================
def load_dataset(filepath, label_col=LABEL_COLUMN):
    """
    Load a CSV where:
      - Row 0 is the header (gene IDs + label column name)
      - Last column is `label_col` (the target)
      - All other columns are numeric features

    Returns X (DataFrame), y (encoded int array), class_names, label_encoder
    """
    df = pd.read_csv(filepath)

    if label_col not in df.columns:
        raise ValueError(
            f"Column '{label_col}' not found in {filepath}.\n"
            f"Available columns (last 5): {list(df.columns[-5:])}"
        )

    # Separate features and labels
    X = df.drop(columns=[label_col])
    y_raw = df[label_col]

    # Drop any completely-NaN feature columns, then impute remaining NaNs
    X = X.dropna(axis=1, how='all')
    X = X.fillna(X.mean(numeric_only=True))

    # Encode labels → 0-based integers
    le          = LabelEncoder()
    y           = le.fit_transform(y_raw.astype(str))
    class_names = le.classes_

    return X.values.astype(np.float32), y, class_names, le


# ============================================================
# TRAIN  (eMPA hyperparameter optimisation + final model)
# ============================================================
def train_xgboost_model_kfold(X, y, class_names, k=5):
    X = np.array(X, dtype=np.float32)
    y = np.array(y).flatten()

    task, n_classes = detect_task(y)

    print(f"\n  Task         : {task.upper()}  ({n_classes} classes)")
    print(f"  Samples      : {X.shape[0]}   Features : {X.shape[1]}")
    print(f"  Distribution : {np.bincount(y).tolist()}")

    # ---- inner objective for eMPA ----
    def objective(learning_rate, max_depth, colsample_bytree, reg_alpha, reg_lambda):
        params = build_xgb_params(task, n_classes,
                                  learning_rate, max_depth,
                                  colsample_bytree, reg_alpha, reg_lambda)
        skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=RANDOM_SEED)
        accs = []
        for tr_idx, val_idx in skf.split(X, y):
            X_tr, X_val = X[tr_idx], X[val_idx]
            y_tr, y_val = y[tr_idx], y[val_idx]
            dtrain = xgb.DMatrix(X_tr,  label=y_tr)
            dval   = xgb.DMatrix(X_val, label=y_val)
            model  = xgb.train(
                params, dtrain, num_boost_round=200,
                evals=[(dtrain, 'train'), (dval, 'val')],
                early_stopping_rounds=20, verbose_eval=False
            )
            y_proba = model.predict(dval)
            y_pred  = predict_from_proba(task, y_proba)
            accs.append(accuracy_score(y_val, y_pred))
        return -float(np.mean(accs))

    # ---- search space ----
    param_bounds = {
        'learning_rate':    np.arange(0.001, 1.0,   0.1),
        'max_depth':        np.arange(5,    16,     1),
        'colsample_bytree': np.arange(0.1,  1.0,   0.1),
        'reg_alpha':        np.arange(1e-7, 100.0, 0.01),
        'reg_lambda':       np.arange(1e-7, 100.0, 0.01),
    }
    dim = len(param_bounds)
    lb  = [v[0]  for v in param_bounds.values()]
    ub  = [v[-1] for v in param_bounds.values()]

    # ---- run eMPA ----
    wrapped = ObjectiveFunctionWrapper(objective)
    result  = eMPA(wrapped, lb, ub, dim,
                   SearchAgents_no=EMPA_AGENTS,
                   Max_iter=EMPA_ITERS,
                   function_name=f"XGB_{task}_HyperOpt")

    best_vec  = result.bestIndividual
    best_params = {pk: best_vec[i] for i, pk in enumerate(param_bounds)}
    best_params['max_depth'] = int(best_params['max_depth'])
    best_params['gamma']     = 0.0

    print(f"\n  Best params  : {best_params}")
    print(f"  Best CV Acc  : {-result.best:.4f}")

    opt_results = {
        'convergence_curve': result.convergence,
        'run_time':          result.executionTime,
        'best_score':        result.best
    }

    # ---- final model on full data ----
    final_params = build_xgb_params(
        task, n_classes,
        best_params['learning_rate'], best_params['max_depth'],
        best_params['colsample_bytree'],
        best_params['reg_alpha'],     best_params['reg_lambda'],
        gamma=0.0
    )
    dtrain_full = xgb.DMatrix(X, label=y)
    final_model = xgb.train(final_params, dtrain_full,
                             num_boost_round=200, verbose_eval=False)

    return final_model, best_params, -result.best, opt_results, task, n_classes


# ============================================================
# EVALUATE  (k-fold metrics)
# ============================================================
def evaluate_xgboost_model_kfold(X, y, best_params, task, n_classes,
                                  k=5, dataset_name=""):
    X = np.array(X, dtype=np.float32)
    y = np.array(y).flatten()

    avg = 'binary' if task == 'binary' else 'weighted'
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=RANDOM_SEED)
    fold_results = []

    for fold, (tr_idx, val_idx) in enumerate(skf.split(X, y), 1):
        X_tr, X_val = X[tr_idx], X[val_idx]
        y_tr, y_val = y[tr_idx], y[val_idx]

        params = build_xgb_params(
            task, n_classes,
            best_params['learning_rate'], best_params['max_depth'],
            best_params['colsample_bytree'],
            best_params['reg_alpha'],     best_params['reg_lambda'],
            gamma=best_params.get('gamma', 0.0)
        )
        dtrain = xgb.DMatrix(X_tr,  label=y_tr)
        dval   = xgb.DMatrix(X_val, label=y_val)
        model  = xgb.train(params, dtrain, num_boost_round=200, verbose_eval=False)

        y_proba = model.predict(dval)
        y_pred  = predict_from_proba(task, y_proba)

        cm = confusion_matrix(y_val, y_pred)

        fold_results.append({
            'fold':         fold,
            'accuracy':     accuracy_score(y_val, y_pred),
            'f1_score':     f1_score(       y_val, y_pred, average=avg, zero_division=0),
            'precision':    precision_score(y_val, y_pred, average=avg, zero_division=0),
            'recall':       recall_score(   y_val, y_pred, average=avg, zero_division=0),
            'roc_auc':      compute_roc_auc(task, y_val, y_proba),
            'specificity':  compute_specificity(task, cm, n_classes),
            'y_true':       y_val,
            'y_pred':       y_pred,
            'y_pred_proba': y_proba,
        })

    def _mean(key): return float(np.mean([r[key] for r in fold_results]))
    def _std( key): return float(np.std( [r[key] for r in fold_results]))

    summary = {
        'fold_results':     fold_results,
        'mean_accuracy':    _mean('accuracy'),
        'std_accuracy':     _std ('accuracy'),
        'mean_f1':          _mean('f1_score'),
        'mean_precision':   _mean('precision'),
        'mean_recall':      _mean('recall'),
        'mean_roc_auc':     _mean('roc_auc'),
        'mean_specificity': _mean('specificity'),
    }

    auc_lbl = 'standard' if task == 'binary' else 'OvR weighted'
    print(f"\n  ── {task.upper()} results  [{dataset_name}] ──")
    print(f"  Accuracy     : {summary['mean_accuracy']:.4f} ± {summary['std_accuracy']:.4f}")
    print(f"  F1 ({avg:>8}) : {summary['mean_f1']:.4f}")
    print(f"  Precision    : {summary['mean_precision']:.4f}")
    print(f"  Recall       : {summary['mean_recall']:.4f}")
    print(f"  Specificity  : {summary['mean_specificity']:.4f}")
    print(f"  ROC AUC ({auc_lbl}): {summary['mean_roc_auc']:.4f}")
    for r in fold_results:
        print(f"    Fold {r['fold']}: Acc={r['accuracy']:.4f}  "
              f"F1={r['f1_score']:.4f}  AUC={r['roc_auc']:.4f}")

    return summary


# ============================================================
# PLOTS
# ============================================================
def plot_roc_curve(evaluation_results, task, class_names, dataset_name, out_dir):
    all_y_true  = np.concatenate([r['y_true']       for r in evaluation_results['fold_results']])
    all_y_proba = np.concatenate([r['y_pred_proba']  for r in evaluation_results['fold_results']])

    fig, ax = plt.subplots(figsize=(9, 7))

    if task == 'binary':
        fpr, tpr, _ = roc_curve(all_y_true, all_y_proba)
        ax.plot(fpr, tpr, lw=2, color='darkorange',
                label=f'ROC (AUC = {auc(fpr, tpr):.3f})')
    else:
        n_cls  = all_y_proba.shape[1]
        y_bin  = label_binarize(all_y_true, classes=list(range(n_cls)))
        colors = plt.cm.tab10(np.linspace(0, 1, n_cls))
        for c in range(n_cls):
            fpr, tpr, _ = roc_curve(y_bin[:, c], all_y_proba[:, c])
            lbl = class_names[c] if class_names is not None else f"Class {c}"
            ax.plot(fpr, tpr, lw=2, color=colors[c],
                    label=f'{lbl} (AUC = {auc(fpr, tpr):.3f})')

    ax.plot([0, 1], [0, 1], 'k--', lw=1.5, label='Random')
    ax.set_xlim([0, 1]); ax.set_ylim([0, 1.05])
    ax.set_xlabel('False Positive Rate'); ax.set_ylabel('True Positive Rate')
    ax.set_title(f'ROC Curve{"s (OvR)" if task!="binary" else ""} — {dataset_name}')
    ax.legend(loc='lower right'); ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f'roc_curve_{dataset_name}.png'),
                dpi=300, bbox_inches='tight')
    plt.close(fig)


def plot_confusion_matrix(evaluation_results, task, class_names, dataset_name, out_dir):
    all_y_true = np.concatenate([r['y_true'] for r in evaluation_results['fold_results']])
    all_y_pred = np.concatenate([r['y_pred'] for r in evaluation_results['fold_results']])
    cm     = confusion_matrix(all_y_true, all_y_pred)
    labels = (list(class_names) if class_names is not None
              else [f'Class {i}' for i in range(cm.shape[0])])

    sz  = max(6, cm.shape[0])
    fig, ax = plt.subplots(figsize=(sz + 1, sz))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_xlabel('Predicted'); ax.set_ylabel('Actual')
    task_lbl = 'Binary' if task == 'binary' else 'Multiclass'
    ax.set_title(f'Confusion Matrix — {dataset_name}\n{task_lbl} Classification')
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f'confusion_matrix_{dataset_name}.png'),
                dpi=300, bbox_inches='tight')
    plt.close(fig)
    return cm


def plot_convergence(all_opt_results, dataset_name, n_runs, out_dir):
    fig, ax = plt.subplots(figsize=(11, 6))
    for run_idx, opt in enumerate(all_opt_results, 1):
        ax.plot(opt['convergence_curve'],
                label=f'Run {run_idx} (final: {-opt["best_score"]:.4f})',
                alpha=0.8, linewidth=2)
    ax.set_xlabel('Iteration'); ax.set_ylabel('Fitness (−Accuracy)')
    ax.set_title(f'eMPA Convergence — {dataset_name} ({n_runs} runs)')
    ax.legend(); ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f'convergence_{dataset_name}.png'),
                dpi=300, bbox_inches='tight')
    plt.close(fig)


def plot_accuracy_bars(combined_kfold_df, dataset_name, n_runs, out_dir):
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(range(1, n_runs + 1),
           combined_kfold_df['Mean_CV_Accuracy'],
           yerr=combined_kfold_df['Std_CV_Accuracy'],
           capsize=5, alpha=0.75, color='steelblue')
    mean_val = combined_kfold_df['Mean_CV_Accuracy'].mean()
    ax.axhline(y=mean_val, color='red', linestyle='--',
               label=f'Mean: {mean_val:.4f}')
    ax.set_xlabel('Run Number'); ax.set_ylabel('K-Fold CV Accuracy')
    ax.set_title(f'CV Accuracy per Run — {dataset_name}')
    ax.legend(); ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f'accuracy_per_run_{dataset_name}.png'),
                dpi=300, bbox_inches='tight')
    plt.close(fig)


# ============================================================
# PER-DATASET RUNNER
# ============================================================
def run_dataset(csv_path, dataset_name, out_dir):
    """
    Full pipeline for a single dataset:
      load → train (eMPA) → evaluate → save results + plots
    """
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, f'log_{dataset_name}.txt')

    print(f"\n{'#'*65}")
    print(f"#  DATASET : {dataset_name}")
    print(f"#  Output  : {out_dir}")
    print(f"{'#'*65}")

    # ── Load ──────────────────────────────────────────────
    X, y, class_names, label_encoder = load_dataset(csv_path)
    task, n_classes = detect_task(y)

    joblib.dump(label_encoder, os.path.join(out_dir, 'label_encoder.pkl'))

    print(f"  Loaded   : {X.shape[0]} samples × {X.shape[1]} features")
    print(f"  Classes  : {list(class_names)}  → task = {task.upper()}")

    # ── Storage across runs ────────────────────────────────
    all_models    = []
    all_opt       = []
    all_params    = []
    all_kfold     = []
    task_global   = task

    print(f"\n  Running {N_RUNS} repetitions × {KFOLD_NUMBER}-fold CV  [eMPA]\n")

    for run in range(1, N_RUNS + 1):
        print(f"\n  ── Run {run}/{N_RUNS} ──────────────────────")
        (model, best_params, best_cv_acc,
         opt_results, task_global, n_classes) = train_xgboost_model_kfold(
            X, y, class_names, k=KFOLD_NUMBER
        )
        all_models.append(model)
        all_params.append(best_params)
        all_opt.append(opt_results)

        kfold_res = evaluate_xgboost_model_kfold(
            X, y, best_params, task_global, n_classes,
            k=KFOLD_NUMBER,
            dataset_name=f"{dataset_name}_run{run}"
        )
        all_kfold.append(kfold_res)

        # per-fold detail CSV
        pd.DataFrame([
            {k2: v for k2, v in r.items()
             if k2 not in ('y_true', 'y_pred', 'y_pred_proba')}
            for r in kfold_res['fold_results']
        ]).to_csv(os.path.join(out_dir, f'fold_details_run{run}.csv'), index=False)

        print(f"  Run {run} done | Best CV Acc = {best_cv_acc:.4f}")

    # ── Aggregate CSVs ────────────────────────────────────
    conv_rows, stat_rows, kfold_rows = [], [], []
    for i, (opt, kf) in enumerate(zip(all_opt, all_kfold), 1):
        for j, v in enumerate(opt['convergence_curve']):
            conv_rows.append({'Run': i, 'Iteration': j, 'Fitness': v})
        stat_rows.append({
            'Run':              i,
            'Task':             task_global,
            'Dataset':          dataset_name,
            'Run_Time_s':       opt['run_time'],
            'Best_Score':       opt['best_score'],
            'Best_CV_Accuracy': -opt['best_score'],
        })
        kfold_rows.append({
            'Run':              i,
            'Task':             task_global,
            'Dataset':          dataset_name,
            'Mean_CV_Accuracy': kf['mean_accuracy'],
            'Std_CV_Accuracy':  kf['std_accuracy'],
            'Mean_F1':          kf['mean_f1'],
            'Mean_Precision':   kf['mean_precision'],
            'Mean_Recall':      kf['mean_recall'],
            'Mean_ROC_AUC':     kf['mean_roc_auc'],
            'Mean_Specificity': kf['mean_specificity'],
        })

    conv_df  = pd.DataFrame(conv_rows)
    stat_df  = pd.DataFrame(stat_rows)
    kfold_df = pd.DataFrame(kfold_rows)

    conv_df.to_csv( os.path.join(out_dir, 'convergence_all_runs.csv'),    index=False)
    stat_df.to_csv( os.path.join(out_dir, 'optimization_all_runs.csv'),   index=False)
    kfold_df.to_csv(os.path.join(out_dir, 'cv_results_all_runs.csv'),     index=False)

    # ── Summary print ─────────────────────────────────────
    print(f"\n  {'='*55}")
    print(f"  SUMMARY  [{dataset_name}]  Task: {task_global.upper()}")
    print(f"  {'='*55}")
    print(f"  Mean Best CV Acc  : {stat_df['Best_CV_Accuracy'].mean():.4f}"
          f" ± {stat_df['Best_CV_Accuracy'].std():.4f}")
    print(f"  Mean KFold CV Acc : {kfold_df['Mean_CV_Accuracy'].mean():.4f}"
          f" ± {kfold_df['Mean_CV_Accuracy'].std():.4f}")
    print(f"  Best CV Acc (max) : {stat_df['Best_CV_Accuracy'].max():.4f}")
    print(f"  Mean Run Time     : {stat_df['Run_Time_s'].mean():.1f} s")

    # Write summary to log file
    with open(log_path, 'w') as f:
        f.write(f"Dataset      : {dataset_name}\n")
        f.write(f"Task         : {task_global.upper()}\n")
        f.write(f"Classes      : {list(class_names)}\n")
        f.write(f"Samples      : {X.shape[0]}\n")
        f.write(f"Features     : {X.shape[1]}\n")
        f.write(f"K-Folds      : {KFOLD_NUMBER}\n")
        f.write(f"N_Runs       : {N_RUNS}\n\n")
        f.write(kfold_df.to_string(index=False))
        f.write("\n\nBest params per run:\n")
        for i, p in enumerate(all_params, 1):
            f.write(f"  Run {i}: {p}\n")

    # ── Plots ─────────────────────────────────────────────
    plot_convergence(all_opt, dataset_name, N_RUNS, out_dir)
    plot_accuracy_bars(kfold_df, dataset_name, N_RUNS, out_dir)

    # Best run → ROC + CM
    best_run_idx = kfold_df['Mean_CV_Accuracy'].idxmax()
    best_kfold   = all_kfold[best_run_idx]

    plot_roc_curve(best_kfold, task_global, class_names,
                   dataset_name=f"{dataset_name}_best", out_dir=out_dir)
    plot_confusion_matrix(best_kfold, task_global, class_names,
                          dataset_name=f"{dataset_name}_best", out_dir=out_dir)

    # ── Save best model ───────────────────────────────────
    best_model  = all_models[best_run_idx]
    best_params = all_params[best_run_idx]
    joblib.dump(best_model,  os.path.join(out_dir, 'best_model.pkl'))
    joblib.dump(best_params, os.path.join(out_dir, 'best_params.pkl'))

    print(f"\n  ✓ All results saved to: {out_dir}")

    # Return summary dict for the global report
    return {
        'dataset':          dataset_name,
        'task':             task_global,
        'n_classes':        n_classes,
        'n_samples':        X.shape[0],
        'n_features':       X.shape[1],
        'mean_accuracy':    kfold_df['Mean_CV_Accuracy'].mean(),
        'std_accuracy':     kfold_df['Mean_CV_Accuracy'].std(),
        'mean_f1':          kfold_df['Mean_F1'].mean(),
        'mean_precision':   kfold_df['Mean_Precision'].mean(),
        'mean_recall':      kfold_df['Mean_Recall'].mean(),
        'mean_roc_auc':     kfold_df['Mean_ROC_AUC'].mean(),
        'mean_specificity': kfold_df['Mean_Specificity'].mean(),
        'best_cv_accuracy': stat_df['Best_CV_Accuracy'].max(),
        'mean_run_time_s':  stat_df['Run_Time_s'].mean(),
    }


# ============================================================
# GLOBAL SUMMARY PLOT  (all datasets side-by-side)
# ============================================================
def plot_global_summary(global_df, out_dir):
    metrics = ['mean_accuracy', 'mean_f1', 'mean_roc_auc', 'mean_specificity']
    titles  = ['Accuracy', 'F1 Score', 'ROC AUC', 'Specificity']
    colors  = ['steelblue', 'seagreen', 'darkorange', 'mediumpurple']

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    axes = axes.flatten()

    for ax, metric, title, color in zip(axes, metrics, titles, colors):
        bars = ax.bar(global_df['dataset'], global_df[metric],
                      color=color, alpha=0.8, edgecolor='grey')
        ax.set_title(title, fontsize=13, fontweight='bold')
        ax.set_ylim(0, 1.05)
        ax.set_ylabel(title)
        ax.tick_params(axis='x', rotation=35)
        ax.grid(axis='y', alpha=0.3)
        for bar, val in zip(bars, global_df[metric]):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.01,
                    f'{val:.3f}', ha='center', va='bottom', fontsize=8)

    fig.suptitle('XGBoost + eMPA — All Datasets Comparison', fontsize=15, fontweight='bold')
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'global_summary_metrics.png'),
                dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"\nGlobal summary plot saved → {out_dir}/global_summary_metrics.png")


# ============================================================
# MAIN  — iterate over all datasets
# ============================================================
def main():
    os.makedirs(RESULTS_ROOT, exist_ok=True)

    global_summary = []
    failed_datasets = []

    print(f"\n{'='*65}")
    print(f"  XGBoost + eMPA  |  {len(DATASET_FILES)} datasets")
    print(f"  Results root    : {os.path.abspath(RESULTS_ROOT)}")
    print(f"  K-Folds         : {KFOLD_NUMBER}   |   Runs : {N_RUNS}")
    print(f"  eMPA agents     : {EMPA_AGENTS}   |   Iters : {EMPA_ITERS}")
    print(f"{'='*65}")

    for filename in DATASET_FILES:
        # Derive clean dataset name (strip extension)
        dataset_name = os.path.splitext(filename)[0]
        csv_path     = os.path.join(DATASETS_DIR, filename)
        out_dir      = os.path.join(RESULTS_ROOT, dataset_name)

        if not os.path.isfile(csv_path):
            print(f"\n[SKIP] File not found: {csv_path}")
            failed_datasets.append({'dataset': dataset_name, 'reason': 'File not found'})
            continue

        try:
            summary = run_dataset(csv_path, dataset_name, out_dir)
            global_summary.append(summary)
        except Exception as exc:
            msg = f"{type(exc).__name__}: {exc}"
            print(f"\n[ERROR] {dataset_name} failed — {msg}")
            traceback.print_exc()
            failed_datasets.append({'dataset': dataset_name, 'reason': msg})

    # ── Global report ──────────────────────────────────────
    if global_summary:
        global_df = pd.DataFrame(global_summary)
        report_path = os.path.join(RESULTS_ROOT, 'global_summary.csv')
        global_df.to_csv(report_path, index=False)

        plot_global_summary(global_df, RESULTS_ROOT)

        print(f"\n{'='*65}")
        print("  GLOBAL SUMMARY ACROSS ALL DATASETS")
        print(f"{'='*65}")
        print(global_df[['dataset', 'task', 'n_samples', 'n_features',
                          'mean_accuracy', 'mean_f1', 'mean_roc_auc']].to_string(index=False))
        print(f"\n  Global summary saved → {report_path}")

    if failed_datasets:
        fail_df = pd.DataFrame(failed_datasets)
        fail_path = os.path.join(RESULTS_ROOT, 'failed_datasets.csv')
        fail_df.to_csv(fail_path, index=False)
        print(f"\n  Failed datasets ({len(failed_datasets)}) saved → {fail_path}")
        for f in failed_datasets:
            print(f"    ✗  {f['dataset']}  —  {f['reason']}")

    print(f"\n{'='*65}")
    print(f"  Pipeline complete.  Processed: {len(global_summary)}/{len(DATASET_FILES)} datasets")
    print(f"{'='*65}\n")


if __name__ == '__main__':
    main()