
# ============================================================
# QECDS v2 — OPTIMIZED HIGH-IMPACT RESEARCH PIPELINE
# ============================================================
# Scientific priorities:
# 1) No target leakage.
# 2) Untouched test set.
# 3) Tuning only on training/CV.
# 4) Ensemble weights learned on validation data only.
# 5) Calibration and conformal data separated from validation/test.
# 6) Quantum branches must earn ensemble weight.
# 7) All results come from the supplied CSV — no hard-coded performance.
# ============================================================

from __future__ import annotations

import os, json, math, time, random, warnings, shutil
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Optional, List, Dict, Tuple, Any

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.optimize import minimize_scalar
from scipy.stats import binomtest, entropy

from sklearn.base import clone
from sklearn.preprocessing import (
    LabelEncoder, OneHotEncoder, StandardScaler, RobustScaler,
    MinMaxScaler, label_binarize
)
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.model_selection import (
    train_test_split, StratifiedKFold, RandomizedSearchCV
)
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score, recall_score,
    f1_score, precision_recall_fscore_support, confusion_matrix,
    classification_report, cohen_kappa_score, roc_auc_score, roc_curve,
    precision_recall_curve, average_precision_score, log_loss,
    brier_score_loss, mean_absolute_error, mean_squared_error, r2_score
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.inspection import permutation_importance
from sklearn.calibration import calibration_curve

from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

# -----------------------------
# Reproducibility
# -----------------------------

def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)

# -----------------------------
# Configuration
# -----------------------------

@dataclass
class QECDSOptimalConfig:
    target_col: str = "Final_Label"
    treatment_col: str = "Treatment_Decision"
    severity_score_col: str = "Case_Severity_Score"
    severity_class_col: str = "Case_Severity_Class"

    clinical_cols: List[str] = field(default_factory=list)
    molecular_cols: List[str] = field(default_factory=list)
    context_cols: List[str] = field(default_factory=list)

    random_state: int = 42

    # Split: 60 train / 15 val / 5 temp-cal / 5 conformal-cal / 15 test
    train_fraction: float = 0.60
    val_fraction: float = 0.15
    temp_cal_fraction: float = 0.05
    conformal_fraction: float = 0.05
    test_fraction: float = 0.15

    # Classical optimization
    tune_classical: bool = True
    tuning_iterations: int = 20
    cv_folds: int = 5

    # Quantum architecture
    fast_mode: bool = True
    n_clin_qubits: int = 6
    n_mol_qubits: int = 8
    n_ctx_qubits: int = 4
    fast_n_clin_qubits: int = 2
    fast_n_mol_qubits: int = 2
    fast_n_ctx_qubits: int = 2

    quantum_reps: int = 2
    data_reuploading_blocks: int = 2
    quantum_maxiter: int = 80
    quantum_train_cap: Optional[int] = 400
    quantum_val_cap: Optional[int] = 200

    run_vqc: bool = True
    run_quantum_kernel: bool = True
    run_entanglement_utility: bool = True

    # Ensemble
    ensemble_weight_trials: int = 5000
    minimum_quantum_weight: float = 0.0

    # Robustness
    noise_levels: List[float] = field(default_factory=lambda: [0, 0.05, 0.10, 0.15, 0.20, 0.30])
    missingness_levels: List[float] = field(default_factory=lambda: [0, 0.05, 0.10, 0.20])

    # Inference
    conformal_alpha: float = 0.10
    bootstrap_reps: int = 1000

    # Figures
    dpi: int = 600

    def qubits(self) -> Tuple[int,int,int]:
        if self.fast_mode:
            return self.fast_n_clin_qubits, self.fast_n_mol_qubits, self.fast_n_ctx_qubits
        return self.n_clin_qubits, self.n_mol_qubits, self.n_ctx_qubits


# -----------------------------
# Feature grouping + leakage audit
# -----------------------------

CLINICAL_HINTS = [
    "clinical_", "age", "sex", "gender", "weight", "height", "bmi",
    "temperature", "temp", "pulse", "heart", "resp", "systolic", "diastolic",
    "bp", "spo2", "oxygen", "wbc", "rbc", "platelet", "hemoglobin",
    "glucose", "symptom", "fever", "chill", "headache", "vomit", "nausea",
    "fatigue", "malaria_risk", "typhoid_risk", "parasite", "widal"
]
MOLECULAR_HINTS = [
    "molecular_", "protein", "binding", "affinity", "homo", "lumo",
    "electron", "logp", "quantum", "stability", "orbital", "energy",
    "dipole", "ground_state", "vqe", "hamiltonian"
]
CONTEXT_HINTS = [
    "context_", "region", "season", "rain", "rainfall", "humidity",
    "prevalence", "facility", "resource", "district", "location", "month"
]

LEAKAGE_PATTERNS = [
    "final_label", "diagnosis_label", "true_label", "ground_truth",
    "treatment_decision", "case_severity_score", "case_severity_class",
    "outcome", "post_treatment", "discharge", "confirmed_diagnosis"
]

def infer_feature_groups(df: pd.DataFrame, cfg: QECDSOptimalConfig) -> Dict[str,List[str]]:
    excluded = {
        cfg.target_col, cfg.treatment_col, cfg.severity_score_col, cfg.severity_class_col
    }
    candidates = [c for c in df.columns if c not in excluded]

    if cfg.clinical_cols or cfg.molecular_cols or cfg.context_cols:
        groups = {
            "clinical": [c for c in cfg.clinical_cols if c in df.columns],
            "molecular": [c for c in cfg.molecular_cols if c in df.columns],
            "context": [c for c in cfg.context_cols if c in df.columns],
        }
        used = set(sum(groups.values(), []))
        groups["clinical"] += [c for c in candidates if c not in used]
        return groups

    groups = {"clinical": [], "molecular": [], "context": []}
    for c in candidates:
        name = c.lower()
        if any(k in name for k in MOLECULAR_HINTS):
            groups["molecular"].append(c)
        elif any(k in name for k in CONTEXT_HINTS):
            groups["context"].append(c)
        else:
            groups["clinical"].append(c)
    return groups

def leakage_audit(df: pd.DataFrame, predictors: List[str], cfg: QECDSOptimalConfig) -> pd.DataFrame:
    rows = []
    forbidden_exact = {
        cfg.target_col.lower(), cfg.treatment_col.lower(),
        cfg.severity_score_col.lower(), cfg.severity_class_col.lower()
    }
    for c in predictors:
        low = c.lower()
        reason = None
        severity = "INFO"
        if low in forbidden_exact:
            reason, severity = "Explicit downstream/target variable", "CRITICAL"
        elif any(p in low for p in LEAKAGE_PATTERNS):
            reason, severity = "Name resembles downstream/ground-truth information", "HIGH"
        if reason:
            rows.append({"Column": c, "Severity": severity, "Reason": reason})
    return pd.DataFrame(rows)

def data_quality_audit(df: pd.DataFrame, target: str) -> pd.DataFrame:
    rows = []
    rows.append({"Check": "Rows", "Value": len(df)})
    rows.append({"Check": "Columns", "Value": df.shape[1]})
    rows.append({"Check": "Duplicate rows", "Value": int(df.duplicated().sum())})
    rows.append({"Check": "Missing target", "Value": int(df[target].isna().sum())})
    rows.append({"Check": "Unique target classes", "Value": int(df[target].nunique())})
    rows.append({"Check": "Total missing cells", "Value": int(df.isna().sum().sum())})
    return pd.DataFrame(rows)


# -----------------------------
# Strict split
# -----------------------------

def split_strict(y: np.ndarray, cfg: QECDSOptimalConfig):
    idx = np.arange(len(y))

    train_idx, rest = train_test_split(
        idx, train_size=cfg.train_fraction, random_state=cfg.random_state, stratify=y
    )

    remaining_fraction = 1.0 - cfg.train_fraction
    val_share = cfg.val_fraction / remaining_fraction
    val_idx, rest2 = train_test_split(
        rest, train_size=val_share, random_state=cfg.random_state + 1, stratify=y[rest]
    )

    rem2_fraction = remaining_fraction - cfg.val_fraction
    temp_share = cfg.temp_cal_fraction / rem2_fraction
    temp_idx, rest3 = train_test_split(
        rest2, train_size=temp_share, random_state=cfg.random_state + 2, stratify=y[rest2]
    )

    rem3_fraction = rem2_fraction - cfg.temp_cal_fraction
    conf_share = cfg.conformal_fraction / rem3_fraction
    conf_idx, test_idx = train_test_split(
        rest3, train_size=conf_share, random_state=cfg.random_state + 3, stratify=y[rest3]
    )

    return train_idx, val_idx, temp_idx, conf_idx, test_idx


# -----------------------------
# Preprocessing
# -----------------------------

def build_preprocessor(df: pd.DataFrame, columns: List[str]) -> ColumnTransformer:
    num = [c for c in columns if pd.api.types.is_numeric_dtype(df[c])]
    cat = [c for c in columns if c not in num]

    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("scaler", RobustScaler())
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    tx = []
    if num: tx.append(("num", num_pipe, num))
    if cat: tx.append(("cat", cat_pipe, cat))
    return ColumnTransformer(tx, remainder="drop")

def transform_all(df, cols, train_idx, val_idx, temp_idx, conf_idx, test_idx):
    prep = build_preprocessor(df, cols)
    Xtr = prep.fit_transform(df.iloc[train_idx][cols])
    return (
        Xtr,
        prep.transform(df.iloc[val_idx][cols]),
        prep.transform(df.iloc[temp_idx][cols]),
        prep.transform(df.iloc[conf_idx][cols]),
        prep.transform(df.iloc[test_idx][cols]),
        prep
    )

def transform_modality(df, cols, indices, n_components, seed=42):
    train_idx, val_idx, temp_idx, conf_idx, test_idx = indices
    if not cols:
        return tuple(np.zeros((len(ix), n_components)) for ix in indices)

    prep = build_preprocessor(df, cols)
    Xtr = prep.fit_transform(df.iloc[train_idx][cols])
    transformed = [Xtr] + [prep.transform(df.iloc[ix][cols]) for ix in indices[1:]]

    ncomp = min(n_components, Xtr.shape[1], max(1, Xtr.shape[0]-1))
    pca = PCA(n_components=ncomp, random_state=seed)
    transformed = [pca.fit_transform(transformed[0])] + [pca.transform(z) for z in transformed[1:]]

    def pad(z):
        if z.shape[1] < n_components:
            z = np.pad(z, ((0,0),(0,n_components-z.shape[1])))
        return z[:, :n_components]

    transformed = [pad(z) for z in transformed]
    scaler = MinMaxScaler(feature_range=(0, np.pi))
    transformed = [scaler.fit_transform(transformed[0])] + [scaler.transform(z) for z in transformed[1:]]
    return tuple(transformed)


# -----------------------------
# Classical model optimization
# -----------------------------

def base_models(seed=42):
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=5000, C=1.0, class_weight="balanced", random_state=seed
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=700, class_weight="balanced_subsample",
            random_state=seed, n_jobs=-1
        ),
        "XGBoost": XGBClassifier(
            n_estimators=500, max_depth=5, learning_rate=0.05,
            subsample=0.9, colsample_bytree=0.9,
            min_child_weight=1, reg_alpha=0.0, reg_lambda=1.0,
            objective="multi:softprob", eval_metric="mlogloss",
            random_state=seed, n_jobs=-1
        ),
        "MLP": MLPClassifier(
            hidden_layer_sizes=(128,64,32), alpha=1e-4,
            learning_rate_init=1e-3, early_stopping=True,
            validation_fraction=0.15, max_iter=700, random_state=seed
        )
    }

def tune_models(X, y, cfg):
    models = base_models(cfg.random_state)
    if not cfg.tune_classical:
        for m in models.values():
            m.fit(X, y)
        return models, {}

    cv = StratifiedKFold(n_splits=cfg.cv_folds, shuffle=True, random_state=cfg.random_state)
    spaces = {
        "Logistic Regression": {
            "C": np.logspace(-3, 2, 30)
        },
        "Random Forest": {
            "n_estimators": [400,700,1000],
            "max_depth": [None, 8, 12, 18, 24],
            "min_samples_split": [2,4,8],
            "min_samples_leaf": [1,2,4],
            "max_features": ["sqrt", "log2", 0.7]
        },
        "XGBoost": {
            "n_estimators": [300,500,700,900],
            "max_depth": [3,4,5,6,7],
            "learning_rate": [0.015,0.03,0.05,0.08,0.12],
            "subsample": [0.75,0.85,0.95,1.0],
            "colsample_bytree": [0.7,0.8,0.9,1.0],
            "min_child_weight": [1,2,4,6],
            "reg_alpha": [0, 1e-3, 1e-2, 0.1, 0.5],
            "reg_lambda": [0.5,1,2,5,10]
        },
        "MLP": {
            "hidden_layer_sizes": [(64,32),(128,64),(128,64,32),(256,128,64)],
            "alpha": np.logspace(-6,-2,10),
            "learning_rate_init": [3e-4, 7e-4, 1e-3, 2e-3]
        }
    }

    fitted, search_summary = {}, {}
    for name, model in models.items():
        n_iter = min(cfg.tuning_iterations, max(5, len(spaces[name])))
        search = RandomizedSearchCV(
            model, spaces[name], n_iter=n_iter, scoring="f1_macro",
            cv=cv, random_state=cfg.random_state, n_jobs=-1, refit=True,
            return_train_score=False
        )
        start = time.time()
        search.fit(X, y)
        fitted[name] = search.best_estimator_
        search_summary[name] = {
            "best_cv_macro_f1": float(search.best_score_),
            "best_params": search.best_params_,
            "search_seconds": time.time()-start
        }
    return fitted, search_summary


# -----------------------------
# Probability + metrics
# -----------------------------

def safe_proba(model, X, n_classes):
    if hasattr(model, "predict_proba"):
        p = np.asarray(model.predict_proba(X), dtype=float)
    else:
        s = np.asarray(model.decision_function(X))
        if s.ndim == 1:
            s = np.column_stack([-s,s])
        s = s - s.max(axis=1, keepdims=True)
        p = np.exp(s)
        p /= p.sum(axis=1, keepdims=True)
    if p.shape[1] != n_classes:
        raise ValueError("Probability output dimension does not match number of classes.")
    return np.clip(p, 1e-12, 1-1e-12)

def metrics_multiclass(y, pred, prob, n_classes):
    pr, rc, f1, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    out = {
        "Accuracy": accuracy_score(y,pred),
        "Balanced Accuracy": balanced_accuracy_score(y,pred),
        "Macro Precision": pr,
        "Macro Recall": rc,
        "Macro F1": f1,
        "Weighted F1": f1_score(y,pred,average="weighted",zero_division=0),
        "Cohen's Kappa": cohen_kappa_score(y,pred),
        "Log Loss": log_loss(y,prob,labels=np.arange(n_classes))
    }
    try:
        out["ROC-AUC"] = roc_auc_score(
            y, prob, multi_class="ovr", average="macro", labels=np.arange(n_classes)
        )
    except Exception:
        out["ROC-AUC"] = np.nan
    onehot = label_binarize(y, classes=np.arange(n_classes))
    out["Multiclass Brier"] = float(np.mean(np.sum((prob-onehot)**2, axis=1)))
    return out

def per_class_diagnostic_metrics(y, pred, class_names):
    cm = confusion_matrix(y,pred,labels=np.arange(len(class_names)))
    rows = []
    for c,name in enumerate(class_names):
        TP = cm[c,c]
        FN = cm[c,:].sum()-TP
        FP = cm[:,c].sum()-TP
        TN = cm.sum()-TP-FN-FP
        sens = TP/(TP+FN) if TP+FN else np.nan
        spec = TN/(TN+FP) if TN+FP else np.nan
        ppv = TP/(TP+FP) if TP+FP else np.nan
        npv = TN/(TN+FN) if TN+FN else np.nan
        rows.append({
            "Class":name, "Sensitivity":sens, "Specificity":spec,
            "PPV":ppv, "NPV":npv, "TP":TP, "FP":FP, "FN":FN, "TN":TN
        })
    return pd.DataFrame(rows)


# -----------------------------
# Temperature scaling
# -----------------------------

def temperature_scale(prob, T):
    logp = np.log(np.clip(prob,1e-12,1))
    z = logp / max(float(T), 1e-4)
    z -= z.max(axis=1,keepdims=True)
    e = np.exp(z)
    return e/e.sum(axis=1,keepdims=True)

def fit_temperature(prob, y):
    obj = lambda t: log_loss(y, temperature_scale(prob,t), labels=np.arange(prob.shape[1]))
    res = minimize_scalar(obj, bounds=(0.25,5.0), method="bounded")
    return float(res.x)


# -----------------------------
# Validation-only adaptive ensemble
# -----------------------------

def composite_score(y, prob):
    pred = np.argmax(prob,axis=1)
    acc = accuracy_score(y,pred)
    f1 = f1_score(y,pred,average="macro",zero_division=0)
    try:
        auc = roc_auc_score(y,prob,multi_class="ovr",average="macro")
    except Exception:
        auc = 0.5
    # F1 receives the highest weight because the manuscript emphasizes balanced diagnosis.
    return 0.50*f1 + 0.25*acc + 0.25*auc

def optimize_ensemble_weights(prob_dict, y_val, trials=5000, seed=42, min_quantum_weight=0.0):
    names = list(prob_dict)
    stack = np.stack([prob_dict[n] for n in names], axis=0)
    rng = np.random.default_rng(seed)

    candidates = [np.eye(len(names))[i] for i in range(len(names))]
    candidates.append(np.ones(len(names))/len(names))
    candidates.extend(rng.dirichlet(np.ones(len(names)), size=trials))

    best_score = -np.inf
    best_w = None
    for w in candidates:
        if min_quantum_weight > 0:
            qidx = [i for i,n in enumerate(names) if "Quantum" in n or "QECDS" in n]
            if qidx and np.sum(w[qidx]) < min_quantum_weight:
                continue
        p = np.tensordot(w, stack, axes=(0,0))
        s = composite_score(y_val,p)
        if s > best_score:
            best_score, best_w = s, np.asarray(w,dtype=float)

    return dict(zip(names,best_w)), float(best_score)

def blend_probs(prob_dict, weights):
    names = list(weights)
    p = sum(float(weights[n])*prob_dict[n] for n in names)
    return p / p.sum(axis=1,keepdims=True)


# -----------------------------
# Conformal prediction
# -----------------------------

def conformal_qhat(prob_cal, y_cal, alpha=0.10):
    scores = 1.0 - prob_cal[np.arange(len(y_cal)), y_cal]
    n = len(scores)
    q_level = min(1.0, np.ceil((n+1)*(1-alpha))/n)
    return float(np.quantile(scores, q_level, method="higher"))

def conformal_sets(prob, qhat):
    return [np.where((1.0-row) <= qhat)[0].tolist() for row in prob]

def conformal_summary(sets, y):
    coverage = np.mean([int(y[i] in sets[i]) for i in range(len(y))])
    mean_size = np.mean([len(s) for s in sets])
    return coverage, mean_size


# -----------------------------
# Confidence / selective prediction
# -----------------------------

def confidence_coverage_curve(y, prob, coverages=np.linspace(0.5,1.0,11)):
    conf = prob.max(axis=1)
    pred = prob.argmax(axis=1)
    order = np.argsort(-conf)
    rows = []
    for cov in coverages:
        k = max(1,int(np.ceil(cov*len(y))))
        ix = order[:k]
        rows.append({
            "Coverage":cov,
            "Accuracy":accuracy_score(y[ix],pred[ix]),
            "Macro F1":f1_score(y[ix],pred[ix],average="macro",zero_division=0),
            "Mean Confidence":float(conf[ix].mean())
        })
    return pd.DataFrame(rows)


# -----------------------------
# Bootstrap CI + McNemar
# -----------------------------

def bootstrap_ci(y, pred, fn, reps=1000, seed=42):
    rng = np.random.default_rng(seed)
    vals = []
    n = len(y)
    for _ in range(reps):
        ix = rng.integers(0,n,n)
        vals.append(fn(y[ix],pred[ix]))
    return np.percentile(vals,[2.5,97.5])

def mcnemar_exact(y, pred_a, pred_b):
    a = pred_a == y
    b = pred_b == y
    n01 = int(np.sum(a & ~b))
    n10 = int(np.sum(~a & b))
    if n01+n10 == 0:
        return n01,n10,1.0
    p = binomtest(min(n01,n10), n=n01+n10, p=0.5, alternative="two-sided").pvalue
    return n01,n10,float(p)


# -----------------------------
# Quantum feature preparation
# -----------------------------

def stratified_cap(X,y,cap,seed=42):
    if cap is None or len(y)<=cap:
        return X,y
    idx = np.arange(len(y))
    keep,_ = train_test_split(idx,train_size=cap,stratify=y,random_state=seed)
    return X[keep],y[keep]

def create_reuploading_feature_map(nc,nm,nx,blocks=2,entanglement="full"):
    from qiskit import QuantumCircuit
    from qiskit.circuit import ParameterVector

    n = nc+nm+nx
    x = ParameterVector("x",n)
    phi = ParameterVector("phi", max(1,n*blocks))
    qc = QuantumCircuit(n,name=f"QECDS_Reupload_{entanglement}")

    k = 0
    for b in range(blocks):
        # data re-uploading: two noncommuting rotations per feature
        for q in range(n):
            qc.ry(x[q],q)
            qc.rz((b+1)*x[q],q)

        if entanglement in ("clinical_molecular","full") and nc and nm:
            for i in range(min(nc,nm)):
                qc.cx(i,nc+i)

        if entanglement in ("molecular_context","full") and nm and nx:
            for j in range(nx):
                qc.cx(nc+(j%nm),nc+nm+j)

        if entanglement == "full" and nc and nx:
            for j in range(nx):
                qc.cx(j%nc,nc+nm+j)

        # trainable phase modulation inside feature map
        for q in range(n):
            qc.ry(phi[k],q)
            k += 1

    return qc, list(phi)

def create_ansatz(n,reps=2):
    from qiskit import QuantumCircuit
    from qiskit.circuit import ParameterVector
    theta = ParameterVector("theta", 2*n*reps)
    qc = QuantumCircuit(n,name="QECDS_Ansatz")
    k=0
    for _ in range(reps):
        for q in range(n):
            qc.ry(theta[k],q); k+=1
            qc.rz(theta[k],q); k+=1
        for q in range(n-1):
            qc.cx(q,q+1)
        if n>1:
            qc.cx(n-1,0)
    return qc


# -----------------------------
# VQC branch
# -----------------------------

def train_vqc(Xtr,ytr,cfg,nc,nm,nx,entanglement="full"):
    from qiskit_machine_learning.algorithms import VQC
    from qiskit_machine_learning.optimizers import SPSA
    from qiskit.primitives import StatevectorSampler

    Xq,yq = stratified_cap(Xtr,ytr,cfg.quantum_train_cap,cfg.random_state)
    fm,_ = create_reuploading_feature_map(
        nc,nm,nx,cfg.data_reuploading_blocks,entanglement
    )
    ans = create_ansatz(nc+nm+nx,cfg.quantum_reps)
    history=[]

    def cb(weights,obj):
        history.append({"Iteration":len(history)+1,"Objective":float(obj)})

    # SPSA is robust to noisy objectives and remains useful for VQAs.
    opt = SPSA(maxiter=cfg.quantum_maxiter)
    model = VQC(
        feature_map=fm, ansatz=ans, loss="cross_entropy",
        optimizer=opt, sampler=StatevectorSampler(seed=cfg.random_state),
        callback=cb
    )
    start=time.time()
    model.fit(Xq,yq)
    return model,pd.DataFrame(history),time.time()-start,len(yq)


# -----------------------------
# Quantum-kernel branch
# -----------------------------

def train_quantum_kernel(Xtr,ytr,cfg):
    from qiskit_machine_learning.kernels import FidelityStatevectorKernel

    # Quantum kernel matrix scales O(N^2), so keep a controlled training subset.
    Xq,yq = stratified_cap(Xtr,ytr,cfg.quantum_train_cap,cfg.random_state)
    dim = min(Xq.shape[1],8)

    from qiskit.circuit.library import zz_feature_map
    fmap = zz_feature_map(feature_dimension=dim,reps=2,entanglement="full")
    kernel = FidelityStatevectorKernel(feature_map=fmap,enforce_psd=True)
    svc = SVC(
        kernel=kernel.evaluate, C=2.0, probability=True,
        class_weight="balanced", random_state=cfg.random_state
    )
    start=time.time()
    svc.fit(Xq[:,:dim],yq)
    return svc,dim,time.time()-start,len(yq)


# -----------------------------
# Robustness tests
# -----------------------------

def gaussian_noise_robustness(model_predict_proba,X,y,levels,n_classes,seed=42,clip=None):
    rng=np.random.default_rng(seed)
    sd=np.std(X,axis=0)
    sd[sd==0]=1.0
    rows=[]
    for level in levels:
        Xn=X.copy() if level==0 else X+rng.normal(0,level,size=X.shape)*sd
        if clip is not None:
            Xn=np.clip(Xn,clip[0],clip[1])
        p=model_predict_proba(Xn)
        pred=p.argmax(axis=1)
        m=metrics_multiclass(y,pred,p,n_classes)
        rows.append({"Noise Level":level,**m})
    return pd.DataFrame(rows)

def feature_mask_robustness(model_predict_proba,X,y,levels,n_classes,seed=42):
    rng=np.random.default_rng(seed)
    rows=[]
    for level in levels:
        Xm=X.copy()
        if level>0:
            mask=rng.random(Xm.shape)<level
            # data here are already preprocessed; 0 corresponds to a neutral standardized value
            Xm[mask]=0.0
        p=model_predict_proba(Xm)
        pred=p.argmax(axis=1)
        m=metrics_multiclass(y,pred,p,n_classes)
        rows.append({"Masked Fraction":level,**m})
    return pd.DataFrame(rows)


# -----------------------------
# Clinical decision curve
# -----------------------------

def decision_curve_one_vs_rest(y,prob,class_index,thresholds=np.linspace(0.05,0.95,19)):
    binary=(y==class_index).astype(int)
    N=len(y)
    prevalence=binary.mean()
    rows=[]
    for t in thresholds:
        pred=(prob[:,class_index]>=t).astype(int)
        TP=np.sum((pred==1)&(binary==1))
        FP=np.sum((pred==1)&(binary==0))
        net=(TP/N)-(FP/N)*(t/(1-t))
        treat_all=prevalence-(1-prevalence)*(t/(1-t))
        rows.append({"Threshold":t,"Net Benefit":net,"Treat All":treat_all,"Treat None":0.0})
    return pd.DataFrame(rows)


# -----------------------------
# Secondary tasks
# -----------------------------

def evaluate_secondary_classifier(df,target,feature_cols,indices,seed=42):
    train_idx,val_idx,temp_idx,conf_idx,test_idx=indices
    if target not in df.columns:
        return None
    le=LabelEncoder()
    yy=le.fit_transform(df[target].astype(str))
    prep=build_preprocessor(df,feature_cols)
    Xtr=prep.fit_transform(df.iloc[train_idx][feature_cols])
    Xte=prep.transform(df.iloc[test_idx][feature_cols])
    model=XGBClassifier(
        n_estimators=500,max_depth=4,learning_rate=0.05,
        subsample=0.9,colsample_bytree=0.9,
        objective="multi:softprob",eval_metric="mlogloss",
        random_state=seed,n_jobs=-1
    )
    model.fit(Xtr,yy[train_idx])
    pred=model.predict(Xte)
    pr,rc,f1,sup=precision_recall_fscore_support(
        yy[test_idx],pred,labels=np.arange(len(le.classes_)),zero_division=0
    )
    return pd.DataFrame({
        "Class":le.classes_,"Precision":pr,"Recall":rc,"F1":f1,"Support":sup
    })

def evaluate_severity_regression(df,target,feature_cols,indices,seed=42):
    train_idx,val_idx,temp_idx,conf_idx,test_idx=indices
    if target not in df.columns:
        return None
    yy=pd.to_numeric(df[target],errors="coerce")
    if yy.iloc[train_idx].isna().any() or yy.iloc[test_idx].isna().any():
        return None
    prep=build_preprocessor(df,feature_cols)
    Xtr=prep.fit_transform(df.iloc[train_idx][feature_cols])
    Xte=prep.transform(df.iloc[test_idx][feature_cols])
    model=RandomForestRegressor(n_estimators=700,random_state=seed,n_jobs=-1)
    model.fit(Xtr,yy.iloc[train_idx])
    pred=model.predict(Xte)
    return {
        "MAE":mean_absolute_error(yy.iloc[test_idx],pred),
        "RMSE":math.sqrt(mean_squared_error(yy.iloc[test_idx],pred)),
        "R2":r2_score(yy.iloc[test_idx],pred),
        "Observed":yy.iloc[test_idx].to_numpy(),
        "Predicted":pred
    }


# -----------------------------
# Plotting
# -----------------------------

def savefig(fig,outdir,name,dpi=600):
    path=Path(outdir)/f"{name}.png"
    fig.savefig(path,dpi=dpi,bbox_inches="tight")
    plt.close(fig)
    return path

def plot_model_comparison(df,outdir,cfg):
    metrics=["Accuracy","Macro F1","Macro Recall","ROC-AUC"]
    x=np.arange(len(df)); w=0.19
    fig,ax=plt.subplots(figsize=(13,6))
    for i,m in enumerate(metrics):
        ax.bar(x+(i-1.5)*w,df[m],w,label=m)
    ax.set_xticks(x); ax.set_xticklabels(df["Model"],rotation=20,ha="right")
    ax.set_ylim(0,1.05); ax.set_ylabel("Score"); ax.set_title("Diagnostic Model Comparison")
    ax.legend(ncol=2)
    savefig(fig,outdir,"Figure_01_Diagnostic_Model_Comparison",cfg.dpi)

def plot_confusion(y,pred,class_names,outdir,cfg):
    cm=confusion_matrix(y,pred,labels=np.arange(len(class_names)))
    fig,ax=plt.subplots(figsize=(7,6))
    im=ax.imshow(cm,aspect="auto"); fig.colorbar(im,ax=ax)
    ax.set_xticks(np.arange(len(class_names))); ax.set_xticklabels(class_names,rotation=25,ha="right")
    ax.set_yticks(np.arange(len(class_names))); ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title("QECDS Confusion Matrix")
    th=cm.max()/2
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j,i,str(cm[i,j]),ha="center",va="center",
                    color="white" if cm[i,j]>th else "black")
    savefig(fig,outdir,"Figure_07_Confusion_Matrix",cfg.dpi)

def plot_roc(y,prob,class_names,outdir,cfg):
    yy=label_binarize(y,classes=np.arange(len(class_names)))
    fig,ax=plt.subplots(figsize=(7,6))
    rows=[]
    for c,name in enumerate(class_names):
        fpr,tpr,_=roc_curve(yy[:,c],prob[:,c])
        auc=roc_auc_score(yy[:,c],prob[:,c])
        rows.append({"Class":name,"ROC-AUC":auc})
        ax.plot(fpr,tpr,label=f"{name} (AUC={auc:.3f})")
    ax.plot([0,1],[0,1],"--"); ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title("QECDS One-vs-Rest ROC Curves"); ax.legend(fontsize=8)
    savefig(fig,outdir,"Figure_06_ROC_Curves",cfg.dpi)
    return pd.DataFrame(rows)

def plot_pr(y,prob,class_names,outdir,cfg):
    yy=label_binarize(y,classes=np.arange(len(class_names)))
    fig,ax=plt.subplots(figsize=(7,6))
    for c,name in enumerate(class_names):
        p,r,_=precision_recall_curve(yy[:,c],prob[:,c])
        ap=average_precision_score(yy[:,c],prob[:,c])
        ax.plot(r,p,label=f"{name} (AP={ap:.3f})")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_title("Precision-Recall Curves"); ax.legend(fontsize=8)
    savefig(fig,outdir,"Figure_11_Precision_Recall_Curves",cfg.dpi)

def plot_calibration(y,prob,class_names,outdir,cfg):
    yy=label_binarize(y,classes=np.arange(len(class_names)))
    fig,ax=plt.subplots(figsize=(7,6))
    for c,name in enumerate(class_names):
        try:
            frac,mean=calibration_curve(yy[:,c],prob[:,c],n_bins=8,strategy="quantile")
            ax.plot(mean,frac,marker="o",label=name)
        except Exception:
            pass
    ax.plot([0,1],[0,1],"--"); ax.set_xlabel("Predicted probability"); ax.set_ylabel("Observed frequency")
    ax.set_title("Probability Calibration"); ax.legend(fontsize=8)
    savefig(fig,outdir,"Figure_12_Calibration_Curves",cfg.dpi)


# -----------------------------
# Main end-to-end experiment
# -----------------------------

def run_qecds_optimal(csv_path: str, output_dir: str="QECDS_Optimal_Results", cfg: Optional[QECDSOptimalConfig]=None):
    cfg = cfg or QECDSOptimalConfig()
    seed_everything(cfg.random_state)
    outdir=Path(output_dir); outdir.mkdir(parents=True,exist_ok=True)

    df=pd.read_csv(csv_path)
    if cfg.target_col not in df.columns:
        raise ValueError(f"Missing primary target: {cfg.target_col}")

    # Remove exact duplicate rows before any split.
    df=df.drop_duplicates().reset_index(drop=True)

    groups=infer_feature_groups(df,cfg)
    predictors=groups["clinical"]+groups["molecular"]+groups["context"]
    if not predictors:
        raise ValueError("No predictor columns detected.")

    data_quality_audit(df,cfg.target_col).to_csv(outdir/"Table_Data_Quality_Audit.csv",index=False)
    leak=leakage_audit(df,predictors,cfg)
    leak.to_csv(outdir/"Table_Leakage_Audit.csv",index=False)
    if not leak.empty and (leak["Severity"]=="CRITICAL").any():
        raise ValueError("Critical target leakage detected. Inspect Table_Leakage_Audit.csv")

    with open(outdir/"feature_groups.json","w") as f:
        json.dump(groups,f,indent=2)

    le=LabelEncoder()
    y=le.fit_transform(df[cfg.target_col].astype(str))
    class_names=le.classes_.tolist()
    n_classes=len(class_names)
    if n_classes < 2:
        raise ValueError("At least two diagnostic classes are required.")

    indices=split_strict(y,cfg)
    train_idx,val_idx,temp_idx,conf_idx,test_idx=indices

    pd.DataFrame(
        [(split,int(i)) for split,ix in zip(
            ["train","validation","temperature_calibration","conformal_calibration","test"],
            indices
        ) for i in ix],
        columns=["Split","Row Index"]
    ).to_csv(outdir/"data_split_indices.csv",index=False)

    # Classical matrix
    Xtr,Xval,Xtemp,Xconf,Xtest,prep=transform_all(
        df,predictors,*indices
    )

    models,search_summary=tune_models(Xtr,y[train_idx],cfg)
    with open(outdir/"classical_tuning_summary.json","w") as f:
        json.dump(search_summary,f,indent=2,default=str)

    # Quantum modality matrix
    nc,nm,nx=cfg.qubits()
    C=transform_modality(df,groups["clinical"],indices,nc,cfg.random_state)
    M=transform_modality(df,groups["molecular"],indices,nm,cfg.random_state)
    T=transform_modality(df,groups["context"],indices,nx,cfg.random_state)
    Q=[np.hstack([C[i],M[i],T[i]]) for i in range(5)]
    Qtr,Qval,Qtemp,Qconf,Qtest=Q

    # Fit branches; test is never touched here.
    branch_models={}
    val_probs={}
    temp_probs={}
    conf_probs={}
    test_probs={}
    branch_meta={}

    for name,model in models.items():
        branch_models[name]=model
        val_probs[name]=safe_proba(model,Xval,n_classes)
        temp_probs[name]=safe_proba(model,Xtemp,n_classes)
        conf_probs[name]=safe_proba(model,Xconf,n_classes)
        test_probs[name]=safe_proba(model,Xtest,n_classes)
        branch_meta[name]={"type":"classical","train_n":len(train_idx)}

    # Quantum VQC
    if cfg.run_vqc:
        try:
            vqc,hist,seconds,qtrain_n=train_vqc(Qtr,y[train_idx],cfg,nc,nm,nx,"full")
            branch_models["QECDS VQC"]=vqc
            val_probs["QECDS VQC"]=safe_proba(vqc,Qval,n_classes)
            temp_probs["QECDS VQC"]=safe_proba(vqc,Qtemp,n_classes)
            conf_probs["QECDS VQC"]=safe_proba(vqc,Qconf,n_classes)
            test_probs["QECDS VQC"]=safe_proba(vqc,Qtest,n_classes)
            hist.to_csv(outdir/"qecds_vqc_training_history.csv",index=False)
            branch_meta["QECDS VQC"]={"type":"quantum_vqc","train_n":qtrain_n,"seconds":seconds}
        except Exception as e:
            branch_meta["QECDS VQC"]={"status":"skipped","reason":repr(e)}

    # Quantum kernel
    if cfg.run_quantum_kernel:
        try:
            qk,dim,seconds,qtrain_n=train_quantum_kernel(Qtr,y[train_idx],cfg)
            branch_models["Hybrid Quantum Kernel"]=qk
            val_probs["Hybrid Quantum Kernel"]=safe_proba(qk,Qval[:,:dim],n_classes)
            temp_probs["Hybrid Quantum Kernel"]=safe_proba(qk,Qtemp[:,:dim],n_classes)
            conf_probs["Hybrid Quantum Kernel"]=safe_proba(qk,Qconf[:,:dim],n_classes)
            test_probs["Hybrid Quantum Kernel"]=safe_proba(qk,Qtest[:,:dim],n_classes)
            branch_meta["Hybrid Quantum Kernel"]={"type":"quantum_kernel","dim":dim,"train_n":qtrain_n,"seconds":seconds}
        except Exception as e:
            branch_meta["Hybrid Quantum Kernel"]={"status":"skipped","reason":repr(e)}

    # Validation performance before ensemble
    val_rows=[]
    for name,p in val_probs.items():
        pred=p.argmax(axis=1)
        val_rows.append({"Model":name,**metrics_multiclass(y[val_idx],pred,p,n_classes)})
    pd.DataFrame(val_rows).to_csv(outdir/"Table_Validation_Branch_Performance.csv",index=False)

    # Validation-only adaptive weights
    weights,val_composite=optimize_ensemble_weights(
        val_probs,y[val_idx],cfg.ensemble_weight_trials,cfg.random_state,cfg.minimum_quantum_weight
    )
    with open(outdir/"ensemble_weights.json","w") as f:
        json.dump({"weights":weights,"validation_composite":val_composite},f,indent=2)

    # Temperature calibration of each branch on dedicated calibration subset.
    temperatures={}
    for name in weights:
        temperatures[name]=fit_temperature(temp_probs[name],y[temp_idx])

    def calibrated_blend(prob_dict):
        calibrated={
            n:temperature_scale(prob_dict[n],temperatures[n]) for n in weights
        }
        return blend_probs(calibrated,weights)

    final_conf=calibrated_blend(conf_probs)
    final_test=calibrated_blend(test_probs)

    # Conformal calibration on separate conformal subset.
    qhat=conformal_qhat(final_conf,y[conf_idx],cfg.conformal_alpha)
    test_sets=conformal_sets(final_test,qhat)
    conformal_cov,conformal_size=conformal_summary(test_sets,y[test_idx])

    # Final predictions
    final_pred=final_test.argmax(axis=1)

    # Branch + final test metrics
    rows=[]
    for name,p in test_probs.items():
        # calibrate branch for fair probabilistic comparison
        if name in temperatures:
            p=temperature_scale(p,temperatures[name])
        pred=p.argmax(axis=1)
        rows.append({"Model":name,**metrics_multiclass(y[test_idx],pred,p,n_classes)})
    rows.append({"Model":"QECDS Adaptive Ensemble",**metrics_multiclass(
        y[test_idx],final_pred,final_test,n_classes
    )})
    comparison=pd.DataFrame(rows).sort_values("Macro F1",ascending=False)
    comparison.to_csv(outdir/"Table_Model_Comparison.csv",index=False)
    plot_model_comparison(comparison,outdir,cfg)

    # Class-level metrics
    pr,rc,f1,sup=precision_recall_fscore_support(
        y[test_idx],final_pred,labels=np.arange(n_classes),zero_division=0
    )
    classperf=pd.DataFrame({
        "Class":class_names,"Precision":pr,"Recall":rc,"F1":f1,"Support":sup
    })
    classperf.to_csv(outdir/"Table_Classwise_Performance.csv",index=False)
    per_class_diagnostic_metrics(
        y[test_idx],final_pred,class_names
    ).to_csv(outdir/"Table_Classwise_Sensitivity_Specificity.csv",index=False)

    # Main plots
    plot_confusion(y[test_idx],final_pred,class_names,outdir,cfg)
    roc_table=plot_roc(y[test_idx],final_test,class_names,outdir,cfg)
    roc_table.to_csv(outdir/"Table_ROC_AUC_By_Class.csv",index=False)
    plot_pr(y[test_idx],final_test,class_names,outdir,cfg)
    plot_calibration(y[test_idx],final_test,class_names,outdir,cfg)

    fig,ax=plt.subplots(figsize=(8,5))
    ax.bar(classperf["Class"],classperf["F1"])
    ax.set_ylim(0,1.02); ax.set_ylabel("F1-score"); ax.set_title("QECDS Class-wise F1 Scores")
    ax.tick_params(axis="x",rotation=15)
    savefig(fig,outdir,"Figure_03_Classwise_F1",cfg.dpi)

    # Selective prediction
    sel=confidence_coverage_curve(y[test_idx],final_test)
    sel.to_csv(outdir/"Table_Confidence_Coverage.csv",index=False)
    fig,ax=plt.subplots(figsize=(8,5))
    ax.plot(sel["Coverage"],sel["Accuracy"],marker="o",label="Accuracy")
    ax.plot(sel["Coverage"],sel["Macro F1"],marker="s",label="Macro F1")
    ax.set_xlabel("Coverage"); ax.set_ylabel("Score"); ax.set_ylim(0,1.02)
    ax.set_title("Selective Prediction: Confidence-Coverage Trade-off"); ax.legend()
    savefig(fig,outdir,"Figure_18_Confidence_Coverage",cfg.dpi)

    # Entropy uncertainty
    uncertainty=entropy(final_test.T)
    uncertainty_df=pd.DataFrame({
        "True Class":[class_names[i] for i in y[test_idx]],
        "Predicted Class":[class_names[i] for i in final_pred],
        "Confidence":final_test.max(axis=1),
        "Entropy":uncertainty,
        "Correct":final_pred==y[test_idx]
    })
    uncertainty_df.to_csv(outdir/"Table_Patient_Level_Uncertainty.csv",index=False)

    # Conformal summary
    pd.DataFrame([{
        "Alpha":cfg.conformal_alpha,
        "Target Coverage":1-cfg.conformal_alpha,
        "Observed Coverage":conformal_cov,
        "Mean Prediction Set Size":conformal_size,
        "qhat":qhat
    }]).to_csv(outdir/"Table_Conformal_Prediction.csv",index=False)

    # Decision curve per diagnostic class
    for c,name in enumerate(class_names):
        dc=decision_curve_one_vs_rest(y[test_idx],final_test,c)
        dc.to_csv(outdir/f"Table_Decision_Curve_{name}.csv",index=False)
        fig,ax=plt.subplots(figsize=(7,5))
        ax.plot(dc["Threshold"],dc["Net Benefit"],label="QECDS")
        ax.plot(dc["Threshold"],dc["Treat All"],"--",label="Treat all")
        ax.plot(dc["Threshold"],dc["Treat None"],":",label="Treat none")
        ax.set_xlabel("Probability threshold"); ax.set_ylabel("Net benefit")
        ax.set_title(f"Decision Curve — {name}"); ax.legend()
        safe="".join(ch if ch.isalnum() else "_" for ch in name)
        savefig(fig,outdir,f"Figure_DCA_{safe}",cfg.dpi)

    # Classical ablation with XGBoost held constant
    abl_rows=[]
    ablations=[
        ("Clinical only",groups["clinical"]),
        ("Clinical + Context",groups["clinical"]+groups["context"]),
        ("Clinical + Molecular",groups["clinical"]+groups["molecular"]),
        ("All Classical Modalities",predictors),
    ]
    for label,cols in ablations:
        if not cols: continue
        Ztr,Zv,Zt,Zc,Zte,_=transform_all(df,cols,*indices)
        mdl=clone(models["XGBoost"])
        mdl.fit(Ztr,y[train_idx])
        p=safe_proba(mdl,Zte,n_classes)
        pred=p.argmax(axis=1)
        abl_rows.append({"Configuration":label,**metrics_multiclass(y[test_idx],pred,p,n_classes)})
    abl_rows.append({"Configuration":"Full QECDS Adaptive Ensemble",**metrics_multiclass(
        y[test_idx],final_pred,final_test,n_classes
    )})
    abldf=pd.DataFrame(abl_rows)
    abldf.to_csv(outdir/"Table_Ablation_Study.csv",index=False)
    fig,ax=plt.subplots(figsize=(10,5))
    ax.plot(abldf["Configuration"],abldf["Macro F1"],marker="o",label="Macro F1")
    ax.plot(abldf["Configuration"],abldf["Accuracy"],marker="s",label="Accuracy")
    ax.set_ylim(0,1.02); ax.tick_params(axis="x",rotation=20); ax.legend()
    ax.set_title("Ablation Study Performance")
    savefig(fig,outdir,"Figure_04_Ablation_Study",cfg.dpi)

    # Robustness for the final ensemble: perturb each branch's native feature matrix coherently.
    # For publication, use the classical preprocessing perturbation as the common sensor-noise benchmark.
    def classical_final_proba(X):
        local={}
        for name,mdl in models.items():
            local[name]=safe_proba(mdl,X,n_classes)
        # Quantum branches cannot consume classical X; re-normalize weights over available classical branches.
        classical_weights={n:w for n,w in weights.items() if n in local}
        s=sum(classical_weights.values())
        classical_weights={n:w/s for n,w in classical_weights.items()}
        temp_local={n:temperature_scale(local[n],temperatures[n]) for n in classical_weights}
        return blend_probs(temp_local,classical_weights)

    robust=gaussian_noise_robustness(
        classical_final_proba,Xtest,y[test_idx],cfg.noise_levels,n_classes,cfg.random_state
    )
    robust.to_csv(outdir/"Table_Robustness_GaussianNoise.csv",index=False)
    fig,ax=plt.subplots(figsize=(8,5))
    ax.plot(robust["Noise Level"],robust["Accuracy"],marker="o",label="Accuracy")
    ax.plot(robust["Noise Level"],robust["Macro F1"],marker="s",label="Macro F1")
    ax.set_xlabel("Noise SD fraction"); ax.set_ylabel("Score"); ax.set_ylim(0,1.02)
    ax.set_title("Robustness to Measurement Noise"); ax.legend()
    savefig(fig,outdir,"Figure_05_Robustness_Analysis",cfg.dpi)

    masked=feature_mask_robustness(
        classical_final_proba,Xtest,y[test_idx],cfg.missingness_levels,n_classes,cfg.random_state
    )
    masked.to_csv(outdir/"Table_Robustness_FeatureMasking.csv",index=False)

    # Quantum entanglement utility on validation/test using independent VQC fits.
    if cfg.run_entanglement_utility and cfg.run_vqc:
        ent_rows=[]
        for ent in ["none","clinical_molecular","molecular_context","full"]:
            try:
                mdl,hist,sec,qn=train_vqc(Qtr,y[train_idx],cfg,nc,nm,nx,ent)
                p=safe_proba(mdl,Qtest,n_classes)
                pred=p.argmax(axis=1)
                ent_rows.append({
                    "Configuration":ent.replace("_"," ").title(),
                    **metrics_multiclass(y[test_idx],pred,p,n_classes),
                    "Train N":qn,"Seconds":sec
                })
            except Exception as e:
                ent_rows.append({"Configuration":ent,"Error":repr(e)})
        entdf=pd.DataFrame(ent_rows)
        entdf.to_csv(outdir/"Table_Quantum_Entanglement_Utility.csv",index=False)
        if "Accuracy" in entdf:
            ok=entdf.dropna(subset=["Accuracy"])
            fig,ax=plt.subplots(figsize=(9,5))
            ax.bar(ok["Configuration"],ok["Accuracy"])
            ax.set_ylim(0,1.02); ax.set_ylabel("Accuracy"); ax.set_title("Quantum Entanglement Utility")
            ax.tick_params(axis="x",rotation=15)
            savefig(fig,outdir,"Figure_08_Quantum_Entanglement_Utility",cfg.dpi)

    # Feature importance from tuned XGBoost reference.
    try:
        imp=permutation_importance(
            models["XGBoost"],Xtest,y[test_idx],scoring="f1_macro",
            n_repeats=8,random_state=cfg.random_state,n_jobs=-1
        )
        names=np.array(prep.get_feature_names_out(),dtype=object)
        ix=np.argsort(imp.importances_mean)[-20:]
        idf=pd.DataFrame({"Feature":names[ix],"Importance":imp.importances_mean[ix]})
        idf.to_csv(outdir/"Table_Feature_Importance.csv",index=False)
        fig,ax=plt.subplots(figsize=(9,7))
        ax.barh(np.arange(len(ix)),imp.importances_mean[ix])
        ax.set_yticks(np.arange(len(ix))); ax.set_yticklabels(names[ix],fontsize=8)
        ax.set_xlabel("Permutation importance (Δ macro-F1)")
        ax.set_title("Top Predictive Features")
        savefig(fig,outdir,"Figure_13_Feature_Importance",cfg.dpi)
    except Exception as e:
        with open(outdir/"feature_importance_error.txt","w") as f: f.write(repr(e))

    # Bootstrap CIs for final model.
    acc_ci=bootstrap_ci(y[test_idx],final_pred,accuracy_score,cfg.bootstrap_reps,cfg.random_state)
    f1_ci=bootstrap_ci(
        y[test_idx],final_pred,
        lambda a,b:f1_score(a,b,average="macro",zero_division=0),
        cfg.bootstrap_reps,cfg.random_state
    )
    pd.DataFrame([
        {"Metric":"Accuracy","Estimate":accuracy_score(y[test_idx],final_pred),
         "CI Low":acc_ci[0],"CI High":acc_ci[1]},
        {"Metric":"Macro F1","Estimate":f1_score(y[test_idx],final_pred,average="macro",zero_division=0),
         "CI Low":f1_ci[0],"CI High":f1_ci[1]},
    ]).to_csv(outdir/"Table_QECDS_Bootstrap_95CI.csv",index=False)

    # Pairwise exact McNemar against each branch.
    mc=[]
    for name,p in test_probs.items():
        pred=temperature_scale(p,temperatures[name]).argmax(axis=1)
        b,c,pv=mcnemar_exact(y[test_idx],final_pred,pred)
        mc.append({"Comparison":f"QECDS Ensemble vs {name}","b":b,"c":c,"p_value":pv})
    pd.DataFrame(mc).to_csv(outdir/"Table_McNemar_Tests.csv",index=False)

    # Secondary outcomes
    treat=evaluate_secondary_classifier(df,cfg.treatment_col,predictors,indices,cfg.random_state)
    if treat is not None:
        treat.to_csv(outdir/"Table_Treatment_Decision.csv",index=False)
        x=np.arange(len(treat)); w=.25
        fig,ax=plt.subplots(figsize=(10,5))
        ax.bar(x-w,treat["Precision"],w,label="Precision")
        ax.bar(x,treat["Recall"],w,label="Recall")
        ax.bar(x+w,treat["F1"],w,label="F1")
        ax.set_xticks(x); ax.set_xticklabels(treat["Class"],rotation=20,ha="right")
        ax.set_ylim(0,1.02); ax.legend(); ax.set_title("Treatment Decision Performance")
        savefig(fig,outdir,"Figure_10_Treatment_Decision_Performance",cfg.dpi)

    sev=evaluate_secondary_classifier(df,cfg.severity_class_col,predictors,indices,cfg.random_state)
    if sev is not None:
        sev.to_csv(outdir/"Table_Severity_Classification.csv",index=False)
        x=np.arange(len(sev)); w=.25
        fig,ax=plt.subplots(figsize=(9,5))
        ax.bar(x-w,sev["Precision"],w,label="Precision")
        ax.bar(x,sev["Recall"],w,label="Recall")
        ax.bar(x+w,sev["F1"],w,label="F1")
        ax.set_xticks(x); ax.set_xticklabels(sev["Class"],rotation=15)
        ax.set_ylim(0,1.02); ax.legend(); ax.set_title("Severity Classification Performance")
        savefig(fig,outdir,"Figure_09_Severity_Classification_Performance",cfg.dpi)

    sevreg=evaluate_severity_regression(df,cfg.severity_score_col,predictors,indices,cfg.random_state)
    if sevreg is not None:
        pd.DataFrame([{
            "MAE":sevreg["MAE"],"RMSE":sevreg["RMSE"],"R2":sevreg["R2"]
        }]).to_csv(outdir/"Table_Severity_Score_Regression.csv",index=False)
        fig,ax=plt.subplots(figsize=(6,6))
        ax.scatter(sevreg["Observed"],sevreg["Predicted"],alpha=.6)
        lo=min(sevreg["Observed"].min(),sevreg["Predicted"].min())
        hi=max(sevreg["Observed"].max(),sevreg["Predicted"].max())
        ax.plot([lo,hi],[lo,hi],"--")
        ax.set_xlabel("Observed"); ax.set_ylabel("Predicted"); ax.set_title("Severity Score Regression")
        savefig(fig,outdir,"Figure_14_Severity_Score_Regression",cfg.dpi)

    # Final metadata.
    metadata={
        "classes":class_names,
        "rows_after_duplicate_removal":len(df),
        "feature_groups":{k:len(v) for k,v in groups.items()},
        "qubits":{"clinical":nc,"molecular":nm,"context":nx,"total":nc+nm+nx},
        "config":asdict(cfg),
        "ensemble_weights":weights,
        "temperatures":temperatures,
        "conformal_qhat":qhat,
        "branch_metadata":branch_meta,
        "important_reporting_note":(
            "The test set was untouched until final evaluation. "
            "Quantum branches were allowed zero ensemble weight if they did not improve validation performance. "
            "Synthetic-data results are simulation evidence, not clinical validation."
        )
    }
    with open(outdir/"run_metadata.json","w") as f:
        json.dump(metadata,f,indent=2,default=str)

    # Patient-level final predictions.
    pred_df=pd.DataFrame({
        "True Label":[class_names[i] for i in y[test_idx]],
        "Predicted Label":[class_names[i] for i in final_pred],
        "Confidence":final_test.max(axis=1),
        "Entropy":uncertainty,
        "Conformal Set":["|".join(class_names[j] for j in s) for s in test_sets]
    })
    for j,name in enumerate(class_names):
        pred_df[f"P({name})"]=final_test[:,j]
    pred_df.to_csv(outdir/"QECDS_Test_Predictions.csv",index=False)

    return {
        "comparison":comparison,
        "class_performance":classperf,
        "weights":weights,
        "temperatures":temperatures,
        "conformal_coverage":conformal_cov,
        "conformal_mean_set_size":conformal_size,
        "output_dir":str(outdir)
    }



# ============================================================
# FPBS v2 — physically grounded molecular ground-state module
# ============================================================
# This is separate from patient-level prediction. Use it to create physically
# justified descriptors that can then be merged into the molecular feature block.

def fpbs_ground_state(
    atom_geometry: str,
    basis: str = "sto3g",
    charge: int = 0,
    spin: int = 0,
    method: str = "vqe",
    maxiter: int = 250
):
    from qiskit_nature.units import DistanceUnit
    from qiskit_nature.second_q.drivers import PySCFDriver
    from qiskit_nature.second_q.mappers import ParityMapper
    from qiskit_nature.second_q.algorithms import GroundStateEigensolver

    driver = PySCFDriver(
        atom=atom_geometry,
        basis=basis,
        charge=charge,
        spin=spin,
        unit=DistanceUnit.ANGSTROM
    )
    problem = driver.run()

    # Particle-aware parity mapping can reduce qubit count for small molecules.
    mapper = ParityMapper(num_particles=problem.num_particles)

    if method.lower() == "exact":
        from qiskit_algorithms import NumPyMinimumEigensolver
        solver = NumPyMinimumEigensolver()
    else:
        from qiskit_algorithms import VQE
        from qiskit_algorithms.optimizers import L_BFGS_B
        from qiskit.primitives import StatevectorEstimator
        from qiskit_nature.second_q.circuit.library import HartreeFock, UCCSD

        initial_state = HartreeFock(
            problem.num_spatial_orbitals,
            problem.num_particles,
            mapper
        )
        ansatz = UCCSD(
            problem.num_spatial_orbitals,
            problem.num_particles,
            mapper,
            initial_state=initial_state
        )
        solver = VQE(
            StatevectorEstimator(),
            ansatz,
            L_BFGS_B(maxiter=maxiter)
        )
        solver.initial_point = np.zeros(ansatz.num_parameters)

    gs = GroundStateEigensolver(mapper, solver)
    result = gs.solve(problem)

    return {
        "method":method,
        "geometry":atom_geometry,
        "basis":basis,
        "charge":charge,
        "spin":spin,
        "total_ground_state_energy_hartree":float(result.total_energies[0].real),
        "electronic_ground_state_energy_hartree":float(result.electronic_energies[0].real),
        "num_spatial_orbitals":int(problem.num_spatial_orbitals),
        "num_particles":[int(v) for v in problem.num_particles]
    }
