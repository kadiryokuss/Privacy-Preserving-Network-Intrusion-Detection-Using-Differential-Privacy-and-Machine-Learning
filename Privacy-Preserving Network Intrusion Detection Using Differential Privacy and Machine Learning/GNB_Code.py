#GNB
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, confusion_matrix
from sklearn.neural_network import MLPClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression

TRAIN_PATH = "UNSW_NB15_training-set.csv"
TEST_PATH  = "UNSW_NB15_testing-set.csv"

TOTAL_TRAIN = 7000
TOTAL_TEST  = 3000

SFS_K_RANGE = list(range(1, 7))    # 1..6
SFS_CV = 3
SFS_BASE = "gnb"   # "lr" (for comparability with original LR experiment) or "gnb"

# GaussianNB
VAR_SMOOTH = 1e-2     # improved smoothing for stability with one-hot
USE_CLIPPING = False  # True → clip features to [-3,3] before training; False → no clipping

# DP
DP_EPSILONS = [0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0 , 1.5]
DP_REPEATS = 15

# Random seeds
SEED_TRAIN_SAMPLE = 42
SEED_TEST_SAMPLE  = 123

# ----------------------------------------------------------------
# Data loading and preprocessing
train_df = pd.read_csv(TRAIN_PATH)
test_df  = pd.read_csv(TEST_PATH)

# Normalize the label column name
if "label" in train_df.columns and "Label" not in train_df.columns:
    train_df = train_df.rename(columns={"label": "Label"})
if "label" in test_df.columns and "Label" not in test_df.columns:
    test_df = test_df.rename(columns={"label": "Label"})

n_tr_per = TOTAL_TRAIN // 2
n_te_per = TOTAL_TEST  // 2
if (train_df["Label"].value_counts().min() < n_tr_per):
    raise ValueError(f"Not enough samples per class in the training set: need at least {n_tr_per} per class. Reduce TOTAL_TRAIN.")

train_sub = pd.concat([
    train_df[train_df["Label"] == 0].sample(n=n_tr_per, random_state=SEED_TRAIN_SAMPLE),
    train_df[train_df["Label"] == 1].sample(n=n_tr_per, random_state=SEED_TRAIN_SAMPLE),
]).sample(frac=1, random_state=SEED_TRAIN_SAMPLE).reset_index(drop=True)

if (test_df["Label"].value_counts().min() >= n_te_per):
    test_sub = pd.concat([
        test_df[test_df["Label"] == 0].sample(n=n_te_per, random_state=SEED_TEST_SAMPLE),
        test_df[test_df["Label"] == 1].sample(n=n_te_per, random_state=SEED_TEST_SAMPLE),
    ]).sample(frac=1, random_state=SEED_TEST_SAMPLE).reset_index(drop=True)
else:
    test_sub = test_df.sample(frac=1, random_state=SEED_TEST_SAMPLE).reset_index(drop=True)
    print("Warning: Not enough samples in the test set; using the full test set:", test_sub.shape)

DROP_COLS = [c for c in ["Label","attack_cat","id"] if c in train_sub.columns]
X_train_raw = train_sub.drop(columns=DROP_COLS); y_train = train_sub["Label"].astype(int)
X_test_raw  = test_sub.drop(columns=DROP_COLS);  y_test  = test_sub["Label"].astype(int)

cat_cols = X_train_raw.select_dtypes(include=["object","category"]).columns.tolist()
num_cols = [c for c in X_train_raw.columns if c not in cat_cols]

try:
    ohe = OneHotEncoder(handle_unknown="ignore", min_frequency=0.01, sparse_output=True)
except TypeError:
    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=True)

ct = ColumnTransformer(
    transformers=[
        ("cat", ohe, cat_cols),
        ("num", StandardScaler(with_mean=True, with_std=True), num_cols),
    ],
    remainder="drop",
    sparse_threshold=1.0
)

X_train = ct.fit_transform(X_train_raw)
X_test  = ct.transform(X_test_raw)
print("Encoded shapes →", "X_train:", X_train.shape, "| X_test:", X_test.shape)

# ----------------------------------------------------------------
# SFS (1..6) — choose base estimator (LR or GNB)
if SFS_BASE == "gnb":
    base_est = GaussianNB(var_smoothing=VAR_SMOOTH)
    # GaussianNB needs dense arrays
    X_for_sfs = X_train.toarray() if hasattr(X_train, "toarray") else X_train
else:
    base_est = LogisticRegression(max_iter=5000, solver="liblinear")
    X_for_sfs = X_train

cv_scores = []; sfs_last = None
for k in SFS_K_RANGE:
    sfs = SequentialFeatureSelector(
        base_est, n_features_to_select=k, direction="forward",
        scoring="accuracy", cv=SFS_CV, n_jobs=-1
    )
    sfs.fit(X_for_sfs, y_train)
    mask = sfs.get_support()

    X_mask = (X_for_sfs[:, mask])
    score = cross_val_score(base_est, X_mask, y_train, cv=SFS_CV,
                            scoring="accuracy", n_jobs=-1).mean()
    cv_scores.append(score)
    import json

    with open("sfs_scores_gnb.json", "w") as f:
        json.dump(cv_scores, f)

    sfs_last = sfs
    print(f"SFS(k={k}) CV acc={score:.4f}")

plt.figure(figsize=(8,5))
plt.plot(SFS_K_RANGE, cv_scores, marker="o")
plt.title(f"Sequential Feature Selection Performance (base={SFS_BASE})")
plt.xlabel("Number of Features Selected")
plt.ylabel("Cross-validated Accuracy")
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()

mask = sfs_last.get_support()
Xtr_sel = X_train[:, mask]
Xte_sel = X_test[:,  mask]
feature_names = np.array(ct.get_feature_names_out())
selected_features = feature_names[mask]
print("Selected 6 features:")
for f in selected_features: print(" -", f)

# Convert to dense arrays (GaussianNB expects dense input)
Xtr = Xtr_sel.toarray() if hasattr(Xtr_sel, "toarray") else Xtr_sel
Xte = Xte_sel.toarray() if hasattr(Xte_sel, "toarray") else Xte_sel

if USE_CLIPPING:
    Xtr = np.clip(Xtr, -3, 3)
    Xte = np.clip(Xte, -3, 3)
    print("Clipping: ON ([-3,3])")
else:
    print("Clipping: OFF")

# ----------------------------------------------------------------
# Baseline (no DP) - GaussianNB
plain_gnb = GaussianNB(var_smoothing=VAR_SMOOTH)
plain_gnb.fit(Xtr, y_train)
pred_tr = plain_gnb.predict(Xtr)
pred_te = plain_gnb.predict(Xte)
proba_tr = plain_gnb.predict_proba(Xtr)
proba_te = plain_gnb.predict_proba(Xte)

acc_tr = accuracy_score(y_train, pred_tr)
acc_te = accuracy_score(y_test, pred_te)
auc_te = roc_auc_score(y_test, proba_te[:,1])
f1_te  = f1_score(y_test, pred_te, average='weighted')
print(f"[No-DP GNB] Train Acc={acc_tr:.4f} | Test Acc={acc_te:.4f} | ROC-AUC={auc_te:.4f} | F1(w)={f1_te:.4f}")

# Δμ bar plot (difference in class means)
mu_ndp = plain_gnb.theta_.copy()
var_ndp = plain_gnb.var_.copy()
delta_mu_ndp = mu_ndp[1] - mu_ndp[0]

df_mu_full = pd.DataFrame({
    "Feature": selected_features,
    "Mu0_Plain": mu_ndp[0],
    "Mu1_Plain": mu_ndp[1],
    "Var0_Plain": var_ndp[0],
    "Var1_Plain": var_ndp[1],
    "DeltaMu_Plain": delta_mu_ndp
})
df_mu_full.to_csv("selected_features_gnb_params.csv", index=False, sep=';', encoding='utf-8-sig', float_format="%.8f")
try:
    df_mu_full.to_excel("selected_features_gnb_params.xlsx", index=False, engine="openpyxl")
except Exception as e:
    print("Skipped saving Excel file (openpyxl may be missing):", e)

df_mu = df_mu_full[["Feature","DeltaMu_Plain"]].copy()
df_mu["abs"] = df_mu["DeltaMu_Plain"].abs()
df_mu = df_mu.sort_values("abs", ascending=False)

plt.figure(figsize=(10,5))
plt.barh(df_mu["Feature"], df_mu["DeltaMu_Plain"], alpha=0.85, label="No-DP (Δμ)")
plt.xlabel("Δμ = μ(class=1) - μ(class=0)")
plt.title("Selected Features — Δμ (GaussianNB)")
plt.legend()
plt.tight_layout()
plt.show()

# ----------------------------------------------------------------
# DP-GNB (noisy parameters)
def robust_global_B(X):
# Robust scale estimate via IQR
    q1, q3 = np.quantile(X, [0.25, 0.75], axis=0)
    iqr = np.maximum(q3 - q1, 1e-6)
    return 3.0 * float(np.mean(iqr))   # single global bound-like scale

def fit_dp_gnb(X, y, epsilon, var_smoothing=1e-2, seed=42):
    rng = np.random.default_rng(seed)
    X = np.asarray(X); y = np.asarray(y).astype(int)
    classes = np.unique(y); d = X.shape[1]

    mu = np.zeros((len(classes), d)); var = np.zeros((len(classes), d)); count = np.zeros(len(classes))
    B = robust_global_B(X)

    for i, c in enumerate(classes):
        Xc = X[y == c]; n = max(1, Xc.shape[0]); count[i] = n
        mu_hat = Xc.mean(axis=0)
        var_hat = Xc.var(axis=0) + var_smoothing

        mean_sens = (2*B) / n
        var_sens  = ((2*B)**2) / n

        mu[i]  = mu_hat + rng.normal(0, mean_sens / max(epsilon, 1e-12), size=d)
        var[i] = np.maximum(var_smoothing, var_hat + rng.normal(0, var_sens / max(epsilon, 1e-12), size=d))

    g = GaussianNB(var_smoothing=var_smoothing)
    g.fit(X, y)
    g.theta_ = mu; g.var_ = var; g.class_count_ = count; g.class_prior_ = count / count.sum()
    return g

avg_accuracies = []
for eps in DP_EPSILONS:
    run_acc = []
    for seed in range(DP_REPEATS):
        dp_g = fit_dp_gnb(Xtr, y_train, epsilon=eps, var_smoothing=VAR_SMOOTH, seed=seed)
        run_acc.append(accuracy_score(y_test, dp_g.predict(Xte)))
    avg = float(np.mean(run_acc))
    avg_accuracies.append(avg)
    print(f"ε={eps:<5} → mean test acc (DP-GNB) = {avg:.4f}")

plt.figure(figsize=(8,6))
plt.plot(DP_EPSILONS, [acc_te]*len(DP_EPSILONS), linestyle="--", marker="o", label="Without DP (GNB)")
plt.plot(DP_EPSILONS, avg_accuracies, marker="o", label=f"With DP (DP-GNB, {DP_REPEATS}-run mean)")
plt.xscale("log"); plt.xlabel("Epsilon (log scale)"); plt.ylabel("Accuracy")
plt.title("SFS + DP-GaussianNB — Epsilon vs Accuracy")
plt.grid(True, which="both", ls=":"); plt.legend(); plt.tight_layout()
plt.savefig("epsilon_vs_accuracy_gnb.png", dpi=300)
plt.show()

# Compare Δμ for a few epsilons
dp_eps_list = [0.001, 0.01, 0.1, 1.0]
dp_mu_cols = {}
for eps in dp_eps_list:
    dp_tmp = fit_dp_gnb(Xtr, y_train, epsilon=eps, var_smoothing=VAR_SMOOTH, seed=42)
    mu_dp = dp_tmp.theta_
    dp_mu_cols[f"DeltaMu_DP_eps_{str(eps).replace('.','_')}"] = (mu_dp[1] - mu_dp[0])

df_mu_cmp = pd.DataFrame({"Feature": selected_features, "DeltaMu_Plain": delta_mu_ndp})
for k, v in dp_mu_cols.items():
    df_mu_cmp[k] = v

plt.figure(figsize=(10,5))
plt.barh(df_mu_cmp["Feature"], df_mu_cmp["DeltaMu_Plain"], alpha=0.8, label="No-DP (Δμ)")
for eps in dp_eps_list:
    key = f"DeltaMu_DP_eps_{str(eps).replace('.','_')}"
    if key in df_mu_cmp:
        plt.barh(df_mu_cmp["Feature"], df_mu_cmp[key], alpha=0.45, label=f"DP ε={eps}")
plt.xlabel("Δμ"); plt.title("Feature Δμ — GNB: No-DP vs DP-GNB")
plt.legend(); plt.tight_layout(); plt.show()

# ----------------------------------------------------------------
# Confusion matrices (No-DP vs DP, eps=0.001)
def plot_cm_pair(y_true, y_pred_no, y_pred_dp, eps_label="0.001"):
    cm_no = confusion_matrix(y_true, y_pred_no, labels=[0,1])
    cm_dp = confusion_matrix(y_true, y_pred_dp, labels=[0,1])

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), gridspec_kw={"wspace": 0.25})

    im0 = axes[0].imshow(cm_no, cmap="Blues", vmin=0)
    axes[0].set_title("GaussianNB (No DP)")
    axes[0].set_xlabel("Predicted label"); axes[0].set_ylabel("True label")
    axes[0].set_xticks([0,1]); axes[0].set_yticks([0,1])
    for (i,j), v in np.ndenumerate(cm_no):
        axes[0].text(j, i, str(v), ha="center", va="center")

    im1 = axes[1].imshow(cm_dp, cmap="Blues", vmin=0)
    axes[1].set_title(f"GaussianNB (With DP, ε={eps_label})")
    axes[1].set_xlabel("Predicted label"); axes[1].set_ylabel("True label")
    axes[1].set_xticks([0,1]); axes[1].set_yticks([0,1])
    for (i,j), v in np.ndenumerate(cm_dp):
        axes[1].text(j, i, str(v), ha="center", va="center")

    cbar = fig.colorbar(im1, ax=axes, location="right", fraction=0.046, pad=0.04)
    cbar.ax.set_ylabel("Count", rotation=270, labelpad=12)
    plt.show()

eps_compare = 0.01
dp_cmp = fit_dp_gnb(Xtr, y_train, epsilon=eps_compare, var_smoothing=VAR_SMOOTH, seed=42)
y_pred_dp_cmp = dp_cmp.predict(Xte)
plot_cm_pair(y_test, pred_te, y_pred_dp_cmp, eps_label=str(eps_compare))

# ----------------------------------------------------------------
# Membership inference attack (MIA) - same attacker design
def classwise_z(x, y):
    x = np.asarray(x); y = np.asarray(y).astype(int)
    z = np.zeros_like(x, dtype=float)
    for c in np.unique(y):
        idx = (y == c)
        if idx.sum() > 1:
            mu = x[idx].mean(); sd = x[idx].std(ddof=0) + 1e-12
            z[idx] = (x[idx] - mu) / sd
        else:
            z[idx] = 0.0
    return z

def mia_features(probs, y_true):
    p = np.clip(np.asarray(probs), 1e-12, 1.0)
    y = np.asarray(y_true).astype(int)
    max_prob = p.max(axis=1)
    entropy  = (-p * np.log(p)).sum(axis=1)
    sorted_p = -np.sort(-p, axis=1)
    margin   = sorted_p[:,0] - sorted_p[:,1] if p.shape[1] > 1 else np.zeros(len(p))
    nll      = -np.log(p[np.arange(len(p)), y])
    nll_z    = classwise_z(nll, y)
    correct  = (p.argmax(axis=1) == y).astype(int)
    second   = sorted_p[:,1] if p.shape[1] > 1 else np.zeros(len(p))
    ratio    = p[np.arange(len(p)), y] / (second + 1e-12)
    ratio_z  = classwise_z(ratio, y)
    return np.column_stack([max_prob, entropy, margin, nll, nll_z, correct, ratio, ratio_z])

def mia_threshold_auc(probs_train, probs_test, y_train_true, y_test_true):
    p_in  = np.clip(np.asarray(probs_train), 1e-12, 1.0)
    p_out = np.clip(np.asarray(probs_test), 1e-12, 1.0)
    nll_in  = -np.log(p_in [np.arange(len(y_train_true)), np.asarray(y_train_true).astype(int)])
    nll_out = -np.log(p_out[np.arange(len(y_test_true)),  np.asarray(y_test_true ).astype(int)])
    z_in = classwise_z(nll_in, y_train_true)
    z_out= classwise_z(nll_out, y_test_true)
    y_true = np.concatenate([np.ones_like(z_in), np.zeros_like(z_out)])
    scores = -np.concatenate([z_in, z_out])
    return roc_auc_score(y_true, scores)

def run_mia_auc(probs_train, probs_test, y_train_true, y_test_true, title=""):
    X_mia = np.vstack([mia_features(probs_train, y_train_true),
                       mia_features(probs_test,  y_test_true)])
    y_mia = np.array([1]*len(probs_train) + [0]*len(probs_test))
    X_tr, X_te, y_tr, y_te = train_test_split(X_mia, y_mia, test_size=0.3, random_state=42, stratify=y_mia)
    attacker = MLPClassifier(hidden_layer_sizes=(256,128), activation='relu', solver='adam',
                             alpha=0.0, max_iter=2000, random_state=42)
    attacker.fit(X_tr, y_tr)
    auc = roc_auc_score(y_te, attacker.predict_proba(X_te)[:,1])
    print(f"{title}\nMIA AUC = {auc:.4f}\n")
    return auc

# evaluate MIA for no-DP and a few DP eps
n = min(len(y_train), len(y_test), 5000)
proba_tr_n = plain_gnb.predict_proba(Xtr[:n])
proba_te_n = plain_gnb.predict_proba(Xte[:n])
thr_auc = mia_threshold_auc(proba_tr_n, proba_te_n, y_train.iloc[:n], y_test.iloc[:n])
print("Threshold-only MIA AUC (No-DP GNB):", thr_auc)
auc0 = run_mia_auc(proba_tr_n, proba_te_n, y_train.iloc[:n], y_test.iloc[:n], "MIA (No DP, GNB)")

eps_for_mia = [0.001, 0.01, 0.1, 1.0]
dp_mia_aucs = []
for eps in eps_for_mia:
    dp_g = fit_dp_gnb(Xtr, y_train, epsilon=eps, var_smoothing=VAR_SMOOTH, seed=42)
    dp_proba_tr = dp_g.predict_proba(Xtr[:n])
    dp_proba_te = dp_g.predict_proba(Xte[:n])
    thr_auc_dp = mia_threshold_auc(dp_proba_tr, dp_proba_te, y_train.iloc[:n], y_test.iloc[:n])
    print(f"Threshold-only MIA AUC (DP-GNB, ε={eps}) = {thr_auc_dp:.4f}")
    auc_dp = run_mia_auc(dp_proba_tr, dp_proba_te, y_train.iloc[:n], y_test.iloc[:n],
                         f"MIA (DP-GNB, ε={eps})")
    dp_mia_aucs.append(auc_dp)

# bar plot for MIA AUCs
labels = ["No-DP"] + [f"ε={e}" for e in eps_for_mia]
values = [float(auc0)] + [float(v) for v in dp_mia_aucs]
print("\n[MIA AUC values]")
for lab, val in zip(labels, values):
    print(f"{lab:>8}: {val:.4f}")

plt.figure(figsize=(6,6))
x = np.arange(len(labels))
bars = plt.bar(x, values, width=0.55)
for bar, val in zip(bars, values):
    plt.text(bar.get_x() + bar.get_width()/2, min(val+0.01, 1.02), f"{val:.3f}", ha='center', va='bottom', fontsize=9)
plt.xticks(x, labels); plt.ylim(0, 1.05); plt.ylabel("MIA AUC")
plt.title("MIA AUC — No-DP vs DP-GNB")
plt.grid(axis='y', linestyle='--', alpha=0.4); plt.tight_layout(); plt.show()

print("Experiment completed. Settings — SFS_BASE:", SFS_BASE, "| VAR_SMOOTH:", VAR_SMOOTH, "| CLIP:", USE_CLIPPING)
