#LR

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.linear_model import LogisticRegression as SkLogisticRegression
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    f1_score,
    confusion_matrix,
)
from sklearn.neural_network import MLPClassifier

# diffprivlib is optional
try:
    from diffprivlib.models import LogisticRegression as DPLogisticRegression
    HAS_DP = True
except Exception:
    HAS_DP = False
    print("[Warning] diffprivlib not found (HAS_DP=False). DP-LR-related sections will be skipped.")

# 0) PARAMETERS

TRAIN_PATH = "UNSW_NB15_training-set.csv"
TEST_PATH = "UNSW_NB15_testing-set.csv"

TOTAL_TRAIN = 7000   # total samples in the balanced training subset
TOTAL_TEST =  3000   # total samples in the balanced test subset

SFS_K_RANGE = list(range(1, 7))  # 1..6
SFS_CV = 3

# DP settings
DP_EPSILONS = [0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 1.5]
DP_REPEATS = 15

# Epsilons used for coefficient comparisons
DP_COEF_EPS_LIST = [0.001, 0.01, 0.1, 1.0]

# Epsilons used for MIA
MIA_EPS_LIST = [0.001, 0.01, 0.1, 1.0]

# Epsilon used for confusion-matrix comparison
EPS_COMPARE_CM = 0.01



# Helper functions

def classwise_z(x, y):
    """Class-conditional z-score normalization."""
    x = np.asarray(x)
    y = np.asarray(y).astype(int)
    z = np.zeros_like(x, dtype=float)
    for c in np.unique(y):
        idx = (y == c)
        if idx.sum() > 1:
            mu = x[idx].mean()
            sd = x[idx].std(ddof=0) + 1e-12
            z[idx] = (x[idx] - mu) / sd
        else:
            z[idx] = 0.0
    return z


def mia_features(probs, y_true):
    """
    Eight membership-inference features:
    max_prob, entropy, margin, nll, nll_z, correct, ratio, ratio_z
    """
    p = np.clip(np.asarray(probs), 1e-12, 1.0)
    y = np.asarray(y_true).astype(int)

    max_prob = p.max(axis=1)
    entropy = (-p * np.log(p)).sum(axis=1)

    sorted_p = -np.sort(-p, axis=1)
    margin = sorted_p[:, 0] - sorted_p[:, 1] if p.shape[1] > 1 else np.zeros(len(p))

    nll = -np.log(p[np.arange(len(p)), y])
    nll_z = classwise_z(nll, y)

    correct = (p.argmax(axis=1) == y).astype(int)

    second = sorted_p[:, 1] if p.shape[1] > 1 else np.zeros(len(p))
    ratio = p[np.arange(len(p)), y] / (second + 1e-12)
    ratio_z = classwise_z(ratio, y)

    return np.column_stack(
        [max_prob, entropy, margin, nll, nll_z, correct, ratio, ratio_z]
    )


def mia_threshold_auc(probs_train, probs_test, y_train_true, y_test_true):
    """
    Threshold-based MIA AUC using only class-conditional NLL z-scores.
    """
    p_in = np.clip(np.asarray(probs_train), 1e-12, 1.0)
    p_out = np.clip(np.asarray(probs_test), 1e-12, 1.0)

    y_tr = np.asarray(y_train_true).astype(int)
    y_te = np.asarray(y_test_true).astype(int)

    nll_in = -np.log(p_in[np.arange(len(y_tr)), y_tr])
    nll_out = -np.log(p_out[np.arange(len(y_te)), y_te])

    z_in = classwise_z(nll_in, y_tr)
    z_out = classwise_z(nll_out, y_te)

    y_true = np.concatenate([np.ones_like(z_in), np.zeros_like(z_out)])
    scores = -np.concatenate([z_in, z_out])  # lower nll_z => higher membership likelihood

    return roc_auc_score(y_true, scores)


def run_mia_auc(probs_train, probs_test, y_train_true, y_test_true, title=""):
    """
    Computes AUC for an enhanced MIA (MLP-based attacker).
    """
    X_mia = np.vstack(
        [
            mia_features(probs_train, y_train_true),
            mia_features(probs_test, y_test_true),
        ]
    )
    y_mia = np.array([1] * len(probs_train) + [0] * len(probs_test))

    X_tr, X_te, y_tr, y_te = train_test_split(
        X_mia, y_mia, test_size=0.3, random_state=42, stratify=y_mia
    )

    attacker = MLPClassifier(
        hidden_layer_sizes=(256, 128),
        activation="relu",
        solver="adam",
        alpha=0.0,
        max_iter=2000,
        random_state=42,
    )
    attacker.fit(X_tr, y_tr)
    auc = roc_auc_score(y_te, attacker.predict_proba(X_te)[:, 1])
    print(f"{title}\nMIA AUC = {auc:.4f}\n")
    return auc


def plot_cm_comparison(y_true, y_pred_no_dp, y_pred_dp, eps_label="0.1",
                       title_left=None, title_right=None):
    """
    Plots No-DP vs DP confusion matrices side by side.
    """
    cm_no = confusion_matrix(y_true, y_pred_no_dp, labels=[0, 1])
    cm_dp = confusion_matrix(y_true, y_pred_dp, labels=[0, 1])

    fig, axes = plt.subplots(1, 2, figsize=(12, 4),
                             gridspec_kw={"wspace": 0.25})

    # Left: No-DP
    im0 = axes[0].imshow(cm_no, cmap="Blues", vmin=0)
    axes[0].set_title(title_left or "Logistic Regression (No DP)")
    axes[0].set_xlabel("Predicted label")
    axes[0].set_ylabel("True label")
    axes[0].set_xticks([0, 1])
    axes[0].set_yticks([0, 1])
    for (i, j), v in np.ndenumerate(cm_no):
        axes[0].text(j, i, str(v), ha="center", va="center")

    # Right: DP
    im1 = axes[1].imshow(cm_dp, cmap="Blues", vmin=0)
    axes[1].set_title(title_right or f"Logistic Regression (With DP, ε={eps_label})")
    axes[1].set_xlabel("Predicted label")
    axes[1].set_ylabel("True label")
    axes[1].set_xticks([0, 1])
    axes[1].set_yticks([0, 1])
    for (i, j), v in np.ndenumerate(cm_dp):
        axes[1].text(j, i, str(v), ha="center", va="center")

    cbar = fig.colorbar(im1, ax=axes, location="right",
                        fraction=0.046, pad=0.04)
    cbar.ax.set_ylabel("Count", rotation=270, labelpad=12)

    fig.subplots_adjust(right=0.88)

    plt.show()


def main():
    
    # 1) LOAD DATA & CREATE A BALANCED SUBSET
    
    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)

    # normalize the label column name
    if "label" in train_df.columns and "Label" not in train_df.columns:
        train_df = train_df.rename(columns={"label": "Label"})
    if "label" in test_df.columns and "Label" not in test_df.columns:
        test_df = test_df.rename(columns={"label": "Label"})

    # samples per class
    n_tr_per = TOTAL_TRAIN // 2
    n_te_per = TOTAL_TEST // 2

    # balanced sampling for training
    if train_df["Label"].value_counts().min() < n_tr_per:
        raise ValueError(
            f"Training data does not have at least {n_tr_per} samples per class. Reduce TOTAL_TRAIN."
        )

    train_sub = pd.concat(
        [
            train_df[train_df["Label"] == 0].sample(n=n_tr_per, random_state=42),
            train_df[train_df["Label"] == 1].sample(n=n_tr_per, random_state=42),
        ]
    ).sample(frac=1, random_state=42).reset_index(drop=True)

    # balanced sampling for test (otherwise use the full test set)
    if test_df["Label"].value_counts().min() >= n_te_per:
        test_sub = pd.concat(
            [
                test_df[test_df["Label"] == 0].sample(n=n_te_per, random_state=123),
                test_df[test_df["Label"] == 1].sample(n=n_te_per, random_state=123),
            ]
        ).sample(frac=1, random_state=123).reset_index(drop=True)
    else:
        test_sub = test_df.sample(frac=1, random_state=123).reset_index(drop=True)
        print("Warning: Not enough samples in the test set; using the full test set:", test_sub.shape)

    print("Training subset:", train_sub.shape, "| Test subset:", test_sub.shape)

    # prevent leakage: drop attack_cat and id from the feature set
    DROP_COLS = [c for c in ["Label", "attack_cat", "id"] if c in train_sub.columns]
    X_train_raw = train_sub.drop(columns=DROP_COLS)
    y_train = train_sub["Label"].astype(int)

    X_test_raw = test_sub.drop(columns=DROP_COLS)
    y_test = test_sub["Label"].astype(int)

    # column types
    cat_cols = X_train_raw.select_dtypes(include=["object", "category"]).columns.tolist()
    num_cols = [c for c in X_train_raw.columns if c not in cat_cols]
    print("Categorical columns:", cat_cols)
    print("Number of numerical columns:", len(num_cols))

    # OneHotEncoder (fall back if min_frequency is not supported)
    try:
        ohe = OneHotEncoder(
            handle_unknown="ignore", min_frequency=0.01, sparse_output=True
        )
    except TypeError:
        # Fallback for older scikit-learn versions
        ohe = OneHotEncoder(handle_unknown="ignore", sparse=True)

    ct = ColumnTransformer(
        transformers=[
            ("cat", ohe, cat_cols),
            ("num", StandardScaler(with_mean=True, with_std=True), num_cols),
        ],
        remainder="drop",
        sparse_threshold=1.0,
    )

    # Fit on the training subset only
    X_train = ct.fit_transform(X_train_raw)
    X_test = ct.transform(X_test_raw)
    print("Shapes (after encoding) ->", "X_train:", X_train.shape, "| X_test:", X_test.shape)

    
    # 2) SFS (1→6) — training subset only
    
    base_est = SkLogisticRegression(max_iter=5000, solver="liblinear")
    cv_scores = []

    sfs_last = None
    for k in SFS_K_RANGE:
        sfs = SequentialFeatureSelector(
            base_est,
            n_features_to_select=k,
            direction="forward",
            scoring="accuracy",
            cv=SFS_CV,
            n_jobs=-1,
        )
        sfs.fit(X_train, y_train)
        mask = sfs.get_support()
        score = cross_val_score(
            base_est, X_train[:, mask], y_train, cv=SFS_CV,
            scoring="accuracy", n_jobs=-1
        ).mean()
        cv_scores.append(score)
        import json
        with open("sfs_scores_lr.json", "w") as f:
            json.dump(cv_scores, f)

        sfs_last = sfs
        print(f"k={k}: CV acc={score:.4f}")

    # SFS performance plot
    plt.figure(figsize=(8, 5))
    plt.plot(SFS_K_RANGE, cv_scores, marker="o")
    plt.title("Sequential Feature Selection Performance (balanced subset)")
    plt.xlabel("Number of Features Selected")
    plt.ylabel("Cross-validated Accuracy")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.show()

    # final k = selected by the last SFS run (here, 6)
    final_mask = sfs_last.get_support()
    Xtr_sel = X_train[:, final_mask]
    Xte_sel = X_test[:, final_mask]
    k_final = Xtr_sel.shape[1]
    print("Number of selected features:", k_final)

    # Print selected feature names
    all_feature_names = np.array(ct.get_feature_names_out())
    selected_features = all_feature_names[final_mask]
    print("\nSelected Features:")
    for f in selected_features:
        print(" -", f)

    # clipping and data_norm (tightened)
    Xtr_sel = Xtr_sel.toarray() if hasattr(Xtr_sel, "toarray") else Xtr_sel
    Xte_sel = Xte_sel.toarray() if hasattr(Xte_sel, "toarray") else Xte_sel

    Xtr_sel = np.clip(Xtr_sel, -3, 3)
    Xte_sel = np.clip(Xte_sel, -3, 3)

    data_norm = 2.5 * np.sqrt(k_final)
    print("DP data_norm (tightened):", round(data_norm, 3))

    
    # 3) BASELINE (No-DP) — large C to allow some overfitting
    
    plain_lr = SkLogisticRegression(max_iter=10000, solver="liblinear", C=1e6)
    plain_lr.fit(Xtr_sel, y_train)

    pred_tr = plain_lr.predict(Xtr_sel)
    pred_te = plain_lr.predict(Xte_sel)
    proba_tr_1d = plain_lr.predict_proba(Xtr_sel)[:, 1]
    proba_te_1d = plain_lr.predict_proba(Xte_sel)[:, 1]

    print(
        f"[No-DP] Train Acc={accuracy_score(y_train, pred_tr):.4f} | "
        f"Test Acc={accuracy_score(y_test, pred_te):.4f} | "
        f"ROC-AUC={roc_auc_score(y_test, proba_te_1d):.4f} | "
        f"F1(w)={f1_score(y_test, pred_te, average='weighted'):.4f}"
    )

    
    # 3.1) Selected 6 features and coefficients — No-DP vs DP (multiple ε)
    
    feature_names_sel = selected_features
    coef_plain = plain_lr.coef_.ravel()

    dp_coefs = {}
    if HAS_DP:
        for eps in DP_COEF_EPS_LIST:
            dp_lr_temp = DPLogisticRegression(
                epsilon=eps,
                data_norm=data_norm,
                max_iter=5000,
                tol=1e-6,
                random_state=42,
            )
            dp_lr_temp.fit(Xtr_sel, y_train)
            dp_coefs[f"Coef_DP_eps_{str(eps).replace('.', '_')}"] = (
                dp_lr_temp.coef_.ravel()
            )
    else:
        print("[Warning] diffprivlib is unavailable; only No-DP coefficients will be shown.")

    df_coef = pd.DataFrame(
        {
            "Feature": feature_names_sel,
            "Coef_Plain": coef_plain,
        }
    )
    for k, v in dp_coefs.items():
        df_coef[k] = v

    df_coef["|Coef_Plain|"] = df_coef["Coef_Plain"].abs()
    df_coef = df_coef.sort_values("|Coef_Plain|", ascending=False).reset_index(drop=True)

    coef_cols = [c for c in df_coef.columns if c.startswith("Coef_") or c == "|Coef_Plain|"]

    # Format console output to 4 decimals
    df_print = df_coef.copy()
    df_print[coef_cols] = df_print[coef_cols].astype(float).round(4)

    with pd.option_context("display.float_format", "{:.4f}".format):
        print("\nSelected Features and Coefficients (Plain vs DP):")
        print(df_print.to_string(index=False))

    df_coef.to_csv(
        "selected_features_coefficients.csv",
        index=False,
        sep=";",
        encoding="utf-8-sig",
        float_format="%.8f",
    )
    print("Table saved: selected_features_coefficients.csv")

    try:
        df_coef.to_excel(
            "selected_features_coefficients.xlsx",
            index=False,
            float_format="%.8f",
        )
        print("Excel file saved: selected_features_coefficients.xlsx")
    except Exception as e:
        print("Error while writing Excel (openpyxl may be missing):", e)

    # Coefficient bar plot
    plt.figure(figsize=(10, 5))
    plt.barh(df_coef["Feature"], df_coef["Coef_Plain"], alpha=0.8, label="No-DP")
    for eps in DP_COEF_EPS_LIST:
        key = f"Coef_DP_eps_{str(eps).replace('.', '_')}"
        if key in df_coef:
            plt.barh(df_coef["Feature"], df_coef[key], alpha=0.5, label=f"DP ε={eps}")
    plt.xlabel("Coefficient Value")
    plt.title("Feature Coefficients — Logistic Regression vs DP-LR")
    plt.legend()
    plt.tight_layout()
    plt.show()

    # ================================================================
    # 4) DP-LR — Epsilon vs Accuracy
    # ================================================================
    if HAS_DP:
        avg_accuracies = []
        for eps in DP_EPSILONS:
            run_acc = []
            for seed in range(DP_REPEATS):
                dp_lr = DPLogisticRegression(
                    epsilon=eps,
                    data_norm=data_norm,
                    max_iter=5000,
                    tol=1e-6,
                    random_state=seed,
                )
                dp_lr.fit(Xtr_sel, y_train)
                run_acc.append(accuracy_score(y_test, dp_lr.predict(Xte_sel)))
            mean_acc = float(np.mean(run_acc))
            avg_accuracies.append(mean_acc)
            print(f"ε = {eps:<7}  →  mean accuracy = {mean_acc:.4f}")

        plt.figure(figsize=(8, 6))
        no_dp_acc = accuracy_score(y_test, pred_te)
        plt.plot(
            DP_EPSILONS,
            [no_dp_acc] * len(DP_EPSILONS),
            label="Without DP",
            linestyle="--",
            marker="o",
        )
        plt.plot(
            DP_EPSILONS,
            avg_accuracies,
            label=f"With DP ({DP_REPEATS}-run mean)",
            marker="o",
        )
        plt.xscale("log")
        plt.xlabel("Epsilon (log scale)")
        plt.ylabel("Accuracy")
        plt.title("SFS + DP-Logistic Regression — Epsilon vs Accuracy")
        plt.grid(True, which="both", ls=":")
        plt.legend()
        plt.tight_layout()
        plt.savefig("epsilon_vs_accuracy.png", dpi=300)
        plt.show()
    else:
        print("[DP-LR] diffprivlib is not installed; skipping DP plot.")

    # ================================================================
    # 4.1) No-DP vs DP (ε=EPS_COMPARE_CM) — Confusion Matrix comparison
    # ================================================================
    if HAS_DP:
        dp_lr_cmp = DPLogisticRegression(
            epsilon=EPS_COMPARE_CM,
            data_norm=data_norm,
            max_iter=5000,
            tol=1e-6,
            random_state=42,
        )
        dp_lr_cmp.fit(Xtr_sel, y_train)
        y_pred_dp_cmp = dp_lr_cmp.predict(Xte_sel)

        plot_cm_comparison(
            y_test,
            pred_te,
            y_pred_dp_cmp,
            eps_label=str(EPS_COMPARE_CM),
        )
    else:
        print("[Warning] diffprivlib is not installed (HAS_DP=False). DP comparison matrix could not be drawn.")

    
    # 5) ENHANCED MIA — AUC for No-DP and DP
    
    n = min(len(y_train), len(y_test), 5000)
    y_train_slice = y_train.iloc[:n] if hasattr(y_train, "iloc") else y_train[:n]
    y_test_slice = y_test.iloc[:n] if hasattr(y_test, "iloc") else y_test[:n]

    proba_tr_full = plain_lr.predict_proba(Xtr_sel[:n])
    proba_te_full = plain_lr.predict_proba(Xte_sel[:n])

    thr_auc = mia_threshold_auc(proba_tr_full, proba_te_full, y_train_slice, y_test_slice)
    print("Threshold-only MIA AUC (No-DP):", thr_auc)

    auc_no_dp = run_mia_auc(
        proba_tr_full,
        proba_te_full,
        y_train_slice,
        y_test_slice,
        "MIA (No DP)",
    )

    mia_eps_labels = ["No-DP"]
    mia_auc_values = [float(auc_no_dp)]

    dp_mia_aucs = []
    if HAS_DP:
        for eps in MIA_EPS_LIST:
            dp_lr = DPLogisticRegression(
                epsilon=eps, data_norm=data_norm,
                max_iter=5000, tol=1e-6, random_state=42
            )
            dp_lr.fit(Xtr_sel, y_train)

            dp_proba_tr = dp_lr.predict_proba(Xtr_sel[:n])
            dp_proba_te = dp_lr.predict_proba(Xte_sel[:n])

            thr_auc_dp = mia_threshold_auc(
                dp_proba_tr,
                dp_proba_te,
                y_train_slice,
                y_test_slice,
            )
            print(f"Threshold-only MIA AUC (DP, ε={eps}) = {thr_auc_dp:.4f}")

            auc_dp = run_mia_auc(
                dp_proba_tr,
                dp_proba_te,
                y_train_slice,
                y_test_slice,
                f"MIA (DP, ε={eps})",
            )
            dp_mia_aucs.append(auc_dp)

        mia_eps_labels += [f"ε={e}" for e in MIA_EPS_LIST]
        mia_auc_values += [float(v) for v in dp_mia_aucs]
    else:
        print("DP-LR not available; reported only No-DP MIA.")

    # MIA AUC bar plot
    print("\n[MIA AUC (values used in the plot)]")
    for lab, val in zip(mia_eps_labels, mia_auc_values):
        print(f"{lab:>8}: {val:.4f}")

    plt.figure(figsize=(6, 6))
    x = np.arange(len(mia_eps_labels))
    bars = plt.bar(x, mia_auc_values, width=0.55)

    for bar, val in zip(bars, mia_auc_values):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            min(val + 0.01, 1.02),
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    plt.xticks(x, mia_eps_labels)
    plt.ylim(0, 1.05)
    plt.ylabel("MIA AUC")
    plt.title("MIA AUC — No-DP vs DP")
    plt.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.show()

    print("Done.")


if __name__ == "__main__":
    main()
