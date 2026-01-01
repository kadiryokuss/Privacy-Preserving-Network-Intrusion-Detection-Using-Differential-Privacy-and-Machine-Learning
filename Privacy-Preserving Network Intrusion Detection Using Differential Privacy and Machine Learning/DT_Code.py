#DT

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix
from sklearn.neural_network import MLPClassifier


# 0) PARAMETERS

TRAIN_PATH = "UNSW_NB15_training-set.csv"
TEST_PATH = "UNSW_NB15_testing-set.csv"

TOTAL_TRAIN = 7000
TOTAL_TEST = 3000

SFS_K_RANGE = list(range(1, 7))  # 1..6
SFS_CV = 3

# Decision tree settings
DT_MAX_DEPTH = 3
DT_MIN_SAMPLES_SPLIT = 13

# DP settings (PrivaTree-like)
DP_EPSILONS = [0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 1.5]
DP_REPEATS = 15
EPS_COMPARE_CM = 0.01  # used for confusion matrix

# epsilons used for MIA
MIA_EPS_LIST = [0.001, 0.01, 0.1, 1.0]

# Randomness
SEED_TRAIN_SAMPLE = 42
SEED_TEST_SAMPLE = 123
SEED_GLOBAL = 2025


# 1) PrivaTree-like DP Decision Tree implementation


class PrivaTreeClassifier:
    """
    Differentially private decision tree inspired by PrivaTree (Vos et al., 2023).
    
    This implementation uses one noisy histogram per feature at each node, then computes
    all candidate thresholds via post-processing from that single noisy histogram (instead
    of adding fresh noise for every threshold). Leaf labels are sampled with an
    exponential-mechanism-style softmax.
    
    Notes:
    - The paper proposes specific mechanisms (e.g., geometric for splits and MPF for leaves).
      Here we use a practical discrete-Laplace (two-sided geometric) mechanism for counts,
      and softmax sampling for leaf labels.
    - Quantile binning is implemented as a practical approximation based on noisy histograms
      (not the paper's full joint exponential mechanism).
    """

    class Node:
        __slots__ = ("is_leaf", "prediction", "proba",
                     "feature", "threshold_bin", "left", "right")

        def __init__(self, is_leaf=True, prediction=0, proba=None,
                     feature=None, threshold_bin=None, left=None, right=None):
            self.is_leaf = bool(is_leaf)
            self.prediction = int(prediction)
            self.proba = proba if proba is not None else np.array([0.5, 0.5], dtype=float)
            self.feature = feature
            self.threshold_bin = threshold_bin
            self.left = left
            self.right = right
    def __init__(self, epsilon=0.1, max_depth=4,
                 min_samples_split=20, Emax=0.01, n_bins=10,
                 random_state=None, feature_ranges=None, clip_values=True):
        """
        Initialize a PrivaTree-inspired DP decision tree.
        
        Key privacy/accounting choices:
        - The quantile-binning budget and the node-split budget are divided across features
          (sequential composition, since each record contributes to all feature histograms).
        - The min_samples_split check is applied on noisy counts (derived from the DP mechanism).
        - Leaf probabilities are returned as one-hot vectors for the sampled label to avoid
          extra information leakage.
        
        Important:
        - feature_ranges (lo, hi) are assumed public. If they are derived from private data,
          that derivation is not differentially private unless you add a DP mechanism there.
        """
        self.epsilon = float(epsilon)
        self.max_depth = int(max_depth)
        self.min_samples_split = int(min_samples_split)
        self.Emax = float(Emax)
        self.n_bins = int(n_bins)
        self.random_state = random_state
        self.feature_ranges = feature_ranges  # list/array of (lo,hi) or None
        self.clip_values = bool(clip_values)

        self.root_ = None
        self._rng = np.random.RandomState(random_state)

        # Bin edges per feature (length = n_bins-1)
        self.bins_ = None
        # (min, max) range per feature (assumed public)
        self.ranges_ = None


    # ---------------- DP helper functions -----------------

    def _lap(self, scale, size=None):
        return self._rng.laplace(loc=0.0, scale=scale, size=size)

    def _two_sided_geometric(self, eps, size=None):
        """
        Two-sided geometric (discrete Laplace) noise.
        
        Distribution: P(Z = k) ∝ exp(-eps * |k|).
        Sample by drawing a geometric random variable for the magnitude and a random sign.
        """
        eps = float(eps)
        if eps <= 0:
            raise ValueError("epsilon must be > 0")
        p = 1.0 - np.exp(-eps)
        # numpy.geometric returns 1,2,...; subtract 1 -> 0,1,2,...
        g = self._rng.geometric(p, size=size) - 1
        s = self._rng.choice([-1, 1], size=size)
        return s * g

    @staticmethod
    def _gini_from_counts(counts):
        counts = np.maximum(counts, 0.0)
        tot = counts.sum()
        if tot <= 0:
            return 1.0
        p = counts / tot
        return 1.0 - np.sum(p * p)

    def _compute_eps_leaf(self, n_samples, n_classes):
        """
        Approximate eps_leaf based on the paper's Corollary 1 / Eq.(7).
        
        This follows the same approximation used in the earlier dt.py version.
        """
        depth = self.max_depth
        ps = np.linspace(1e-3, 1 - 1e-3, 400)
        term = ps**2 * np.log(1.0 / ps) * (
            (1.0 - (1.0 - ps)**n_classes) / (n_classes * ps)
        )
        c = term.max()
        eps_leaf_prime = 2.0 * depth * c / (n_samples * max(self.Emax, 1e-12))
        eps_leaf = min(self.epsilon / 2.0, eps_leaf_prime)
        return float(eps_leaf)

    # ---------------- DP quantile binning -----------------
    def _fit_bins(self, X, eps_quantiles):
        """
        Approximate DP quantile binning.
        
        The paper suggests a joint exponential mechanism; here we use a practical approach:
        for each feature, build a histogram over a fixed (lo, hi) range, add two-sided
        geometric noise to bin counts, and read quantile cut points from the noisy CDF.
        
        Assumptions:
        - (lo, hi) is treated as public. Prefer passing feature_ranges from domain knowledge.
        - eps_quantiles is split evenly across features (sequential composition).
        """
        X = np.asarray(X, dtype=float)
        n, m = X.shape
        bins = []
        ranges = []

        # n_bins bins => n_bins-1 internal cut points
        qs = np.linspace(0.0, 1.0, self.n_bins + 1)[1:-1]

        eps_q_feat = float(eps_quantiles) / max(m, 1)
        # Use a finer histogram to read quantile cut points
        hist_bins = max(self.n_bins * 10, 50)

        for j in range(m):
            col = X[:, j]

            # (lo, hi): preferably provided by the user (public domain)
            if self.feature_ranges is not None:
                lo, hi = self.feature_ranges[j]
                lo, hi = float(lo), float(hi)
            else:
                lo = float(np.nanmin(col))
                hi = float(np.nanmax(col))

            if not np.isfinite(lo) or not np.isfinite(hi):
                lo, hi = -1.0, 1.0
            if hi <= lo:
                hi = lo + 1.0

            ranges.append((lo, hi))

            if self.clip_values:
                col = np.clip(col, lo, hi)

            counts, _ = np.histogram(col, bins=hist_bins, range=(lo, hi))
            counts = counts.astype(int)

            if eps_q_feat > 0:
                noise = self._two_sided_geometric(eps_q_feat, size=counts.shape)
                counts_noisy = counts + noise
            else:
                counts_noisy = counts

            counts_noisy = np.maximum(counts_noisy, 0)
            cdf = np.cumsum(counts_noisy).astype(float)

            total = float(cdf[-1]) if cdf[-1] > 0 else float(np.sum(counts))
            if total <= 0:
                total = 1.0

            edges_hist = np.linspace(lo, hi, hist_bins + 1)

            q_edges = []
            for q in qs:
                target = q * total
                bidx = int(np.searchsorted(cdf, target, side="left"))
                bidx = min(max(bidx, 0), hist_bins - 1)
                q_edges.append(edges_hist[bidx + 1])  # right edge of the bin

            q_edges = np.asarray(q_edges, dtype=float)
            q_edges = np.clip(q_edges, lo, hi)
            q_edges = np.maximum.accumulate(q_edges)

            # Add a tiny jitter to enforce strict monotonicity
            for k in range(1, len(q_edges)):
                if q_edges[k] <= q_edges[k - 1]:
                    q_edges[k] = min(hi, q_edges[k - 1] + 1e-9)

            bins.append(q_edges)

        self.bins_ = bins
        self.ranges_ = ranges
    def _bin_data(self, X):
        X = np.asarray(X, dtype=float)
        Xb = np.zeros_like(X, dtype=int)
        for j, edges in enumerate(self.bins_):
            col = X[:, j]
            if self.clip_values and self.ranges_ is not None:
                lo, hi = self.ranges_[j]
                col = np.clip(col, lo, hi)
            Xb[:, j] = np.searchsorted(edges, col, side="right")  # 0..n_bins-1
        return Xb



    # ---------------- Leaf labeling -----------------
    def _dp_leaf(self, y, eps_leaf):
        """
        Leaf labeling via exponential-mechanism-style sampling over class counts.
        
        Security note:
        - Publishing calibrated class probabilities can leak additional information.
          This function returns a one-hot probability vector for the sampled label only.
        """
        y = np.asarray(y, dtype=int)
        n0 = int(np.sum(y == 0))
        n1 = int(np.sum(y == 1))

        # Stabil softmax
        u0 = (eps_leaf * n0) / 2.0
        u1 = (eps_leaf * n1) / 2.0
        mx = max(u0, u1)
        w0 = np.exp(u0 - mx)
        w1 = np.exp(u1 - mx)
        s = w0 + w1
        p1 = float(w1 / s) if s > 0 else 0.5

        pred = int(self._rng.rand() < p1)
        proba = np.array([1.0, 0.0], dtype=float) if pred == 0 else np.array([0.0, 1.0], dtype=float)
        return pred, proba



    # ---------------- Split selection using private histograms -----------------

    def _private_histograms(self, Xb, y, indices, eps_node):
        """
        Build per-feature histograms H[bin, class] for the current node and add noise once.
        
        Noise is applied independently to each (feature, bin, class) count (parallel composition
        within a feature histogram, then sequential composition across features).
        """
        y_node = y[indices]
        X_node = Xb[indices, :]
        n_features = Xb.shape[1]
        n_bins = self.n_bins  # 0..n_bins-1

        # True counts (used for debugging/analysis; not used for DP decisions)
        h_true = np.zeros((n_features, n_bins, 2), dtype=int)
        # Noisy counts
        h_noisy = np.zeros_like(h_true, dtype=float)

        for j in range(n_features):
            col = X_node[:, j]
            # Fast counting
            for b in range(n_bins):
                mask_b = (col == b)
                if not np.any(mask_b):
                    continue
                yb = y_node[mask_b]
                h_true[j, b, 0] = int(np.sum(yb == 0))
                h_true[j, b, 1] = int(np.sum(yb == 1))

        # PrivaTree node split: Geometric mechanism
        # Count query sensitivity = 1
        # Note: since each record contributes to every feature histogram, split eps_node across features.
        eps_node_feat = float(eps_node) / max(n_features, 1)
        noise = self._two_sided_geometric(eps_node_feat, size=h_true.shape)
        h_noisy = h_true.astype(int) + noise
        h_noisy = np.maximum(h_noisy, 0)

        return h_true, h_noisy.astype(float)

    def _best_split(self, Xb, y, indices, eps_node):
        """
        Select the best split using post-processing from noisy histograms (PrivaTree-style).
        """
        n_features = Xb.shape[1]
        n_bins = self.n_bins

        h_true, h_noisy = self._private_histograms(Xb, y, indices, eps_node)

        best_imp = np.inf
        best_feat = None
        best_t = None
        for j in range(n_features):
            # (bins,2)
            # Split selection uses only the noisy histogram (post-processing).
            Hn = h_noisy[j]

            # Noisy bin totals (apply min_samples_split using DP outputs)
            bin_tot = np.maximum(Hn.sum(axis=1), 0.0)  # (bins,)
            cum_tot = np.cumsum(bin_tot)
            total_tot = float(cum_tot[-1]) if len(cum_tot) > 0 else 0.0
            if total_tot <= 0.0:
                continue

            # Noisy cumulative counts by class
            cum0 = np.cumsum(Hn[:, 0]).astype(float)
            cum1 = np.cumsum(Hn[:, 1]).astype(float)
            tot0 = float(cum0[-1])
            tot1 = float(cum1[-1])

            # thresholds between bins: t = 0..n_bins-2 (split left<=t, right>t)
            for t in range(n_bins - 1):
                n_left = float(cum_tot[t])
                n_right = float(total_tot - n_left)
                if n_left < self.min_samples_split or n_right < self.min_samples_split:
                    continue

                l_counts = np.array([cum0[t], cum1[t]], dtype=float)
                r_counts = np.array([tot0 - cum0[t], tot1 - cum1[t]], dtype=float)

                g_left = self._gini_from_counts(l_counts)
                g_right = self._gini_from_counts(r_counts)

                tot = max(l_counts.sum() + r_counts.sum(), 1e-12)
                w_left = max(l_counts.sum(), 0.0) / tot
                w_right = max(r_counts.sum(), 0.0) / tot
                imp = w_left * g_left + w_right * g_right

                if imp < best_imp:
                    best_imp = imp
                    best_feat = j
                    best_t = t

        return best_feat, best_t

    def _build_tree(self, Xb, y, indices, depth, eps_node, eps_leaf):
        y_node = y[indices]

        # From a DP perspective: avoid controlling structure using true counts/purity
        # Instead, stop at a fixed depth and choose splits from the noisy histogram.
        if depth >= self.max_depth or len(indices) == 0:
            pred, proba = self._dp_leaf(y_node, eps_leaf)
            return PrivaTreeClassifier.Node(True, pred, proba)

        feat, tbin = self._best_split(Xb, y, indices, eps_node)
        if feat is None:
            pred, proba = self._dp_leaf(y_node, eps_leaf)
            return PrivaTreeClassifier.Node(True, pred, proba)

        col = Xb[indices, feat]
        left_idx = indices[col <= tbin]
        right_idx = indices[col > tbin]

        if len(left_idx) == 0 or len(right_idx) == 0:
            pred, proba = self._dp_leaf(y_node, eps_leaf)
            return PrivaTreeClassifier.Node(True, pred, proba)

        left_child = self._build_tree(Xb, y, left_idx, depth + 1, eps_node, eps_leaf)
        right_child = self._build_tree(Xb, y, right_idx, depth + 1, eps_node, eps_leaf)

        return PrivaTreeClassifier.Node(
            is_leaf=False,
            prediction=0,
            proba=None,
            feature=feat,
            threshold_bin=tbin,
            left=left_child,
            right=right_child,
        )

    # ---------------- Public API -----------------

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)

        n_samples, n_features = X.shape
        classes = np.unique(y)
        if len(classes) != 2 or not np.array_equal(classes, [0, 1]):
            raise ValueError("This implementation expects binary classification labels (0/1).")

        # 1) eps_leaf (Eq. 8)
        eps_leaf = self._compute_eps_leaf(n_samples, n_classes=2)

        # 2) Remaining budget (Eq. 9) — for numeric histograms
        #   eps_quantiles = eps_node_num = (eps - eps_leaf) / (1 + d)
        d = max(self.max_depth, 1)
        rem = max(self.epsilon - eps_leaf, 1e-12)
        eps_quantiles = rem / (1.0 + d)
        eps_node = rem / (1.0 + d)

        # 3) DP quantile binning (approximation)
        self._fit_bins(X, eps_quantiles)

        # 4) bin'le
        Xb = self._bin_data(X)

        # 5) Build the tree
        indices = np.arange(n_samples)
        self.root_ = self._build_tree(Xb, y, indices, depth=0, eps_node=eps_node, eps_leaf=eps_leaf)
        return self

    def _predict_proba_one(self, x):
        node = self.root_
        while not node.is_leaf:
            feat = node.feature
            tbin = node.threshold_bin
            edges = self.bins_[feat]
            val = x[feat]
            if self.clip_values and self.ranges_ is not None:
                lo, hi = self.ranges_[feat]
                val = np.clip(val, lo, hi)
            bin_idx = int(np.searchsorted(edges, val, side="right"))
            node = node.left if bin_idx <= tbin else node.right
        return node.proba

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        return np.array([self._predict_proba_one(x) for x in X], dtype=float)

    def predict(self, X):
        probs = self.predict_proba(X)
        return probs.argmax(axis=1).astype(int)



# 2) MIA helper functions (same as LR script)


def classwise_z(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=int)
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
    p = np.clip(np.asarray(probs), 1e-12, 1.0)
    y = np.asarray(y_true).astype(int)

    max_prob = p.max(axis=1)
    entropy = (-p * np.log(p)).sum(axis=1)

    sorted_p = -np.sort(-p, axis=1)
    margin = sorted_p[:, 0] - sorted_p[:, 1]

    nll = -np.log(p[np.arange(len(y)), y])
    nll_z = classwise_z(nll, y)

    pred = p.argmax(axis=1)
    correct = (pred == y).astype(float)

    ratio = p[np.arange(len(y)), y] / np.clip(1.0 - p[np.arange(len(y)), y], 1e-12, None)
    ratio_z = classwise_z(ratio, y)

    feats = np.stack(
        [max_prob, entropy, margin, nll, nll_z, correct, ratio, ratio_z], axis=1
    )
    return feats


def run_mia_auc(probs_train, probs_test, y_train_true, y_test_true, title=""):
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

    clf = MLPClassifier(
        hidden_layer_sizes=(32, 32),
        activation="relu",
        max_iter=500,
        random_state=42,
    )
    clf.fit(X_tr, y_tr)
    mia_scores = clf.predict_proba(X_te)[:, 1]
    auc = roc_auc_score(y_te, mia_scores)
    print(f"[MIA] {title:20s} AUC = {auc:.4f}")
    return auc



# 3) Confusion matrix plotting


def plot_cm_comparison(y_true, y_pred_plain, y_pred_dp, eps_label="0.1"):
    cm_plain = confusion_matrix(y_true, y_pred_plain)
    cm_dp = confusion_matrix(y_true, y_pred_dp)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    im0 = axes[0].imshow(cm_plain, cmap="Blues")
    axes[0].set_title("Decision Tree (No DP)")
    axes[0].set_xlabel("Predicted label")
    axes[0].set_ylabel("True label")
    axes[0].set_xticks([0, 1])
    axes[0].set_yticks([0, 1])
    for (i, j), v in np.ndenumerate(cm_plain):
        axes[0].text(j, i, str(v), ha="center", va="center")

    im1 = axes[1].imshow(cm_dp, cmap="Blues")
    axes[1].set_title(f"PrivaTree (ε={eps_label})")
    axes[1].set_xlabel("Predicted label")
    axes[1].set_ylabel("True label")
    axes[1].set_xticks([0, 1])
    axes[1].set_yticks([0, 1])
    for (i, j), v in np.ndenumerate(cm_dp):
        axes[1].text(j, i, str(v), ha="center", va="center")


    plt.tight_layout()
    plt.savefig("confusion_matrix_dt_dp.png", dpi=300)
    plt.show()



# 4) Main flow


def main():
    # 4.1) Load data and create subsets
    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)

    if "label" in train_df.columns and "Label" not in train_df.columns:
        train_df = train_df.rename(columns={"label": "Label"})
    if "label" in test_df.columns and "Label" not in test_df.columns:
        test_df = test_df.rename(columns={"label": "Label"})

    n_tr_per = TOTAL_TRAIN // 2
    n_te_per = TOTAL_TEST // 2

    if train_df["Label"].value_counts().min() < n_tr_per:
        raise ValueError(f"Not enough samples per class in training. Need at least {n_tr_per} per class; reduce TOTAL_TRAIN.")

    train_sub = pd.concat(
        [
            train_df[train_df["Label"] == 0].sample(n=n_tr_per, random_state=SEED_TRAIN_SAMPLE),
            train_df[train_df["Label"] == 1].sample(n=n_tr_per, random_state=SEED_TRAIN_SAMPLE),
        ]
    ).sample(frac=1, random_state=SEED_TRAIN_SAMPLE).reset_index(drop=True)

    if test_df["Label"].value_counts().min() >= n_te_per:
        test_sub = pd.concat(
            [
                test_df[test_df["Label"] == 0].sample(n=n_te_per, random_state=SEED_TEST_SAMPLE),
                test_df[test_df["Label"] == 1].sample(n=n_te_per, random_state=SEED_TEST_SAMPLE),
            ]
        ).sample(frac=1, random_state=SEED_TEST_SAMPLE).reset_index(drop=True)
    else:
        test_sub = test_df.sample(frac=1, random_state=SEED_TEST_SAMPLE).reset_index(drop=True)
        print("Warning: Not enough samples per class in the test set; using the full test set:", test_sub.shape)

    print("Training subset:", train_sub.shape, "| Test subset:", test_sub.shape)

    DROP_COLS = [c for c in ["Label", "attack_cat", "id"] if c in train_sub.columns]
    X_train_raw = train_sub.drop(columns=DROP_COLS)
    y_train = train_sub["Label"].astype(int)
    X_test_raw = test_sub.drop(columns=DROP_COLS)
    y_test = test_sub["Label"].astype(int)

    cat_cols = X_train_raw.select_dtypes(include=["object", "category"]).columns.tolist()
    num_cols = [c for c in X_train_raw.columns if c not in cat_cols]
    print("Categorical columns:", cat_cols)
    print("Number of numeric columns:", len(num_cols))

    try:
        ohe = OneHotEncoder(
            handle_unknown="ignore", min_frequency=0.01, sparse_output=True
        )
    except TypeError:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse=True)

    ct = ColumnTransformer(
        transformers=[
            ("cat", ohe, cat_cols),
            ("num", StandardScaler(), num_cols),
        ]
    )

    X_train = ct.fit_transform(X_train_raw)
    X_test = ct.transform(X_test_raw)

    if not hasattr(X_train, "toarray"):
        X_train = np.asarray(X_train, dtype=float)
        X_test = np.asarray(X_test, dtype=float)
    else:
        X_train = X_train.toarray()
        X_test = X_test.toarray()

    print("Encoded shapes → X_train:", X_train.shape, "| X_test:", X_test.shape)

    # 4.2) SFS (1..6 features) — based on DecisionTreeClassifier
    base_est = DecisionTreeClassifier(
        max_depth=DT_MAX_DEPTH,
        min_samples_split=DT_MIN_SAMPLES_SPLIT,
        random_state=SEED_GLOBAL,
    )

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
            base_est, X_train[:, mask], y_train,
            cv=SFS_CV, scoring="accuracy", n_jobs=-1
        ).mean()
        cv_scores.append(score)
        import json
        with open("sfs_scores_dt.json", "w") as f:
            json.dump(cv_scores, f)

        sfs_last = sfs
        print(f"[SFS] k={k}: CV acc={score:.4f}")

    plt.figure(figsize=(8, 5))
    plt.plot(SFS_K_RANGE, cv_scores, marker="o")
    plt.title("Sequential Feature Selection (Decision Tree, balanced subset)")
    plt.xlabel("Number of Features Selected")
    plt.ylabel("Cross-validated Accuracy")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig("sfs_performance_dt.png", dpi=300)
    plt.show()

    final_mask = sfs_last.get_support()
    Xtr_sel = X_train[:, final_mask]
    Xte_sel = X_test[:, final_mask]
    k_final = Xtr_sel.shape[1]
    all_feature_names = np.array(ct.get_feature_names_out())
    selected_features = all_feature_names[final_mask]

    print("Number of selected features:", k_final)
    print("\nSelected features:")
    for f in selected_features:
        print(" -", f)

    # 4.3) No-DP Decision Tree (baseline)
    plain_dt = DecisionTreeClassifier(
        max_depth=DT_MAX_DEPTH,
        min_samples_split=DT_MIN_SAMPLES_SPLIT,
        random_state=SEED_GLOBAL,
    )
    plain_dt = DecisionTreeClassifier(
        max_depth=DT_MAX_DEPTH,
        min_samples_split=DT_MIN_SAMPLES_SPLIT,
        random_state=SEED_GLOBAL,
    )
    plain_dt.fit(Xtr_sel, y_train)

    # === No-DP Decision Tree Visualization ===
    from sklearn.tree import plot_tree
    plt.figure(figsize=(25, 12))
    plot_tree(
        plain_dt,
        feature_names=selected_features,
        class_names=["Normal", "Attack"],
        filled=True,
        rounded=True,
        fontsize=9
    )
    plt.tight_layout()
    plt.savefig("decision_tree_structure.png", dpi=300)
    plt.show()
# ----------------------------------------------------------------

    pred_tr = plain_dt.predict(Xtr_sel)
    pred_te = plain_dt.predict(Xte_sel)
    proba_tr = plain_dt.predict_proba(Xtr_sel)
    proba_te = plain_dt.predict_proba(Xte_sel)

        # 4.4) Epsilon–accuracy curve for PrivaTree (style aligned with LR / GNB)
    eps_acc = []
    for eps in DP_EPSILONS:
        acc_list = []
        for rep in range(DP_REPEATS):
            dp_dt = PrivaTreeClassifier(
                epsilon=eps,
                max_depth=DT_MAX_DEPTH,
                min_samples_split=DT_MIN_SAMPLES_SPLIT,
                Emax=0.01,
                n_bins=16,
                random_state=SEED_GLOBAL + rep,
            )
            dp_dt.fit(Xtr_sel, y_train)
            y_pred = dp_dt.predict(Xte_sel)
            acc_list.append(accuracy_score(y_test, y_pred))
        mean_acc = float(np.mean(acc_list))
        eps_acc.append(mean_acc)
        print(f"[PrivaTree] eps={eps:.4g} → mean test acc={mean_acc:.4f}")

    baseline_acc = accuracy_score(y_test, pred_te)

    plt.figure(figsize=(8, 6))

    # Without DP (dashed, marker=o)
    plt.plot(
        DP_EPSILONS,
        [baseline_acc] * len(DP_EPSILONS),
        linestyle="--",
        marker="o",
        label="Without DP",
    )

    # With DP (marker=o)
    plt.plot(
        DP_EPSILONS,
        eps_acc,
        marker="o",
        label=f"With DP (PrivaTree, {DP_REPEATS}-run mean)",
    )

    plt.xscale("log")
    plt.xlabel("Epsilon (log scale)")
    plt.ylabel("Accuracy")
    plt.title("SFS + DP-Decision Tree — Epsilon vs Accuracy")
    plt.grid(True, which="both", ls=":")
    plt.legend()
    plt.tight_layout()
    plt.savefig("epsilon_vs_accuracy_dt.png", dpi=300)
    plt.show()


    # 4.5) Confusion matrix (No-DP vs PrivaTree, ε=0.1)
    dp_cmp = PrivaTreeClassifier(
        epsilon=EPS_COMPARE_CM,
        max_depth=DT_MAX_DEPTH,
        min_samples_split=DT_MIN_SAMPLES_SPLIT,
        Emax=0.01,
        n_bins=16,
        random_state=SEED_GLOBAL + 999,
    )
    dp_cmp.fit(Xtr_sel, y_train)
    y_pred_dp_cmp = dp_cmp.predict(Xte_sel)

    plot_cm_comparison(y_test, pred_te, y_pred_dp_cmp, eps_label=str(EPS_COMPARE_CM))

    # 4.6) MIA AUC — for No-DP and PrivaTree
    n = min(len(y_train), len(y_test), 5000)
    y_train_slice = y_train.iloc[:n] if hasattr(y_train, "iloc") else y_train[:n]
    y_test_slice = y_test.iloc[:n] if hasattr(y_test, "iloc") else y_test[:n]
    Xtr_sel_slice = Xtr_sel[:n]
    Xte_sel_slice = Xte_sel[:n]

    probs_tr_plain = plain_dt.predict_proba(Xtr_sel_slice)
    probs_te_plain = plain_dt.predict_proba(Xte_sel_slice)
    mia_auc_plain = run_mia_auc(
        probs_tr_plain, probs_te_plain, y_train_slice, y_test_slice, title="DT No-DP"
    )

    mia_eps_labels = ["No-DP"]
    mia_auc_values = [mia_auc_plain]

    for eps in MIA_EPS_LIST:
        dp_dt_mia = PrivaTreeClassifier(
            epsilon=eps,
            max_depth=DT_MAX_DEPTH,
            min_samples_split=DT_MIN_SAMPLES_SPLIT,
            Emax=0.01,
            n_bins=16,
            random_state=SEED_GLOBAL + int(eps * 1000),
        )
        dp_dt_mia.fit(Xtr_sel_slice, y_train_slice)
        probs_tr_dp = dp_dt_mia.predict_proba(Xtr_sel_slice)
        probs_te_dp = dp_dt_mia.predict_proba(Xte_sel_slice)
        auc_dp = run_mia_auc(
            probs_tr_dp,
            probs_te_dp,
            y_train_slice,
            y_test_slice,
            title=f"PrivaTree eps={eps}",
        )
        mia_eps_labels.append(f"DP ε={eps}")
        mia_auc_values.append(auc_dp)

    print("\n[MIA AUC (values used for the plot)]")
    for lab, val in zip(mia_eps_labels, mia_auc_values):
        print(f"{lab:>10}: {val:.4f}")

    plt.figure(figsize=(6, 6))
    x = np.arange(len(mia_eps_labels))
    bars = plt.bar(x, mia_auc_values, width=0.55)
    for bar, val in zip(bars, mia_auc_values):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.01,
            f"{val:.3f}",
            ha="center",
            va="bottom",
        )
    plt.xticks(x, mia_eps_labels, rotation=20)
    plt.ylabel("MIA AUC")
    plt.ylim(0.0, 1.0)
    plt.title("MIA AUC — Decision Tree vs PrivaTree")
    plt.tight_layout()
    plt.savefig("mia_auc_dt.png", dpi=300)
    plt.show()


if __name__ == "__main__":
    main()
