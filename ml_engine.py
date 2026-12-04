import os
from math import erf, exp, gamma, log, log1p, log2, pi, sqrt
from time import perf_counter

COLUMN_NAMES = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "target"
]

NUMERIC_FEATURES = ["age", "trestbps", "chol", "thalach", "oldpeak"]

CATEGORY_MAPS = {
    "sex": {0.0: 0, 1.0: 1},
    "cp": {1.0: 0, 2.0: 1, 3.0: 2, 4.0: 3},
    "fbs": {0.0: 0, 1.0: 1},
    "restecg": {0.0: 0, 1.0: 1, 2.0: 2},
    "exang": {0.0: 0, 1.0: 1},
    "slope": {1.0: 0, 2.0: 1, 3.0: 2},
    "thal": {3.0: 0, 6.0: 1, 7.0: 2}
}

CLINICAL_LABELS = {
    "sex": {0.0: "Female", 1.0: "Male"},
    "cp": {1.0: "Typical angina", 2.0: "Atypical angina", 3.0: "Non-anginal pain", 4.0: "Asymptomatic"},
    "fbs": {0.0: "At most 120", 1.0: "Above 120"},
    "restecg": {0.0: "Normal", 1.0: "ST-T abnormality", 2.0: "LV hypertrophy"},
    "exang": {0.0: "No exercise angina", 1.0: "Exercise angina"},
    "slope": {1.0: "Upsloping", 2.0: "Flat", 3.0: "Downsloping"},
    "ca": {0.0: "0 vessels", 1.0: "1 vessel", 2.0: "2 vessels", 3.0: "3 vessels"},
    "thal": {3.0: "Normal", 6.0: "Fixed defect", 7.0: "Reversible defect"}
}

MULTI_CAT_COLUMNS = ["cp", "restecg", "slope", "thal"]
SCALE_FEATURES = ["age", "trestbps", "chol", "thalach", "oldpeak", "risk_factor"]
SKEWED_FEATURES = ["trestbps", "chol", "oldpeak", "risk_factor"]

DATE_CATALOG = [
    {
        "date": "24 Aug 2026",
        "phase": "Phase 1 · Data Ingestion & Profiling",
        "tasks": [
            "Manual CSV Parser, Pagination & Sorting",
            "Manual Summary Statistics Engine",
            "Missing Value Detection & Imputation Report"
        ]
    },
    {
        "date": "25 Aug 2026",
        "phase": "Phase 2 · Deduplication & Univariate EDA",
        "tasks": [
            "Custom Row-by-Row Duplicate Removal",
            "Raw Matplotlib Numerical Distributions",
            "Manual Categorical Encoding & Unseen Handling"
        ]
    },
    {
        "date": "26 Aug 2026",
        "phase": "Phase 3 · Feature Engineering & Scaling",
        "tasks": [
            "Domain 'risk_factor' Feature Engineering",
            "Dynamic One-Hot Encoding (Unseen Adaptive)",
            "Manual Scaling Comparison (Z-Score / Min-Max / Robust)"
        ]
    },
    {
        "date": "27 Aug 2026",
        "phase": "Phase 4 · Outlier Geometry & Storage",
        "tasks": [
            "Manual Quartile & IQR Fence Boxplots",
            "Custom Binned Histograms & Relative Density",
            "Optimized CSV Export (Zero DataFrame Overhead)"
        ]
    },
    {
        "date": "22 Oct 2026",
        "phase": "Phase 5 · Bivariate & Structural Visualization",
        "tasks": [
            "Correlated Pair Plots with OLS Trendlines",
            "Manual Grid Heatmap of Missing Values",
            "Dynamic Categorical Bar Plots (Raw Patches)"
        ]
    },
    {
        "date": "26 Oct 2026",
        "phase": "Phase 6 · Density & Multivariate Relationships",
        "tasks": [
            "Manual Gaussian KDE Violin Plots",
            "Multi-Attribute Dynamic Scatter Plots",
            "Manual Correlation Matrix Heatmap"
        ]
    },
    {
        "date": "27 Oct 2026",
        "phase": "Phase 7 · Statistical Hypothesis & Anomalies",
        "tasks": [
            "Dual-Rule Outlier Detection (IQR vs Z-Score)",
            "Raw Patch Stacked Bar Chart (Sex vs Target)",
            "Manual Chi-Square Independence Test"
        ]
    },
    {
        "date": "02 Nov 2026",
        "phase": "Phase 8 · Feature Selection & Collinearity",
        "tasks": [
            "Scratch Decision Tree Feature Importance",
            "Manual VIF Multicollinearity Solver",
            "Outlier Handling Comparison (Winsorize vs Log1p)"
        ]
    },
    {
        "date": "03 Nov 2026",
        "phase": "Phase 9 · Dataset Finalization & Baseline ML",
        "tasks": [
            "Final Cleaned Dataset Export & Compression",
            "Manual Stratified 80/20 Train-Test Split",
            "Scratch Logistic Regression (Gradient Descent)"
        ]
    },
    {
        "date": "26 Nov 2026",
        "phase": "Phase 10 · Tree Modeling & Hyperparameter Tuning",
        "tasks": [
            "Scratch Decision Tree & Decision Path Tracer",
            "Manual 5-Fold GridSearch CV Hyperparameter Tuning",
            "Manual Confusion Matrices & Error Breakdown"
        ]
    },
    {
        "date": "30 Nov 2026",
        "phase": "Phase 11 · Ensemble Learning & Validation",
        "tasks": [
            "Scratch Random Forest (Bootstrap + Subspaces)",
            "Scratch XGBoost (2nd-Order Gradient Boosting)",
            "Manual 5-Fold Stratified Cross-Validation"
        ]
    },
    {
        "date": "01 Dec 2026",
        "phase": "Phase 12 · Hyperparameter Optimization, ROC Analysis & Margin Classifiers",
        "tasks": [
            "Manual XGBoost Random Search",
            "Multi-Model ROC and Threshold Analysis",
            "Soft-Margin SVM Diagnostics"
        ]
    },
    {
        "date": "02 Dec 2026",
        "phase": "Phase 13 · Kernelized SVMs, KD-Tree k-NN & Elbow Optimization",
        "tasks": [
            "Kernel SVM Comparison & Support Vector Distribution",
            "KD-Tree k-NN Search & Tie-Breaking Inspector",
            "Interactive k-NN Elbow Curve Explorer"
        ]
    },
    {
        "date": "03 Dec 2026",
        "phase": "Phase 14 · Decision Boundaries, BatchNorm/Dropout MLP & Bayesian Architecture Search",
        "tasks": [
            "SVM vs. k-NN vs. Decision Tree Trade-Off & 2D Boundary Visualizer",
            "BatchNorm & Dropout MLP Training Diagnostics",
            "Bayesian Architecture Search Explorer"
        ]
    },
    {
        "date": "04 Dec 2026",
        "phase": "Phase 15 · DL vs. Classical Benchmarks, Epoch Loss Curves & OOF Stacking",
        "tasks": [
            "DL vs. Classical ML Overfitting Benchmark",
            "Interactive Epoch Train/Val Loss Curve Explorer",
            "Leakage-Free OOF Stacking Meta-Learner Diagnostics"
        ]
    }
]


def load_raw_dataset(filepath="data/processed.cleveland.data"):
    rows = []
    with open(filepath, "r", encoding="utf-8") as data_file:
        for line in data_file:
            if not line.strip():
                continue
            values = line.strip().split(",")
            row = {}
            for idx, col in enumerate(COLUMN_NAMES):
                val = values[idx].strip()
                if val == "?":
                    row[col] = None
                else:
                    num = float(val)
                    if col == "target":
                        row[col] = 1 if num > 0 else 0
                    else:
                        row[col] = num
            rows.append(row)
    return rows


def get_sorted_paginated_rows(rows, page=1, page_size=10, sort_by=None, reverse=False):
    rows_to_show = [r.copy() for r in rows]
    if sort_by is not None:
        with_val = [r for r in rows_to_show if r[sort_by] is not None]
        without_val = [r for r in rows_to_show if r[sort_by] is None]
        with_val = sorted(with_val, key=lambda r: r[sort_by], reverse=reverse)
        rows_to_show = with_val + without_val
    start = (page - 1) * page_size
    end = start + page_size
    return rows_to_show[start:end], len(rows_to_show)


def get_column_values(rows, column_name):
    return [
        r[column_name] for r in rows
        if r[column_name] is not None and r[column_name] != "?" and r[column_name] != ""
    ]


def calc_mean(values):
    return sum(values) / len(values) if values else 0.0


def calc_median(values):
    if not values:
        return 0.0
    ordered = sorted(values)
    mid = len(ordered) // 2
    return ordered[mid] if len(ordered) % 2 == 1 else (ordered[mid - 1] + ordered[mid]) / 2.0


def calc_mode(values):
    if not values:
        return None
    freq = {}
    for v in values:
        freq[v] = freq.get(v, 0) + 1
    best_v, best_c = None, 0
    for v, c in freq.items():
        if c > best_c:
            best_v, best_c = v, c
    return best_v


def calc_min(values):
    if not values:
        return 0.0
    m = values[0]
    for v in values:
        if v < m:
            m = v
    return m


def calc_max(values):
    if not values:
        return 0.0
    m = values[0]
    for v in values:
        if v > m:
            m = v
    return m


def calc_std(values):
    if len(values) < 2:
        return 0.0
    avg = calc_mean(values)
    var = sum((v - avg) ** 2 for v in values) / (len(values) - 1)
    return var ** 0.5


def calc_quartile(values, percentile):
    ordered = sorted(values)
    idx = int((len(ordered) - 1) * percentile / 100)
    return ordered[idx]


def copy_rows(rows):
    return [{col: r[col] for col in r} for r in rows]


def impute_column(rows_to_impute, column_name, method):
    vals = get_column_values(rows_to_impute, column_name)
    if method == "mean":
        rep = calc_mean(vals)
    elif method == "median":
        rep = calc_median(vals)
    else:
        rep = calc_mode(vals)
    for r in rows_to_impute:
        if r[column_name] is None or r[column_name] == "?" or r[column_name] == "":
            r[column_name] = rep
    return rep


def remove_duplicate_rows(data_rows):
    unique = []
    for curr in data_rows:
        dup = False
        for saved in unique:
            if len(curr) == len(saved) and all(curr.get(k) == saved.get(k) for k in curr):
                dup = True
                break
        if not dup:
            unique.append(curr.copy())
    return unique


def encode_categorical_columns(data_rows, category_maps=CATEGORY_MAPS):
    encoded = []
    unseen = {}
    for row in data_rows:
        enc_row = row.copy()
        for col, cmap in category_maps.items():
            val = row[col]
            if val in cmap:
                enc_row[col] = cmap[val]
            else:
                enc_row[col] = -1
                unseen.setdefault(col, [])
                if val not in unseen[col]:
                    unseen[col].append(val)
        encoded.append(enc_row)
    return encoded, unseen


def calc_percentile_rank(values, target_val):
    if not values:
        return 0.0
    at_or_below = sum(1 for v in values if v <= target_val)
    return at_or_below / len(values) * 100.0


def engineer_risk_factor(encoded_rows):
    chol_vals = get_column_values(encoded_rows, "chol")
    thalach_vals = get_column_values(encoded_rows, "thalach")
    ratios = [r["chol"] / r["thalach"] for r in encoded_rows]
    interactions = [(r["chol"] / 200.0) * (150.0 / r["thalach"]) for r in encoded_rows]
    max_ratio = calc_max(ratios)
    max_inter = calc_max(interactions)

    featured = []
    for r in encoded_rows:
        fr = r.copy()
        ratio = r["chol"] / r["thalach"]
        inter = (r["chol"] / 200.0) * (150.0 / r["thalach"])
        c_pct = calc_percentile_rank(chol_vals, r["chol"])
        t_pct = calc_percentile_rank(thalach_vals, r["thalach"])
        r_score = (ratio / max_ratio * 100.0) if max_ratio else 0.0
        i_score = (inter / max_inter * 100.0) if max_inter else 0.0
        w_pct = 0.4 * c_pct + 0.6 * (100.0 - t_pct)
        fr["risk_factor"] = 0.25 * r_score + 0.25 * i_score + 0.50 * w_pct
        featured.append(fr)

    stats_ref = {
        "chol_vals": chol_vals,
        "thalach_vals": thalach_vals,
        "max_ratio": max_ratio,
        "max_inter": max_inter
    }
    return featured, stats_ref


def fit_one_hot_categories(data_rows, cols=MULTI_CAT_COLUMNS):
    known = {}
    for col in cols:
        cats = sorted({r[col] for r in data_rows})
        known[col] = cats
    return known


def transform_one_hot(data_rows, known_categories):
    curr_cats = {k: list(v) for k, v in known_categories.items()}
    encoded_rows = []
    new_cols = []
    for row in data_rows:
        for col in curr_cats:
            cat = row[col]
            if cat not in curr_cats[col]:
                curr_cats[col].append(cat)
                nc = f"{col}_{cat}"
                new_cols.append(nc)
                for prev in encoded_rows:
                    prev[nc] = 0
        enc = row.copy()
        for col in curr_cats:
            del enc[col]
        for col, cats in curr_cats.items():
            for cat in cats:
                enc[f"{col}_{cat}"] = 1 if row[col] == cat else 0
        encoded_rows.append(enc)
    return encoded_rows, curr_cats, new_cols


def apply_manual_scaling(data_rows, method="robust", features=SCALE_FEATURES):
    scaled = [r.copy() for r in data_rows]
    scaler_params = {}
    for feat in features:
        vals = get_column_values(data_rows, feat)
        s_min, s_max = calc_min(vals), calc_max(vals)
        s_mean, s_std = calc_mean(vals), calc_std(vals)
        s_med = calc_median(vals)
        q1, q3 = calc_quartile(vals, 25), calc_quartile(vals, 75)
        iqr = q3 - q1
        scaler_params[feat] = {
            "min": s_min, "max": s_max, "mean": s_mean,
            "std": s_std, "median": s_med, "iqr": iqr
        }
        for sr in scaled:
            v = sr[feat]
            if method == "z_score":
                sr[feat] = (v - s_mean) / s_std if s_std else 0.0
            elif method == "min_max":
                sr[feat] = (v - s_min) / (s_max - s_min) if (s_max - s_min) else 0.0
            else:
                sr[feat] = (v - s_med) / iqr if iqr else 0.0
    return scaled, scaler_params


def calc_pearson_corr(x_vals, y_vals):
    if len(x_vals) != len(y_vals) or len(x_vals) < 2:
        return 0.0
    mx, my = calc_mean(x_vals), calc_mean(y_vals)
    num = sum((x - mx) * (y - my) for x, y in zip(x_vals, y_vals))
    den = (sum((x - mx) ** 2 for x in x_vals) * sum((y - my) ** 2 for y in y_vals)) ** 0.5
    return num / den if den else 0.0


def calc_ols_line(x_vals, y_vals):
    mx, my = calc_mean(x_vals), calc_mean(y_vals)
    num = sum((x - mx) * (y - my) for x, y in zip(x_vals, y_vals))
    den = sum((x - mx) ** 2 for x in x_vals)
    slope = num / den if den else 0.0
    return slope, my - slope * mx


def calc_gaussian_kde(values, grid_points):
    if not values:
        return [0.0 for _ in grid_points]
    sd = calc_std(values)
    bw = 1.06 * sd * (len(values) ** (-0.2))
    if bw == 0:
        bw = 1.0
    norm = 1.0 / (sqrt(2.0 * pi) * bw * len(values))
    return [
        norm * sum(exp(-0.5 * (((gp - obs) / bw) ** 2)) for obs in values)
        for gp in grid_points
    ]


def chi_square_density(value, df):
    if value <= 0:
        return 0.0
    shape = df / 2.0
    return (value ** (shape - 1.0)) * exp(-value / 2.0) / ((2.0 ** shape) * gamma(shape))


def manual_chi_square_p_value(chi_sq, df):
    upper = 100.0
    if chi_sq >= upper:
        return 0.0
    start = max(chi_sq, 1e-8)
    n_int = 4000
    h = (upper - start) / n_int
    total = chi_square_density(start, df) + chi_square_density(upper, df)
    for i in range(1, n_int):
        w = 2 if i % 2 == 0 else 4
        total += w * chi_square_density(start + i * h, df)
    return min(max(total * h / 3.0, 0.0), 1.0)


def manual_chi_square_test(data_rows, feature_col, target_col="target"):
    crit_vals = {1: 3.841, 2: 5.991, 3: 7.815, 4: 9.488}
    cats = sorted({r[feature_col] for r in data_rows})
    targs = sorted({r[target_col] for r in data_rows})
    obs = {c: {t: 0 for t in targs} for c in cats}
    r_tot = {c: 0 for c in cats}
    c_tot = {t: 0 for t in targs}
    for r in data_rows:
        c, t = r[feature_col], r[target_col]
        obs[c][t] += 1
        r_tot[c] += 1
        c_tot[t] += 1
    grand = sum(r_tot.values())
    chi_sq = 0.0
    details = []
    for c in cats:
        for t in targs:
            exp_v = r_tot[c] * c_tot[t] / grand
            contrib = ((obs[c][t] - exp_v) ** 2 / exp_v) if exp_v else 0.0
            chi_sq += contrib
            details.append({"Category": c, "Target": t, "Observed": obs[c][t], "Expected": round(exp_v, 2), "Contribution": round(contrib, 3)})
    df = (len(cats) - 1) * (len(targs) - 1)
    p_val = manual_chi_square_p_value(chi_sq, df)
    crit = crit_vals.get(df)
    sig = (chi_sq > crit) if crit is not None else (p_val < 0.05)
    return {
        "feature": feature_col,
        "chi_square": chi_sq,
        "df": df,
        "p_value": p_val,
        "critical": crit,
        "significant": sig,
        "details": details
    }


def solve_linear_system(coeff_mat, rhs):
    n = len(rhs)
    aug = [list(coeff_mat[i]) + [rhs[i]] for i in range(n)]
    for p in range(n):
        best_r = max(range(p, n), key=lambda r: abs(aug[r][p]))
        aug[p], aug[best_r] = aug[best_r], aug[p]
        piv = aug[p][p]
        for c in range(p, n + 1):
            aug[p][c] /= piv
        for r in range(n):
            if r != p:
                mult = aug[r][p]
                for c in range(p, n + 1):
                    aug[r][c] -= mult * aug[p][c]
    return [aug[i][n] for i in range(n)]


def compute_vif_table(featured_rows):
    cont = ["age", "trestbps", "chol", "thalach", "oldpeak", "risk_factor"]
    std_cols = {}
    for f in cont:
        vals = [r[f] for r in featured_rows]
        m, s = calc_mean(vals), calc_std(vals)
        std_cols[f] = [(v - m) / s if s else 0.0 for v in vals]

    results = []
    for target_f in cont:
        others = [f for f in cont if f != target_f]
        X = [[1.0] + [std_cols[f][i] for f in others] for i in range(len(featured_rows))]
        y = std_cols[target_f]
        m_sz = len(X[0])
        norm_mat = [[sum(X[r][c1] * X[r][c2] for r in range(len(X))) for c2 in range(m_sz)] for c1 in range(m_sz)]
        rhs = [sum(X[r][c1] * y[r] for r in range(len(X))) for c1 in range(m_sz)]
        beta = solve_linear_system(norm_mat, rhs)
        y_mean = calc_mean(y)
        rss = sum((y[r] - sum(X[r][c] * beta[c] for c in range(m_sz))) ** 2 for r in range(len(X)))
        tss = sum((y[r] - y_mean) ** 2 for r in range(len(X)))
        r2 = min(max(1.0 - rss / tss, 0.0), 0.999999999)
        vif = 1.0 / (1.0 - r2)
        lvl = "Low" if vif < 5 else ("Moderate" if vif <= 10 else "High")
        results.append({"Feature": target_f, "R-Squared": round(r2, 4), "VIF": round(vif, 3), "Multicollinearity": lvl})
    return results


def apply_iqr_winsorization(data_rows, features=SKEWED_FEATURES):
    out = copy_rows(data_rows)
    bounds = {}
    for f in features:
        vals = [r[f] for r in data_rows]
        q1, q3 = calc_quartile(vals, 25), calc_quartile(vals, 75)
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        bounds[f] = (lo, hi)
        for r in out:
            if r[f] < lo:
                r[f] = lo
            elif r[f] > hi:
                r[f] = hi
    return out, bounds


def apply_percentile_winsorization(data_rows, features=SKEWED_FEATURES):
    out = copy_rows(data_rows)
    for f in features:
        vals = [r[f] for r in data_rows]
        lo, hi = calc_quartile(vals, 5), calc_quartile(vals, 95)
        for r in out:
            r[f] = min(max(r[f], lo), hi)
    return out


def apply_log1p_transformation(data_rows, features=SKEWED_FEATURES):
    out = copy_rows(data_rows)
    for r in out:
        for f in features:
            r[f] = log1p(max(r[f], 0.0))
    return out


def deterministic_shuffle(items, seed=42):
    shuffled = list(items)
    state = seed
    for idx in range(len(shuffled) - 1, 0, -1):
        state = (1664525 * state + 1013904223) % (2 ** 32)
        swap_idx = state % (idx + 1)
        shuffled[idx], shuffled[swap_idx] = shuffled[swap_idx], shuffled[idx]
    return shuffled


def manual_stratified_split(data_rows, test_ratio=0.2, seed=42):
    buckets = {}
    for idx, r in enumerate(data_rows):
        buckets.setdefault(r["target"], []).append(idx)
    tr_idx, te_idx = [], []
    for lbl in sorted(buckets.keys()):
        shuf = deterministic_shuffle(buckets[lbl], seed=seed + int(lbl))
        t_cnt = round(len(shuf) * test_ratio)
        te_idx.extend(shuf[:t_cnt])
        tr_idx.extend(shuf[t_cnt:])
    tr_idx = deterministic_shuffle(tr_idx, seed=seed + 10)
    te_idx = deterministic_shuffle(te_idx, seed=seed + 20)
    return [data_rows[i].copy() for i in tr_idx], [data_rows[i].copy() for i in te_idx], tr_idx, te_idx


def extract_xy(data_rows, feature_cols):
    X = [[float(r[c]) for c in feature_cols] for r in data_rows]
    y = [int(r["target"]) for r in data_rows]
    return X, y


def sigmoid_fn(z):
    z = min(max(z, -500.0), 500.0)
    return 1.0 / (1.0 + exp(-z))


def train_logistic_regression(X_data, y_data, learning_rate=0.08, epochs=800):
    n_samples = len(X_data)
    n_feats = len(X_data[0])
    weights = [0.0] * n_feats
    bias = 0.0
    loss_hist = []
    for _ in range(epochs):
        gw = [0.0] * n_feats
        gb = 0.0
        loss = 0.0
        for i in range(n_samples):
            z = bias + sum(weights[j] * X_data[i][j] for j in range(n_feats))
            p = sigmoid_fn(z)
            cp = min(max(p, 1e-15), 1.0 - 1e-15)
            loss += -(y_data[i] * log(cp) + (1 - y_data[i]) * log(1.0 - cp))
            err = p - y_data[i]
            for j in range(n_feats):
                gw[j] += err * X_data[i][j]
            gb += err
        for j in range(n_feats):
            weights[j] -= learning_rate * (gw[j] / n_samples)
        bias -= learning_rate * (gb / n_samples)
        loss_hist.append(loss / n_samples)
    return weights, bias, loss_hist


def predict_logistic_regression(X_data, weights, bias, threshold=0.5):
    probs = [sigmoid_fn(bias + sum(w * x for w, x in zip(weights, row))) for row in X_data]
    preds = [1 if p >= threshold else 0 for p in probs]
    return preds, probs


def compute_classification_metrics(y_true, y_pred):
    tp = fp = tn = fn = 0
    for a, p in zip(y_true, y_pred):
        if a == 1 and p == 1:
            tp += 1
        elif a == 0 and p == 1:
            fp += 1
        elif a == 0 and p == 0:
            tn += 1
        else:
            fn += 1
    acc = (tp + tn) / len(y_true) if y_true else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn, "accuracy": acc, "precision": prec, "recall": rec, "f1_score": f1}


def calc_impurity(data_rows, criterion="gini"):
    if not data_rows:
        return 0.0
    counts = {0: 0, 1: 0}
    for r in data_rows:
        counts[int(r["target"])] += 1
    tot = len(data_rows)
    if criterion == "entropy":
        return -sum((counts[c] / tot) * log2(counts[c] / tot) for c in counts if counts[c] > 0)
    return 1.0 - sum((counts[c] / tot) ** 2 for c in counts)


def find_best_tree_split(data_rows, feature_names, criterion="gini"):
    parent_imp = calc_impurity(data_rows, criterion=criterion)
    best_feat = best_thresh = None
    best_gain = 0.0
    best_left = best_right = []
    for feat in feature_names:
        vals = sorted({r[feat] for r in data_rows})
        for idx in range(1, len(vals)):
            thresh = (vals[idx - 1] + vals[idx]) / 2.0
            left = [r for r in data_rows if r[feat] <= thresh]
            right = [r for r in data_rows if r[feat] > thresh]
            if not left or not right:
                continue
            gain = parent_imp - (
                (len(left) / len(data_rows)) * calc_impurity(left, criterion)
                + (len(right) / len(data_rows)) * calc_impurity(right, criterion)
            )
            if gain > best_gain:
                best_gain, best_feat, best_thresh, best_left, best_right = gain, feat, thresh, left, right
    return best_feat, best_thresh, best_gain, best_left, best_right


def fit_decision_tree(data_rows, feature_names, depth=0, max_depth=4, min_samples_split=8, criterion="gini", imp_tracker=None):
    pos = sum(1 for r in data_rows if int(r["target"]) == 1)
    neg = len(data_rows) - pos
    pred_class = 1 if pos > neg else 0
    imp = calc_impurity(data_rows, criterion=criterion)
    leaf = {"type": "leaf", "prediction": pred_class, "samples": len(data_rows), "class_counts": {0: neg, 1: pos}, "impurity": imp}
    if depth >= max_depth or len(data_rows) < min_samples_split or imp == 0.0:
        return leaf
    feat, thresh, gain, left_r, right_r = find_best_tree_split(data_rows, feature_names, criterion)
    if feat is None or gain <= 0.0:
        return leaf
    if imp_tracker is not None:
        imp_tracker[feat] += len(data_rows) * gain
    return {
        "type": "node",
        "feature": feat,
        "threshold": thresh,
        "samples": len(data_rows),
        "gain": gain,
        "left": fit_decision_tree(left_r, feature_names, depth + 1, max_depth, min_samples_split, criterion, imp_tracker),
        "right": fit_decision_tree(right_r, feature_names, depth + 1, max_depth, min_samples_split, criterion, imp_tracker)
    }


def predict_single_tree_row(tree_node, row):
    curr = tree_node
    while curr["type"] == "node":
        curr = curr["left"] if row[curr["feature"]] <= curr["threshold"] else curr["right"]
    return curr["prediction"]


def predict_tree_rows(tree_node, data_rows):
    return [predict_single_tree_row(tree_node, r) for r in data_rows]


def trace_decision_path(tree_node, row):
    steps = []
    curr = tree_node
    while curr["type"] == "node":
        feat, thresh, val = curr["feature"], curr["threshold"], row[curr["feature"]]
        if val <= thresh:
            steps.append(f"{feat} ({val:.2f}) <= {thresh:.2f}")
            curr = curr["left"]
        else:
            steps.append(f"{feat} ({val:.2f}) > {thresh:.2f}")
            curr = curr["right"]
    steps.append(f"Leaf -> Pred {curr['prediction']} (counts {curr['class_counts']})")
    return " -> ".join(steps)


def create_stratified_k_folds(data_rows, k=5, seed=42):
    c0 = deterministic_shuffle([i for i, r in enumerate(data_rows) if int(r["target"]) == 0], seed=seed)
    c1 = deterministic_shuffle([i for i, r in enumerate(data_rows) if int(r["target"]) == 1], seed=seed + 1)
    folds = [[] for _ in range(k)]
    for idx, ri in enumerate(c0):
        folds[idx % k].append(ri)
    for idx, ri in enumerate(c1):
        folds[idx % k].append(ri)
    return folds


def manual_grid_search_dt(train_data, feature_names, k=5):
    folds = create_stratified_k_folds(train_data, k=k, seed=42)
    grid = {"criterion": ["gini", "entropy"], "max_depth": [2, 3, 4, 5], "min_samples_split": [4, 8, 14]}
    results = []
    for crit in grid["criterion"]:
        for md in grid["max_depth"]:
            for ms in grid["min_samples_split"]:
                accs, f1s = [], []
                for f_idx in range(k):
                    v_set = set(folds[f_idx])
                    f_tr = [train_data[i] for i in range(len(train_data)) if i not in v_set]
                    f_va = [train_data[i] for i in folds[f_idx]]
                    tm = fit_decision_tree(f_tr, feature_names, max_depth=md, min_samples_split=ms, criterion=crit)
                    vp = predict_tree_rows(tm, f_va)
                    vt = [int(r["target"]) for r in f_va]
                    m = compute_classification_metrics(vt, vp)
                    accs.append(m["accuracy"])
                    f1s.append(m["f1_score"])
                results.append({
                    "criterion": crit, "max_depth": md, "min_samples_split": ms,
                    "cv_accuracy": calc_mean(accs), "cv_f1": calc_mean(f1s)
                })
    return sorted(results, key=lambda x: (x["cv_accuracy"], x["cv_f1"]), reverse=True)


def bootstrap_sample_rows(data_rows, seed=100):
    n = len(data_rows)
    state = seed
    sampled = []
    for _ in range(n):
        state = (1664525 * state + 1013904223) % (2 ** 32)
        sampled.append(data_rows[state % n])
    return sampled


def fit_rf_tree(data_rows, feature_names, max_features, depth=0, max_depth=4, min_samples_split=6, seed=100, imp_tracker=None):
    pos = sum(1 for r in data_rows if int(r["target"]) == 1)
    neg = len(data_rows) - pos
    imp = calc_impurity(data_rows, "gini")
    leaf = {"type": "leaf", "prediction": 1 if pos > neg else 0, "samples": len(data_rows), "class_counts": {0: neg, 1: pos}, "impurity": imp}
    if depth >= max_depth or len(data_rows) < min_samples_split or imp == 0.0:
        return leaf
    sub_f = deterministic_shuffle(feature_names, seed=seed + depth * 31)[:max_features]
    feat, thresh, gain, left_r, right_r = find_best_tree_split(data_rows, sub_f, "gini")
    if feat is None or gain <= 0.0:
        return leaf
    if imp_tracker is not None:
        imp_tracker[feat] += len(data_rows) * gain
    return {
        "type": "node", "feature": feat, "threshold": thresh, "samples": len(data_rows), "gain": gain,
        "left": fit_rf_tree(left_r, feature_names, max_features, depth + 1, max_depth, min_samples_split, seed + 7, imp_tracker),
        "right": fit_rf_tree(right_r, feature_names, max_features, depth + 1, max_depth, min_samples_split, seed + 13, imp_tracker)
    }


def train_random_forest(train_data, feature_names, n_estimators=25, max_depth=4, min_samples_split=6, seed=42):
    max_f = max(1, int(len(feature_names) ** 0.5))
    forest = []
    rf_imp = {f: 0.0 for f in feature_names}
    for t_idx in range(n_estimators):
        t_seed = seed + t_idx * 97
        boot = bootstrap_sample_rows(train_data, seed=t_seed)
        forest.append(fit_rf_tree(boot, feature_names, max_f, 0, max_depth, min_samples_split, t_seed, rf_imp))
    tot = sum(rf_imp.values())
    if tot > 0:
        for f in rf_imp:
            rf_imp[f] /= tot
    return forest, rf_imp


def predict_random_forest(forest, data_rows):
    preds, ratios = [], []
    n_t = len(forest)
    for r in data_rows:
        v1 = sum(predict_single_tree_row(t, r) for t in forest)
        ratios.append(v1 / n_t)
        preds.append(1 if v1 >= (n_t / 2.0) else 0)
    return preds, ratios


def fit_xgb_weak_tree(X_data, gradients, hessians, feature_names, reg_lambda=1.5, gamma_reg=0.05, depth=0, max_depth=2, xgb_gain_tracker=None):
    sg, sh = sum(gradients), sum(hessians)
    leaf = {"type": "leaf", "weight": -sg / (sh + reg_lambda), "samples": len(X_data)}
    if depth >= max_depth or len(X_data) < 6:
        return leaf
    p_score = (sg ** 2) / (sh + reg_lambda)
    best_gain = 0.0
    best_f = best_t = best_split = None
    for f_idx, _ in enumerate(feature_names):
        vals = sorted({row[f_idx] for row in X_data})
        for i in range(1, len(vals)):
            thresh = (vals[i - 1] + vals[i]) / 2.0
            l_idx, r_idx = [], []
            gl = hl = gr = hr = 0.0
            for ri, row in enumerate(X_data):
                if row[f_idx] <= thresh:
                    l_idx.append(ri); gl += gradients[ri]; hl += hessians[ri]
                else:
                    r_idx.append(ri); gr += gradients[ri]; hr += hessians[ri]
            if not l_idx or not r_idx:
                continue
            gain = 0.5 * ((gl ** 2) / (hl + reg_lambda) + (gr ** 2) / (hr + reg_lambda) - p_score) - gamma_reg
            if gain > best_gain:
                best_gain, best_f, best_t, best_split = gain, f_idx, thresh, (l_idx, r_idx)
    if best_f is None or best_gain <= 0.0:
        return leaf
    if xgb_gain_tracker is not None:
        xgb_gain_tracker[feature_names[best_f]] += best_gain
    li, ri = best_split
    return {
        "type": "node", "f_idx": best_f, "feature": feature_names[best_f], "threshold": best_t, "gain": best_gain,
        "left": fit_xgb_weak_tree([X_data[i] for i in li], [gradients[i] for i in li], [hessians[i] for i in li], feature_names, reg_lambda, gamma_reg, depth + 1, max_depth, xgb_gain_tracker),
        "right": fit_xgb_weak_tree([X_data[i] for i in ri], [gradients[i] for i in ri], [hessians[i] for i in ri], feature_names, reg_lambda, gamma_reg, depth + 1, max_depth, xgb_gain_tracker)
    }


def predict_xgb_tree_row(node, x_row):
    curr = node
    while curr["type"] == "node":
        curr = curr["left"] if x_row[curr["f_idx"]] <= curr["threshold"] else curr["right"]
    return curr["weight"]


def train_manual_xgboost(X_data, y_data, feature_names, n_rounds=35, learning_rate=0.15, max_depth=2, reg_lambda=1.5, gamma_reg=0.05):
    pr = min(max(sum(y_data) / len(y_data), 1e-6), 1.0 - 1e-6)
    base_score = log(pr / (1.0 - pr))
    raw = [base_score] * len(X_data)
    boosters = []
    xgb_imp = {f: 0.0 for f in feature_names}
    for _ in range(n_rounds):
        grads, hess = [], []
        for i in range(len(X_data)):
            p = sigmoid_fn(raw[i])
            grads.append(p - y_data[i])
            hess.append(max(p * (1.0 - p), 1e-6))
        wt = fit_xgb_weak_tree(X_data, grads, hess, feature_names, reg_lambda, gamma_reg, 0, max_depth, xgb_imp)
        boosters.append(wt)
        for i in range(len(X_data)):
            raw[i] += learning_rate * predict_xgb_tree_row(wt, X_data[i])
    tot = sum(xgb_imp.values())
    if tot > 0:
        for f in xgb_imp:
            xgb_imp[f] /= tot
    return base_score, boosters, learning_rate, xgb_imp


def predict_manual_xgboost(X_data, base_score, boosters, learning_rate, threshold=0.5):
    preds, probs = [], []
    for xr in X_data:
        sc = base_score + sum(learning_rate * predict_xgb_tree_row(t, xr) for t in boosters)
        p = sigmoid_fn(sc)
        probs.append(p)
        preds.append(1 if p >= threshold else 0)
    return preds, probs


def sample_xgb_param_candidates(n_iter=12, seed=42):
    search_space = {
        "n_rounds": [20, 30, 40, 50],
        "learning_rate": [0.05, 0.10, 0.15, 0.22],
        "max_depth": [1, 2, 3],
        "reg_lambda": [0.5, 1.0, 1.5, 2.5],
        "gamma_reg": [0.0, 0.05, 0.15]
    }
    parameter_names = list(search_space.keys())
    state = seed
    modulus = 2 ** 32
    candidates = []
    seen = set()
    attempts = 0

    while len(candidates) < n_iter and attempts < 10000:
        candidate = {}
        candidate_key = []
        for parameter_name in parameter_names:
            state = (1664525 * state + 1013904223) % modulus
            choices = search_space[parameter_name]
            selected_value = choices[state % len(choices)]
            candidate[parameter_name] = selected_value
            candidate_key.append(selected_value)
        candidate_key = tuple(candidate_key)
        if candidate_key not in seen:
            seen.add(candidate_key)
            candidates.append(candidate)
        attempts += 1

    if len(candidates) != n_iter:
        raise ValueError("Could not sample the requested number of unique XGBoost configurations.")
    return candidates


def manual_random_search_xgb(train_data, feature_names, n_iter=12, k=5, seed=42):
    candidates = sample_xgb_param_candidates(n_iter=n_iter, seed=seed)
    folds = create_stratified_k_folds(train_data, k=k, seed=seed)
    trial_results = []

    for candidate in candidates:
        fold_accuracies = []
        fold_f1_scores = []
        for fold_index in range(k):
            validation_indices = set(folds[fold_index])
            fold_train_rows = [
                train_data[row_index]
                for row_index in range(len(train_data))
                if row_index not in validation_indices
            ]
            fold_validation_rows = [train_data[row_index] for row_index in folds[fold_index]]
            fold_X_train, fold_y_train = extract_xy(fold_train_rows, feature_names)
            fold_X_validation, fold_y_validation = extract_xy(fold_validation_rows, feature_names)
            base_score, boosters, learning_rate, _ = train_manual_xgboost(
                fold_X_train,
                fold_y_train,
                feature_names,
                n_rounds=candidate["n_rounds"],
                learning_rate=candidate["learning_rate"],
                max_depth=candidate["max_depth"],
                reg_lambda=candidate["reg_lambda"],
                gamma_reg=candidate["gamma_reg"]
            )
            fold_predictions, _ = predict_manual_xgboost(
                fold_X_validation,
                base_score,
                boosters,
                learning_rate
            )
            fold_metrics = compute_classification_metrics(fold_y_validation, fold_predictions)
            fold_accuracies.append(fold_metrics["accuracy"])
            fold_f1_scores.append(fold_metrics["f1_score"])

        trial_result = candidate.copy()
        trial_result["cv_accuracy"] = calc_mean(fold_accuracies)
        trial_result["cv_f1"] = calc_mean(fold_f1_scores)
        trial_results.append(trial_result)

    return sorted(
        trial_results,
        key=lambda result: (result["cv_accuracy"], result["cv_f1"]),
        reverse=True
    )


def predict_tree_probability_row(tree_node, row):
    current_node = tree_node
    while current_node["type"] == "node":
        if row[current_node["feature"]] <= current_node["threshold"]:
            current_node = current_node["left"]
        else:
            current_node = current_node["right"]
    class_counts = current_node.get("class_counts", {})
    total_count = class_counts.get(0, 0) + class_counts.get(1, 0)
    if total_count == 0:
        return float(current_node["prediction"])
    return class_counts.get(1, 0) / total_count


def compute_manual_roc_auc(y_true, y_scores):
    if len(y_true) != len(y_scores) or not y_true:
        raise ValueError("ROC computation requires equally sized, non-empty labels and scores.")
    positive_count = sum(1 for label in y_true if label == 1)
    negative_count = sum(1 for label in y_true if label == 0)
    if positive_count == 0 or negative_count == 0:
        raise ValueError("ROC computation requires both target classes.")
    if any(score < 0.0 or score > 1.0 for score in y_scores):
        raise ValueError("ROC scores must be probabilities between zero and one.")

    epsilon = 1e-12
    unique_thresholds = sorted(set(y_scores), reverse=True)
    thresholds = [1.0 + epsilon] + unique_thresholds + [0.0 - epsilon]
    roc_points = []

    for threshold in thresholds:
        true_positive = 0
        false_positive = 0
        false_negative = 0
        true_negative = 0
        for actual, score in zip(y_true, y_scores):
            predicted_positive = score >= threshold
            if actual == 1 and predicted_positive:
                true_positive += 1
            elif actual == 0 and predicted_positive:
                false_positive += 1
            elif actual == 1:
                false_negative += 1
            else:
                true_negative += 1
        true_positive_rate = true_positive / (true_positive + false_negative)
        false_positive_rate = false_positive / (false_positive + true_negative)
        roc_points.append({
            "threshold": threshold,
            "tpr": true_positive_rate,
            "fpr": false_positive_rate,
            "youden_j": true_positive_rate - false_positive_rate
        })

    auc_value = 0.0
    for point_index in range(1, len(roc_points)):
        previous_point = roc_points[point_index - 1]
        current_point = roc_points[point_index]
        auc_value += (
            0.5
            * (current_point["fpr"] - previous_point["fpr"])
            * (current_point["tpr"] + previous_point["tpr"])
        )

    best_point = roc_points[0]
    for point in roc_points:
        if point["youden_j"] > best_point["youden_j"]:
            best_point = point
    return {
        "auc": auc_value,
        "optimal_threshold": best_point["threshold"],
        "optimal_tpr": best_point["tpr"],
        "optimal_fpr": best_point["fpr"],
        "optimal_youden_j": best_point["youden_j"],
        "points": roc_points
    }


def train_manual_svm(X_data, y_data, regularization=0.01, learning_rate=0.1, epochs=800, decay=0.002):
    if not X_data or len(X_data) != len(y_data):
        raise ValueError("SVM training requires equally sized, non-empty feature and target lists.")
    if regularization <= 0:
        raise ValueError("SVM regularization must be greater than zero.")

    sample_count = len(X_data)
    feature_count = len(X_data[0])
    weights = [0.0] * feature_count
    bias = 0.0
    loss_history = []

    for epoch in range(epochs):
        weight_gradient = [regularization * weight for weight in weights]
        bias_gradient = 0.0
        for row_index in range(sample_count):
            signed_target = 1.0 if y_data[row_index] == 1 else -1.0
            margin = signed_target * (
                bias + sum(weights[index] * X_data[row_index][index] for index in range(feature_count))
            )
            if margin <= 1.0:
                for feature_index in range(feature_count):
                    weight_gradient[feature_index] -= (
                        signed_target * X_data[row_index][feature_index] / sample_count
                    )
                bias_gradient -= signed_target / sample_count

        current_learning_rate = learning_rate / (1.0 + decay * epoch)
        for feature_index in range(feature_count):
            weights[feature_index] -= current_learning_rate * weight_gradient[feature_index]
        bias -= current_learning_rate * bias_gradient

        hinge_total = 0.0
        for row_index in range(sample_count):
            signed_target = 1.0 if y_data[row_index] == 1 else -1.0
            margin = signed_target * (
                bias + sum(weights[index] * X_data[row_index][index] for index in range(feature_count))
            )
            hinge_total += max(0.0, 1.0 - margin)
        weight_penalty = regularization * sum(weight ** 2 for weight in weights) / 2.0
        loss_history.append(weight_penalty + hinge_total / sample_count)

    training_margins = predict_manual_svm(X_data, weights, bias)[1]
    support_vector_count = sum(
        1 for row_index, margin_score in enumerate(training_margins)
        if (1.0 if y_data[row_index] == 1 else -1.0) * margin_score <= 1.0
    )
    return {
        "weights": weights,
        "bias": bias,
        "regularization": regularization,
        "loss_history": loss_history,
        "support_vector_count": support_vector_count
    }


def predict_manual_svm(X_data, weights, bias=None, threshold=0.0):
    if isinstance(weights, dict):
        model = weights
        weights = model["weights"]
        bias = model["bias"]
    if bias is None:
        raise ValueError("A bias value is required when passing weights directly.")

    predictions = []
    margin_scores = []
    calibrated_probabilities = []
    for row in X_data:
        margin = bias + sum(weights[index] * row[index] for index in range(len(weights)))
        margin_scores.append(margin)
        predictions.append(1 if margin >= threshold else 0)
        calibrated_probabilities.append(sigmoid_fn(margin))
    return predictions, margin_scores, calibrated_probabilities


def calc_kernel_value(x_row, z_row, kernel="rbf", gamma_value=None, coef0=1.0, degree=2):
    if len(x_row) != len(z_row):
        raise ValueError("Kernel vectors must have matching feature dimensions.")
    if not x_row:
        raise ValueError("Kernel vectors must contain at least one feature.")
    gamma_value = 1.0 / len(x_row) if gamma_value is None else float(gamma_value)
    if gamma_value <= 0:
        raise ValueError("Kernel gamma must be greater than zero.")
    if kernel == "linear":
        return sum(x_value * z_value for x_value, z_value in zip(x_row, z_row))
    if kernel == "poly":
        if degree < 1:
            raise ValueError("Polynomial kernel degree must be at least one.")
        return (gamma_value * sum(x_value * z_value for x_value, z_value in zip(x_row, z_row)) + coef0) ** degree
    if kernel == "rbf":
        squared_distance = sum((x_value - z_value) ** 2 for x_value, z_value in zip(x_row, z_row))
        return exp(-gamma_value * squared_distance)
    raise ValueError("Kernel must be 'linear', 'poly', or 'rbf'.")


def train_manual_kernel_svm(
    X_data,
    y_data,
    kernel="rbf",
    C=1.0,
    gamma_value=None,
    coef0=1.0,
    degree=2,
    tolerance=0.001,
    alpha_tolerance=1e-6,
    max_passes=12,
    max_iterations=8000
):
    if not X_data or len(X_data) != len(y_data):
        raise ValueError("Kernel SVM training requires equally sized, non-empty feature and target lists.")
    if any(len(row) != len(X_data[0]) for row in X_data):
        raise ValueError("Kernel SVM feature rows must have consistent dimensions.")
    if len(set(y_data)) != 2 or any(label not in (0, 1) for label in y_data):
        raise ValueError("Kernel SVM training requires both binary target classes, encoded as zero and one.")
    if C <= 0 or tolerance <= 0 or max_passes < 1 or max_iterations < 1:
        raise ValueError("C, tolerance, max_passes, and max_iterations must be positive.")

    sample_count = len(X_data)
    gamma_value = 1.0 / len(X_data[0]) if gamma_value is None else float(gamma_value)
    signed_labels = [1.0 if label == 1 else -1.0 for label in y_data]
    gram_matrix = [
        [
            calc_kernel_value(
                X_data[row_index],
                X_data[column_index],
                kernel=kernel,
                gamma_value=gamma_value,
                coef0=coef0,
                degree=degree
            )
            for column_index in range(sample_count)
        ]
        for row_index in range(sample_count)
    ]

    alphas = [0.0] * sample_count
    decision_values = [0.0] * sample_count
    bias = 0.0
    passes_without_change = 0
    iteration = 0

    while passes_without_change < max_passes and iteration < max_iterations:
        changed_count = 0
        for first_index in range(sample_count):
            first_error = decision_values[first_index] - signed_labels[first_index]
            first_alpha = alphas[first_index]
            violates_lower = signed_labels[first_index] * first_error < -tolerance and first_alpha < C - alpha_tolerance
            violates_upper = signed_labels[first_index] * first_error > tolerance and first_alpha > alpha_tolerance
            if not (violates_lower or violates_upper):
                continue

            second_index = max(
                (index for index in range(sample_count) if index != first_index),
                key=lambda index: abs(first_error - (decision_values[index] - signed_labels[index]))
            )
            second_error = decision_values[second_index] - signed_labels[second_index]
            second_alpha = alphas[second_index]
            if signed_labels[first_index] != signed_labels[second_index]:
                lower_bound = max(0.0, second_alpha - first_alpha)
                upper_bound = min(C, C + second_alpha - first_alpha)
            else:
                lower_bound = max(0.0, first_alpha + second_alpha - C)
                upper_bound = min(C, first_alpha + second_alpha)
            if upper_bound - lower_bound <= alpha_tolerance:
                continue

            eta = (
                2.0 * gram_matrix[first_index][second_index]
                - gram_matrix[first_index][first_index]
                - gram_matrix[second_index][second_index]
            )
            if eta >= -1e-15:
                continue
            updated_second_alpha = second_alpha - (
                signed_labels[second_index] * (first_error - second_error) / eta
            )
            updated_second_alpha = min(upper_bound, max(lower_bound, updated_second_alpha))
            if abs(updated_second_alpha - second_alpha) < alpha_tolerance:
                continue

            updated_first_alpha = first_alpha + (
                signed_labels[first_index] * signed_labels[second_index]
                * (second_alpha - updated_second_alpha)
            )
            previous_bias = bias
            first_bias = (
                bias - first_error
                - signed_labels[first_index] * (updated_first_alpha - first_alpha)
                * gram_matrix[first_index][first_index]
                - signed_labels[second_index] * (updated_second_alpha - second_alpha)
                * gram_matrix[first_index][second_index]
            )
            second_bias = (
                bias - second_error
                - signed_labels[first_index] * (updated_first_alpha - first_alpha)
                * gram_matrix[first_index][second_index]
                - signed_labels[second_index] * (updated_second_alpha - second_alpha)
                * gram_matrix[second_index][second_index]
            )
            if alpha_tolerance < updated_first_alpha < C - alpha_tolerance:
                bias = first_bias
            elif alpha_tolerance < updated_second_alpha < C - alpha_tolerance:
                bias = second_bias
            else:
                bias = (first_bias + second_bias) / 2.0

            first_delta = signed_labels[first_index] * (updated_first_alpha - first_alpha)
            second_delta = signed_labels[second_index] * (updated_second_alpha - second_alpha)
            alphas[first_index] = updated_first_alpha
            alphas[second_index] = updated_second_alpha
            bias_delta = bias - previous_bias
            for row_index in range(sample_count):
                decision_values[row_index] += (
                    first_delta * gram_matrix[row_index][first_index]
                    + second_delta * gram_matrix[row_index][second_index]
                    + bias_delta
                )
            changed_count += 1

        iteration += 1
        passes_without_change = passes_without_change + 1 if changed_count == 0 else 0

    support_indices = [
        index for index, alpha_value in enumerate(alphas)
        if alpha_value > alpha_tolerance
    ]
    free_support_indices = [
        index for index, alpha_value in enumerate(alphas)
        if alpha_tolerance < alpha_value < C - alpha_tolerance
    ]
    bounded_support_indices = [
        index for index, alpha_value in enumerate(alphas)
        if alpha_value >= C - alpha_tolerance
    ]
    return {
        "kernel": kernel,
        "C": C,
        "gamma": gamma_value,
        "coef0": coef0,
        "degree": degree,
        "alphas": alphas,
        "support_indices": support_indices,
        "free_support_indices": free_support_indices,
        "bounded_support_indices": bounded_support_indices,
        "support_vector_count": len(support_indices),
        "free_support_vector_count": len(free_support_indices),
        "bounded_support_vector_count": len(bounded_support_indices),
        "support_vectors": [X_data[index][:] for index in support_indices],
        "support_labels": [signed_labels[index] for index in support_indices],
        "support_alphas": [alphas[index] for index in support_indices],
        "bias": bias,
        "iterations": iteration,
        "converged": passes_without_change >= max_passes
    }


def predict_manual_kernel_svm(X_data, model, threshold=0.0):
    predictions = []
    margin_scores = []
    calibrated_probabilities = []
    for row in X_data:
        margin = model["bias"]
        for support_vector, signed_label, alpha_value in zip(
            model["support_vectors"], model["support_labels"], model["support_alphas"]
        ):
            margin += alpha_value * signed_label * calc_kernel_value(
                support_vector,
                row,
                kernel=model["kernel"],
                gamma_value=model["gamma"],
                coef0=model["coef0"],
                degree=model["degree"]
            )
        margin_scores.append(margin)
        predictions.append(1 if margin >= threshold else 0)
        calibrated_probabilities.append(sigmoid_fn(margin))
    return predictions, margin_scores, calibrated_probabilities


def calc_euclidean_distance(first_row, second_row):
    if len(first_row) != len(second_row):
        raise ValueError("Distance vectors must have matching feature dimensions.")
    return sqrt(sum((first_row[index] - second_row[index]) ** 2 for index in range(len(first_row))))


def build_kd_tree(X_data, y_data=None):
    if not X_data:
        raise ValueError("KD-Tree construction requires at least one feature row.")
    if any(len(row) != len(X_data[0]) for row in X_data):
        raise ValueError("KD-Tree feature rows must have consistent dimensions.")
    if y_data is not None and len(X_data) != len(y_data):
        raise ValueError("KD-Tree feature and target lists must have matching lengths.")
    if not X_data[0]:
        raise ValueError("KD-Tree feature rows must contain at least one feature.")

    indexed_rows = [
        (index, row[:], y_data[index] if y_data is not None else None)
        for index, row in enumerate(X_data)
    ]
    dimensions = len(X_data[0])

    def build_node(items, depth):
        if not items:
            return None
        axis = depth % dimensions
        ordered_items = sorted(items, key=lambda item: (item[1][axis], item[0]))
        median_position = len(ordered_items) // 2
        sample_index, point, label = ordered_items[median_position]
        return {
            "index": sample_index,
            "point": point,
            "label": label,
            "axis": axis,
            "left": build_node(ordered_items[:median_position], depth + 1),
            "right": build_node(ordered_items[median_position + 1:], depth + 1)
        }

    return {"root": build_node(indexed_rows, 0), "dimensions": dimensions, "size": len(X_data)}


def kd_tree_knn_search(tree, query_row, k):
    if tree is None or tree.get("root") is None:
        raise ValueError("KD-Tree search requires a populated tree.")
    if len(query_row) != tree["dimensions"]:
        raise ValueError("KD-Tree query must match the indexed feature dimensions.")
    if k < 1:
        raise ValueError("k must be at least one.")
    neighbor_limit = min(int(k), tree["size"])
    best_neighbors = []

    def visit(node):
        if node is None:
            return
        axis = node["axis"]
        axis_delta = query_row[axis] - node["point"][axis]
        near_node = node["left"] if axis_delta <= 0.0 else node["right"]
        far_node = node["right"] if axis_delta <= 0.0 else node["left"]
        visit(near_node)

        candidate = {
            "index": node["index"],
            "distance": calc_euclidean_distance(query_row, node["point"]),
            "label": node["label"]
        }
        best_neighbors.append(candidate)
        best_neighbors.sort(key=lambda neighbor: (neighbor["distance"], neighbor["index"]))
        if len(best_neighbors) > neighbor_limit:
            best_neighbors.pop()

        if len(best_neighbors) < neighbor_limit or abs(axis_delta) <= best_neighbors[-1]["distance"]:
            visit(far_node)

    visit(tree["root"])
    return best_neighbors


def predict_manual_knn(X_query, tree, k, epsilon=1e-12):
    predictions = []
    vote_details = []
    for query_row in X_query:
        neighbors = kd_tree_knn_search(tree, query_row, k)
        vote_counts = {}
        vote_weights = {}
        for neighbor in neighbors:
            label = neighbor["label"]
            vote_counts[label] = vote_counts.get(label, 0) + 1
            vote_weights[label] = vote_weights.get(label, 0.0) + 1.0 / (neighbor["distance"] + epsilon)
        highest_count = max(vote_counts.values())
        tied_labels = [label for label, count in vote_counts.items() if count == highest_count]
        if len(tied_labels) == 1:
            prediction = tied_labels[0]
        else:
            highest_weight = max(vote_weights[label] for label in tied_labels)
            weighted_winners = [
                label for label in tied_labels
                if abs(vote_weights[label] - highest_weight) <= epsilon
            ]
            prediction = weighted_winners[0] if len(weighted_winners) == 1 else neighbors[0]["label"]
        total_weight = sum(vote_weights.values())
        vote_details.append({
            "neighbors": neighbors,
            "vote_counts": vote_counts,
            "vote_weights": vote_weights,
            "positive_probability": vote_weights.get(1, 0.0) / total_weight if total_weight else 0.0,
            "prediction": prediction
        })
        predictions.append(prediction)
    return predictions, vote_details


def optimize_manual_knn(train_rows, test_rows, feature_names, candidate_ks=None, k_folds=5, seed=42):
    if not train_rows or not test_rows:
        raise ValueError("k-NN optimization requires non-empty training and holdout rows.")
    if not feature_names:
        raise ValueError("k-NN optimization requires at least one feature.")
    candidate_ks = candidate_ks or [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21]
    candidate_ks = sorted(set(int(value) for value in candidate_ks))
    if not candidate_ks or candidate_ks[0] < 1:
        raise ValueError("Candidate k values must be positive integers.")
    if k_folds < 2:
        raise ValueError("Stratified cross-validation requires at least two folds.")

    folds = create_stratified_k_folds(train_rows, k=k_folds, seed=seed)
    fold_errors = {candidate_k: [] for candidate_k in candidate_ks}
    largest_k = candidate_ks[-1]
    for fold_indices in folds:
        validation_index_set = set(fold_indices)
        fold_train_rows = [
            train_rows[index] for index in range(len(train_rows))
            if index not in validation_index_set
        ]
        fold_validation_rows = [train_rows[index] for index in fold_indices]
        fold_X_train, fold_y_train = extract_xy(fold_train_rows, feature_names)
        fold_X_validation, fold_y_validation = extract_xy(fold_validation_rows, feature_names)
        fold_tree = build_kd_tree(fold_X_train, fold_y_train)
        fold_predictions_by_k = {candidate_k: [] for candidate_k in candidate_ks}
        for validation_row in fold_X_validation:
            max_neighbors = kd_tree_knn_search(fold_tree, validation_row, largest_k)
            for candidate_k in candidate_ks:
                neighbor_subset = max_neighbors[:candidate_k]
                vote_counts = {}
                vote_weights = {}
                for neighbor in neighbor_subset:
                    label = neighbor["label"]
                    vote_counts[label] = vote_counts.get(label, 0) + 1
                    vote_weights[label] = vote_weights.get(label, 0.0) + 1.0 / (neighbor["distance"] + 1e-12)
                largest_count = max(vote_counts.values())
                tied = [label for label, count in vote_counts.items() if count == largest_count]
                if len(tied) == 1:
                    predicted_label = tied[0]
                else:
                    largest_weight = max(vote_weights[label] for label in tied)
                    weighted_tied = [
                        label for label in tied
                        if abs(vote_weights[label] - largest_weight) <= 1e-12
                    ]
                    predicted_label = weighted_tied[0] if len(weighted_tied) == 1 else neighbor_subset[0]["label"]
                fold_predictions_by_k[candidate_k].append(predicted_label)
        for candidate_k in candidate_ks:
            fold_metrics = compute_classification_metrics(
                fold_y_validation,
                fold_predictions_by_k[candidate_k]
            )
            fold_errors[candidate_k].append(1.0 - fold_metrics["accuracy"])

    X_train, y_train = extract_xy(train_rows, feature_names)
    X_test, y_test = extract_xy(test_rows, feature_names)
    holdout_tree = build_kd_tree(X_train, y_train)
    curve = []
    for candidate_k in candidate_ks:
        test_predictions, _ = predict_manual_knn(X_test, holdout_tree, candidate_k)
        test_metrics = compute_classification_metrics(y_test, test_predictions)
        error_values = fold_errors[candidate_k]
        curve.append({
            "k": candidate_k,
            "cv_error_rate": calc_mean(error_values),
            "cv_error_std": calc_std(error_values),
            "fold_errors": error_values,
            "test_accuracy": test_metrics["accuracy"],
            "test_error_rate": 1.0 - test_metrics["accuracy"],
            "test_metrics": test_metrics
        })

    first_point, last_point = curve[0], curve[-1]
    line_dx = last_point["k"] - first_point["k"]
    line_dy = last_point["cv_error_rate"] - first_point["cv_error_rate"]
    line_length = sqrt(line_dx ** 2 + line_dy ** 2)
    for point in curve:
        if line_length:
            point["elbow_distance"] = abs(
                line_dy * point["k"]
                - line_dx * point["cv_error_rate"]
                + last_point["k"] * first_point["cv_error_rate"]
                - last_point["cv_error_rate"] * first_point["k"]
            ) / line_length
        else:
            point["elbow_distance"] = 0.0

    max_distance = max(point["elbow_distance"] for point in curve)
    tie_tolerance = max(1e-12, abs(max_distance) * 1e-9)
    elbow_candidates = [
        point for point in curve
        if max_distance - point["elbow_distance"] <= tie_tolerance
    ]
    selected_point = min(
        elbow_candidates,
        key=lambda point: (point["cv_error_std"], point["k"])
    )
    return {
        "candidate_ks": candidate_ks,
        "curve": curve,
        "optimal_k": selected_point["k"],
        "optimal_point": selected_point,
        "folds": folds,
        "holdout_tree": holdout_tree,
        "holdout_predictions": predict_manual_knn(
            X_test, holdout_tree, selected_point["k"]
        )[0]
    }


def analyze_2d_decision_boundaries(train_rows, test_rows, feature_names, knn_k, grid_resolution=28):
    if not train_rows or not test_rows or len(feature_names) < 2:
        raise ValueError("Two-dimensional boundary analysis requires non-empty data and at least two features.")
    if grid_resolution < 8:
        raise ValueError("Decision-boundary grid resolution must be at least eight.")

    feature_scores = []
    for feature in feature_names:
        class_zero = [float(row[feature]) for row in train_rows if int(row["target"]) == 0]
        class_one = [float(row[feature]) for row in train_rows if int(row["target"]) == 1]
        mean_zero = calc_mean(class_zero)
        mean_one = calc_mean(class_one)
        variance_zero = sum((value - mean_zero) ** 2 for value in class_zero) / max(1, len(class_zero))
        variance_one = sum((value - mean_one) ** 2 for value in class_one) / max(1, len(class_one))
        pooled_scale = sqrt((variance_zero + variance_one) / 2.0)
        score = abs(mean_one - mean_zero) / pooled_scale if pooled_scale else 0.0
        feature_scores.append((score, feature))
    selected_features = [
        feature for _, feature in sorted(feature_scores, key=lambda item: (-item[0], item[1]))[:2]
    ]
    x_feature, y_feature = selected_features
    X_train_full, y_train = extract_xy(train_rows, feature_names)
    X_test_full, y_test = extract_xy(test_rows, feature_names)
    feature_indices = [feature_names.index(feature) for feature in selected_features]
    X_train_2d = [[row[index] for index in feature_indices] for row in X_train_full]
    X_test_2d = [[row[index] for index in feature_indices] for row in X_test_full]
    svm_2d = train_manual_kernel_svm(
        X_train_2d,
        y_train,
        kernel="rbf",
        C=1.0,
        gamma_value=0.5,
        max_passes=10,
        max_iterations=5000
    )
    knn_2d = build_kd_tree(X_train_2d, y_train)
    tree_train_2d = [
        {x_feature: row[0], y_feature: row[1], "target": label}
        for row, label in zip(X_train_2d, y_train)
    ]
    tree_2d = fit_decision_tree(
        tree_train_2d,
        selected_features,
        max_depth=4,
        min_samples_split=8,
        criterion="gini"
    )
    x_values = [row[0] for row in X_train_2d]
    y_values = [row[1] for row in X_train_2d]
    x_min, x_max = min(x_values), max(x_values)
    y_min, y_max = min(y_values), max(y_values)
    x_padding = max((x_max - x_min) * 0.06, 0.05)
    y_padding = max((y_max - y_min) * 0.06, 0.05)
    grid_x = [
        x_min - x_padding + (x_max - x_min + 2.0 * x_padding) * index / (grid_resolution - 1)
        for index in range(grid_resolution)
    ]
    grid_y = [
        y_min - y_padding + (y_max - y_min + 2.0 * y_padding) * index / (grid_resolution - 1)
        for index in range(grid_resolution)
    ]
    grid_rows = [[x_value, y_value] for y_value in grid_y for x_value in grid_x]
    svm_grid_predictions, svm_grid_margins, _ = predict_manual_kernel_svm(grid_rows, svm_2d)
    knn_grid_predictions, _ = predict_manual_knn(grid_rows, knn_2d, knn_k)
    tree_grid_rows = [
        {x_feature: point[0], y_feature: point[1]}
        for point in grid_rows
    ]
    tree_grid_predictions = predict_tree_rows(tree_2d, tree_grid_rows)
    grid_count = grid_resolution
    grid_predictions = {
        "RBF Kernel SVM": [
            svm_grid_predictions[start:start + grid_count]
            for start in range(0, len(svm_grid_predictions), grid_count)
        ],
        "Optimal KD-Tree k-NN": [
            knn_grid_predictions[start:start + grid_count]
            for start in range(0, len(knn_grid_predictions), grid_count)
        ],
        "CART Decision Tree": [
            tree_grid_predictions[start:start + grid_count]
            for start in range(0, len(tree_grid_predictions), grid_count)
        ]
    }
    grid_margins = [
        svm_grid_margins[start:start + grid_count]
        for start in range(0, len(svm_grid_margins), grid_count)
    ]
    return {
        "features": selected_features,
        "feature_scores": {feature: score for score, feature in feature_scores},
        "x_grid": grid_x,
        "y_grid": grid_y,
        "grid_predictions": grid_predictions,
        "svm_margin_grid": grid_margins,
        "training_points": X_train_2d,
        "training_targets": y_train,
        "holdout_points": X_test_2d,
        "holdout_targets": y_test,
        "models": {
            "svm": svm_2d,
            "knn": knn_2d,
            "decision_tree": tree_2d
        }
    }


def _mlp_forward_batch(X_batch, model, training=False, random_state=None):
    weights = model["weights"]
    biases = model["biases"]
    batch_size = len(X_batch)
    current_values = [row[:] for row in X_batch]
    layer_inputs = []
    hidden_cache = []
    activation_variances = []
    for layer_index in range(len(model["hidden_layers"])):
        layer_inputs.append(current_values)
        layer_weights = weights[layer_index]
        layer_biases = biases[layer_index]
        preactivations = [
            [
                sum(current_values[row_index][input_index] * layer_weights[input_index][unit_index]
                    for input_index in range(len(layer_weights)))
                + layer_biases[unit_index]
                for unit_index in range(len(layer_biases))
            ]
            for row_index in range(batch_size)
        ]
        if model["batch_normalization"]:
            normalization = model["batch_norm"][layer_index]
            if training:
                means = [
                    sum(preactivations[row_index][unit_index] for row_index in range(batch_size)) / batch_size
                    for unit_index in range(len(layer_biases))
                ]
                variances = [
                    sum((preactivations[row_index][unit_index] - means[unit_index]) ** 2
                        for row_index in range(batch_size)) / batch_size
                    for unit_index in range(len(layer_biases))
                ]
                for unit_index in range(len(layer_biases)):
                    normalization["running_mean"][unit_index] = (
                        normalization["momentum"] * normalization["running_mean"][unit_index]
                        + (1.0 - normalization["momentum"]) * means[unit_index]
                    )
                    normalization["running_variance"][unit_index] = (
                        normalization["momentum"] * normalization["running_variance"][unit_index]
                        + (1.0 - normalization["momentum"]) * variances[unit_index]
                    )
            else:
                means = normalization["running_mean"][:]
                variances = normalization["running_variance"][:]
            inverse_std = [
                1.0 / sqrt(variances[unit_index] + normalization["epsilon"])
                for unit_index in range(len(layer_biases))
            ]
            normalized = [
                [
                    (preactivations[row_index][unit_index] - means[unit_index]) * inverse_std[unit_index]
                    for unit_index in range(len(layer_biases))
                ]
                for row_index in range(batch_size)
            ]
            batch_norm_values = [
                [
                    normalization["gamma"][unit_index] * normalized[row_index][unit_index]
                    + normalization["beta"][unit_index]
                    for unit_index in range(len(layer_biases))
                ]
                for row_index in range(batch_size)
            ]
        else:
            means = None
            variances = None
            inverse_std = None
            normalized = None
            batch_norm_values = preactivations

        relu_values = [
            [max(0.0, value) for value in row]
            for row in batch_norm_values
        ]
        dropout_scales = [[1.0] * len(layer_biases) for _ in range(batch_size)]
        if training and model["dropout_rate"] > 0.0:
            keep_probability = 1.0 - model["dropout_rate"]
            for row_index in range(batch_size):
                for unit_index in range(len(layer_biases)):
                    random_state[0] = (
                        1664525 * random_state[0] + 1013904223
                    ) % (2 ** 32)
                    if random_state[0] / (2 ** 32) < model["dropout_rate"]:
                        dropout_scales[row_index][unit_index] = 0.0
                    else:
                        dropout_scales[row_index][unit_index] = 1.0 / keep_probability
        current_values = [
            [
                relu_values[row_index][unit_index] * dropout_scales[row_index][unit_index]
                for unit_index in range(len(layer_biases))
            ]
            for row_index in range(batch_size)
        ]
        flat_activations = [value for row in relu_values for value in row]
        activation_mean = sum(flat_activations) / len(flat_activations) if flat_activations else 0.0
        activation_variance = (
            sum((value - activation_mean) ** 2 for value in flat_activations) / len(flat_activations)
            if flat_activations else 0.0
        )
        activation_variances.append(activation_variance)
        hidden_cache.append({
            "preactivations": preactivations,
            "normalized": normalized,
            "means": means,
            "variances": variances,
            "inverse_std": inverse_std,
            "batch_norm_values": batch_norm_values,
            "relu_values": relu_values,
            "dropout_scales": dropout_scales
        })

    layer_inputs.append(current_values)
    output_layer_index = len(model["hidden_layers"])
    output_weights = weights[output_layer_index]
    output_biases = biases[output_layer_index]
    output_logits = [
        sum(current_values[row_index][input_index] * output_weights[input_index][0]
            for input_index in range(len(output_weights)))
        + output_biases[0]
        for row_index in range(batch_size)
    ]
    output_probabilities = [sigmoid_fn(value) for value in output_logits]
    return output_probabilities, layer_inputs, hidden_cache, activation_variances


def train_manual_mlp(
    X_data,
    y_data,
    hidden_layers=None,
    learning_rate=0.03,
    batch_size=32,
    epochs=80,
    batch_normalization=False,
    dropout_rate=0.0,
    regularization=0.0005,
    seed=42,
    batch_norm_momentum=0.9,
    batch_norm_epsilon=1e-5,
    validation_data=None
):
    if not X_data or len(X_data) != len(y_data):
        raise ValueError("MLP training requires equally sized, non-empty feature and target lists.")
    if any(len(row) != len(X_data[0]) for row in X_data):
        raise ValueError("MLP feature rows must have consistent dimensions.")
    if len(set(y_data)) != 2 or any(label not in (0, 1) for label in y_data):
        raise ValueError("MLP training requires both binary target classes, encoded as zero and one.")
    hidden_layers = [32, 16] if hidden_layers is None else list(hidden_layers)
    if not hidden_layers or any(int(width) < 1 for width in hidden_layers):
        raise ValueError("MLP hidden layers must contain positive integer widths.")
    if learning_rate <= 0 or batch_size < 1 or epochs < 1 or regularization < 0:
        raise ValueError("MLP learning rate, batch size, and epochs must be positive; regularization cannot be negative.")
    if not 0.0 <= dropout_rate < 1.0:
        raise ValueError("MLP dropout rate must be in the interval [0, 1).")
    if validation_data is not None:
        if len(validation_data) != 2:
            raise ValueError("MLP validation data must be an (X_validation, y_validation) pair.")
        validation_X, validation_y = validation_data
        if not validation_X or len(validation_X) != len(validation_y):
            raise ValueError("MLP validation data requires equally sized, non-empty features and labels.")
        if any(len(row) != len(X_data[0]) for row in validation_X):
            raise ValueError("MLP validation rows must match the training feature dimension.")
        if any(label not in (0, 1) for label in validation_y):
            raise ValueError("MLP validation labels must be encoded as zero or one.")

    hidden_layers = [int(width) for width in hidden_layers]
    layer_widths = [len(X_data[0])] + hidden_layers + [1]
    random_state = [seed % (2 ** 32)]
    weights = []
    biases = []
    for layer_index in range(len(layer_widths) - 1):
        input_width = layer_widths[layer_index]
        output_width = layer_widths[layer_index + 1]
        scale = sqrt(2.0 / input_width) if layer_index < len(hidden_layers) else sqrt(1.0 / input_width)
        layer_weights = []
        for _ in range(input_width):
            weight_row = []
            for _ in range(output_width):
                random_state[0] = (1664525 * random_state[0] + 1013904223) % (2 ** 32)
                weight_row.append((2.0 * random_state[0] / (2 ** 32) - 1.0) * scale)
            layer_weights.append(weight_row)
        weights.append(layer_weights)
        biases.append([0.0] * output_width)

    batch_norm = [
        {
            "gamma": [1.0] * width,
            "beta": [0.0] * width,
            "running_mean": [0.0] * width,
            "running_variance": [1.0] * width,
            "momentum": batch_norm_momentum,
            "epsilon": batch_norm_epsilon
        }
        for width in hidden_layers
    ]
    model = {
        "weights": weights,
        "biases": biases,
        "hidden_layers": hidden_layers,
        "batch_normalization": bool(batch_normalization),
        "batch_norm": batch_norm,
        "dropout_rate": float(dropout_rate),
        "regularization": float(regularization),
        "input_features": len(X_data[0]),
        "training_seed": seed
    }
    loss_history = []
    validation_loss_history = []
    activation_variance_history = []
    normalization_variance_history = []
    sample_count = len(X_data)

    for epoch_index in range(epochs):
        epoch_state = (seed + epoch_index * 104729) % (2 ** 32)
        shuffled_indices = deterministic_shuffle(list(range(sample_count)), seed=epoch_state)
        epoch_loss = 0.0
        epoch_activation_variances = []
        epoch_normalized_variances = []
        for batch_start in range(0, sample_count, batch_size):
            batch_indices = shuffled_indices[batch_start:batch_start + batch_size]
            X_batch = [X_data[index] for index in batch_indices]
            y_batch = [y_data[index] for index in batch_indices]
            dropout_state = [random_state[0]]
            probabilities, layer_inputs, hidden_cache, activation_variances = _mlp_forward_batch(
                X_batch, model, training=True, random_state=dropout_state
            )
            random_state[0] = dropout_state[0]
            epoch_activation_variances.extend(activation_variances)
            if batch_normalization:
                for layer_cache in hidden_cache:
                    normalized = layer_cache["normalized"]
                    if normalized:
                        feature_count = len(normalized[0])
                        epoch_normalized_variances.extend(
                            sum(normalized[row_index][feature_index] ** 2
                                for row_index in range(len(normalized))) / len(normalized)
                            for feature_index in range(feature_count)
                        )

            clipped_probabilities = [
                min(max(probability, 1e-12), 1.0 - 1e-12)
                for probability in probabilities
            ]
            epoch_loss += sum(
                -target * log(probability) - (1 - target) * log(1.0 - probability)
                for target, probability in zip(y_batch, clipped_probabilities)
            )

            output_gradient = [[
                (probabilities[row_index] - y_batch[row_index]) / len(batch_indices)
            ] for row_index in range(len(batch_indices))]
            layer_gradients = [None] * len(weights)
            layer_gradients[-1] = output_gradient
            for layer_index in range(len(hidden_layers) - 1, -1, -1):
                next_weights = weights[layer_index + 1]
                next_gradient = layer_gradients[layer_index + 1]
                hidden_width = hidden_layers[layer_index]
                upstream_gradient = [
                    [
                        sum(next_weights[unit_index][output_index] * next_gradient[row_index][output_index]
                            for output_index in range(len(next_gradient[row_index])))
                        for unit_index in range(hidden_width)
                    ]
                    for row_index in range(len(batch_indices))
                ]
                cache = hidden_cache[layer_index]
                gradient_after_relu = [
                    [
                        upstream_gradient[row_index][unit_index]
                        * cache["dropout_scales"][row_index][unit_index]
                        if cache["batch_norm_values"][row_index][unit_index] > 0.0 else 0.0
                        for unit_index in range(hidden_width)
                    ]
                    for row_index in range(len(batch_indices))
                ]
                if batch_normalization:
                    normalization = batch_norm[layer_index]
                    d_gamma = [
                        sum(gradient_after_relu[row_index][unit_index]
                            * cache["normalized"][row_index][unit_index]
                            for row_index in range(len(batch_indices)))
                        for unit_index in range(hidden_width)
                    ]
                    d_beta = [
                        sum(gradient_after_relu[row_index][unit_index]
                            for row_index in range(len(batch_indices)))
                        for unit_index in range(hidden_width)
                    ]
                    dx = [[0.0] * hidden_width for _ in batch_indices]
                    for unit_index in range(hidden_width):
                        centered = [
                            cache["preactivations"][row_index][unit_index] - cache["means"][unit_index]
                            for row_index in range(len(batch_indices))
                        ]
                        dxhat = [
                            gradient_after_relu[row_index][unit_index] * normalization["gamma"][unit_index]
                            for row_index in range(len(batch_indices))
                        ]
                        variance_gradient = (
                            -0.5
                            * sum(dxhat[row_index] * centered[row_index] for row_index in range(len(batch_indices)))
                            * cache["inverse_std"][unit_index] ** 3
                        )
                        mean_gradient = (
                            -sum(dxhat) * cache["inverse_std"][unit_index]
                            + variance_gradient
                            * (-2.0 * sum(centered) / len(batch_indices))
                        )
                        for row_index in range(len(batch_indices)):
                            dx[row_index][unit_index] = (
                                dxhat[row_index] * cache["inverse_std"][unit_index]
                                + variance_gradient * 2.0 * centered[row_index] / len(batch_indices)
                                + mean_gradient / len(batch_indices)
                            )
                    for unit_index in range(hidden_width):
                        normalization["gamma"][unit_index] -= learning_rate * d_gamma[unit_index]
                        normalization["beta"][unit_index] -= learning_rate * d_beta[unit_index]
                    hidden_gradient = dx
                else:
                    hidden_gradient = gradient_after_relu
                layer_gradients[layer_index] = hidden_gradient

            for layer_index in range(len(weights)):
                input_values = layer_inputs[layer_index]
                output_width = len(weights[layer_index][0])
                input_width = len(weights[layer_index])
                gradient = layer_gradients[layer_index]
                for input_index in range(input_width):
                    for output_index in range(output_width):
                        gradient_value = sum(
                            input_values[row_index][input_index] * gradient[row_index][output_index]
                            for row_index in range(len(batch_indices))
                        )
                        weights[layer_index][input_index][output_index] -= learning_rate * (
                            gradient_value + regularization * weights[layer_index][input_index][output_index]
                        )
                for output_index in range(output_width):
                    biases[layer_index][output_index] -= learning_rate * sum(
                        gradient[row_index][output_index]
                        for row_index in range(len(batch_indices))
                    )

        loss_history.append(epoch_loss / sample_count)
        if validation_data is not None:
            validation_probabilities, _, _, _ = _mlp_forward_batch(
                validation_X, model, training=False, random_state=None
            )
            validation_loss = 0.0
            for label, probability in zip(validation_y, validation_probabilities):
                clipped_probability = min(max(probability, 1e-12), 1.0 - 1e-12)
                validation_loss += (
                    -label * log(clipped_probability)
                    - (1 - label) * log(1.0 - clipped_probability)
                )
            validation_loss_history.append(validation_loss / len(validation_y))
        activation_variance_history.append(
            sum(epoch_activation_variances) / len(epoch_activation_variances)
            if epoch_activation_variances else 0.0
        )
        normalization_variance_history.append(
            sum(epoch_normalized_variances) / len(epoch_normalized_variances)
            if epoch_normalized_variances else None
        )

    model["loss_history"] = loss_history
    model["training_loss_history"] = loss_history[:]
    model["validation_loss_history"] = validation_loss_history
    model["best_validation_epoch"] = (
        min(range(len(validation_loss_history)), key=validation_loss_history.__getitem__) + 1
        if validation_loss_history else None
    )
    model["best_validation_loss"] = (
        min(validation_loss_history) if validation_loss_history else None
    )
    model["activation_variance_history"] = activation_variance_history
    model["normalization_variance_history"] = normalization_variance_history
    model["epochs"] = epochs
    return model


def train_manual_mlp_with_history(
    X_data,
    y_data,
    X_validation,
    y_validation,
    **training_options
):
    return train_manual_mlp(
        X_data,
        y_data,
        validation_data=(X_validation, y_validation),
        **training_options
    )


def predict_manual_mlp(X_data, model):
    if not X_data:
        return [], []
    if any(len(row) != model["input_features"] for row in X_data):
        raise ValueError("MLP prediction rows must match the model input dimension.")
    probabilities = []
    for row in X_data:
        batch_probabilities, _, _, _ = _mlp_forward_batch(
            [row], model, training=False, random_state=None
        )
        probabilities.append(batch_probabilities[0])
    predictions = [1 if probability >= 0.5 else 0 for probability in probabilities]
    return predictions, probabilities


def solve_linear_system_partial_pivot(matrix, vector):
    if not matrix or len(matrix) != len(vector):
        raise ValueError("Linear-system solve requires a non-empty square matrix and matching vector.")
    size = len(vector)
    augmented = [matrix[row_index][:] + [float(vector[row_index])] for row_index in range(size)]
    for pivot_index in range(size):
        best_row = max(
            range(pivot_index, size),
            key=lambda row_index: abs(augmented[row_index][pivot_index])
        )
        if abs(augmented[best_row][pivot_index]) < 1e-14:
            raise ValueError("Linear system is singular or ill-conditioned.")
        augmented[pivot_index], augmented[best_row] = augmented[best_row], augmented[pivot_index]
        pivot_value = augmented[pivot_index][pivot_index]
        for column_index in range(pivot_index, size + 1):
            augmented[pivot_index][column_index] /= pivot_value
        for row_index in range(size):
            if row_index == pivot_index:
                continue
            multiplier = augmented[row_index][pivot_index]
            if multiplier:
                for column_index in range(pivot_index, size + 1):
                    augmented[row_index][column_index] -= (
                        multiplier * augmented[pivot_index][column_index]
                    )
    return [augmented[row_index][size] for row_index in range(size)]


def _mlp_configuration_vector(configuration):
    widths = list(configuration["hidden_layers"])[:3]
    widths.extend([0] * (3 - len(widths)))
    learning_rate_position = log(configuration["learning_rate"] / 0.01) / log(8.0)
    return (
        [width / 64.0 for width in widths]
        + [len(configuration["hidden_layers"]) / 3.0]
        + [configuration["dropout_rate"] / 0.35]
        + [learning_rate_position]
        + [(configuration["batch_size"] - 16.0) / 16.0]
    )


def _mlp_gp_kernel(first_vector, second_vector, length_scale=0.55):
    squared_distance = sum(
        (first_value - second_value) ** 2
        for first_value, second_value in zip(first_vector, second_vector)
    )
    return exp(-0.5 * squared_distance / (length_scale ** 2))


def _mlp_gp_posterior(candidate_vector, observed_vectors, observed_scores, noise=1e-5):
    prior_mean = 0.5
    prior_variance = 1.0
    if not observed_vectors:
        expected_improvement = max(0.0, prior_mean - 0.5)
        return prior_mean, sqrt(prior_variance), expected_improvement
    covariance = [
        [
            _mlp_gp_kernel(first, second) + (noise if row_index == column_index else 0.0)
            for column_index, second in enumerate(observed_vectors)
        ]
        for row_index, first in enumerate(observed_vectors)
    ]
    centered_scores = [score - prior_mean for score in observed_scores]
    alpha = solve_linear_system_partial_pivot(covariance, centered_scores)
    cross_covariance = [
        _mlp_gp_kernel(candidate_vector, observed)
        for observed in observed_vectors
    ]
    posterior_mean = prior_mean + sum(
        cross_covariance[index] * alpha[index]
        for index in range(len(alpha))
    )
    covariance_projection = solve_linear_system_partial_pivot(covariance, cross_covariance)
    posterior_variance = max(
        1e-12,
        _mlp_gp_kernel(candidate_vector, candidate_vector)
        - sum(cross_covariance[index] * covariance_projection[index]
              for index in range(len(covariance_projection)))
    )
    posterior_std = sqrt(posterior_variance)
    best_observed = max(observed_scores)
    improvement = posterior_mean - best_observed - 0.01
    z_score = improvement / posterior_std
    normal_cdf = 0.5 * (1.0 + erf(z_score / sqrt(2.0)))
    normal_density = exp(-0.5 * z_score ** 2) / sqrt(2.0 * pi)
    expected_improvement = max(
        0.0,
        improvement * normal_cdf + posterior_std * normal_density
    )
    return posterior_mean, posterior_std, expected_improvement


def manual_bayesian_optimize_mlp(
    train_rows,
    feature_names,
    n_init=4,
    n_iter=8,
    k_folds=5,
    seed=42,
    cv_epochs=12,
    final_epochs=70
):
    if not train_rows or not feature_names:
        raise ValueError("Bayesian MLP search requires training rows and at least one feature.")
    if n_init < 1 or n_iter < 0 or k_folds < 2 or cv_epochs < 1 or final_epochs < 1:
        raise ValueError("Bayesian search iteration, fold, and epoch settings are invalid.")
    topology_space = [[16], [32], [32, 16], [64, 32], [64, 32, 16]]
    dropout_space = [0.0, 0.15, 0.25, 0.35]
    learning_rate_space = [0.01, 0.03, 0.05, 0.08]
    batch_size_space = [16, 32]
    candidates = []
    for topology in topology_space:
        for dropout_value in dropout_space:
            for learning_rate in learning_rate_space:
                for candidate_batch_size in batch_size_space:
                    candidates.append({
                        "hidden_layers": topology[:],
                        "dropout_rate": dropout_value,
                        "learning_rate": learning_rate,
                        "batch_size": candidate_batch_size,
                        "batch_normalization": True,
                        "regularization": 0.0005
                    })
    if n_init + n_iter > len(candidates):
        raise ValueError("Bayesian search requests more evaluations than the finite candidate space.")

    folds = create_stratified_k_folds(train_rows, k=k_folds, seed=seed)
    candidate_vectors = [_mlp_configuration_vector(candidate) for candidate in candidates]
    selection_state = seed % (2 ** 32)
    initial_indices = []
    while len(initial_indices) < n_init:
        selection_state = (1664525 * selection_state + 1013904223) % (2 ** 32)
        candidate_index = selection_state % len(candidates)
        if candidate_index not in initial_indices:
            initial_indices.append(candidate_index)
    selected_indices = []
    observed_vectors = []
    observed_accuracies = []
    trajectory = []

    for evaluation_index in range(n_init + n_iter):
        if evaluation_index < n_init:
            candidate_index = initial_indices[evaluation_index]
        else:
            acquisition_candidates = []
            for candidate_index in range(len(candidates)):
                if candidate_index in selected_indices:
                    continue
                posterior_mean, posterior_std, expected_improvement = _mlp_gp_posterior(
                    candidate_vectors[candidate_index],
                    observed_vectors,
                    observed_accuracies
                )
                acquisition_candidates.append((
                    expected_improvement,
                    posterior_mean,
                    posterior_std,
                    candidate_index
                ))
            _, selected_mean, selected_std, candidate_index = max(
                acquisition_candidates,
                key=lambda item: (item[0], -item[3])
            )
            selected_ei = max(item[0] for item in acquisition_candidates)

        if evaluation_index < n_init:
            selected_mean, selected_std, selected_ei = _mlp_gp_posterior(
                candidate_vectors[candidate_index],
                observed_vectors,
                observed_accuracies
            )
        configuration = candidates[candidate_index]
        fold_accuracies = []
        fold_f1_scores = []
        for fold_index, validation_indices in enumerate(folds):
            validation_index_set = set(validation_indices)
            fold_train_rows = [
                train_rows[index]
                for index in range(len(train_rows))
                if index not in validation_index_set
            ]
            fold_validation_rows = [train_rows[index] for index in validation_indices]
            X_fold_train, y_fold_train = extract_xy(fold_train_rows, feature_names)
            X_fold_validation, y_fold_validation = extract_xy(fold_validation_rows, feature_names)
            fold_model = train_manual_mlp(
                X_fold_train,
                y_fold_train,
                hidden_layers=configuration["hidden_layers"],
                learning_rate=configuration["learning_rate"],
                batch_size=configuration["batch_size"],
                epochs=cv_epochs,
                batch_normalization=True,
                dropout_rate=configuration["dropout_rate"],
                regularization=configuration["regularization"],
                seed=seed + evaluation_index * 101 + fold_index
            )
            fold_predictions, _ = predict_manual_mlp(X_fold_validation, fold_model)
            fold_metrics = compute_classification_metrics(y_fold_validation, fold_predictions)
            fold_accuracies.append(fold_metrics["accuracy"])
            fold_f1_scores.append(fold_metrics["f1_score"])

        mean_accuracy = calc_mean(fold_accuracies)
        mean_f1 = calc_mean(fold_f1_scores)
        selected_indices.append(candidate_index)
        observed_vectors.append(candidate_vectors[candidate_index])
        observed_accuracies.append(mean_accuracy)
        record = {
            "iteration": evaluation_index + 1,
            "phase": "initial" if evaluation_index < n_init else "acquisition",
            "hidden_layers": configuration["hidden_layers"][:],
            "dropout_rate": configuration["dropout_rate"],
            "learning_rate": configuration["learning_rate"],
            "batch_size": configuration["batch_size"],
            "predicted_mean": selected_mean,
            "predicted_std": selected_std,
            "expected_improvement": selected_ei,
            "cv_accuracy": mean_accuracy,
            "cv_f1_score": mean_f1,
            "fold_accuracies": fold_accuracies,
            "fold_f1_scores": fold_f1_scores,
            "candidate_index": candidate_index
        }
        trajectory.append(record)

    best_record = max(
        trajectory,
        key=lambda record: (record["cv_accuracy"], record["cv_f1_score"], -record["iteration"])
    )
    best_configuration = {
        "hidden_layers": best_record["hidden_layers"][:],
        "dropout_rate": best_record["dropout_rate"],
        "learning_rate": best_record["learning_rate"],
        "batch_size": best_record["batch_size"],
        "batch_normalization": True,
        "regularization": 0.0005
    }
    X_train, y_train = extract_xy(train_rows, feature_names)
    tuned_model = train_manual_mlp(
        X_train,
        y_train,
        hidden_layers=best_configuration["hidden_layers"],
        learning_rate=best_configuration["learning_rate"],
        batch_size=best_configuration["batch_size"],
        epochs=final_epochs,
        batch_normalization=True,
        dropout_rate=best_configuration["dropout_rate"],
        regularization=best_configuration["regularization"],
        seed=seed + 9001
    )
    return {
        "trajectory": trajectory,
        "best_configuration": best_configuration,
        "best_cv_accuracy": best_record["cv_accuracy"],
        "best_cv_f1_score": best_record["cv_f1_score"],
        "candidate_count": len(candidates),
        "evaluations": len(trajectory),
        "initial_evaluations": n_init,
        "acquisition_evaluations": n_iter,
        "folds": folds,
        "best_model": tuned_model
    }


def _metric_specificity(metrics):
    return metrics["tn"] / (metrics["tn"] + metrics["fp"]) if metrics["tn"] + metrics["fp"] else 0.0


def compare_boundary_models(train_rows, test_rows, model_features, rbf_model, knn_tree, knn_k, cart_model):
    X_test, y_test = extract_xy(test_rows, model_features)
    started_at = perf_counter()
    svm_predictions, _, _ = predict_manual_kernel_svm(X_test, rbf_model)
    svm_seconds = perf_counter() - started_at
    started_at = perf_counter()
    knn_predictions, _ = predict_manual_knn(X_test, knn_tree, knn_k)
    knn_seconds = perf_counter() - started_at
    started_at = perf_counter()
    cart_predictions = predict_tree_rows(cart_model, test_rows)
    cart_seconds = perf_counter() - started_at
    comparisons = []
    for model_name, predictions, elapsed, interpretability, latency_profile in [
        ("RBF Kernel SVM", svm_predictions, svm_seconds, "Low: nonlinear margin is difficult to explain directly.", "Kernel evaluations scale with support-vector count."),
        ("Optimal KD-Tree k-NN", knn_predictions, knn_seconds, "Moderate: local neighbors and distances are inspectable.", "Query cost depends on tree pruning and feature dimension."),
        ("CART Decision Tree", cart_predictions, cart_seconds, "High: explicit feature thresholds form a readable path.", "Typically low for a shallow tree.")
    ]:
        metrics = compute_classification_metrics(y_test, predictions)
        comparisons.append({
            "model": model_name,
            "accuracy": metrics["accuracy"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "specificity": _metric_specificity(metrics),
            "f1_score": metrics["f1_score"],
            "inference_seconds": elapsed,
            "inference_microseconds_per_row": elapsed * 1e6 / len(X_test) if X_test else 0.0,
            "interpretability": interpretability,
            "latency_profile": latency_profile,
            "confusion": metrics
        })
    return comparisons


def _select_stacking_xgb_parameters(train_rows, feature_names, seed=42, k_folds=3):
    parameter_candidates = [
        {"n_rounds": 20, "learning_rate": 0.10, "max_depth": 1, "reg_lambda": 1.5, "gamma_reg": 0.05},
        {"n_rounds": 30, "learning_rate": 0.15, "max_depth": 2, "reg_lambda": 1.5, "gamma_reg": 0.05},
        {"n_rounds": 40, "learning_rate": 0.10, "max_depth": 2, "reg_lambda": 2.0, "gamma_reg": 0.10}
    ]
    folds = create_stratified_k_folds(train_rows, k=k_folds, seed=seed)
    ranked_candidates = []
    for candidate in parameter_candidates:
        fold_accuracies = []
        fold_f1_scores = []
        for fold_index, validation_indices in enumerate(folds):
            validation_index_set = set(validation_indices)
            fold_train_rows = [
                train_rows[index]
                for index in range(len(train_rows))
                if index not in validation_index_set
            ]
            fold_validation_rows = [train_rows[index] for index in validation_indices]
            X_fold_train, y_fold_train = extract_xy(fold_train_rows, feature_names)
            X_fold_validation, y_fold_validation = extract_xy(fold_validation_rows, feature_names)
            base_score, boosters, learning_rate, _ = train_manual_xgboost(
                X_fold_train,
                y_fold_train,
                feature_names,
                n_rounds=candidate["n_rounds"],
                learning_rate=candidate["learning_rate"],
                max_depth=candidate["max_depth"],
                reg_lambda=candidate["reg_lambda"],
                gamma_reg=candidate["gamma_reg"]
            )
            fold_predictions, _ = predict_manual_xgboost(
                X_fold_validation, base_score, boosters, learning_rate
            )
            fold_metrics = compute_classification_metrics(
                [int(row["target"]) for row in fold_validation_rows],
                fold_predictions
            )
            fold_accuracies.append(fold_metrics["accuracy"])
            fold_f1_scores.append(fold_metrics["f1_score"])
        ranked_candidates.append((
            calc_mean(fold_accuracies),
            calc_mean(fold_f1_scores),
            candidate
        ))
    return max(ranked_candidates, key=lambda result: (result[0], result[1]))[2].copy()


def _fit_stacking_base_models(train_rows, feature_names, seed=42, mlp_epochs=24):
    X_train, y_train = extract_xy(train_rows, feature_names)
    decision_tree_trials = manual_grid_search_dt(train_rows, feature_names, k=3)
    selected_tree_parameters = decision_tree_trials[0]
    decision_tree_model = fit_decision_tree(
        train_rows,
        feature_names,
        max_depth=selected_tree_parameters["max_depth"],
        min_samples_split=selected_tree_parameters["min_samples_split"],
        criterion=selected_tree_parameters["criterion"]
    )
    random_forest, _ = train_random_forest(
        train_rows,
        feature_names,
        n_estimators=20,
        max_depth=4,
        min_samples_split=6,
        seed=seed
    )
    xgb_parameters = _select_stacking_xgb_parameters(
        train_rows, feature_names, seed=seed + 17, k_folds=3
    )
    xgb_base, xgb_trees, xgb_learning_rate, _ = train_manual_xgboost(
        X_train,
        y_train,
        feature_names,
        n_rounds=xgb_parameters["n_rounds"],
        learning_rate=xgb_parameters["learning_rate"],
        max_depth=xgb_parameters["max_depth"],
        reg_lambda=xgb_parameters["reg_lambda"],
        gamma_reg=xgb_parameters["gamma_reg"]
    )
    rbf_svm = train_manual_kernel_svm(
        X_train,
        y_train,
        kernel="rbf",
        C=1.0,
        gamma_value=1.0 / len(feature_names),
        max_passes=10,
        max_iterations=6000
    )
    regularized_mlp = train_manual_mlp(
        X_train,
        y_train,
        hidden_layers=[32, 16],
        learning_rate=0.03,
        batch_size=32,
        epochs=mlp_epochs,
        batch_normalization=True,
        dropout_rate=0.25,
        regularization=0.0005,
        seed=seed + 31
    )
    logistic_weights, logistic_bias, _ = train_logistic_regression(
        X_train, y_train, learning_rate=0.08, epochs=700
    )
    return {
        "logistic_regression": {
            "weights": logistic_weights,
            "bias": logistic_bias
        },
        "decision_tree": decision_tree_model,
        "decision_tree_parameters": selected_tree_parameters,
        "random_forest": random_forest,
        "xgboost": {
            "base_score": xgb_base,
            "boosters": xgb_trees,
            "learning_rate": xgb_learning_rate,
            "parameters": xgb_parameters
        },
        "rbf_svm": rbf_svm,
        "regularized_mlp": regularized_mlp
    }


def _stacking_base_probabilities(X_data, feature_names, base_models):
    _, logistic_probabilities = predict_logistic_regression(
        X_data,
        base_models["logistic_regression"]["weights"],
        base_models["logistic_regression"]["bias"]
    )
    row_dicts = [
        {feature_names[index]: row[index] for index in range(len(feature_names))}
        for row in X_data
    ]
    tree_probabilities = [
        predict_tree_probability_row(base_models["decision_tree"], row)
        for row in row_dicts
    ]
    _, forest_probabilities = predict_random_forest(
        base_models["random_forest"], row_dicts
    )
    xgb = base_models["xgboost"]
    _, xgb_probabilities = predict_manual_xgboost(
        X_data, xgb["base_score"], xgb["boosters"], xgb["learning_rate"]
    )
    _, _, svm_probabilities = predict_manual_kernel_svm(
        X_data, base_models["rbf_svm"]
    )
    _, mlp_probabilities = predict_manual_mlp(
        X_data, base_models["regularized_mlp"]
    )
    return {
        "Logistic Regression": logistic_probabilities,
        "Tuned CART Decision Tree": tree_probabilities,
        "Random Forest": forest_probabilities,
        "Tuned XGBoost": xgb_probabilities,
        "RBF Kernel SVM": svm_probabilities,
        "Regularized MLP": mlp_probabilities
    }


def train_manual_meta_logistic_regression(
    X_data,
    y_data,
    learning_rate=0.2,
    epochs=1400,
    regularization=0.02
):
    if not X_data or len(X_data) != len(y_data):
        raise ValueError("Meta-learner training requires equally sized, non-empty features and labels.")
    if any(len(row) != len(X_data[0]) for row in X_data):
        raise ValueError("Meta-feature rows must have consistent dimensions.")
    if len(set(y_data)) != 2 or any(label not in (0, 1) for label in y_data):
        raise ValueError("Meta-learner training requires both binary target classes.")
    if learning_rate <= 0 or epochs < 1 or regularization < 0:
        raise ValueError("Meta-learner optimization settings are invalid.")
    feature_count = len(X_data[0])
    sample_count = len(X_data)
    weights = [0.0] * feature_count
    bias = 0.0
    loss_history = []
    for _ in range(epochs):
        weight_gradient = [0.0] * feature_count
        bias_gradient = 0.0
        total_loss = 0.0
        for row, target in zip(X_data, y_data):
            probability = sigmoid_fn(bias + sum(
                weights[index] * row[index] for index in range(feature_count)
            ))
            clipped_probability = min(max(probability, 1e-12), 1.0 - 1e-12)
            total_loss += (
                -target * log(clipped_probability)
                - (1 - target) * log(1.0 - clipped_probability)
            )
            error = probability - target
            for feature_index in range(feature_count):
                weight_gradient[feature_index] += error * row[feature_index]
            bias_gradient += error
        for feature_index in range(feature_count):
            gradient = weight_gradient[feature_index] / sample_count + regularization * weights[feature_index]
            weights[feature_index] -= learning_rate * gradient
        bias -= learning_rate * bias_gradient / sample_count
        loss_history.append(
            total_loss / sample_count
            + regularization * sum(weight ** 2 for weight in weights) / 2.0
        )
    return weights, bias, loss_history


def train_manual_stacking_ensemble(
    train_rows,
    feature_names,
    n_folds=5,
    seed=42,
    fold_mlp_epochs=24,
    final_mlp_epochs=60
):
    if not train_rows or not feature_names:
        raise ValueError("Stacking requires non-empty training rows and feature names.")
    if n_folds < 2:
        raise ValueError("Stacking requires at least two stratified folds.")
    folds = create_stratified_k_folds(train_rows, k=n_folds, seed=seed)
    X_train, y_train = extract_xy(train_rows, feature_names)
    model_names = [
        "Logistic Regression",
        "Tuned CART Decision Tree",
        "Random Forest",
        "Tuned XGBoost",
        "RBF Kernel SVM",
        "Regularized MLP"
    ]
    oof_meta_features = [[None] * len(model_names) for _ in train_rows]
    oof_fold_index = [None] * len(train_rows)
    fold_audit = []
    fold_hyperparameters = []
    fold_base_metrics = []
    for fold_index, validation_indices in enumerate(folds):
        validation_index_set = set(validation_indices)
        training_indices = [
            index for index in range(len(train_rows))
            if index not in validation_index_set
        ]
        if validation_index_set.intersection(training_indices):
            raise RuntimeError("Stacking fold audit found training/validation overlap.")
        fold_train_rows = [train_rows[index] for index in training_indices]
        fold_validation_rows = [train_rows[index] for index in validation_indices]
        fold_models = _fit_stacking_base_models(
            fold_train_rows,
            feature_names,
            seed=seed + fold_index * 1009,
            mlp_epochs=fold_mlp_epochs
        )
        X_validation, _ = extract_xy(fold_validation_rows, feature_names)
        fold_probability_map = _stacking_base_probabilities(
            X_validation, feature_names, fold_models
        )
        validation_labels = [int(row["target"]) for row in fold_validation_rows]
        fold_metrics = {}
        for model_name in model_names:
            fold_predictions = [
                1 if probability >= 0.5 else 0
                for probability in fold_probability_map[model_name]
            ]
            fold_metrics[model_name] = compute_classification_metrics(
                validation_labels, fold_predictions
            )
        fold_base_metrics.append(fold_metrics)
        for validation_offset, row_index in enumerate(validation_indices):
            if oof_fold_index[row_index] is not None:
                raise RuntimeError("A training row received more than one OOF prediction.")
            oof_fold_index[row_index] = fold_index
            oof_meta_features[row_index] = [
                fold_probability_map[model_name][validation_offset]
                for model_name in model_names
            ]
        fold_audit.append({
            "fold": fold_index + 1,
            "training_rows": len(training_indices),
            "validation_rows": len(validation_indices),
            "train_validation_overlap": len(validation_index_set.intersection(training_indices)),
            "validation_indices": validation_indices[:]
        })
        fold_hyperparameters.append({
            "fold": fold_index + 1,
            "decision_tree": fold_models["decision_tree_parameters"],
            "xgboost": fold_models["xgboost"]["parameters"]
        })
    if any(fold_index is None for fold_index in oof_fold_index):
        raise RuntimeError("Stacking failed to generate an OOF prediction for every training row.")
    if any(any(value is None for value in row) for row in oof_meta_features):
        raise RuntimeError("Stacking generated incomplete OOF meta-features.")

    meta_weights, meta_bias, meta_loss = train_manual_meta_logistic_regression(
        oof_meta_features,
        y_train,
        learning_rate=0.2,
        epochs=1400,
        regularization=0.02
    )
    oof_meta_probabilities = [
        sigmoid_fn(
            meta_bias + sum(
                meta_weights[index] * row[index]
                for index in range(len(meta_weights))
            )
        )
        for row in oof_meta_features
    ]
    ordered_oof_probabilities = sorted(set(oof_meta_probabilities))
    threshold_candidates = {0.0, 0.5, 1.0}
    for probability_index in range(len(ordered_oof_probabilities) - 1):
        threshold_candidates.add(
            (ordered_oof_probabilities[probability_index]
             + ordered_oof_probabilities[probability_index + 1]) / 2.0
        )
    threshold_results = []
    for threshold in threshold_candidates:
        threshold_predictions = [
            1 if probability >= threshold else 0
            for probability in oof_meta_probabilities
        ]
        threshold_metrics = compute_classification_metrics(y_train, threshold_predictions)
        threshold_results.append((
            threshold_metrics["f1_score"],
            threshold_metrics["accuracy"],
            -abs(threshold - 0.5),
            threshold,
            threshold_metrics
        ))
    _, _, _, decision_threshold, threshold_training_metrics = max(threshold_results)
    full_base_models = _fit_stacking_base_models(
        train_rows,
        feature_names,
        seed=seed + 5003,
        mlp_epochs=final_mlp_epochs
    )
    return {
        "model_names": model_names,
        "feature_names": feature_names[:],
        "oof_meta_features": oof_meta_features,
        "oof_fold_index": oof_fold_index,
        "fold_audit": fold_audit,
        "fold_hyperparameters": fold_hyperparameters,
        "fold_base_metrics": fold_base_metrics,
        "meta_weights": meta_weights,
        "meta_bias": meta_bias,
        "meta_loss_history": meta_loss,
        "decision_threshold": decision_threshold,
        "threshold_training_metrics": threshold_training_metrics,
        "base_models": full_base_models,
        "fold_count": n_folds,
        "training_row_count": len(train_rows),
        "out_of_fold_only": True
    }


def predict_manual_stacking_ensemble(X_data, model):
    if not X_data:
        return [], []
    if any(len(row) != len(model["feature_names"]) for row in X_data):
        raise ValueError("Stacking prediction rows must match the fitted feature dimension.")
    base_probability_map = predict_manual_stacking_base_probabilities(X_data, model)
    meta_probabilities = []
    for row_index in range(len(X_data)):
        meta_features = [
            base_probability_map[name][row_index]
            for name in model["model_names"]
        ]
        meta_probabilities.append(sigmoid_fn(
            model["meta_bias"]
            + sum(
                model["meta_weights"][feature_index] * meta_features[feature_index]
                for feature_index in range(len(meta_features))
            )
        ))
    predictions = [
        1 if probability >= model["decision_threshold"] else 0
        for probability in meta_probabilities
    ]
    return predictions, meta_probabilities


def predict_manual_stacking_base_probabilities(X_data, model):
    if not X_data:
        return {name: [] for name in model["model_names"]}
    if any(len(row) != len(model["feature_names"]) for row in X_data):
        raise ValueError("Stacking base predictions must match the fitted feature dimension.")
    return _stacking_base_probabilities(
        X_data, model["feature_names"], model["base_models"]
    )


def build_training_holdout_benchmark(y_train, y_test, model_entries):
    benchmark_rows = []
    for model_name, train_predictions, test_predictions, test_probabilities in model_entries:
        train_metrics = compute_classification_metrics(y_train, train_predictions)
        test_metrics = compute_classification_metrics(y_test, test_predictions)
        roc_result = compute_manual_roc_auc(y_test, test_probabilities)
        benchmark_rows.append({
            "model": model_name,
            "train_accuracy": train_metrics["accuracy"],
            "test_accuracy": test_metrics["accuracy"],
            "generalization_gap": train_metrics["accuracy"] - test_metrics["accuracy"],
            "precision": test_metrics["precision"],
            "recall": test_metrics["recall"],
            "f1_score": test_metrics["f1_score"],
            "auc": roc_result["auc"],
            "train_metrics": train_metrics,
            "test_metrics": test_metrics
        })
    return benchmark_rows


def run_full_pipeline(filepath="data/processed.cleveland.data"):
    raw_rows = load_raw_dataset(filepath)

    # 24 Aug: Imputation
    clean_rows = copy_rows(raw_rows)
    ca_rep = impute_column(clean_rows, "ca", "median")
    thal_rep = impute_column(clean_rows, "thal", "mode")

    # 25 Aug: Deduplication & Categorical Encoding
    unique_rows = remove_duplicate_rows(clean_rows)
    encoded_rows, unseen_lookup = encode_categorical_columns(unique_rows, CATEGORY_MAPS)

    # 26 Aug: Risk Factor, One-Hot, Scaling
    featured_rows, risk_ref = engineer_risk_factor(encoded_rows)
    known_cats = fit_one_hot_categories(featured_rows, MULTI_CAT_COLUMNS)
    onehot_rows, _, _ = transform_one_hot(featured_rows, known_cats)
    zscore_rows, _ = apply_manual_scaling(onehot_rows, "z_score")
    minmax_rows, _ = apply_manual_scaling(onehot_rows, "min_max")
    robust_rows, _ = apply_manual_scaling(onehot_rows, "robust")

    # 02 Nov: Feature Importance, VIF, Outlier Handling
    pred_feats_02nov = [
        "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
        "thalach", "exang", "oldpeak", "slope", "ca", "thal", "risk_factor"
    ]
    dt_imp_02nov = {f: 0.0 for f in pred_feats_02nov}
    fit_decision_tree(featured_rows, pred_feats_02nov, 0, 4, 10, "gini", dt_imp_02nov)
    tot_imp_02 = sum(dt_imp_02nov.values())
    if tot_imp_02 > 0:
        for f in dt_imp_02nov:
            dt_imp_02nov[f] /= tot_imp_02

    vif_table = compute_vif_table(featured_rows)
    iqr_win_rows, iqr_bounds = apply_iqr_winsorization(featured_rows, SKEWED_FEATURES)
    pct_win_rows = apply_percentile_winsorization(featured_rows, SKEWED_FEATURES)
    log_tr_rows = apply_log1p_transformation(featured_rows, SKEWED_FEATURES)

    # 03 Nov: Final Cleaned Dataset, Stratified Split, Logistic Regression
    final_oh, _, _ = transform_one_hot(iqr_win_rows, known_cats)
    final_cleaned_rows, final_scaler_params = apply_manual_scaling(final_oh, "robust")
    train_rows, test_rows, tr_idx, te_idx = manual_stratified_split(final_cleaned_rows, 0.2, 42)
    model_features = [c for c in train_rows[0] if c != "target"]

    X_train, y_train = extract_xy(train_rows, model_features)
    X_test, y_test = extract_xy(test_rows, model_features)

    lr_w, lr_b, lr_loss = train_logistic_regression(X_train, y_train, 0.08, 800)
    lr_tr_p, _ = predict_logistic_regression(X_train, lr_w, lr_b)
    lr_te_p, lr_te_prob = predict_logistic_regression(X_test, lr_w, lr_b)
    lr_tr_m = compute_classification_metrics(y_train, lr_tr_p)
    lr_te_m = compute_classification_metrics(y_test, lr_te_p)

    # 26 Nov: Decision Tree, GridSearch CV, Confusion Matrices
    base_dt = fit_decision_tree(train_rows, model_features, 0, 4, 8, "gini")
    dt_tr_p = predict_tree_rows(base_dt, train_rows)
    dt_te_p = predict_tree_rows(base_dt, test_rows)
    dt_tr_m = compute_classification_metrics(y_train, dt_tr_p)
    dt_te_m = compute_classification_metrics(y_test, dt_te_p)

    grid_results = manual_grid_search_dt(train_rows, model_features, k=5)
    best_params = grid_results[0]
    tuned_dt = fit_decision_tree(
        train_rows, model_features, 0,
        best_params["max_depth"], best_params["min_samples_split"], best_params["criterion"]
    )
    tuned_dt_te_p = predict_tree_rows(tuned_dt, test_rows)
    tuned_dt_te_m = compute_classification_metrics(y_test, tuned_dt_te_p)

    # 30 Nov: Random Forest, XGBoost, 5-Fold Cross Validation
    rf_forest, rf_imp = train_random_forest(train_rows, model_features, 25, 4, 6, 42)
    rf_tr_p, _ = predict_random_forest(rf_forest, train_rows)
    rf_te_p, rf_te_prob = predict_random_forest(rf_forest, test_rows)
    rf_tr_m = compute_classification_metrics(y_train, rf_tr_p)
    rf_te_m = compute_classification_metrics(y_test, rf_te_p)

    xgb_base, xgb_trees, xgb_lr, xgb_imp = train_manual_xgboost(X_train, y_train, model_features, 35, 0.15, 2, 1.5, 0.05)
    xgb_tr_p, _ = predict_manual_xgboost(X_train, xgb_base, xgb_trees, xgb_lr)
    xgb_te_p, xgb_te_prob = predict_manual_xgboost(X_test, xgb_base, xgb_trees, xgb_lr)
    xgb_tr_m = compute_classification_metrics(y_train, xgb_tr_p)
    xgb_te_m = compute_classification_metrics(y_test, xgb_te_p)

    # 01 Dec: Manual XGBoost Random Search, ROC Analysis, and Soft-Margin SVM
    xgb_random_search_results = manual_random_search_xgb(
        train_rows,
        model_features,
        n_iter=12,
        k=5,
        seed=42
    )
    best_xgb_params = xgb_random_search_results[0]
    tuned_xgb_base, tuned_xgb_trees, tuned_xgb_lr, tuned_xgb_imp = train_manual_xgboost(
        X_train,
        y_train,
        model_features,
        n_rounds=best_xgb_params["n_rounds"],
        learning_rate=best_xgb_params["learning_rate"],
        max_depth=best_xgb_params["max_depth"],
        reg_lambda=best_xgb_params["reg_lambda"],
        gamma_reg=best_xgb_params["gamma_reg"]
    )
    tuned_xgb = {
        "base_score": tuned_xgb_base,
        "boosters": tuned_xgb_trees,
        "learning_rate": tuned_xgb_lr,
        "feature_importance": tuned_xgb_imp,
        "parameters": {
            "n_rounds": best_xgb_params["n_rounds"],
            "learning_rate": best_xgb_params["learning_rate"],
            "max_depth": best_xgb_params["max_depth"],
            "reg_lambda": best_xgb_params["reg_lambda"],
            "gamma_reg": best_xgb_params["gamma_reg"]
        }
    }
    tuned_xgb_train_predictions, tuned_xgb_train_probabilities = predict_manual_xgboost(
        X_train, tuned_xgb_base, tuned_xgb_trees, tuned_xgb_lr
    )
    tuned_xgb_test_predictions, tuned_xgb_test_probabilities = predict_manual_xgboost(
        X_test, tuned_xgb_base, tuned_xgb_trees, tuned_xgb_lr
    )
    tuned_xgb_train_metrics = compute_classification_metrics(y_train, tuned_xgb_train_predictions)
    tuned_xgb_test_metrics = compute_classification_metrics(y_test, tuned_xgb_test_predictions)

    svm_model = train_manual_svm(
        X_train,
        y_train,
        regularization=0.01,
        learning_rate=0.1,
        epochs=800,
        decay=0.002
    )
    svm_train_predictions, svm_train_margins, svm_train_probabilities = predict_manual_svm(
        X_train, svm_model
    )
    svm_test_predictions, svm_test_margins, svm_test_probabilities = predict_manual_svm(
        X_test, svm_model
    )
    svm_train_metrics = compute_classification_metrics(y_train, svm_train_predictions)
    svm_test_metrics = compute_classification_metrics(y_test, svm_test_predictions)

    # 02 Dec: Kernel SVM comparison, KD-Tree k-NN, and geometric elbow selection
    kernel_svm_models = {}
    kernel_svm_comparison = []
    kernel_svm_test_predictions = {}
    kernel_svm_test_margins = {}
    kernel_svm_test_probabilities = {}
    kernel_svm_roc_results = {}
    for model_name, kernel_name, kernel_options in [
        ("Linear Soft-Margin SVM", "linear", {}),
        ("Polynomial Kernel SVM", "poly", {"degree": 2, "coef0": 1.0}),
        ("RBF Kernel SVM", "rbf", {})
    ]:
        kernel_model = train_manual_kernel_svm(
            X_train,
            y_train,
            kernel=kernel_name,
            C=1.0,
            gamma_value=1.0 / len(model_features),
            **kernel_options
        )
        kernel_test_predictions, kernel_test_margins, kernel_test_probabilities = predict_manual_kernel_svm(
            X_test, kernel_model
        )
        kernel_test_metrics = compute_classification_metrics(y_test, kernel_test_predictions)
        kernel_roc = compute_manual_roc_auc(y_test, kernel_test_probabilities)
        kernel_svm_models[kernel_name] = kernel_model
        kernel_svm_test_predictions[kernel_name] = kernel_test_predictions
        kernel_svm_test_margins[kernel_name] = kernel_test_margins
        kernel_svm_test_probabilities[kernel_name] = kernel_test_probabilities
        kernel_svm_roc_results[kernel_name] = kernel_roc
        kernel_svm_comparison.append({
            "model": model_name,
            "kernel": kernel_name,
            "accuracy": kernel_test_metrics["accuracy"],
            "f1_score": kernel_test_metrics["f1_score"],
            "auc": kernel_roc["auc"],
            "support_vectors": kernel_model["support_vector_count"],
            "free_support_vectors": kernel_model["free_support_vector_count"],
            "bounded_support_vectors": kernel_model["bounded_support_vector_count"],
            "test_metrics": kernel_test_metrics,
            "roc": kernel_roc
        })

    knn_optimization = optimize_manual_knn(
        train_rows,
        test_rows,
        model_features,
        candidate_ks=[1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21],
        k_folds=5,
        seed=42
    )
    knn_kd_tree = knn_optimization["holdout_tree"]
    knn_test_predictions, knn_test_vote_details = predict_manual_knn(
        X_test,
        knn_kd_tree,
        knn_optimization["optimal_k"]
    )
    knn_test_metrics = compute_classification_metrics(y_test, knn_test_predictions)
    knn_test_probabilities = [
        detail["positive_probability"] for detail in knn_test_vote_details
    ]

    knn_parity_k = min(21, len(X_train))
    knn_parity_matches = 0
    for query_row in X_test:
        tree_neighbors = kd_tree_knn_search(knn_kd_tree, query_row, knn_parity_k)
        brute_force_neighbors = sorted(
            [
                {
                    "index": train_index,
                    "distance": calc_euclidean_distance(query_row, train_row),
                    "label": y_train[train_index]
                }
                for train_index, train_row in enumerate(X_train)
            ],
            key=lambda neighbor: (neighbor["distance"], neighbor["index"])
        )[:knn_parity_k]
        tree_signature = [(item["index"], item["distance"]) for item in tree_neighbors]
        brute_force_signature = [
            (item["index"], item["distance"]) for item in brute_force_neighbors
        ]
        if tree_signature != brute_force_signature:
            raise RuntimeError("KD-Tree nearest-neighbor results did not match brute-force search.")
        knn_parity_matches += 1
    knn_kd_tree_benchmark = {
        "queries_checked": len(X_test),
        "queries_matched": knn_parity_matches,
        "neighbors_per_query": knn_parity_k,
        "exact_parity": knn_parity_matches == len(X_test)
    }

    model_tradeoff_comparison = compare_boundary_models(
        train_rows,
        test_rows,
        model_features,
        kernel_svm_models["rbf"],
        knn_kd_tree,
        knn_optimization["optimal_k"],
        tuned_dt
    )
    boundary_analysis_2d = analyze_2d_decision_boundaries(
        train_rows,
        test_rows,
        model_features,
        knn_optimization["optimal_k"],
        grid_resolution=28
    )

    plain_mlp_model = train_manual_mlp(
        X_train,
        y_train,
        hidden_layers=[32, 16],
        learning_rate=0.03,
        batch_size=32,
        epochs=45,
        batch_normalization=False,
        dropout_rate=0.0,
        regularization=0.0005,
        seed=42
    )
    regularized_mlp_model = train_manual_mlp(
        X_train,
        y_train,
        hidden_layers=[32, 16],
        learning_rate=0.03,
        batch_size=32,
        epochs=45,
        batch_normalization=True,
        dropout_rate=0.25,
        regularization=0.0005,
        seed=42
    )
    plain_mlp_train_predictions, plain_mlp_train_probabilities = predict_manual_mlp(
        X_train, plain_mlp_model
    )
    plain_mlp_test_predictions, plain_mlp_test_probabilities = predict_manual_mlp(
        X_test, plain_mlp_model
    )
    regularized_mlp_train_predictions, regularized_mlp_train_probabilities = predict_manual_mlp(
        X_train, regularized_mlp_model
    )
    regularized_mlp_test_predictions, regularized_mlp_test_probabilities = predict_manual_mlp(
        X_test, regularized_mlp_model
    )
    plain_mlp_train_metrics = compute_classification_metrics(y_train, plain_mlp_train_predictions)
    plain_mlp_test_metrics = compute_classification_metrics(y_test, plain_mlp_test_predictions)
    regularized_mlp_train_metrics = compute_classification_metrics(
        y_train, regularized_mlp_train_predictions
    )
    regularized_mlp_test_metrics = compute_classification_metrics(
        y_test, regularized_mlp_test_predictions
    )
    mlp_diagnostics = {
        "Plain MLP": {
            "model": plain_mlp_model,
            "train_metrics": plain_mlp_train_metrics,
            "test_metrics": plain_mlp_test_metrics,
            "generalization_gap": plain_mlp_train_metrics["accuracy"] - plain_mlp_test_metrics["accuracy"],
            "train_probabilities": plain_mlp_train_probabilities,
            "test_probabilities": plain_mlp_test_probabilities
        },
        "MLP + BatchNorm + Dropout": {
            "model": regularized_mlp_model,
            "train_metrics": regularized_mlp_train_metrics,
            "test_metrics": regularized_mlp_test_metrics,
            "generalization_gap": (
                regularized_mlp_train_metrics["accuracy"] - regularized_mlp_test_metrics["accuracy"]
            ),
            "train_probabilities": regularized_mlp_train_probabilities,
            "test_probabilities": regularized_mlp_test_probabilities
        }
    }

    mlp_bayesian_search = manual_bayesian_optimize_mlp(
        train_rows,
        model_features,
        n_init=4,
        n_iter=8,
        k_folds=5,
        seed=42,
        cv_epochs=10,
        final_epochs=60
    )
    bayesian_mlp_model = mlp_bayesian_search["best_model"]
    bayesian_mlp_train_predictions, bayesian_mlp_train_probabilities = predict_manual_mlp(
        X_train, bayesian_mlp_model
    )
    bayesian_mlp_test_predictions, bayesian_mlp_test_probabilities = predict_manual_mlp(
        X_test, bayesian_mlp_model
    )
    bayesian_mlp_train_metrics = compute_classification_metrics(
        y_train, bayesian_mlp_train_predictions
    )
    bayesian_mlp_test_metrics = compute_classification_metrics(
        y_test, bayesian_mlp_test_predictions
    )
    mlp_diagnostics["Bayesian-Tuned Regularized MLP"] = {
        "model": bayesian_mlp_model,
        "train_metrics": bayesian_mlp_train_metrics,
        "test_metrics": bayesian_mlp_test_metrics,
        "generalization_gap": bayesian_mlp_train_metrics["accuracy"] - bayesian_mlp_test_metrics["accuracy"],
        "train_probabilities": bayesian_mlp_train_probabilities,
        "test_probabilities": bayesian_mlp_test_probabilities
    }

    mlp_curve_train_rows, mlp_curve_validation_rows, mlp_curve_train_indices, mlp_curve_validation_indices = (
        manual_stratified_split(train_rows, test_ratio=0.2, seed=314)
    )
    mlp_curve_X_train, mlp_curve_y_train = extract_xy(mlp_curve_train_rows, model_features)
    mlp_curve_X_validation, mlp_curve_y_validation = extract_xy(
        mlp_curve_validation_rows, model_features
    )
    plain_mlp_history_model = train_manual_mlp_with_history(
        mlp_curve_X_train,
        mlp_curve_y_train,
        mlp_curve_X_validation,
        mlp_curve_y_validation,
        hidden_layers=[32, 16],
        learning_rate=0.03,
        batch_size=32,
        epochs=100,
        batch_normalization=False,
        dropout_rate=0.0,
        regularization=0.0,
        seed=314
    )
    regularized_mlp_history_model = train_manual_mlp_with_history(
        mlp_curve_X_train,
        mlp_curve_y_train,
        mlp_curve_X_validation,
        mlp_curve_y_validation,
        hidden_layers=[16],
        learning_rate=0.03,
        batch_size=32,
        epochs=100,
        batch_normalization=True,
        dropout_rate=0.15,
        regularization=0.0005,
        seed=314
    )
    mlp_learning_curve_diagnostics = {
        "Plain Unregularized MLP": {
            "model": plain_mlp_history_model,
            "training_loss": plain_mlp_history_model["training_loss_history"],
            "validation_loss": plain_mlp_history_model["validation_loss_history"],
            "best_validation_epoch": plain_mlp_history_model["best_validation_epoch"],
            "best_validation_loss": plain_mlp_history_model["best_validation_loss"]
        },
        "Regularized MLP (BatchNorm + Dropout)": {
            "model": regularized_mlp_history_model,
            "training_loss": regularized_mlp_history_model["training_loss_history"],
            "validation_loss": regularized_mlp_history_model["validation_loss_history"],
            "best_validation_epoch": regularized_mlp_history_model["best_validation_epoch"],
            "best_validation_loss": regularized_mlp_history_model["best_validation_loss"]
        },
        "training_indices": mlp_curve_train_indices,
        "validation_indices": mlp_curve_validation_indices,
        "holdout_indices_used": False
    }

    stacking_ensemble = train_manual_stacking_ensemble(
        train_rows,
        model_features,
        n_folds=5,
        seed=42,
        fold_mlp_epochs=20,
        final_mlp_epochs=55
    )
    stacking_train_predictions, stacking_train_probabilities = predict_manual_stacking_ensemble(
        X_train, stacking_ensemble
    )
    stacking_test_predictions, stacking_test_probabilities = predict_manual_stacking_ensemble(
        X_test, stacking_ensemble
    )
    stacking_train_metrics = compute_classification_metrics(y_train, stacking_train_predictions)
    stacking_test_metrics = compute_classification_metrics(y_test, stacking_test_predictions)
    stacking_test_roc = compute_manual_roc_auc(y_test, stacking_test_probabilities)
    stacking_ensemble["train_metrics"] = stacking_train_metrics
    stacking_ensemble["test_metrics"] = stacking_test_metrics
    stacking_ensemble["test_auc"] = stacking_test_roc["auc"]
    stacking_base_test_probabilities = predict_manual_stacking_base_probabilities(
        X_test, stacking_ensemble
    )
    stacking_base_test_metrics = {}
    for model_name, probabilities in stacking_base_test_probabilities.items():
        predictions = [1 if probability >= 0.5 else 0 for probability in probabilities]
        metrics = compute_classification_metrics(y_test, predictions)
        metrics["auc"] = compute_manual_roc_auc(y_test, probabilities)["auc"]
        stacking_base_test_metrics[model_name] = metrics

    tuned_dt_test_probabilities = [
        predict_tree_probability_row(tuned_dt, row)
        for row in test_rows
    ]
    roc_model_scores = {
        "Logistic Regression": lr_te_prob,
        "Decision Tree": tuned_dt_test_probabilities,
        "Random Forest": rf_te_prob,
        "Tuned XGBoost": tuned_xgb_test_probabilities,
        "Soft-Margin SVM": svm_test_probabilities
    }
    roc_results = {}
    for model_name, model_scores in roc_model_scores.items():
        roc_results[model_name] = compute_manual_roc_auc(y_test, model_scores)

    # 5-Fold CV across all 4 models
    cv_folds = create_stratified_k_folds(final_cleaned_rows, k=5, seed=42)
    cv_models = ["Logistic Regression", "Decision Tree", "Random Forest", "XGBoost"]
    cv_records = {m: {"acc": [], "prec": [], "rec": [], "f1": []} for m in cv_models}
    fold_rows_summary = []

    for f_i in range(5):
        v_set = set(cv_folds[f_i])
        f_tr = [final_cleaned_rows[i] for i in range(len(final_cleaned_rows)) if i not in v_set]
        f_va = [final_cleaned_rows[i] for i in cv_folds[f_i]]
        Xf_tr, yf_tr = extract_xy(f_tr, model_features)
        Xf_va, yf_va = extract_xy(f_va, model_features)

        w_c, b_c, _ = train_logistic_regression(Xf_tr, yf_tr, 0.08, 600)
        lp, _ = predict_logistic_regression(Xf_va, w_c, b_c)

        dtc = fit_decision_tree(f_tr, model_features, 0, best_params["max_depth"], best_params["min_samples_split"], best_params["criterion"])
        dp = predict_tree_rows(dtc, f_va)

        rfc, _ = train_random_forest(f_tr, model_features, 20, 4, 6, 42 + f_i)
        rp, _ = predict_random_forest(rfc, f_va)

        xbb, xbt, xbl, _ = train_manual_xgboost(Xf_tr, yf_tr, model_features, 30, 0.15, 2, 1.5, 0.05)
        xp, _ = predict_manual_xgboost(Xf_va, xbb, xbt, xbl)

        f_map = {"Logistic Regression": lp, "Decision Tree": dp, "Random Forest": rp, "XGBoost": xp}
        for mn, prds in f_map.items():
            mt = compute_classification_metrics(yf_va, prds)
            cv_records[mn]["acc"].append(mt["accuracy"] * 100)
            cv_records[mn]["prec"].append(mt["precision"] * 100)
            cv_records[mn]["rec"].append(mt["recall"] * 100)
            cv_records[mn]["f1"].append(mt["f1_score"] * 100)

        fold_rows_summary.append({
            "Fold": f"Fold {f_i + 1}",
            "Val Size": len(f_va),
            "Logistic Regression": round(cv_records["Logistic Regression"]["acc"][-1], 2),
            "Decision Tree": round(cv_records["Decision Tree"]["acc"][-1], 2),
            "Random Forest": round(cv_records["Random Forest"]["acc"][-1], 2),
            "XGBoost": round(cv_records["XGBoost"]["acc"][-1], 2)
        })

    tuned_dt_train_predictions = predict_tree_rows(tuned_dt, train_rows)
    rf_train_predictions, rf_train_probabilities = predict_random_forest(rf_forest, train_rows)
    rbf_train_predictions, _, rbf_train_probabilities = predict_manual_kernel_svm(
        X_train, kernel_svm_models["rbf"]
    )
    knn_train_predictions, knn_train_vote_details = predict_manual_knn(
        X_train, knn_kd_tree, knn_optimization["optimal_k"]
    )
    knn_train_probabilities = [
        detail["positive_probability"] for detail in knn_train_vote_details
    ]
    benchmark_entries = [
        ("Logistic Regression", lr_tr_p, lr_te_p, lr_te_prob),
        ("Tuned CART Decision Tree", tuned_dt_train_predictions, tuned_dt_te_p, tuned_dt_test_probabilities),
        ("Random Forest", rf_train_predictions, rf_te_p, rf_te_prob),
        (
            "Tuned XGBoost",
            tuned_xgb_train_predictions,
            tuned_xgb_test_predictions,
            tuned_xgb_test_probabilities
        ),
        (
            "RBF Kernel SVM",
            rbf_train_predictions,
            kernel_svm_test_predictions["rbf"],
            kernel_svm_test_probabilities["rbf"]
        ),
        (
            "Optimal KD-Tree k-NN",
            knn_train_predictions,
            knn_test_predictions,
            knn_test_probabilities
        ),
        (
            "Bayesian-Tuned Regularized MLP",
            bayesian_mlp_train_predictions,
            bayesian_mlp_test_predictions,
            bayesian_mlp_test_probabilities
        ),
        (
            "Out-of-Fold Stacking Meta-Ensemble",
            stacking_train_predictions,
            stacking_test_predictions,
            stacking_test_probabilities
        )
    ]
    deep_learning_classical_benchmark = build_training_holdout_benchmark(
        y_train, y_test, benchmark_entries
    )
    individual_benchmark_rows = [
        row for row in deep_learning_classical_benchmark
        if row["model"] != "Out-of-Fold Stacking Meta-Ensemble"
    ]
    best_individual_by_metric = {
        metric: max(individual_benchmark_rows, key=lambda row: row[metric])
        for metric in ("test_accuracy", "f1_score", "auc")
    }
    best_stacking_base_by_metric = {}
    for metric in ("test_accuracy", "f1_score", "auc"):
        base_metric = "accuracy" if metric == "test_accuracy" else metric
        best_base_model = max(
            stacking_base_test_metrics,
            key=lambda model_name: stacking_base_test_metrics[model_name][base_metric]
        )
        best_stacking_base_by_metric[metric] = {
            "model": best_base_model,
            "score": stacking_base_test_metrics[best_base_model][base_metric]
        }
    stacking_benchmark_row = next(
        row for row in deep_learning_classical_benchmark
        if row["model"] == "Out-of-Fold Stacking Meta-Ensemble"
    )
    stacking_benchmark_comparison = {
        metric: {
            "stacking_score": stacking_benchmark_row[metric],
            "best_individual_model": best_stacking_base_by_metric[metric]["model"],
            "best_individual_score": best_stacking_base_by_metric[metric]["score"],
            "matches_or_exceeds_best": (
                stacking_benchmark_row[metric] + 1e-12
                >= best_stacking_base_by_metric[metric]["score"]
            )
        }
        for metric in ("test_accuracy", "f1_score", "auc")
    }

    unpruned_tree = fit_decision_tree(
        train_rows,
        model_features,
        max_depth=20,
        min_samples_split=2,
        criterion="gini"
    )
    unpruned_tree_train_predictions = predict_tree_rows(unpruned_tree, train_rows)
    unpruned_tree_test_predictions = predict_tree_rows(unpruned_tree, test_rows)
    unpruned_tree_train_metrics = compute_classification_metrics(
        y_train, unpruned_tree_train_predictions
    )
    unpruned_tree_test_metrics = compute_classification_metrics(
        y_test, unpruned_tree_test_predictions
    )
    fold_accuracy_stability = {
        model_name: calc_std([
            fold_metrics[model_name]["accuracy"] * 100
            for fold_metrics in stacking_ensemble["fold_base_metrics"]
        ])
        for model_name in (
            "Tuned CART Decision Tree",
            "Random Forest",
            "Regularized MLP"
        )
    }
    overfitting_diagnostics = [
        {
            "model": "Unpruned CART Decision Tree",
            "training_accuracy": unpruned_tree_train_metrics["accuracy"],
            "evaluation_accuracy": unpruned_tree_test_metrics["accuracy"],
            "evaluation_split": "Holdout test",
            "generalization_gap": (
                unpruned_tree_train_metrics["accuracy"] - unpruned_tree_test_metrics["accuracy"]
            ),
            "fold_accuracy_std": None
        },
        {
            "model": "Plain Unregularized MLP",
            "training_accuracy": compute_classification_metrics(
                mlp_curve_y_train,
                predict_manual_mlp(mlp_curve_X_train, plain_mlp_history_model)[0]
            )["accuracy"],
            "evaluation_accuracy": compute_classification_metrics(
                mlp_curve_y_validation,
                predict_manual_mlp(mlp_curve_X_validation, plain_mlp_history_model)[0]
            )["accuracy"],
            "evaluation_split": "Internal validation",
            "generalization_gap": None,
            "fold_accuracy_std": None
        },
        {
            "model": "Random Forest",
            "training_accuracy": rf_tr_m["accuracy"],
            "evaluation_accuracy": rf_te_m["accuracy"],
            "evaluation_split": "Holdout test",
            "generalization_gap": rf_tr_m["accuracy"] - rf_te_m["accuracy"],
            "fold_accuracy_std": fold_accuracy_stability["Random Forest"]
        },
        {
            "model": "Bayesian-Tuned Regularized MLP",
            "training_accuracy": bayesian_mlp_train_metrics["accuracy"],
            "evaluation_accuracy": bayesian_mlp_test_metrics["accuracy"],
            "evaluation_split": "Holdout test",
            "generalization_gap": (
                bayesian_mlp_train_metrics["accuracy"] - bayesian_mlp_test_metrics["accuracy"]
            ),
            "fold_accuracy_std": fold_accuracy_stability["Regularized MLP"]
        }
    ]
    for diagnostic in overfitting_diagnostics:
        if diagnostic["generalization_gap"] is None:
            diagnostic["generalization_gap"] = (
                diagnostic["training_accuracy"] - diagnostic["evaluation_accuracy"]
            )

    best_classical_accuracy = max(
        row["test_accuracy"] for row in individual_benchmark_rows
        if row["model"] != "Bayesian-Tuned Regularized MLP"
    )
    bayesian_mlp_benchmark_row = next(
        row for row in deep_learning_classical_benchmark
        if row["model"] == "Bayesian-Tuned Regularized MLP"
    )
    bayesian_mlp_parameter_count = sum(
        (input_width + 1) * output_width
        for input_width, output_width in zip(
            [len(model_features)] + bayesian_mlp_model["hidden_layers"],
            bayesian_mlp_model["hidden_layers"] + [1]
        )
    )
    deep_learning_analysis = {
        "raw_sample_count": len(raw_rows),
        "training_sample_count": len(train_rows),
        "bayesian_mlp_parameter_count": bayesian_mlp_parameter_count,
        "training_samples_per_mlp_parameter": (
            len(train_rows) / bayesian_mlp_parameter_count
            if bayesian_mlp_parameter_count else 0.0
        ),
        "mlp_holdout_accuracy": bayesian_mlp_benchmark_row["test_accuracy"],
        "best_classical_holdout_accuracy": best_classical_accuracy,
        "mlp_generalization_gap": bayesian_mlp_benchmark_row["generalization_gap"],
        "best_individual_by_metric": best_individual_by_metric,
        "technical_analysis": (
            "The dataset contains {} source records and {} training observations for a Bayesian-selected "
            "MLP with {} trainable dense parameters ({:.3f} training observations per parameter). "
            "Its holdout accuracy is {:.2f}% versus {:.2f}% for the strongest classical individual model; "
            "its train-minus-test accuracy gap is {:.2f} percentage points. At this tabular sample size, "
            "a flexible MLP can learn nonlinear interactions but has limited independent examples per "
            "parameter, so the BatchNorm/dropout controls and validation-loss stopping signal matter. "
            "Trees expose explicit thresholds, while ensembles and kernel models can represent nonlinear "
            "structure with different variance and interpretability trade-offs."
        ).format(
            len(raw_rows),
            len(train_rows),
            bayesian_mlp_parameter_count,
            len(train_rows) / bayesian_mlp_parameter_count if bayesian_mlp_parameter_count else 0.0,
            bayesian_mlp_benchmark_row["test_accuracy"] * 100,
            best_classical_accuracy * 100,
            bayesian_mlp_benchmark_row["generalization_gap"] * 100
        )
    }

    return {
        "raw_rows": raw_rows,
        "clean_rows": clean_rows,
        "ca_rep": ca_rep,
        "thal_rep": thal_rep,
        "unique_rows": unique_rows,
        "encoded_rows": encoded_rows,
        "unseen_lookup": unseen_lookup,
        "featured_rows": featured_rows,
        "risk_ref": risk_ref,
        "known_cats": known_cats,
        "onehot_rows": onehot_rows,
        "zscore_rows": zscore_rows,
        "minmax_rows": minmax_rows,
        "robust_rows": robust_rows,
        "dt_imp_02nov": dt_imp_02nov,
        "vif_table": vif_table,
        "iqr_win_rows": iqr_win_rows,
        "iqr_bounds": iqr_bounds,
        "pct_win_rows": pct_win_rows,
        "log_tr_rows": log_tr_rows,
        "final_cleaned_rows": final_cleaned_rows,
        "final_scaler_params": final_scaler_params,
        "train_rows": train_rows,
        "test_rows": test_rows,
        "tr_idx": tr_idx,
        "te_idx": te_idx,
        "model_features": model_features,
        "X_train": X_train,
        "y_train": y_train,
        "X_test": X_test,
        "y_test": y_test,
        "lr_w": lr_w,
        "lr_b": lr_b,
        "lr_loss": lr_loss,
        "lr_tr_m": lr_tr_m,
        "lr_te_m": lr_te_m,
        "lr_te_p": lr_te_p,
        "lr_te_prob": lr_te_prob,
        "base_dt": base_dt,
        "dt_tr_m": dt_tr_m,
        "dt_te_m": dt_te_m,
        "dt_te_p": dt_te_p,
        "grid_results": grid_results,
        "best_params": best_params,
        "tuned_dt": tuned_dt,
        "tuned_dt_te_m": tuned_dt_te_m,
        "tuned_dt_te_p": tuned_dt_te_p,
        "rf_forest": rf_forest,
        "rf_imp": rf_imp,
        "rf_tr_m": rf_tr_m,
        "rf_te_m": rf_te_m,
        "rf_te_p": rf_te_p,
        "rf_te_prob": rf_te_prob,
        "xgb_base": xgb_base,
        "xgb_trees": xgb_trees,
        "xgb_lr": xgb_lr,
        "xgb_imp": xgb_imp,
        "xgb_tr_m": xgb_tr_m,
        "xgb_te_m": xgb_te_m,
        "xgb_te_p": xgb_te_p,
        "xgb_te_prob": xgb_te_prob,
        "xgb_random_search_results": xgb_random_search_results,
        "best_xgb_params": best_xgb_params,
        "tuned_xgb_base": tuned_xgb_base,
        "tuned_xgb_trees": tuned_xgb_trees,
        "tuned_xgb_lr": tuned_xgb_lr,
        "tuned_xgb_imp": tuned_xgb_imp,
        "tuned_xgb": tuned_xgb,
        "tuned_xgb_train_m": tuned_xgb_train_metrics,
        "tuned_xgb_test_m": tuned_xgb_test_metrics,
        "tuned_xgb_test_p": tuned_xgb_test_predictions,
        "tuned_xgb_test_prob": tuned_xgb_test_probabilities,
        "svm_model": svm_model,
        "svm_train_m": svm_train_metrics,
        "svm_test_m": svm_test_metrics,
        "svm_train_margins": svm_train_margins,
        "svm_test_margins": svm_test_margins,
        "svm_test_prob": svm_test_probabilities,
        "kernel_svm_models": kernel_svm_models,
        "kernel_svm_comparison": kernel_svm_comparison,
        "kernel_svm_test_predictions": kernel_svm_test_predictions,
        "kernel_svm_test_margins": kernel_svm_test_margins,
        "kernel_svm_test_probabilities": kernel_svm_test_probabilities,
        "kernel_svm_roc_results": kernel_svm_roc_results,
        "linear_svm_reference_metrics": svm_test_metrics,
        "knn_optimization": knn_optimization,
        "knn_optimal_k": knn_optimization["optimal_k"],
        "knn_kd_tree": knn_kd_tree,
        "knn_test_predictions": knn_test_predictions,
        "knn_test_vote_details": knn_test_vote_details,
        "knn_test_probabilities": knn_test_probabilities,
        "knn_test_metrics": knn_test_metrics,
        "knn_kd_tree_benchmark": knn_kd_tree_benchmark,
        "model_tradeoff_comparison": model_tradeoff_comparison,
        "boundary_analysis_2d": boundary_analysis_2d,
        "plain_mlp_model": plain_mlp_model,
        "regularized_mlp_model": regularized_mlp_model,
        "mlp_diagnostics": mlp_diagnostics,
        "plain_mlp_train_metrics": plain_mlp_train_metrics,
        "plain_mlp_test_metrics": plain_mlp_test_metrics,
        "regularized_mlp_train_metrics": regularized_mlp_train_metrics,
        "regularized_mlp_test_metrics": regularized_mlp_test_metrics,
        "mlp_bayesian_search": mlp_bayesian_search,
        "bayesian_mlp_model": bayesian_mlp_model,
        "bayesian_mlp_train_metrics": bayesian_mlp_train_metrics,
        "bayesian_mlp_test_metrics": bayesian_mlp_test_metrics,
        "bayesian_mlp_test_probabilities": bayesian_mlp_test_probabilities,
        "mlp_learning_curve_diagnostics": mlp_learning_curve_diagnostics,
        "stacking_ensemble": stacking_ensemble,
        "stacking_train_predictions": stacking_train_predictions,
        "stacking_test_predictions": stacking_test_predictions,
        "stacking_test_probabilities": stacking_test_probabilities,
        "stacking_train_metrics": stacking_train_metrics,
        "stacking_test_metrics": stacking_test_metrics,
        "stacking_test_roc": stacking_test_roc,
        "stacking_base_test_probabilities": stacking_base_test_probabilities,
        "stacking_base_test_metrics": stacking_base_test_metrics,
        "stacking_benchmark_comparison": stacking_benchmark_comparison,
        "deep_learning_classical_benchmark": deep_learning_classical_benchmark,
        "overfitting_diagnostics": overfitting_diagnostics,
        "deep_learning_analysis": deep_learning_analysis,
        "unpruned_tree_train_metrics": unpruned_tree_train_metrics,
        "unpruned_tree_test_metrics": unpruned_tree_test_metrics,
        "roc_model_scores": roc_model_scores,
        "roc_results": roc_results,
        "cv_records": cv_records,
        "fold_rows_summary": fold_rows_summary
    }


def predict_single_patient(raw_input, state):
    # 1. Categorical map
    enc = raw_input.copy()
    for col, cmap in CATEGORY_MAPS.items():
        enc[col] = cmap.get(float(raw_input[col]), -1)

    # 2. Risk factor using training population reference
    ref = state["risk_ref"]
    ratio = enc["chol"] / enc["thalach"]
    inter = (enc["chol"] / 200.0) * (150.0 / enc["thalach"])
    c_pct = calc_percentile_rank(ref["chol_vals"], enc["chol"])
    t_pct = calc_percentile_rank(ref["thalach_vals"], enc["thalach"])
    r_score = (ratio / ref["max_ratio"] * 100.0) if ref["max_ratio"] else 0.0
    i_score = (inter / ref["max_inter"] * 100.0) if ref["max_inter"] else 0.0
    w_pct = 0.4 * c_pct + 0.6 * (100.0 - t_pct)
    enc["risk_factor"] = 0.25 * r_score + 0.25 * i_score + 0.50 * w_pct

    # 3. IQR Winsorization bounds
    bounds = state["iqr_bounds"]
    for f, (lo, hi) in bounds.items():
        enc[f] = min(max(enc[f], lo), hi)

    # 4. One-hot encode
    oh_rows, _, _ = transform_one_hot([enc], state["known_cats"])
    row_oh = oh_rows[0]

    # 5. Robust scale using training scaler parameters
    sp = state["final_scaler_params"]
    for feat, params in sp.items():
        iqr = params["iqr"]
        row_oh[feat] = (row_oh[feat] - params["median"]) / iqr if iqr else 0.0

    feats = state["model_features"]
    x_vec = [float(row_oh[c]) for c in feats]

    _, lr_probs = predict_logistic_regression([x_vec], state["lr_w"], state["lr_b"])
    dt_pred = predict_single_tree_row(state["tuned_dt"], row_oh)
    dt_path = trace_decision_path(state["tuned_dt"], row_oh)
    rf_preds, rf_probs = predict_random_forest(state["rf_forest"], [row_oh])
    xgb_preds, xgb_probs = predict_manual_xgboost([x_vec], state["xgb_base"], state["xgb_trees"], state["xgb_lr"])
    tuned_xgb_preds, tuned_xgb_probs = predict_manual_xgboost(
        [x_vec],
        state["tuned_xgb"]["base_score"],
        state["tuned_xgb"]["boosters"],
        state["tuned_xgb"]["learning_rate"]
    )
    svm_preds, svm_margins, svm_probs = predict_manual_svm([x_vec], state["svm_model"])
    rbf_svm_preds, rbf_svm_margins, rbf_svm_probs = predict_manual_kernel_svm(
        [x_vec], state["kernel_svm_models"]["rbf"]
    )
    knn_preds, knn_vote_details = predict_manual_knn(
        [x_vec],
        state["knn_kd_tree"],
        state["knn_optimal_k"]
    )
    mlp_preds, mlp_probabilities = predict_manual_mlp(
        [x_vec],
        state["bayesian_mlp_model"]
    )
    stacking_preds, stacking_probabilities = predict_manual_stacking_ensemble(
        [x_vec],
        state["stacking_ensemble"]
    )

    return {
        "risk_factor": enc["risk_factor"],
        "lr_prob": lr_probs[0],
        "lr_pred": 1 if lr_probs[0] >= 0.5 else 0,
        "dt_pred": dt_pred,
        "dt_path": dt_path,
        "rf_prob": rf_probs[0],
        "rf_pred": rf_preds[0],
        "xgb_prob": xgb_probs[0],
        "xgb_pred": xgb_preds[0],
        "tuned_xgb_prob": tuned_xgb_probs[0],
        "tuned_xgb_pred": tuned_xgb_preds[0],
        "svm_prob": svm_probs[0],
        "svm_pred": svm_preds[0],
        "svm_margin": svm_margins[0],
        "rbf_svm_prob": rbf_svm_probs[0],
        "rbf_svm_pred": rbf_svm_preds[0],
        "rbf_svm_margin": rbf_svm_margins[0],
        "optimal_knn_prob": knn_vote_details[0]["positive_probability"],
        "optimal_knn_pred": knn_preds[0],
        "optimal_knn_k": state["knn_optimal_k"],
        "optimal_knn_vote_details": knn_vote_details[0],
        "mlp_prob": mlp_probabilities[0],
        "mlp_pred": mlp_preds[0],
        "stacking_meta_ensemble_prob": stacking_probabilities[0],
        "stacking_meta_ensemble_pred": stacking_preds[0]
    }
