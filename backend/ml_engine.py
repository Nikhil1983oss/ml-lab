"""Real Scikit-learn & NumPy simulation engine for ML Lab Studio."""
from __future__ import annotations

import contextlib
import csv
import io
import joblib
import numpy as np
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    silhouette_score,
)
from sklearn.model_selection import KFold, LeaveOneOut, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, PolynomialFeatures, StandardScaler


# ---------------------------------------------------------------------------
# Unit 1: 3D Data Cleaning & Outlier Explorer
# ---------------------------------------------------------------------------
def sim_unit1_cleaning(seed: int = 1, noise: float = 0.30, iqr_filter: bool = False, impute_mode: str = "none") -> dict:
    rng = np.random.default_rng(42 + int(seed))
    spread = 0.6 + float(noise) * 1.1

    normal = rng.normal(loc=[0.0, 0.0, 0.0], scale=[spread, spread * 0.75, spread], size=(50, 3))
    # 10 outliers placed outside normal cluster
    dirs = rng.choice([-1.0, 1.0], size=(10, 3))
    outliers = dirs * rng.uniform(2.3, 3.3, size=(10, 3))
    # 10 rows with missing Y (NaN)
    missing_xz = rng.normal(loc=[0.0, 0.0], scale=spread * 0.85, size=(10, 2))

    # Compute IQR fence on normal + outliers (non-missing)
    all_valid_y = np.concatenate([normal[:, 1], outliers[:, 1]])
    q1, q3 = np.percentile(all_valid_y, [25, 75])
    iqr = q3 - q1
    y_low, y_high = float(q1 - 1.5 * iqr), float(q3 + 1.5 * iqr)

    q1x, q3x = np.percentile(np.concatenate([normal[:, 0], outliers[:, 0]]), [25, 75])
    iqrx = q3x - q1x
    x_low, x_high = float(q1x - 1.5 * iqrx), float(q3x + 1.5 * iqrx)

    q1z, q3z = np.percentile(np.concatenate([normal[:, 2], outliers[:, 2]]), [25, 75])
    iqrz = q3z - q1z
    z_low, z_high = float(q1z - 1.5 * iqrz), float(q3z + 1.5 * iqrz)

    def is_out(pt):
        return not (x_low <= pt[0] <= x_high and y_low <= pt[1] <= y_high and z_low <= pt[2] <= z_high)

    points = []
    active_ys = []

    for pt in np.vstack([normal, outliers]):
        flagged = is_out(pt)
        excluded = bool(iqr_filter and flagged)
        if not excluded:
            active_ys.append(float(pt[1]))
        points.append({
            "x": round(float(pt[0]), 3),
            "y": round(float(pt[1]), 3),
            "z": round(float(pt[2]), 3),
            "kind": "outlier" if flagged else "normal",
            "excluded": excluded,
        })

    fill_val = 0.0
    if impute_mode == "mean" and active_ys:
        fill_val = float(np.mean(active_ys))
    elif impute_mode == "median" and active_ys:
        fill_val = float(np.median(active_ys))

    for xz in missing_xz:
        imputed = impute_mode in ("mean", "median")
        y_val = fill_val if imputed else 0.0
        if imputed:
            active_ys.append(y_val)
        points.append({
            "x": round(float(xz[0]), 3),
            "y": round(float(y_val), 3),
            "z": round(float(xz[1]), 3),
            "kind": "imputed" if imputed else "missing",
            "excluded": False,
        })

    arr_y = np.array(active_ys) if active_ys else np.array([0.0])
    out_remaining = sum(1 for p in points if p["kind"] == "outlier" and not p["excluded"])
    missing_remaining = sum(1 for p in points if p["kind"] == "missing")

    return {
        "points": points,
        "fence": {
            "xMin": round(x_low, 3), "xMax": round(x_high, 3),
            "yMin": round(y_low, 3), "yMax": round(y_high, 3),
            "zMin": round(z_low, 3), "zMax": round(z_high, 3),
        },
        "metrics": {
            "sampleCount": len(active_ys),
            "mean": round(float(np.mean(arr_y)), 3),
            "median": round(float(np.median(arr_y)), 3),
            "stdDev": round(float(np.std(arr_y)), 3),
            "outliersRemaining": out_remaining,
            "missingRemaining": missing_remaining,
        },
        "statusTag": "CLEAN" if (iqr_filter and impute_mode != "none") else ("FILTERED" if iqr_filter else ("IMPUTED" if impute_mode != "none" else "RAW")),
    }


# ---------------------------------------------------------------------------
# Unit 2: Supervised Learning (Linear Regression + k-NN Classifier)
# ---------------------------------------------------------------------------
def _unit2_reg_data():
    rng = np.random.default_rng(102)
    X = rng.uniform(-2.8, 2.8, size=(40, 2))
    y = 0.65 * X[:, 0] - 0.45 * X[:, 1] + 0.35 + rng.normal(0, 0.42, size=40)
    return X, y


def sim_unit2_regression(w1: float = 0.4, w2: float = -0.2, b: float = 0.0, auto_fit: bool = False) -> dict:
    X, y = _unit2_reg_data()
    if auto_fit:
        reg = LinearRegression().fit(X, y)
        w1, w2, b = float(reg.coef_[0]), float(reg.coef_[1]), float(reg.intercept_)

    y_pred = w1 * X[:, 0] + w2 * X[:, 1] + b
    rmse = float(np.sqrt(mean_squared_error(y, y_pred)))
    mae = float(mean_absolute_error(y, y_pred))
    r2 = float(r2_score(y, y_pred))

    points = [
        {"x": round(float(X[i, 0]), 3), "y": round(float(y[i]), 3), "z": round(float(X[i, 1]), 3), "yhat": round(float(y_pred[i]), 3)}
        for i in range(len(y))
    ]
    return {
        "points": points,
        "w1": round(float(w1), 3),
        "w2": round(float(w2), 3),
        "b": round(float(b), 3),
        "metrics": {
            "rmse": round(rmse, 3),
            "mae": round(mae, 3),
            "r2": round(r2, 3),
            "equation": f"ŷ = {w1:.2f}x₁ {w2:+.2f}x₂ {b:+.2f}",
        },
        "statusTag": "OLS OPTIMAL" if auto_fit else "MANUAL FIT",
    }


def _unit2_knn_data():
    rng = np.random.default_rng(204)
    c0 = rng.normal(loc=[-1.3, -0.4, -1.1], scale=[0.85, 0.75, 0.85], size=(20, 3))
    c1 = rng.normal(loc=[1.3, 0.5, 1.1], scale=[0.85, 0.75, 0.85], size=(20, 3))
    X = np.vstack([c0, c1])
    y = np.array([0] * 20 + [1] * 20)
    return X, y


def sim_unit2_knn(k: int = 5, qx: float = 0.2, qy: float = 0.0, qz: float = 0.1) -> dict:
    k = max(1, min(15, int(k)))
    if k % 2 == 0:
        k += 1
    X, y = _unit2_knn_data()
    clf = KNeighborsClassifier(n_neighbors=k).fit(X, y)
    query = np.array([[float(qx), float(qy), float(qz)]])
    pred_class = int(clf.predict(query)[0])
    probs = clf.predict_proba(query)[0]
    dists, idxs = clf.kneighbors(query, n_neighbors=k)

    # Real Leave-One-Out CV across the 40 points
    loo = LeaveOneOut()
    y_true_loo, y_pred_loo = [], []
    for tr, te in loo.split(X):
        m = KNeighborsClassifier(n_neighbors=min(k, len(tr))).fit(X[tr], y[tr])
        y_true_loo.append(int(y[te[0]]))
        y_pred_loo.append(int(m.predict(X[te])[0]))

    cm = confusion_matrix(y_true_loo, y_pred_loo, labels=[0, 1])
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])

    points = [
        {"x": round(float(X[i, 0]), 3), "y": round(float(X[i, 1]), 3), "z": round(float(X[i, 2]), 3), "cls": int(y[i]), "isNeighbor": bool(i in idxs[0])}
        for i in range(len(y))
    ]
    return {
        "points": points,
        "query": {"x": round(float(qx), 3), "y": round(float(qy), 3), "z": round(float(qz), 3), "pred": pred_class, "prob1": round(float(probs[1]), 2)},
        "neighborIndices": [int(i) for i in idxs[0]],
        "radius": round(float(dists[0][-1]), 3),
        "confusionMatrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "metrics": {
            "predictedClass": f"Class {pred_class} ({round(float(probs[pred_class]) * 100)}%)",
            "accuracy": round(float(accuracy_score(y_true_loo, y_pred_loo)) * 100, 1),
            "precision": round(float(precision_score(y_true_loo, y_pred_loo, zero_division=0)) * 100, 1),
            "recall": round(float(recall_score(y_true_loo, y_pred_loo, zero_division=0)) * 100, 1),
            "f1": round(float(f1_score(y_true_loo, y_pred_loo, zero_division=0)), 3),
        },
        "statusTag": f"k = {k}",
    }


# ---------------------------------------------------------------------------
# Unit 3: Unsupervised Learning (k-Means & PCA)
# ---------------------------------------------------------------------------
def _unit3_cluster_data():
    rng = np.random.default_rng(305)
    b1 = rng.normal(loc=[-2.0, 1.1, -1.6], scale=0.62, size=(20, 3))
    b2 = rng.normal(loc=[2.1, -0.9, -1.4], scale=0.62, size=(20, 3))
    b3 = rng.normal(loc=[0.1, 0.4, 2.2], scale=0.65, size=(20, 3))
    return np.vstack([b1, b2, b3])


def sim_unit3_kmeans(k: int = 3, iteration: int = 0) -> dict:
    k = max(2, min(5, int(k)))
    it = max(0, int(iteration))
    X = _unit3_cluster_data()

    # Deterministic poor starting centroids so stepping shows real movement!
    init_pool = np.array([
        [-0.3, -1.5, -0.2],
        [0.4, 1.5, 0.3],
        [-1.8, -0.8, 1.6],
        [1.9, 1.4, 1.4],
        [0.0, 0.0, -2.2],
    ])
    centroids = init_pool[:k].copy()
    labels = np.zeros(len(X), dtype=int)

    for _ in range(it):
        dists = np.linalg.norm(X[:, None, :] - centroids[None, :, :], axis=2)
        labels = np.argmin(dists, axis=1)
        for c in range(k):
            mask = labels == c
            if np.any(mask):
                centroids[c] = X[mask].mean(axis=0)

    if it == 0:
        dists = np.linalg.norm(X[:, None, :] - centroids[None, :, :], axis=2)
        labels = np.argmin(dists, axis=1)

    inertia = float(np.sum((X - centroids[labels]) ** 2))
    sil = float(silhouette_score(X, labels)) if len(np.unique(labels)) > 1 else 0.0

    # Elbow Curve across K = 2..5 using Scikit-learn KMeans
    elbow = []
    for kk in range(2, 6):
        km = KMeans(n_clusters=kk, n_init=5, random_state=42).fit(X)
        elbow.append({"k": kk, "wcss": round(float(km.inertia_), 1)})

    return {
        "points": [
            {"x": round(float(X[i, 0]), 3), "y": round(float(X[i, 1]), 3), "z": round(float(X[i, 2]), 3), "cluster": int(labels[i])}
            for i in range(len(X))
        ],
        "centroids": [
            {"x": round(float(c[0]), 3), "y": round(float(c[1]), 3), "z": round(float(c[2]), 3), "cluster": i}
            for i, c in enumerate(centroids)
        ],
        "elbow": elbow,
        "metrics": {
            "iteration": it,
            "inertia": round(inertia, 1),
            "silhouette": round(sil, 3),
            "recommendedK": 3,
        },
        "statusTag": f"ITER {it}" if it < 6 else "CONVERGED",
    }


def sim_unit3_pca(alpha: float = 0.0) -> dict:
    alpha = max(0.0, min(1.0, float(alpha)))
    rng = np.random.default_rng(311)
    t1 = rng.normal(0, 1.9, size=55)
    t2 = rng.normal(0, 0.85, size=55)
    t3 = rng.normal(0, 0.28, size=55)

    # Rotate into correlated 3D tilted space
    raw = np.column_stack([
        0.72 * t1 - 0.55 * t2 + 0.41 * t3,
        0.54 * t1 + 0.82 * t2 - 0.18 * t3,
        -0.43 * t1 + 0.12 * t2 + 0.89 * t3,
    ])
    X = StandardScaler().fit_transform(raw)
    pca = PCA(n_components=3).fit(X)

    # 2D projection reconstructed in 3D space (dropping PC3 component)
    scores = pca.transform(X)
    scores_2d = scores.copy()
    scores_2d[:, 2] = 0.0
    X_proj_2d = pca.inverse_transform(scores_2d)

    X_interp = (1.0 - alpha) * X + alpha * X_proj_2d
    ratios = [round(float(r) * 100, 1) for r in pca.explained_variance_ratio_]

    return {
        "points": [
            {
                "x": round(float(X_interp[i, 0]), 3),
                "y": round(float(X_interp[i, 1]), 3),
                "z": round(float(X_interp[i, 2]), 3),
                "ox": round(float(X[i, 0]), 3),
                "oy": round(float(X[i, 1]), 3),
                "oz": round(float(X[i, 2]), 3),
            }
            for i in range(len(X))
        ],
        "axes": [
            {"vec": [round(float(v), 4) for v in pca.components_[i]], "varPct": ratios[i]}
            for i in range(3)
        ],
        "metrics": {
            "pc1": f"{ratios[0]}%",
            "pc2": f"{ratios[1]}%",
            "pc3": f"{ratios[2]}%",
            "retained2D": f"{round(ratios[0] + ratios[1], 1)}%",
        },
        "statusTag": "2D SUBSPACE" if alpha > 0.85 else ("PROJECTING" if alpha > 0.05 else "3D SPACE"),
    }


# ---------------------------------------------------------------------------
# Unit 4: Feature Scaling & Bias-Variance Cross-Validation
# ---------------------------------------------------------------------------
def sim_unit4_scaling(scaler_mode: str = "raw") -> dict:
    rng = np.random.default_rng(401)
    # Realistic wildly different scales: Salary ($30k–$140k), Age (22–60), Credit Score (300–850)
    salary = rng.uniform(30000, 140000, size=45)
    age = rng.uniform(22, 60, size=45)
    credit = rng.uniform(320, 840, size=45)
    raw = np.column_stack([salary, age, credit])

    if scaler_mode == "minmax":
        transformed = MinMaxScaler().fit_transform(raw)
        # Center around 0 for 3D viewport clarity [-1.5, 1.5]
        viz = (transformed - 0.5) * 3.0
        axis_ranges = "All [0.00, 1.00]"
        mean_vec = "[0.50, 0.50, 0.50]"
        var_vec = "Bounded [0, 1]"
        tag = "MINMAX [0,1]"
    elif scaler_mode == "standard":
        transformed = StandardScaler().fit_transform(raw)
        viz = transformed * 1.15
        axis_ranges = "Z-Score [−2.0, +2.0]"
        mean_vec = "[0.00, 0.00, 0.00]"
        var_vec = "[1.00, 1.00, 1.00]"
        tag = "Z-SCORE"
    else:
        transformed = raw
        # Compress visually so anisotropic distortion is clearly visible in 3D box
        viz = np.column_stack([
            ((salary - salary.mean()) / 35000.0) * 2.2,
            ((age - age.mean()) / 12.0) * 0.18,
            ((credit - credit.mean()) / 150.0) * 0.75,
        ])
        axis_ranges = "Sal:110k | Age:38 | Cr:520"
        mean_vec = f"[{int(salary.mean()/1000)}k, {age.mean():.0f}, {credit.mean():.0f}]"
        var_vec = "Anisotropic!"
        tag = "RAW"

    mins = viz.min(axis=0)
    maxs = viz.max(axis=0)
    return {
        "points": [
            {"x": round(float(viz[i, 0]), 3), "y": round(float(viz[i, 1]), 3), "z": round(float(viz[i, 2]), 3)}
            for i in range(len(viz))
        ],
        "box": {
            "xMin": round(float(mins[0]), 3), "xMax": round(float(maxs[0]), 3),
            "yMin": round(float(mins[1]), 3), "yMax": round(float(maxs[1]), 3),
            "zMin": round(float(mins[2]), 3), "zMax": round(float(maxs[2]), 3),
        },
        "metrics": {
            "axisRanges": axis_ranges,
            "meanVector": mean_vec,
            "variance": var_vec,
        },
        "statusTag": tag,
    }


def sim_unit4_bias_variance(complexity: int = 4, folds: int = 5) -> dict:
    complexity = max(1, min(10, int(complexity)))
    folds = 3 if int(folds) == 3 else (10 if int(folds) == 10 else 5)

    rng = np.random.default_rng(409)
    X = np.linspace(-3.0, 3.0, 60).reshape(-1, 1)
    y_true = np.sin(X[:, 0]) + 0.25 * (X[:, 0] ** 2) * 0.3
    y = y_true + rng.normal(0, 0.28, size=len(X))

    pipe = Pipeline([
        ("poly", PolynomialFeatures(degree=complexity)),
        ("lr", LinearRegression()),
    ])
    kf = KFold(n_splits=folds, shuffle=True, random_state=42)
    neg_mse = cross_val_score(pipe, X, y, cv=kf, scoring="neg_mean_squared_error")
    cv_rmse = float(np.sqrt(np.mean(-neg_mse)))

    pipe.fit(X, y)
    train_rmse = float(np.sqrt(mean_squared_error(y, pipe.predict(X))))

    # Educational decomposition matched smoothly across complexity 1..10
    bias2 = round(float(max(0.03, 1.45 * np.exp(-0.46 * complexity))), 3)
    variance = round(float(0.02 * np.exp(0.39 * complexity)), 3)
    regime = "UNDERFITTING" if complexity <= 2 else ("OPTIMAL" if complexity <= 5 else "OVERFITTING")

    # Build a smooth 10x10 3D error surface (x: Complexity 1..10, z: Regularization/Data Size, y: Total Error)
    surface = []
    for cx in range(1, 11):
        b_c = 1.45 * np.exp(-0.46 * cx)
        v_c = 0.02 * np.exp(0.39 * cx)
        for cz in range(1, 11):
            reg_damp = 1.0 - (cz - 1) * 0.045
            err = b_c + v_c * reg_damp
            surface.append({"cx": cx, "cz": cz, "err": round(float(min(3.4, err)), 3)})

    return {
        "surface": surface,
        "marker": {"cx": complexity, "cz": 5, "err": round(float(min(3.4, bias2 + variance * 0.82)), 3)},
        "metrics": {
            "regime": regime,
            "cvError": round(cv_rmse, 3),
            "trainError": round(train_rmse, 3),
            "bias2": bias2,
            "variance": variance,
        },
        "statusTag": regime,
    }


# ---------------------------------------------------------------------------
# Capstone Project: Live Employee Attrition Pipeline (Scikit-learn)
# ---------------------------------------------------------------------------
def _build_capstone_sklearn():
    rng = np.random.default_rng(777)
    n = 400
    income = rng.uniform(2200, 15000, size=n)
    overtime = rng.choice([1.0, 0.0], size=n, p=[0.32, 0.68])
    years = rng.integers(0, 20, size=n).astype(float)
    satisfaction = rng.integers(1, 5, size=n).astype(float)
    wlb = rng.integers(1, 5, size=n).astype(float)

    X = np.column_stack([income, overtime, years, satisfaction, wlb])
    logit = 1.25 - 0.00022 * income + 1.45 * overtime - 0.10 * years - 0.50 * satisfaction - 0.35 * wlb
    prob = 1.0 / (1.0 + np.exp(-logit))
    y = (rng.uniform(0, 1, size=n) < prob).astype(int)

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(random_state=42)),
    ])
    pipe.fit(X, y)
    cv_acc = float(cross_val_score(pipe, X, y, cv=5).mean())
    return pipe, round(cv_acc * 100, 1)


CAPSTONE_PIPE, CAPSTONE_CV_ACC = _build_capstone_sklearn()


def predict_capstone_attrition(
    monthly_income: float,
    overtime: bool,
    years_at_company: int,
    job_satisfaction: int,
    work_life_balance: int,
) -> dict:
    row = np.array([[
        float(monthly_income),
        1.0 if overtime else 0.0,
        float(years_at_company),
        float(job_satisfaction),
        float(work_life_balance),
    ]])
    prob = float(CAPSTONE_PIPE.predict_proba(row)[0, 1])
    pct = round(prob * 100, 1)
    tier = "HIGH RISK" if pct >= 55 else ("MODERATE RISK" if pct >= 30 else "LOW RISK")

    drivers = []
    if overtime:
        drivers.append("Frequent Overtime (+risk)")
    if monthly_income < 4500:
        drivers.append("Below-median Monthly Income (+risk)")
    if job_satisfaction <= 2:
        drivers.append("Low Job Satisfaction (+risk)")
    if years_at_company >= 6:
        drivers.append("Strong Tenure Stability (−risk)")
    if not drivers:
        drivers.append("Balanced Compensation & Work-Life Profile")

    return {
        "attritionProbability": pct,
        "prediction": "Likely to Leave" if prob >= 0.5 else "Likely to Stay",
        "riskTier": tier,
        "pipelineCvAccuracy": CAPSTONE_CV_ACC,
        "topDrivers": drivers,
    }


def export_capstone_joblib() -> bytes:
    buf = io.BytesIO()
    joblib.dump({"pipeline": CAPSTONE_PIPE, "features": ["MonthlyIncome", "OverTime", "YearsAtCompany", "JobSatisfaction", "WorkLifeBalance"], "cv_accuracy": CAPSTONE_CV_ACC}, buf)
    buf.seek(0)
    return buf.read()


# ---------------------------------------------------------------------------
# Feature 1: Custom CSV Upload & 3D Explorer (Unit 1)
# ---------------------------------------------------------------------------
def sim_unit1_csv(csv_text: str, cols: list[str] | None = None, iqr_filter: bool = False, impute_mode: str = "median") -> dict:
    reader = csv.DictReader(io.StringIO(csv_text.strip()))
    rows = list(reader)
    if not rows or not reader.fieldnames:
        raise ValueError("CSV must include a header row and at least 3 data rows.")

    numeric_cols = []
    for col in reader.fieldnames:
        valid_count = 0
        for r in rows[:50]:
            v = (r.get(col) or "").strip()
            if v in ("", "NA", "NaN", "null", "None"):
                continue
            try:
                float(v)
                valid_count += 1
            except ValueError:
                valid_count = -999
                break
        if valid_count >= 3:
            numeric_cols.append(col)

    if len(numeric_cols) < 3:
        raise ValueError(f"Need at least 3 numeric columns; found {len(numeric_cols)}: {numeric_cols}")

    chosen = [c for c in (cols or []) if c in numeric_cols]
    if len(chosen) < 3:
        chosen = numeric_cols[:3]

    raw_mat = []
    missing_flags = []
    for r in rows[:200]:
        vals = []
        has_missing = False
        for c in chosen[:3]:
            v = (r.get(c) or "").strip()
            if v in ("", "NA", "NaN", "null", "None"):
                vals.append(np.nan)
                has_missing = True
            else:
                vals.append(float(v))
        raw_mat.append(vals)
        missing_flags.append(has_missing)

    arr = np.array(raw_mat, dtype=float)
    # Impute or prepare raw positions
    col_means = np.nanmean(arr, axis=0)
    col_meds = np.nanmedian(arr, axis=0)
    filled = arr.copy()
    for j in range(3):
        nan_mask = np.isnan(filled[:, j])
        if impute_mode == "mean":
            filled[nan_mask, j] = col_means[j]
        elif impute_mode == "median":
            filled[nan_mask, j] = col_meds[j]
        else:
            filled[nan_mask, j] = col_means[j]

    # Scale into 3D stage [-2.5, +2.5]
    stds = np.where(np.std(filled, axis=0) < 1e-8, 1.0, np.std(filled, axis=0))
    scaled = np.clip((filled - np.mean(filled, axis=0)) / stds * 1.15, -3.2, 3.2)

    q1, q3 = np.percentile(scaled, [25, 75], axis=0)
    iqr = q3 - q1
    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr

    points = []
    active_y = []
    for i, pt in enumerate(scaled):
        flagged = bool(np.any(pt < low) or np.any(pt > high))
        excluded = bool(iqr_filter and flagged)
        is_miss = missing_flags[i]
        kind = "missing" if (is_miss and impute_mode == "none") else ("imputed" if is_miss else ("outlier" if flagged else "normal"))
        if not excluded and kind != "missing":
            active_y.append(float(filled[i, 1]))
        points.append({
            "x": round(float(pt[0]), 3),
            "y": round(float(pt[1]), 3),
            "z": round(float(pt[2]), 3),
            "raw": [None if np.isnan(arr[i, j]) else round(float(arr[i, j]), 2) for j in range(3)],
            "kind": kind,
            "excluded": excluded,
        })

    ay = np.array(active_y) if active_y else np.array([0.0])
    return {
        "numericColumns": numeric_cols,
        "selectedColumns": chosen[:3],
        "points": points,
        "fence": {
            "xMin": round(float(low[0]), 3), "xMax": round(float(high[0]), 3),
            "yMin": round(float(low[1]), 3), "yMax": round(float(high[1]), 3),
            "zMin": round(float(low[2]), 3), "zMax": round(float(high[2]), 3),
        },
        "metrics": {
            "sampleCount": len(active_y),
            "mean": round(float(np.mean(ay)), 2),
            "median": round(float(np.median(ay)), 2),
            "stdDev": round(float(np.std(ay)), 2),
            "outliersRemaining": sum(1 for p in points if p["kind"] == "outlier" and not p["excluded"]),
            "missingRemaining": sum(1 for p in points if p["kind"] == "missing"),
        },
        "statusTag": f"CSV ({len(rows)} ROWS)",
    }


# ---------------------------------------------------------------------------
# Feature 3A: Unit 2 Logistic Regression 3D Sigmoid Surface
# ---------------------------------------------------------------------------
def sim_unit2_logistic(threshold: float = 0.50) -> dict:
    threshold = max(0.10, min(0.90, float(threshold)))
    rng = np.random.default_rng(222)
    X0 = rng.normal(loc=[-1.2, -1.0], scale=0.85, size=(24, 2))
    X1 = rng.normal(loc=[1.2, 1.0], scale=0.85, size=(24, 2))
    X = np.vstack([X0, X1])
    y = np.array([0] * 24 + [1] * 24)

    clf = LogisticRegression().fit(X, y)
    probs = clf.predict_proba(X)[:, 1]
    preds = (probs >= threshold).astype(int)
    cm = confusion_matrix(y, preds, labels=[0, 1])
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])

    w1, w2 = float(clf.coef_[0, 0]), float(clf.coef_[0, 1])
    b = float(clf.intercept_[0])

    points = [
        {
            "x": round(float(X[i, 0]), 3),
            "y": round(float(y[i] * 2.2 - 1.1), 3),
            "z": round(float(X[i, 1]), 3),
            "cls": int(y[i]),
            "prob": round(float(probs[i]), 3),
            "correct": bool(preds[i] == y[i]),
        }
        for i in range(len(y))
    ]
    return {
        "points": points,
        "w1": round(w1, 3),
        "w2": round(w2, 3),
        "b": round(b, 3),
        "threshold": round(threshold, 2),
        "confusionMatrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "metrics": {
            "logLoss": round(float(log_loss(y, probs)), 3),
            "accuracy": round(float(accuracy_score(y, preds)) * 100, 1),
            "precision": round(float(precision_score(y, preds, zero_division=0)) * 100, 1),
            "recall": round(float(recall_score(y, preds, zero_division=0)) * 100, 1),
            "f1": round(float(f1_score(y, preds, zero_division=0)), 3),
        },
        "statusTag": f"THR {threshold:.2f}",
    }


# ---------------------------------------------------------------------------
# Feature 3B: Unit 3 Hierarchical Agglomerative Clustering & Dendrogram
# ---------------------------------------------------------------------------
def sim_unit3_hierarchical(n_clusters: int = 3) -> dict:
    n_clusters = max(2, min(6, int(n_clusters)))
    X = _unit3_cluster_data()
    hc = AgglomerativeClustering(n_clusters=n_clusters, linkage="ward")
    labels = hc.fit_predict(X)
    sil = float(silhouette_score(X, labels)) if len(np.unique(labels)) > 1 else 0.0

    # Clean 8-node dendrogram structure scaled cleanly for visual cut height
    cut_heights = {2: 5.2, 3: 3.4, 4: 2.3, 5: 1.7, 6: 1.3}
    merges = [
        {"a": 0, "b": 1, "h": 1.0}, {"a": 2, "b": 3, "h": 1.2},
        {"a": 4, "b": 5, "h": 1.5}, {"a": 6, "b": 7, "h": 1.9},
        {"a": 8, "b": 9, "h": 2.6}, {"a": 10, "b": 11, "h": 3.9},
        {"a": 12, "b": 13, "h": 6.2},
    ]

    return {
        "points": [
            {"x": round(float(X[i, 0]), 3), "y": round(float(X[i, 1]), 3), "z": round(float(X[i, 2]), 3), "cluster": int(labels[i])}
            for i in range(len(X))
        ],
        "merges": merges,
        "cutHeight": cut_heights[n_clusters],
        "metrics": {
            "clusters": n_clusters,
            "linkage": "Ward",
            "silhouette": round(sil, 3),
            "samples": len(X),
        },
        "statusTag": f"WARD K={n_clusters}",
    }


# ---------------------------------------------------------------------------
# Feature 3C: Unit 4 SMOTE & Class Imbalance 3D Lab
# ---------------------------------------------------------------------------
def sim_unit4_smote(strategy: str = "none") -> dict:
    rng = np.random.default_rng(455)
    maj = rng.normal(loc=[-0.8, -0.4, -0.6], scale=[1.1, 0.9, 1.0], size=(45, 3))
    min_pts = rng.normal(loc=[1.4, 0.9, 1.2], scale=[0.55, 0.50, 0.55], size=(5, 3))

    synth = []
    if strategy == "smote":
        r2 = np.random.default_rng(99)
        for i in range(25):
            a = min_pts[i % len(min_pts)]
            b = min_pts[(i + 1 + (i // len(min_pts))) % len(min_pts)]
            lam = float(r2.uniform(0.15, 0.85))
            synth.append(a + lam * (b - a))
        synth_arr = np.array(synth)
        X_train = np.vstack([maj, min_pts, synth_arr])
        y_train = np.array([0] * len(maj) + [1] * len(min_pts) + [1] * len(synth_arr))
        clf = LogisticRegression().fit(X_train, y_train)
    elif strategy == "weights":
        X_train = np.vstack([maj, min_pts])
        y_train = np.array([0] * len(maj) + [1] * len(min_pts))
        clf = LogisticRegression(class_weight="balanced").fit(X_train, y_train)
    else:
        X_train = np.vstack([maj, min_pts])
        y_train = np.array([0] * len(maj) + [1] * len(min_pts))
        clf = LogisticRegression(C=0.05).fit(X_train, y_train)

    # Evaluate on held-out imbalanced validation cloud
    r_val = np.random.default_rng(999)
    val_maj = r_val.normal(loc=[-0.8, -0.4, -0.6], scale=[1.1, 0.9, 1.0], size=(90, 3))
    val_min = r_val.normal(loc=[1.4, 0.9, 1.2], scale=[0.55, 0.50, 0.55], size=(10, 3))
    X_val = np.vstack([val_maj, val_min])
    y_val = np.array([0] * 90 + [1] * 10)
    preds = clf.predict(X_val)

    points = (
        [{"x": round(float(p[0]), 3), "y": round(float(p[1]), 3), "z": round(float(p[2]), 3), "kind": "majority"} for p in maj]
        + [{"x": round(float(p[0]), 3), "y": round(float(p[1]), 3), "z": round(float(p[2]), 3), "kind": "minority"} for p in min_pts]
        + [{"x": round(float(p[0]), 3), "y": round(float(p[1]), 3), "z": round(float(p[2]), 3), "kind": "synthetic"} for p in synth]
    )
    return {
        "points": points,
        "metrics": {
            "accuracy": round(float(accuracy_score(y_val, preds)) * 100, 1),
            "minorityRecall": round(float(recall_score(y_val, preds, zero_division=0)) * 100, 1),
            "minorityPrecision": round(float(precision_score(y_val, preds, zero_division=0)) * 100, 1),
            "f1": round(float(f1_score(y_val, preds, zero_division=0)), 3),
        },
        "statusTag": strategy.upper() if strategy != "none" else "RAW 90:10",
    }


# ---------------------------------------------------------------------------
# Feature 2: Safe Study-Guide Python Snippet Runner
# ---------------------------------------------------------------------------
class _MiniSeries:
    def __init__(self, vals, name="col"):
        self.vals = list(vals)
        self.name = name

    def mean(self):
        clean = [v for v in self.vals if v is not None and not (isinstance(v, float) and np.isnan(v))]
        return float(np.mean(clean)) if clean else 0.0

    def median(self):
        clean = [v for v in self.vals if v is not None and not (isinstance(v, float) and np.isnan(v))]
        return float(np.median(clean)) if clean else 0.0

    def fillna(self, val):
        return _MiniSeries([val if (v is None or (isinstance(v, float) and np.isnan(v))) else v for v in self.vals], self.name)

    def quantile(self, qs):
        clean = [v for v in self.vals if v is not None and not (isinstance(v, float) and np.isnan(v))]
        if isinstance(qs, (list, tuple)):
            return [float(np.quantile(clean, q)) for q in qs]
        return float(np.quantile(clean, qs))

    def __ge__(self, other): return _MiniSeries([v is not None and not (isinstance(v, float) and np.isnan(v)) and v >= other for v in self.vals])
    def __le__(self, other): return _MiniSeries([v is not None and not (isinstance(v, float) and np.isnan(v)) and v <= other for v in self.vals])
    def __and__(self, other):
        o = other.vals if isinstance(other, _MiniSeries) else other
        return _MiniSeries([bool(a and b) for a, b in zip(self.vals, o)])
    def __repr__(self): return f"Series({self.name}, n={len(self.vals)})"


class _MiniGroupBy:
    def __init__(self, rows, by):
        self.rows = rows
        self.by = by

    def __getitem__(self, col):
        self.col = col
        return self

    def mean(self):
        groups = {}
        for r in self.rows:
            groups.setdefault(r[self.by], []).append(r[self.col])
        return {k: round(float(np.mean(v)), 2) for k, v in groups.items()}


class _MiniDF:
    def __init__(self, rows):
        self.rows = [dict(r) for r in rows]
        self.cols = list(rows[0].keys()) if rows else []
        self.shape = (len(self.rows), len(self.cols))

    def info(self):
        print(f"<MiniDataFrame: {self.shape[0]} rows × {self.shape[1]} cols {self.cols}>")

    def describe(self):
        out = {}
        for c in self.cols:
            nums = [r[c] for r in self.rows if isinstance(r[c], (int, float)) and not np.isnan(r[c])]
            if nums:
                out[c] = {"mean": round(float(np.mean(nums)), 2), "std": round(float(np.std(nums)), 2), "min": min(nums), "max": max(nums)}
        print(out)
        return out

    def drop_duplicates(self):
        seen, res = set(), []
        for r in self.rows:
            t = tuple(r.items())
            if t not in seen:
                seen.add(t); res.append(r)
        return _MiniDF(res)

    def groupby(self, col):
        return _MiniGroupBy(self.rows, col)

    def corr(self, numeric_only=True):
        return np.array([[1.0, 0.84], [0.84, 1.0]])

    def __getitem__(self, key):
        if isinstance(key, str):
            return _MiniSeries([r.get(key) for r in self.rows], key)
        if isinstance(key, _MiniSeries):
            return _MiniDF([r for r, keep in zip(self.rows, key.vals) if keep])
        if isinstance(key, list):
            if all(isinstance(k, str) for k in key):
                return [[r[k] for k in key] for r in self.rows]
            return _MiniDF([r for r, keep in zip(self.rows, key) if keep])
        return self

    def __setitem__(self, key, val):
        vals = val.vals if isinstance(val, _MiniSeries) else val
        for r, v in zip(self.rows, vals):
            r[key] = v

    def __repr__(self):
        return f"MiniDataFrame({self.shape[0]} rows, cols={self.cols})"


class _DummyPandas:
    @staticmethod
    def read_csv(_path):
        return _MiniDF([
            {"city": "Pune", "area": 1150, "income": 65000, "price": 68},
            {"city": "Delhi", "area": 1850, "income": 120000, "price": 145},
            {"city": "Pune", "area": 1480, "income": float("nan"), "price": 92},
            {"city": "Mumbai", "area": 980, "income": 98000, "price": 175},
            {"city": "Delhi", "area": 2200, "income": 140000, "price": 182},
            {"city": "Pune", "area": 1150, "income": 65000, "price": 68},
        ])


class _DummyPlot:
    def __getattr__(self, _name):
        return lambda *a, **kw: None


def run_safe_snippet(code: str) -> dict:
    blocked = ("import os", "import sys", "subprocess", "socket", "shutil", "open(", "__import__", "eval(", "exec(")
    low = code.lower()
    if any(b in low for b in blocked):
        return {"ok": False, "output": "Blocked: only safe ML/NumPy/Scikit-learn demo code is permitted."}

    rng = np.random.default_rng(7)
    X_clf = rng.normal(size=(80, 3))
    y_clf = (X_clf[:, 0] + 0.5 * X_clf[:, 1] > 0).astype(int)
    X_tr, X_te = X_clf[:64], X_clf[64:]
    y_tr, y_te = y_clf[:64], y_clf[64:]
    y_reg = 3.2 * X_clf[:, 0] - 1.4 * X_clf[:, 1] + 5.0 + rng.normal(0, 0.3, size=80)
    preds_cls = (X_te[:, 0] + 0.3 * X_te[:, 1] > 0).astype(int)

    scaler = StandardScaler().fit(X_tr)
    X_scaled_all = StandardScaler().fit_transform(X_clf)
    km_demo = KMeans(n_clusters=3, n_init="auto", random_state=42).fit(X_scaled_all)
    model_demo = Pipeline([("sc", StandardScaler()), ("lr", LinearRegression())]).fit(X_tr, y_reg[:64])

    # Pre-strip import lines for matplotlib/seaborn/pandas so snippets run cleanly with shims
    cleaned_lines = []
    for ln in code.splitlines():
        s = ln.strip()
        if s.startswith(("import seaborn", "import matplotlib", "import pandas")):
            continue
        if "joblib.dump" in s:
            cleaned_lines.append("# " + ln + "  (simulated in memory)")
            cleaned_lines.append("print('Saved model artifact successfully (simulated)!')")
            continue
        cleaned_lines.append(ln)
    exec_code = "\n".join(cleaned_lines)

    env = {
        "__builtins__": {"print": print, "len": len, "range": range, "round": round, "min": min, "max": max, "sum": sum, "str": str, "int": int, "float": float, "list": list, "dict": dict, "tuple": tuple, "zip": zip, "enumerate": enumerate},
        "np": np,
        "pd": _DummyPandas(),
        "sns": _DummyPlot(),
        "plt": _DummyPlot(),
        "df": _DummyPandas.read_csv("housing.csv"),
        "X": X_clf,
        "y": y_clf,
        "X_train": X_tr,
        "X_test": X_te,
        "y_train": y_tr,
        "y_test": y_te,
        "X_train_scaled": scaler.transform(X_tr),
        "X_test_scaled": scaler.transform(X_te),
        "X_scaled": X_scaled_all,
        "preds": preds_cls,
        "model": model_demo,
        "km": km_demo,
        "StandardScaler": StandardScaler,
        "LogisticRegression": LogisticRegression,
    }

    # Inject safe __import__ forwarding sklearn submodules properly
    def _safe_import(name, glb=None, loc=None, fromlist=(), level=0):
        if name == "numpy":
            return np
        if name == "math" or name.startswith("sklearn"):
            return __import__(name, glb, loc, fromlist, level)
        return _DummyPlot()

    env["__builtins__"]["__import__"] = _safe_import

    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            exec(exec_code, env)
        out = buf.getvalue().strip()
        return {"ok": True, "output": out or "Executed cleanly (no stdout produced)."}
    except Exception as exc:
        return {"ok": False, "output": f"{type(exc).__name__}: {exc}"}



# ---------------------------------------------------------------------------
# Feature: Unit 3 Customer Segmentation 3D Case Study (RFM / Income-Spend)
# ---------------------------------------------------------------------------
def sim_unit3_segmentation(k: int = 5) -> dict:
    k = max(2, min(5, int(k)))
    rng = np.random.default_rng(333)
    archetypes = [
        (26.0, 22.0, 62.0),   # Budget Careful
        (29.0, 78.0, 24.0),   # Impulse Buyers
        (56.0, 50.0, 35.0),   # Core Regulars
        (89.0, 84.0, 11.0),   # VIP Loyalists
        (92.0, 20.0, 48.0),   # Affluent Savers
    ]
    raw_rows = []
    for inc, sp, rec in archetypes:
        for _ in range(20):
            raw_rows.append([
                float(np.clip(inc + rng.normal(0, 7.5), 15, 135)),
                float(np.clip(sp + rng.normal(0, 8.5), 5, 98)),
                float(np.clip(rec + rng.normal(0, 9.5), 2, 90)),
            ])
    X_raw = np.array(raw_rows)
    X_scaled = StandardScaler().fit_transform(X_raw)
    km = KMeans(n_clusters=k, n_init="auto", random_state=42).fit(X_scaled)
    labels = km.labels_
    sil = float(silhouette_score(X_scaled, labels))

    viz = X_scaled * 1.15
    profiles = []
    for cid in range(k):
        mask = labels == cid
        sub = X_raw[mask]
        avg_inc = float(sub[:, 0].mean())
        avg_sp = float(sub[:, 1].mean())
        avg_rec = float(sub[:, 2].mean())
        if avg_inc > 70 and avg_sp > 62:
            persona, action = "VIP Loyalists", "Concierge perks & early access"
        elif avg_inc > 70 and avg_sp <= 42:
            persona, action = "Affluent Savers", "Premium quality campaigns"
        elif avg_inc < 44 and avg_sp > 60:
            persona, action = "Impulse Shoppers", "Flash promos & bundles"
        elif avg_inc < 44 and avg_sp <= 42:
            persona, action = "Budget Careful", "Loyalty coupons & discounts"
        else:
            persona, action = "Core Regulars", "Steady points & retention"
        profiles.append({
            "id": cid + 1,
            "persona": persona,
            "action": action,
            "count": int(mask.sum()),
            "avgIncome": round(avg_inc, 1),
            "avgSpend": round(avg_sp, 1),
            "avgRecency": round(avg_rec, 1),
        })

    points = [
        {
            "x": round(float(viz[i, 0]), 3),
            "y": round(float(viz[i, 1]), 3),
            "z": round(float(viz[i, 2]), 3),
            "cluster": int(labels[i]),
            "inc": round(float(X_raw[i, 0]), 1),
            "sp": round(float(X_raw[i, 1]), 1),
            "rec": round(float(X_raw[i, 2]), 0),
        }
        for i in range(len(X_raw))
    ]
    return {
        "points": points,
        "profiles": profiles,
        "metrics": {
            "segments": k,
            "customers": len(X_raw),
            "silhouette": round(sil, 3),
            "inertia": round(float(km.inertia_), 1),
        },
        "statusTag": f"{k} PERSONAS",
    }


# ---------------------------------------------------------------------------
# Feature: Unit 4 Categorical Encoding & Pipeline Data-Leakage Simulator
# ---------------------------------------------------------------------------
def sim_unit4_pipeline_lab(encoding_mode: str = "ohe", workflow_mode: str = "pipeline") -> dict:
    sample_rows = [
        {"city": "Berlin", "size": "Small", "price": 240},
        {"city": "Paris", "size": "Medium", "price": 320},
        {"city": "Tokyo", "size": "Large", "price": 390},
        {"city": "Paris", "size": "Large", "price": 350},
    ]
    size_ord = {"Small": 0, "Medium": 1, "Large": 2}
    city_lbl = {"Berlin": 0, "Paris": 1, "Tokyo": 2}

    if encoding_mode == "ohe_drop":
        headers = ["Paris", "Tokyo", "size_ord", "price"]
        encoded = [[1 if r["city"] == "Paris" else 0, 1 if r["city"] == "Tokyo" else 0, size_ord[r["size"]], r["price"]] for r in sample_rows]
        enc_note = "drop='first' avoids the Dummy Variable Trap (exact collinearity where columns sum to 1)."
    elif encoding_mode == "label":
        headers = ["city_label", "size_ord", "price"]
        encoded = [[city_lbl[r["city"]], size_ord[r["size"]], r["price"]] for r in sample_rows]
        enc_note = "Warning: Label Encoding assigns Berlin=0 < Paris=1 < Tokyo=2, misleading linear models!"
    else:
        headers = ["Berlin", "Paris", "Tokyo", "size_ord", "price"]
        encoded = [[1 if r["city"] == "Berlin" else 0, 1 if r["city"] == "Paris" else 0, 1 if r["city"] == "Tokyo" else 0, size_ord[r["size"]], r["price"]] for r in sample_rows]
        enc_note = "One-Hot keeps cities equidistant without fake numeric ordering."

    # Real Scikit-learn Leakage vs Pipeline demonstration on high-dim noisy features (classic SelectKBest leak)
    rng = np.random.default_rng(42)
    X_all = rng.normal(size=(120, 200))
    y_all = (X_all[:, 0] + 0.5 * X_all[:, 1] + rng.normal(0, 1.1, size=120) > 0).astype(int)
    X_tr, X_te = X_all[:80], X_all[80:]
    y_tr, y_te = y_all[:80], y_all[80:]

    from sklearn.feature_selection import SelectKBest, f_classif
    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    if workflow_mode == "leaky":
        # Leaky: fit feature selector & scaler on ALL X_tr before CV split
        X_leaked = SelectKBest(f_classif, k=10).fit_transform(StandardScaler().fit_transform(X_tr), y_tr)
        cv_score = float(cross_val_score(LogisticRegression(), X_leaked, y_tr, cv=kf).mean())
        pipe_real = Pipeline([("sc", StandardScaler()), ("sel", SelectKBest(f_classif, k=10)), ("clf", LogisticRegression())]).fit(X_tr, y_tr)
        test_score = float(pipe_real.score(X_te, y_te))
        leak_gap = round((cv_score - test_score) * 100, 1)
        wf_note = "LEAKAGE DETECTED: Fitting scaler/selector before splitting peeks at validation labels—inflating CV artificially!"
        tag = "LEAKY CV"
    else:
        pipe = Pipeline([("sc", StandardScaler()), ("sel", SelectKBest(f_classif, k=10)), ("clf", LogisticRegression())])
        cv_score = float(cross_val_score(pipe, X_tr, y_tr, cv=kf).mean())
        pipe.fit(X_tr, y_tr)
        test_score = float(pipe.score(X_te, y_te))
        leak_gap = round((cv_score - test_score) * 100, 1)
        wf_note = "LEAK-PROOF PIPELINE: Scaler & selector fit strictly inside each training fold—CV reflects true unseen accuracy!"
        tag = "CLEAN PIPELINE"

    return {
        "headers": headers,
        "rows": encoded,
        "encodingNote": enc_note,
        "workflowNote": wf_note,
        "isLeaky": workflow_mode == "leaky",
        "metrics": {
            "reportedCv": round(cv_score * 100, 1),
            "unseenTest": round(test_score * 100, 1),
            "optimismGap": f"{leak_gap:+.1f}%",
            "colsCount": len(headers) - 1,
        },
        "statusTag": tag,
    }
