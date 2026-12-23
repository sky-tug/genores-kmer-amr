"""Metrics and the cross-validation runner.

Resistant is the positive class throughout. A NaN probability means "no
prediction": it lowers coverage instead of being scored as a guess, which keeps
a model that abstains from looking better than one that answers and is wrong.
"""
from __future__ import annotations

import math

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from kmers import top_variance_columns

METRIC_KEYS = ["f1", "roc_auc", "sensitivity", "specificity", "balanced_accuracy", "coverage"]


def binary_metrics(y_true, prob, threshold: float = 0.5) -> dict:
    """F1, ROC-AUC, sensitivity, specificity, balanced accuracy and coverage."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(prob, dtype=float)
    has_pred = ~np.isnan(p)
    coverage = float(has_pred.mean()) if y.size else math.nan
    y, p = y[has_pred], p[has_pred]
    pred = (p >= threshold).astype(int)

    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())

    def ratio(a, b):
        return a / b if b else math.nan

    sens, spec = ratio(tp, tp + fn), ratio(tn, tn + fp)
    return {
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "roc_auc": float(roc_auc_score(y, p)) if len(set(y.tolist())) == 2 else math.nan,
        "sensitivity": sens,
        "specificity": spec,
        "balanced_accuracy": (sens + spec) / 2 if not (math.isnan(sens) or math.isnan(spec)) else math.nan,
        "coverage": coverage,
        "n": int(y.size), "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }


def build_models(n_train: int, n_pos: int, seed: int, use_gpu: bool = False) -> dict:
    """The three predictors compared in this experiment.

    ``majority`` is the reference: it ignores the genome and always answers with the
    training-set prevalence. Any learned model has to beat it to be worth anything.
    """
    models = {"majority": None,
              "logistic_regression": make_pipeline(
                  StandardScaler(),
                  LogisticRegression(C=0.01, class_weight="balanced", max_iter=5000))}
    try:
        from xgboost import XGBClassifier
    except ImportError:
        return models
    pos = max(n_pos, 1)
    models["xgboost"] = XGBClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
        colsample_bytree=0.3, scale_pos_weight=(n_train - pos) / pos,
        tree_method="hist", device="cuda" if use_gpu else "cpu",
        random_state=seed, eval_metric="logloss", n_jobs=-1)
    return models


def cross_validate(X: np.ndarray, y: np.ndarray, canonical: np.ndarray, k: int,
                   n_splits: int = 5, n_repeats: int = 3, top_features: int = 20_000,
                   seed: int = 42, use_gpu: bool = False, verbose: bool = True):
    """Repeated stratified k-fold cross-validation of every model.

    Feature selection happens **inside** each fold and sees training rows only, so
    no information crosses from the held-out genomes into the model.

    Returns ``(fold_rows, oof, importance)``: per-fold metrics, out-of-fold
    probabilities per model and repeat, and summed XGBoost gain per k-mer code.
    """
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    names = list(build_models(len(y), int(y.sum()), seed, use_gpu))
    oof = {m: np.full((n_repeats, len(y)), np.nan) for m in names}
    fold_rows, importance = [], {}

    for split, (tr, te) in enumerate(cv.split(np.zeros(len(y)), y)):
        repeat, fold = divmod(split, n_splits)
        cols = top_variance_columns(X, tr, top_features)
        Xtr = np.log1p(X[np.ix_(tr, cols)].astype(np.float32))
        Xte = np.log1p(X[np.ix_(te, cols)].astype(np.float32))
        models = build_models(len(tr), int(y[tr].sum()), seed + split, use_gpu)

        for name, model in models.items():
            if name == "majority":
                prob = np.full(len(te), y[tr].mean())
            else:
                model.fit(Xtr, y[tr])
                prob = model.predict_proba(Xte)[:, 1]
                if name == "xgboost":
                    for fname, g in model.get_booster().get_score(importance_type="gain").items():
                        code = int(canonical[cols[int(fname[1:])]])
                        importance[code] = importance.get(code, 0.0) + g
            oof[name][repeat, te] = prob
            fold_rows.append({"model": name, "repeat": repeat + 1, "fold": fold + 1,
                              **binary_metrics(y[te], prob)})
        if verbose:
            shown = {r["model"]: r["roc_auc"] for r in fold_rows[-len(models):]}
            print(f"  repeat {repeat + 1} fold {fold + 1}: "
                  + " | ".join(f"{m} AUC={v:.3f}" for m, v in shown.items()))
    return fold_rows, oof, importance


def summarize(fold_rows: list[dict]) -> list[dict]:
    """Mean and standard deviation of every metric, per model."""
    out = []
    for model in dict.fromkeys(r["model"] for r in fold_rows):
        row = {"model": model}
        for key in METRIC_KEYS:
            vals = [r[key] for r in fold_rows if r["model"] == model and not math.isnan(r[key])]
            row[f"{key}_mean"] = round(float(np.mean(vals)), 4) if vals else math.nan
            row[f"{key}_sd"] = round(float(np.std(vals, ddof=1)), 4) if len(vals) > 1 else 0.0
        out.append(row)
    return out


def kmer_association(X: np.ndarray, y: np.ndarray, canonical: np.ndarray, k: int,
                     codes: list[int], min_count: int = 1) -> list[dict]:
    """Presence/absence association between each k-mer and the phenotype.

    For every k-mer a 2x2 table (present/absent against resistant/susceptible) is
    tested with Fisher's exact test, and p-values are corrected for multiple
    testing with the Benjamini-Hochberg procedure. This is the single-locus
    version of a k-mer genome-wide association study: it says which k-mers track
    the phenotype, not which ones cause it.
    """
    from scipy.stats import fisher_exact

    lookup = {int(c): i for i, c in enumerate(canonical)}
    rows = []
    for code in codes:
        col = lookup.get(int(code))
        if col is None:
            continue
        present = X[:, col] >= min_count
        a = int((present & (y == 1)).sum())   # resistant, present
        b = int((present & (y == 0)).sum())   # susceptible, present
        c = int((~present & (y == 1)).sum())
        d = int((~present & (y == 0)).sum())
        odds, p = fisher_exact([[a, b], [c, d]])
        rows.append({"code": int(code), "present_resistant": a, "present_susceptible": b,
                     "absent_resistant": c, "absent_susceptible": d,
                     "frac_resistant": a / (a + c) if a + c else math.nan,
                     "frac_susceptible": b / (b + d) if b + d else math.nan,
                     "odds_ratio": float(odds), "p_value": float(p)})
    # Benjamini-Hochberg correction over the k-mers actually tested
    m = len(rows)
    for rank, row in enumerate(sorted(rows, key=lambda r: r["p_value"]), 1):
        row["q_value"] = min(1.0, row["p_value"] * m / rank)
    running = 1.0
    for row in sorted(rows, key=lambda r: r["p_value"], reverse=True):
        running = min(running, row["q_value"])
        row["q_value"] = running
    return sorted(rows, key=lambda r: r["p_value"])


def jaccard_distances(X: np.ndarray, columns: np.ndarray) -> np.ndarray:
    """Pairwise Jaccard distance between genomes on k-mer presence/absence.

    Used as a cheap stand-in for genome relatedness: two genomes from the same
    clonal lineage share almost all of their k-mers.
    """
    B = (X[:, columns] > 0).astype(np.float32)
    inter = B @ B.T
    sizes = B.sum(axis=1)
    union = sizes[:, None] + sizes[None, :] - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        dist = 1.0 - np.where(union > 0, inter / union, 0.0)
    np.fill_diagonal(dist, 0.0)
    return dist


def nearest_neighbour_concordance(dist: np.ndarray, y) -> tuple[float, float]:
    """Share of genomes whose closest relative carries the same phenotype.

    Returns ``(observed, chance)``. The chance value is what the same statistic
    would give if the phenotypes were shuffled, so the two are directly
    comparable: well above chance means phenotype tracks relatedness, and a
    random train/test split is then optimistic.
    """
    y = np.asarray(y)
    d = dist.copy()
    np.fill_diagonal(d, np.inf)
    observed = float((y[np.argmin(d, axis=1)] == y).mean())
    n = len(y)
    chance = sum((c / n) * ((c - 1) / (n - 1)) for c in np.bincount(y) if c)
    return observed, float(chance)


def pcoa(dist: np.ndarray, n_components: int = 2):
    """Classical multidimensional scaling (principal coordinates analysis).

    Returns the coordinates and the fraction of variation each axis explains.
    """
    n = dist.shape[0]
    J = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * J @ (dist ** 2) @ J
    vals, vecs = np.linalg.eigh(B)
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    pos = np.clip(vals, 0, None)
    coords = vecs[:, :n_components] * np.sqrt(pos[:n_components])
    explained = pos[:n_components] / pos.sum() if pos.sum() else np.zeros(n_components)
    return coords, explained
