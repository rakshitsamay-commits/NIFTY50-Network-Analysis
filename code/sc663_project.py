#!/usr/bin/env python3
"""SC 663 course project: sparse Gaussian graphical model estimation.

Reproduces Part A and Part C from fixed seeds. Part B runs when a daily-price
CSV is supplied (wide format: Date plus one column per ticker).

Core methods:
  * Part A Q generators: diagonal dominance and partial orthogonalization.
  * Estimators: Graphical Lasso (scikit-learn) and neighbourhood selection
    (nodewise Lasso, OR symmetrization).
  * A coordinate-descent Lasso implementation is validated against sklearn.
  * Part C: log-sum penalty solved by majorization-minimization, with each
    weighted graphical-lasso subproblem solved by a spectral ADMM routine.
"""
from __future__ import annotations

import argparse
import json
import math
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from scipy.linalg import solve_triangular
from sklearn.covariance import graphical_lasso
from sklearn.linear_model import Lasso, lasso_path
import zlib
from sklearn.exceptions import ConvergenceWarning
from joblib import Parallel, delayed, parallel_config

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
for _p in (DATA, RESULTS, FIGURES):
    _p.mkdir(parents=True, exist_ok=True)

SEED = 6632026
P = 40
SAMPLE_SIZES = [25, 60, 160]
N_REPS = 20
N_LAMBDAS = 8
# Convergence settings selected after testing all four planted Q scenarios,
# including the relatively ill-conditioned hub/partial-orthogonalization case.
GLASSO_PRIMARY = dict(mode="cd", tol=1e-4, enet_tol=1e-5, max_iter=1000, eps=1e-3)
GLASSO_STRICT = dict(mode="cd", tol=1e-5, enet_tol=1e-6, max_iter=3000, eps=1e-4)
LASSO_MAX_ITER = 5000
LASSO_TOL = 1e-4


def upper_edges(mask: np.ndarray) -> np.ndarray:
    return np.triu(np.asarray(mask, dtype=bool), 1)


def graph_er(p: int, prob: float, rng: np.random.Generator) -> np.ndarray:
    a = np.triu(rng.random((p, p)) < prob, 1)
    return a | a.T


def graph_hub(p: int) -> np.ndarray:
    """Four-hub graph: four hubs, nine private leaves each, hubs in a cycle."""
    if p != 40:
        raise ValueError("The provided hub construction is defined for p=40.")
    a = np.zeros((p, p), dtype=bool)
    hubs = [0, 1, 2, 3]
    leaves = np.arange(4, 40).reshape(4, 9)
    for h, group in zip(hubs, leaves):
        a[h, group] = True
        a[group, h] = True
    for k in range(4):
        u, v = hubs[k], hubs[(k + 1) % 4]
        a[u, v] = a[v, u] = True
    return a


def make_q_diagonal_dominance(mask: np.ndarray, rng: np.random.Generator,
                              delta: float = 0.25) -> np.ndarray:
    """Oct-30 lecture method 1: symmetric random edges + strict dominance."""
    p = mask.shape[0]
    M = np.zeros((p, p), dtype=float)
    vals = rng.uniform(-1.0, 1.0, size=(p, p))
    iu = np.triu_indices(p, 1)
    M[iu] = vals[iu] * mask[iu]
    M[(iu[1], iu[0])] = M[iu]
    np.fill_diagonal(M, np.sum(np.abs(M), axis=1) + delta)
    d = np.diag(M).copy()
    Dm12 = np.diag(1.0 / np.sqrt(d))
    Q = Dm12 @ M @ Dm12
    # Preserve exact topology and unit diagonal against roundoff.
    Q[~mask] = 0.0
    np.fill_diagonal(Q, 1.0)
    return 0.5 * (Q + Q.T)


def make_q_partial_orthogonalization(mask: np.ndarray,
                                     rng: np.random.Generator) -> np.ndarray:
    """Oct-30 lecture method 2: orthogonalize each row to earlier non-neighbours."""
    p = mask.shape[0]
    M = rng.normal(size=(p, p))
    for i in range(p):
        earlier_non = [j for j in range(i) if not mask[i, j]]
        if earlier_non:
            A = M[earlier_non, :].T  # columns span earlier non-neighbour rows
            H, _ = np.linalg.qr(A, mode="reduced")
            v = M[i] - H @ (H.T @ M[i])
        else:
            v = M[i].copy()
        nv = np.linalg.norm(v)
        if nv < 1e-10:
            # A fresh Gaussian vector almost surely leaves a nonzero residual.
            for _ in range(10):
                candidate = rng.normal(size=p)
                if earlier_non:
                    candidate = candidate - H @ (H.T @ candidate)
                nv = np.linalg.norm(candidate)
                if nv >= 1e-10:
                    v = candidate
                    break
            else:
                raise RuntimeError("Partial orthogonalization became rank deficient.")
        M[i] = v / nv
    Q = M @ M.T
    Q = 0.5 * (Q + Q.T)
    # The zeros are exact by construction; explicitly clean numerical residuals.
    Q[~mask] = 0.0
    np.fill_diagonal(Q, 1.0)
    eigmin = float(np.linalg.eigvalsh(Q).min())
    if eigmin <= 1e-9:
        raise RuntimeError(f"Partial-orthogonalization Q not numerically PD: {eigmin}")
    return Q


def validate_q(Q: np.ndarray, mask: np.ndarray, name: str) -> Dict[str, float]:
    eig = np.linalg.eigvalsh(Q)
    nonedge_max = float(np.max(np.abs(Q[~mask & ~np.eye(Q.shape[0], dtype=bool)])))
    if eig.min() <= 0:
        raise ValueError(f"{name} is not positive definite: lambda_min={eig.min()}")
    if nonedge_max > 1e-8:
        raise ValueError(f"{name} violates graph zero pattern: {nonedge_max}")
    strengths = np.abs(Q[upper_edges(mask)])
    return {
        "lambda_min": float(eig.min()),
        "lambda_max": float(eig.max()),
        "n_edges": int(upper_edges(mask).sum()),
        "edge_strength_mean": float(strengths.mean()),
        "edge_strength_min": float(strengths.min()),
        "edge_strength_max": float(strengths.max()),
        "max_abs_nonedge": nonedge_max,
    }


def sample_gaussian_from_precision(Q: np.ndarray, n: int,
                                   rng: np.random.Generator) -> np.ndarray:
    """Sample rows x~N(0,Q^-1) using Q=LL^T and x=L^-T z."""
    L = np.linalg.cholesky(Q)
    Z = rng.normal(size=(n, Q.shape[0]))
    return solve_triangular(L.T, Z.T, lower=False).T


def standardize(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    X = X - X.mean(axis=0, keepdims=True)
    sd = X.std(axis=0, ddof=0, keepdims=True)
    sd[sd < 1e-12] = 1.0
    return X / sd


def covariance_of_standardized(X: np.ndarray) -> np.ndarray:
    Xs = standardize(X)
    return (Xs.T @ Xs) / Xs.shape[0]


def lambda_grid(S: np.ndarray, n_lambdas: int = N_LAMBDAS) -> np.ndarray:
    p = S.shape[0]
    mx = np.max(np.abs(S[np.triu_indices(p, 1)]))
    mx = max(float(mx), 1e-6)
    # Include a near-empty graph and descend to a relatively dense solution.
    ratios = np.linspace(0.95, 0.20, n_lambdas)
    return mx * ratios


def edge_mask_from_precision(Q: np.ndarray, threshold: float = 1e-5) -> np.ndarray:
    m = np.abs(Q) > threshold
    np.fill_diagonal(m, False)
    return m | m.T


def graph_glasso(S: np.ndarray, alpha: float) -> np.ndarray:
    """Fit Graphical Lasso without hiding convergence failures.

    The primary tolerance/iteration budget is used first. If sklearn emits a
    convergence warning, retry once with stricter settings; a second warning
    is promoted to an exception so an unconverged estimate is never silently
    included in reported metrics.
    """
    S = 0.5 * (np.asarray(S, float) + np.asarray(S, float).T)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            _, precision = graphical_lasso(S, alpha=float(alpha), **GLASSO_PRIMARY)
    except ConvergenceWarning:
        warnings.warn(
            f"Graphical Lasso alpha={alpha:.6g} required a stricter retry.",
            RuntimeWarning,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            _, precision = graphical_lasso(S, alpha=float(alpha), **GLASSO_STRICT)
    precision = 0.5 * (precision + precision.T)
    if not np.all(np.isfinite(precision)) or np.linalg.eigvalsh(precision).min() <= 0:
        raise RuntimeError("Graphical Lasso returned a non-finite or non-PD precision estimate.")
    return precision


def neighborhood_selection(X: np.ndarray, alpha: float,
                           threshold: float = 1e-6) -> np.ndarray:
    """Nodewise Lasso regressions, combined with the OR symmetrization rule."""
    X = standardize(X)
    n, p = X.shape
    selected = np.zeros((p, p), dtype=bool)
    for j in range(p):
        idx = np.arange(p) != j
        model = Lasso(alpha=float(alpha), fit_intercept=False,
                      max_iter=LASSO_MAX_ITER, tol=LASSO_TOL, selection="cyclic")
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            model.fit(X[:, idx], X[:, j])
        selected[j, idx] = np.abs(model.coef_) > threshold
    out = selected | selected.T
    np.fill_diagonal(out, False)
    return out


def soft_threshold(x: np.ndarray, t: float) -> np.ndarray:
    return np.sign(x) * np.maximum(np.abs(x) - t, 0.0)


def neighborhood_selection_path(X: np.ndarray, alphas: np.ndarray,
                                threshold: float = 1e-6) -> np.ndarray:
    """Fit all nodewise Lasso paths once, then return OR graphs for each alpha.

    alphas must be in descending order. This is substantially faster than
    refitting p separate Lasso models independently at every lambda.
    """
    X = standardize(X)
    n, p = X.shape
    selected = np.zeros((len(alphas), p, p), dtype=bool)
    for j in range(p):
        idx = np.arange(p) != j
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            aa, coefs, _ = lasso_path(X[:, idx], X[:, j], alphas=alphas,
                                      max_iter=LASSO_MAX_ITER, tol=LASSO_TOL,
                                      precompute="auto")
        # sklearn preserves supplied descending alpha order for lasso_path.
        for k in range(len(alphas)):
            selected[k, j, idx] = np.abs(coefs[:, k]) > threshold
    out = selected | selected.transpose(0, 2, 1)
    for k in range(len(alphas)):
        np.fill_diagonal(out[k], False)
    return out


def lasso_coordinate_descent(X: np.ndarray, y: np.ndarray, alpha: float,
                             max_iter: int = 5000, tol: float = 1e-9) -> np.ndarray:
    """Own cyclic coordinate-descent Lasso for 0.5/n||y-Xb||^2+alpha||b||_1.

    Inputs are expected centred; columns need not have unit norm.
    """
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    n, p = X.shape
    b = np.zeros(p)
    residual = y.copy()
    norms = np.sum(X * X, axis=0) / n
    for _ in range(max_iter):
        largest = 0.0
        for j in range(p):
            if norms[j] <= 1e-14:
                continue
            old = b[j]
            rho = float(X[:, j] @ residual / n + norms[j] * old)
            new = float(soft_threshold(np.array(rho), alpha) / norms[j])
            delta = new - old
            if delta != 0.0:
                residual -= X[:, j] * delta
                b[j] = new
                largest = max(largest, abs(delta))
        if largest < tol:
            break
    return b


def validate_custom_lasso(q_map: Dict[str, np.ndarray]) -> Dict[str, float]:
    """Compare our coordinate-descent Lasso with sklearn on a Part A sample.

    The validation uses one nodewise regression from the ER / diagonal-
    dominance, N=160 Part A setting, making it directly representative of
    the project's neighbourhood-selection subproblem.
    """
    Q = q_map["Erdos-Renyi__Diagonal dominance"]
    p, n = Q.shape[0], 160
    rng = np.random.default_rng(SEED + 100000 + 1000 * n)  # Part A rep 0
    X = standardize(sample_gaussian_from_precision(Q, n, rng))
    response_node = 4
    predictor_idx = np.arange(p) != response_node
    Xpred = X[:, predictor_idx]
    y = X[:, response_node]
    alpha = 0.10
    ours = lasso_coordinate_descent(Xpred, y, alpha, max_iter=20000, tol=1e-11)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        ref = Lasso(alpha=alpha, fit_intercept=False,
                    max_iter=50000, tol=1e-11).fit(Xpred, y).coef_
    result = {
        "setting": "one nodewise regression from Part A ER / diagonal-dominance, N=160, repetition 0",
        "p": p, "N": n, "response_node_zero_based": response_node,
        "alpha": alpha,
        "max_abs_coefficient_difference": float(np.max(np.abs(ours - ref))),
        "l2_coefficient_difference": float(np.linalg.norm(ours - ref)),
        "custom_nonzero": int(np.sum(np.abs(ours) > 1e-8)),
        "sklearn_nonzero": int(np.sum(np.abs(ref) > 1e-8)),
    }
    pd.DataFrame({"predictor_node": np.where(predictor_idx)[0],
                  "custom_cd": ours, "sklearn_lasso": ref,
                  "abs_difference": np.abs(ours-ref)}).to_csv(RESULTS / "custom_lasso_nodewise_validation.csv", index=False)
    (RESULTS / "custom_lasso_nodewise_validation.json").write_text(json.dumps(result, indent=2))
    return result


def confusion_metrics(truth: np.ndarray, estimate: np.ndarray) -> Dict[str, float]:
    # Count each undirected off-diagonal pair exactly once. Counting the full
    # symmetric matrix would double-count edges and incorrectly include the
    # diagonal among true negatives, understating the false-positive rate.
    t = upper_edges(truth)
    e = upper_edges(estimate)
    valid = np.triu(np.ones(t.shape, dtype=bool), 1)
    tp = int(np.sum(t & e & valid))
    fp = int(np.sum((~t) & e & valid))
    fn = int(np.sum(t & (~e) & valid))
    tn = int(np.sum((~t) & (~e) & valid))
    tpr = tp / (tp + fn) if tp + fn else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    return {"TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "TPR": tpr, "FPR": fpr, "F1": f1, "precision": precision}


def save_network_figure(mask: np.ndarray, path: Path, title: str) -> None:
    G = nx.from_numpy_array(mask.astype(int))
    pos = nx.spring_layout(G, seed=SEED, iterations=100)
    fig, ax = plt.subplots(figsize=(5.4, 4.3))
    nx.draw_networkx(G, pos=pos, ax=ax, node_size=150, font_size=6,
                     width=0.8, with_labels=True, edge_color="#53749A",
                     node_color="#E7EDF4", linewidths=0.5)
    ax.set_title(title)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _part_a_one_rep(Q: np.ndarray, truth: np.ndarray, graph_name: str,
                    generator: str, n: int, rep: int, scenario_idx: int) -> List[Dict[str, object]]:
    rng = np.random.default_rng(SEED + 100000 * (scenario_idx + 1) + 1000 * n + rep)
    X = standardize(sample_gaussian_from_precision(Q, n, rng))
    S = (X.T @ X) / n
    lambdas = lambda_grid(S)
    ns_path = neighborhood_selection_path(X, lambdas)
    rows = []
    for li, alpha in enumerate(lambdas):
        qhat = graph_glasso(S, alpha)
        met = confusion_metrics(truth, edge_mask_from_precision(qhat))
        rows.append({"network": graph_name, "generator": generator, "N": n,
                     "rep": rep, "lambda_index": li,
                     "lambda_ratio": float(np.linspace(0.95, 0.20, N_LAMBDAS)[li]),
                     "lambda": float(alpha),
                     "estimator": "Graphical Lasso", **met})
        met2 = confusion_metrics(truth, ns_path[li])
        rows.append({"network": graph_name, "generator": generator, "N": n,
                     "rep": rep, "lambda_index": li,
                     "lambda_ratio": float(np.linspace(0.95, 0.20, N_LAMBDAS)[li]),
                     "lambda": float(alpha),
                     "estimator": "Neighbourhood selection (OR)", **met2})
    return rows


def run_part_a() -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, np.ndarray]]:
    rng_master = np.random.default_rng(SEED)
    masks = {
        "Erdos-Renyi": graph_er(P, 0.12, rng_master),
        "Hub": graph_hub(P),
    }
    q_map: Dict[str, np.ndarray] = {}
    meta = []
    for graph_name, mask in masks.items():
        for generator in ("Diagonal dominance", "Partial orthogonalization"):
            rng = np.random.default_rng(SEED + (zlib.crc32((graph_name + generator).encode()) % 100000))
            if generator == "Diagonal dominance":
                Q = make_q_diagonal_dominance(mask, rng)
            else:
                Q = make_q_partial_orthogonalization(mask, rng)
            key = f"{graph_name}__{generator}"
            q_map[key] = Q
            qstats = validate_q(Q, mask, key)
            qstats.update({"network": graph_name, "generator": generator})
            meta.append(qstats)
            pd.DataFrame(Q).to_csv(DATA / f"Q_{graph_name}_{generator.replace(' ', '_')}.csv", index=False)
            save_network_figure(mask, FIGURES / f"network_{graph_name.replace('-', '_')}.png", graph_name)
    pd.DataFrame(meta).to_csv(RESULTS / "part_a_precision_matrix_diagnostics.csv", index=False)

    all_rows = []
    # One fixed Q per network x generator; 20 fresh data sets per N.
    # Repetitions are independent and run in parallel (4 processes, one BLAS thread each).
    for scenario_idx, (key, Q) in enumerate(q_map.items()):
        graph_name, generator = key.split("__")
        truth = masks[graph_name]
        for n in SAMPLE_SIZES:
            with parallel_config(backend="loky", inner_max_num_threads=1):
                rep_results = Parallel(n_jobs=4, batch_size=1)(
                    delayed(_part_a_one_rep)(Q, truth, graph_name, generator, n, rep, scenario_idx)
                    for rep in range(N_REPS)
                )
            for rows in rep_results:
                all_rows.extend(rows)
            print(f"    completed {graph_name} / {generator} / N={n}", flush=True)
    raw = pd.DataFrame(all_rows)
    raw.to_csv(RESULTS / "part_a_all_repetitions.csv", index=False)
    avg = (raw.groupby(["network", "generator", "N", "lambda_index", "lambda_ratio", "estimator"])
              .agg(lambda_mean=("lambda", "mean"), TPR_mean=("TPR", "mean"), TPR_sd=("TPR", "std"),
                   FPR_mean=("FPR", "mean"), FPR_sd=("FPR", "std"),
                   F1_mean=("F1", "mean"), F1_sd=("F1", "std"))
              .reset_index())
    avg.to_csv(RESULTS / "part_a_roc_averages.csv", index=False)
    # Four ROC panels: two graph families x two Q generators.
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.4), sharex=True, sharey=True)
    for ax, (key, Q) in zip(axes.ravel(), q_map.items()):
        graph_name, generator = key.split("__")
        sub = avg[(avg.network == graph_name) & (avg.generator == generator)]
        for (estimator, n), g in sub.groupby(["estimator", "N"]):
            g = g.sort_values("lambda_ratio", ascending=False)
            ax.errorbar(g.FPR_mean, g.TPR_mean,
                        xerr=g.FPR_sd, yerr=g.TPR_sd,
                        marker="o", ms=2.4, lw=1.0, capsize=1.2,
                        elinewidth=0.55, label=f"{estimator}, N={n}")
        ax.plot([0, 1], [0, 1], "k--", lw=0.6, alpha=0.5)
        ax.set_title(f"{graph_name}: {generator}", fontsize=9)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.2)
    for ax in axes[-1, :]: ax.set_xlabel("False positive rate")
    for ax in axes[:, 0]: ax.set_ylabel("True positive rate")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=7, frameon=False)
    fig.suptitle("Part A: mean ROC curves over 20 repetitions (error bars: +/- 1 SD)", y=0.99)
    fig.tight_layout(rect=[0, 0.09, 1, 0.96])
    fig.savefig(FIGURES / "part_a_mean_roc.png", dpi=240, bbox_inches="tight")
    plt.close(fig)
    (RESULTS / "part_a_solver_settings.json").write_text(json.dumps({
        "graphical_lasso_primary": GLASSO_PRIMARY,
        "graphical_lasso_retry": GLASSO_STRICT,
        "convergence_policy": "ConvergenceWarning is escalated to an exception; a warned fit is retried once with stricter settings; a second warning aborts the run.",
        "neighbourhood_selection_max_iter": LASSO_MAX_ITER,
        "neighbourhood_selection_tolerance": LASSO_TOL,
        "lambda_grid": "8 fixed relative multipliers from 0.95 to 0.20 times each sample's lambda_max"
    }, indent=2))
    return raw, avg, q_map


# ---- Part C2: weighted graphical lasso via spectral ADMM + MM -----------------
def admm_weighted_graphical_lasso(S: np.ndarray, lam: float,
                                 weights: np.ndarray | None = None,
                                 rho: float = 1.0, max_iter: int = 1500,
                                 abs_tol: float = 2e-4,
                                 rel_tol: float = 2e-4) -> Tuple[np.ndarray, Dict[str, float]]:
    """Solve -logdet(Q)+tr(SQ)+lam*sum_{i!=j}w_ij|q_ij| by ADMM."""
    S = 0.5 * (np.asarray(S, float) + np.asarray(S, float).T)
    p = S.shape[0]
    if weights is None:
        W = np.ones((p, p))
    else:
        W = np.asarray(weights, float).copy()
    np.fill_diagonal(W, 0.0)
    Q = np.eye(p)
    Z = np.eye(p)
    U = np.zeros((p, p))
    converged = False
    primal = dual = np.inf
    for it in range(1, max_iter + 1):
        A = rho * (Z - U) - S
        d, V = np.linalg.eigh(0.5 * (A + A.T))
        vals = (d + np.sqrt(d * d + 4.0 * rho)) / (2.0 * rho)
        Q = (V * vals) @ V.T
        Q = 0.5 * (Q + Q.T)
        Zold = Z.copy()
        Vz = Q + U
        Z = Vz.copy()
        # Off-diagonal entries are penalized; diagonal entries are untouched.
        Z = soft_threshold(Z, lam * W / rho)
        np.fill_diagonal(Z, np.diag(Vz))
        Z = 0.5 * (Z + Z.T)
        U = U + Q - Z
        primal = float(np.linalg.norm(Q - Z, ord="fro"))
        dual = float(rho * np.linalg.norm(Z - Zold, ord="fro"))
        eps_pri = math.sqrt(p * p) * abs_tol + rel_tol * max(np.linalg.norm(Q, "fro"), np.linalg.norm(Z, "fro"))
        eps_dual = math.sqrt(p * p) * abs_tol + rel_tol * np.linalg.norm(rho * U, "fro")
        if primal <= eps_pri and dual <= eps_dual:
            converged = True
            break
    return 0.5 * (Z + Z.T), {"iterations": it, "primal_residual": primal,
                              "dual_residual": dual, "converged": converged}


def logsum_objective(Q: np.ndarray, S: np.ndarray, lam: float, eps: float) -> float:
    sign, ld = np.linalg.slogdet(Q)
    if sign <= 0:
        return float("inf")
    off = ~np.eye(Q.shape[0], dtype=bool)
    return float(-ld + np.trace(S @ Q) + lam * np.sum(np.log(np.abs(Q[off]) + eps)))


def reweighted_graphical_lasso_mm(S: np.ndarray, lam: float, eps: float = 0.05,
                                  outer_iter: int = 8) -> Tuple[np.ndarray, List[float], List[Dict[str, float]]]:
    p = S.shape[0]
    Q, info = admm_weighted_graphical_lasso(S, lam, weights=np.ones((p, p)), max_iter=2000)
    history = [logsum_objective(Q, S, lam, eps)]
    infos = [info]
    for _ in range(outer_iter):
        W = 1.0 / (np.abs(Q) + eps)
        np.fill_diagonal(W, 0.0)
        Qnew, inf = admm_weighted_graphical_lasso(S, lam, weights=W, max_iter=2000)
        history.append(logsum_objective(Qnew, S, lam, eps))
        infos.append(inf)
        Q = Qnew
    return Q, history, infos


def run_part_c2(q_map: Dict[str, np.ndarray]) -> Dict[str, float]:
    # Use the ER / diagonal-dominance truth as the Part A instance.
    Qtrue = q_map["Erdos-Renyi__Diagonal dominance"]
    truth = edge_mask_from_precision(Qtrue, threshold=1e-8)
    rng = np.random.default_rng(SEED + 303)
    n = 160
    X = standardize(sample_gaussian_from_precision(Qtrue, n, rng))
    S = (X.T @ X) / n
    lam_max = float(np.max(np.abs(S[np.triu_indices(P, 1)])))
    # Select a conventional graphical-lasso solution close to the true edge count.
    candidates = lam_max * np.geomspace(0.65, 0.08, 15)
    standard = []
    for lam in candidates:
        q = graph_glasso(S, lam)
        standard.append((int(upper_edges(edge_mask_from_precision(q)).sum()), float(lam), q))
    target = int(upper_edges(truth).sum())
    standard_choice = min(standard, key=lambda x: (abs(x[0] - target), x[1]))
    n_edges_gl, lam_gl, q_gl = standard_choice
    # Coarse-to-fine lambda search: match the Graphical Lasso edge count,
    # as requested in the handout, rather than accepting a visibly different
    # sparsity level from a coarse grid. The edge count is usually nonincreasing
    # in lambda; use a geometric bisection on a bracket around the target.
    mm_fits = []
    def fit_mm_at(lam: float):
        q_mm, hist, infos = reweighted_graphical_lasso_mm(S, float(lam), eps=0.05, outer_iter=6)
        n_edges = int(upper_edges(edge_mask_from_precision(q_mm)).sum())
        item = (abs(n_edges - n_edges_gl), n_edges, float(lam), q_mm, hist, infos)
        mm_fits.append(item)
        return item
    coarse = [fit_mm_at(float(lam)) for lam in lam_gl * np.geomspace(0.025, 0.70, 18)]
    # Find nearest coarse bracket: low lambda has at least the target edges,
    # high lambda has at most the target edges.
    above = [x for x in coarse if x[1] >= n_edges_gl]
    below = [x for x in coarse if x[1] <= n_edges_gl]
    if above and below:
        lo = max(above, key=lambda x: x[2])
        hi = min(below, key=lambda x: x[2])
        if lo[2] < hi[2]:
            for _ in range(14):
                mid_lam = float(np.sqrt(lo[2] * hi[2]))
                mid = fit_mm_at(mid_lam)
                if mid[1] == n_edges_gl:
                    break
                if mid[1] > n_edges_gl:
                    lo = mid
                else:
                    hi = mid
    chosen = min(mm_fits, key=lambda x: (x[0], x[2]))
    _, n_edges_mm, lam_mm, q_mm, hist, infos = chosen
    true_e = upper_edges(truth)
    bias_gl = float(np.mean(np.abs(q_gl[true_e]) - np.abs(Qtrue[true_e])))
    bias_mm = float(np.mean(np.abs(q_mm[true_e]) - np.abs(Qtrue[true_e])))
    q_admm_uniform, admm_check = admm_weighted_graphical_lasso(S, lam_gl,
                                                               weights=np.ones_like(S),
                                                               max_iter=3000, abs_tol=1e-5,
                                                               rel_tol=1e-5)
    report = {
        "p": P, "N": n, "true_edges": target,
        "lambda_glasso": lam_gl, "glasso_edges": n_edges_gl,
        "lambda_logsum": lam_mm, "logsum_edges": n_edges_mm,
        "glasso_signed_bias_on_true_edges": bias_gl,
        "logsum_signed_bias_on_true_edges": bias_mm,
        "glasso_objective_logsum_at_solution": logsum_objective(q_gl, S, lam_gl, 0.05),
        "logsum_objective_initial": hist[0],
        "logsum_objective_final": hist[-1],
        "mm_objective_history": hist,
        "admm_converged_final_subproblem": infos[-1]["converged"],
        "admm_all_mm_subproblems_converged": bool(all(info["converged"] for info in infos)),
        "admm_mm_subproblem_iterations": [int(info["iterations"]) for info in infos],
        "admm_final_iterations": infos[-1]["iterations"],
        "admm_vs_sklearn_uniform_weight_frobenius_difference": float(np.linalg.norm(q_admm_uniform - q_gl, ord="fro")),
        "admm_uniform_edge_count": int(upper_edges(edge_mask_from_precision(q_admm_uniform)).sum()),
        "admm_uniform_converged": bool(admm_check["converged"]),
    }
    # Save edge-level estimates for discussion.
    edge_rows = []
    for i, j in zip(*np.where(true_e)):
        edge_rows.append({"i": int(i), "j": int(j), "q_true": float(Qtrue[i,j]),
                          "q_glasso": float(q_gl[i,j]), "q_logsum": float(q_mm[i,j]),
                          "abs_true": float(abs(Qtrue[i,j])),
                          "abs_glasso": float(abs(q_gl[i,j])),
                          "abs_logsum": float(abs(q_mm[i,j]))})
    pd.DataFrame(edge_rows).to_csv(RESULTS / "part_c2_true_edge_estimates.csv", index=False)
    (RESULTS / "part_c2_summary.json").write_text(json.dumps(report, indent=2))
    # C2 comparison: edge magnitudes against truth; show only true edges.
    fig, ax = plt.subplots(figsize=(6.0, 4.4))
    ax.scatter(np.abs(Qtrue[true_e]), np.abs(q_gl[true_e]), s=18, alpha=0.72, label="Graphical Lasso")
    ax.scatter(np.abs(Qtrue[true_e]), np.abs(q_mm[true_e]), s=18, alpha=0.72, marker="x", label="Reweighted log-sum")
    lim = max(float(np.abs(Qtrue[true_e]).max()), float(np.abs(q_mm[true_e]).max()), float(np.abs(q_gl[true_e]).max())) * 1.05
    ax.plot([0, lim], [0, lim], "k--", lw=0.8, label="No bias")
    ax.set(xlabel="True |q_ij|", ylabel="Estimated |q_ij|", title="Part C2: shrinkage on true edges")
    ax.grid(alpha=0.2); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIGURES / "part_c2_bias_scatter.png", dpi=200); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6.0, 3.8))
    ax.plot(range(len(hist)), hist, marker="o")
    ax.set(xlabel="MM iteration", ylabel="Original log-sum objective", title="Part C2: MM objective history")
    ax.grid(alpha=0.2); fig.tight_layout(); fig.savefig(FIGURES / "part_c2_mm_objective.png", dpi=200); plt.close(fig)
    return report


# ---- Part B: real-data pipeline. Expects a wide prices CSV -------------------
def run_part_b(prices_csv: Path) -> Dict[str, object]:
    prices = pd.read_csv(prices_csv)
    date_col = "Date" if "Date" in prices.columns else prices.columns[0]
    prices[date_col] = pd.to_datetime(prices[date_col], errors="coerce")
    prices = prices.dropna(subset=[date_col]).set_index(date_col).sort_index()
    # Part B is specified here for the complete 50-stock data panel.
    prices = prices.apply(pd.to_numeric, errors="coerce")
    # The selected NIFTY-50 window is supplied by the input file; retain it
    # rather than silently applying a narrow demonstration date range.
    prices = prices.dropna(axis=1, how="all").dropna(axis=0, how="any")
    if prices.shape[1] != 50:
        raise ValueError(f"Part B requires all 50 NIFTY-50 stocks; found {prices.shape[1]} columns.")
    if prices.shape[0] < 100:
        raise ValueError("Need at least 100 common trading dates.")
    returns = np.log(prices / prices.shift(1)).dropna()
    returns = returns.replace([np.inf, -np.inf], np.nan).dropna(axis=0, how="any")
    X = standardize(returns.to_numpy())
    n, p = X.shape
    S = (X.T @ X) / n
    # Matched simulation: choose a sparse ER truth of the same p and sample size.
    rng = np.random.default_rng(SEED + 700)
    er_probability = min(0.18, max(0.08, 5.0/(p-1)))
    mask = graph_er(p, er_probability, rng)
    Qsim = make_q_diagonal_dominance(mask, rng)
    np.save(RESULTS / "part_b_Q_simulation_reference.npy", Qsim)
    pd.DataFrame(mask.astype(int), index=prices.columns, columns=prices.columns).to_csv(
        RESULTS / "part_b_simulation_reference_adjacency.csv")
    # Select alpha separately for each estimator by mean F1 across 20 matched simulations.
    lambdas = lambda_grid(S, 12)
    sim_records = []
    for rep in range(20):
        Xsim = standardize(sample_gaussian_from_precision(Qsim, n, rng))
        Ssim = (Xsim.T @ Xsim) / n
        lams = lambda_grid(Ssim, 12)
        for k, lam in enumerate(lams):
            qg = graph_glasso(Ssim, lam)
            m1 = confusion_metrics(mask, edge_mask_from_precision(qg))
            m2 = confusion_metrics(mask, neighborhood_selection(Xsim, lam))
            sim_records.append({"rep":rep,"lambda_index":k,"lambda":float(lam),"estimator":"Graphical Lasso",**m1})
            sim_records.append({"rep":rep,"lambda_index":k,"lambda":float(lam),"estimator":"Neighbourhood selection (OR)",**m2})
    simdf = pd.DataFrame(sim_records)
    simavg = simdf.groupby(["estimator","lambda_index"]).agg(
        F1_mean=("F1", "mean"), F1_sd=("F1", "std"),
        lambda_mean=("lambda", "mean"), lambda_sd=("lambda", "std")
    ).reset_index()
    selected_rows = simavg.loc[simavg.groupby("estimator").F1_mean.idxmax()].copy()
    chosen = {row.estimator: float(row.lambda_mean) for row in selected_rows.itertuples()}
    selected_f1 = {row.estimator: float(row.F1_mean) for row in selected_rows.itertuples()}
    selected_lambda_index = {row.estimator: int(row.lambda_index) for row in selected_rows.itertuples()}
    # Estimate full-data networks with simulation-chosen lambdas.
    estimates = {}
    for estimator, lam in chosen.items():
        if estimator == "Graphical Lasso":
            qhat = graph_glasso(S, lam)
            estimates[estimator] = edge_mask_from_precision(qhat)
        else:
            estimates[estimator] = neighborhood_selection(X, lam)
    # Stability selection: 100 random half samples.
    stab_count = {name: np.zeros((p,p), dtype=float) for name in estimates}
    rng_stab = np.random.default_rng(SEED + 701)
    for b in range(100):
        idx = rng_stab.choice(n, size=max(2,n//2), replace=False)
        Xb = standardize(X[idx])
        Sb = (Xb.T @ Xb) / len(idx)
        for estimator, lam in chosen.items():
            if estimator == "Graphical Lasso":
                mb = edge_mask_from_precision(graph_glasso(Sb, lam))
            else:
                mb = neighborhood_selection(Xb, lam)
            stab_count[estimator] += mb.astype(float)
    # Use Graphical Lasso for main stable network; report both frequencies.
    freq = {name: c/100.0 for name,c in stab_count.items()}
    stable_name = "Graphical Lasso"
    stable_freq = freq[stable_name]
    stable_mask = upper_edges(stable_freq >= 0.80) | upper_edges(stable_freq.T >= 0.80)
    stable_mask = stable_mask | stable_mask.T
    np.fill_diagonal(stable_mask, False)
    # Derive strengths from full-data precision; make a valid PD trust matrix on stable graph.
    q_full = graph_glasso(S, chosen["Graphical Lasso"])
    edge_vals = np.zeros((p,p))
    edge_vals[stable_mask] = q_full[stable_mask]
    np.fill_diagonal(edge_vals, 0.0)
    Qtrust = edge_vals.copy()
    np.fill_diagonal(Qtrust, np.sum(np.abs(Qtrust),axis=1)+0.25)
    d = np.diag(Qtrust).copy(); Dm12=np.diag(1/np.sqrt(d))
    Qtrust = Dm12 @ Qtrust @ Dm12
    np.fill_diagonal(Qtrust,1.0)
    # Matched trust simulation: use the same generated sample for both Part A
    # estimators and each estimator's own simulation-selected lambda.
    Xtrust = standardize(sample_gaussian_from_precision(Qtrust, n, rng_stab))
    Strust = (Xtrust.T @ Xtrust) / n
    qtrust_hat = graph_glasso(Strust, chosen["Graphical Lasso"])
    trust_metrics = confusion_metrics(stable_mask, edge_mask_from_precision(qtrust_hat))
    ns_trust_mask = neighborhood_selection(Xtrust, chosen["Neighbourhood selection (OR)"])
    ns_trust_metrics = confusion_metrics(stable_mask, ns_trust_mask)
    # Save matched trust sample to make the check exactly reproducible/auditable.
    pd.DataFrame(Xtrust, columns=prices.columns).to_csv(RESULTS / "part_b_trust_simulated_sample.csv", index=False)
    # Store outputs.
    returns.to_csv(DATA / "nifty_daily_log_returns.csv", index_label="Date")
    simdf.to_csv(RESULTS / "part_b_lambda_simulations.csv", index=False)
    simavg.to_csv(RESULTS / "part_b_lambda_selection.csv", index=False)
    freq_rows=[]
    names=list(prices.columns)
    for estimator, F in freq.items():
        for i in range(p):
            for j in range(i+1,p):
                freq_rows.append({"estimator":estimator,"stock_i":names[i],"stock_j":names[j],"frequency":float(F[i,j]),"stable_80pct":bool(F[i,j]>=0.8)})
    pd.DataFrame(freq_rows).to_csv(RESULTS / "part_b_edge_stability.csv", index=False)
    stable_edges=[]
    for i,j in zip(*np.where(upper_edges(stable_mask))):
        stable_edges.append({"stock_i":names[i],"stock_j":names[j],"selection_frequency":float(stable_freq[i,j]),"q_full":float(q_full[i,j])})
    pd.DataFrame(stable_edges).to_csv(RESULTS / "part_b_stable_edges.csv", index=False)
    pd.DataFrame(Qtrust, index=names, columns=names).to_csv(RESULTS / "part_b_Q_trust.csv")
    source_meta_path = DATA / "nifty_source_metadata.json"
    source_meta = json.loads(source_meta_path.read_text()) if source_meta_path.exists() else {
        "provider": "User-supplied CSV; source metadata not supplied",
        "price_field": "Not recorded; user should verify adjusted/unadjusted close consistency"
    }
    summary={"period_start":str(returns.index.min().date()),"period_end":str(returns.index.max().date()),
             "n_samples":int(n),"p":int(p),"stocks":names,"chosen_lambdas":chosen,
             "source_metadata":source_meta,
             "preprocessing":"Daily log returns; common complete dates; each series standardized to zero mean and unit variance.",
             "stability_repetitions":100,
             "stable_network_estimator":stable_name,"stability_threshold":0.80,
             "n_stable_edges":int(upper_edges(stable_mask).sum()),
             "n_price_dates":int(prices.shape[0]),
             "half_sample_size":int(max(2, n//2)),
             "matched_simulation_repetitions":20,
             "matched_simulation_lambda_grid_size":12,
             "matched_simulation_reference_graph":"Erdos-Renyi with diagonal-dominance precision matrix",
             "matched_simulation_er_probability":float(er_probability),
             "matched_simulation_reference_edges":int(upper_edges(mask).sum()),
             "matched_simulation_reference_min_eigenvalue":float(np.linalg.eigvalsh(Qsim).min()),
             "chosen_lambda_indices":selected_lambda_index,
             "chosen_lambda_mean_f1":selected_f1,
             "matched_simulation_reference_network":"Graphical Lasso 80%-stable network",
             "matched_simulation_estimators":{
                 "Graphical Lasso": trust_metrics,
                 "Neighbourhood selection (OR)": ns_trust_metrics
             },
             "matched_simulation_TPR":trust_metrics["TPR"],"matched_simulation_FPR":trust_metrics["FPR"],
             "matched_simulation_F1":trust_metrics["F1"],"matched_simulation_confusion":trust_metrics}
    (RESULTS / "part_b_summary.json").write_text(json.dumps(summary,indent=2))
    # Save the full-sample estimates and the NS stable-edge list for reproducibility.
    q_ns_full_edges = neighborhood_selection(X, chosen["Neighbourhood selection (OR)"])
    pd.DataFrame(q_full, index=names, columns=names).to_csv(RESULTS / "part_b_Q_full_graphical_lasso.csv")
    ns_freq = freq["Neighbourhood selection (OR)"]
    ns_stable_mask = upper_edges(ns_freq >= 0.80) | upper_edges(ns_freq.T >= 0.80)
    ns_stable_mask = ns_stable_mask | ns_stable_mask.T
    np.fill_diagonal(ns_stable_mask, False)
    ns_rows = []
    for i, j in zip(*np.where(upper_edges(ns_stable_mask))):
        ns_rows.append({"stock_i": names[i], "stock_j": names[j],
                        "selection_frequency": float(ns_freq[i, j])})
    pd.DataFrame(ns_rows).to_csv(RESULTS / "part_b_stable_edges_neighbourhood_selection.csv", index=False)
    full_rows = []
    for estimator, mask_full in estimates.items():
        for i, j in zip(*np.where(upper_edges(mask_full))):
            full_rows.append({"estimator": estimator, "stock_i": names[i], "stock_j": names[j]})
    pd.DataFrame(full_rows).to_csv(RESULTS / "part_b_full_sample_edges.csv", index=False)
    stable_gl_pairs = set(zip(*np.where(upper_edges(stable_mask))))
    stable_ns_pairs = set(zip(*np.where(upper_edges(ns_stable_mask))))
    summary["n_stable_edges_by_estimator"] = {
        "Graphical Lasso": int(upper_edges(stable_mask).sum()),
        "Neighbourhood selection (OR)": int(upper_edges(ns_stable_mask).sum())
    }
    summary["stable_edge_overlap"] = {
        "common": int(len(stable_gl_pairs & stable_ns_pairs)),
        "graphical_lasso_only": int(len(stable_gl_pairs - stable_ns_pairs)),
        "neighbourhood_selection_only": int(len(stable_ns_pairs - stable_gl_pairs))
    }
    summary["trust_reference_min_eigenvalue"] = float(np.linalg.eigvalsh(Qtrust).min())
    summary["n_full_sample_edges_by_estimator"] = {
        name: int(upper_edges(mask).sum()) for name, mask in estimates.items()
    }
    (RESULTS / "part_b_summary.json").write_text(json.dumps(summary, indent=2))

    # Readable 50-stock network: force-directed layout, broad sectors, and
    # a distinction between edges stable under both estimators and GL-only.
    sectors = {
        "Financials": {"AXISBANK", "BAJAJFINSV", "BAJFINANCE", "HDFCBANK", "HDFCLIFE", "ICICIBANK", "INDUSINDBK", "JIOFIN", "KOTAKBANK", "SBILIFE", "SBIN", "SHRIRAMFIN"},
        "Information technology": {"HCLTECH", "INFY", "TCS", "TECHM", "WIPRO"},
        "Automobiles": {"BAJAJ-AUTO", "EICHERMOT", "HEROMOTOCO", "M&M", "MARUTI", "TATAMOTORS"},
        "Industrials / materials / energy": {"ADANIENT", "ADANIPORTS", "BEL", "COALINDIA", "GRASIM", "HINDALCO", "JSWSTEEL", "LT", "NTPC", "ONGC", "POWERGRID", "RELIANCE", "TATASTEEL", "ULTRACEMCO"},
        "Consumer / telecom / healthcare": {"APOLLOHOSP", "ASIANPAINT", "BHARTIARTL", "CIPLA", "DRREDDY", "ETERNAL", "HINDUNILVR", "ITC", "NESTLEIND", "SUNPHARMA", "TATACONSUM", "TITAN", "TRENT"}
    }
    palette = {
        "Financials": "#4C78A8", "Information technology": "#F58518",
        "Automobiles": "#54A24B", "Industrials / materials / energy": "#B279A2",
        "Consumer / telecom / healthcare": "#E0A12B", "Other": "#8C8C8C"
    }
    sector_of = {}
    for sector, tickers in sectors.items():
        for ticker in tickers:
            sector_of[ticker] = sector
    node_sector = {name: sector_of.get(name, "Other") for name in names}
    G = nx.Graph()
    G.add_nodes_from(names)
    ns_stable_edges = set(zip(*np.where(upper_edges(ns_stable_mask))))
    gl_stable_edges = set(zip(*np.where(upper_edges(stable_mask))))
    for i, j in sorted(gl_stable_edges | ns_stable_edges):
        G.add_edge(names[i], names[j], weight=float(max(stable_freq[i, j], ns_freq[i, j])))
    # Place the 49-node connected component with a force-directed layout;
    # isolated tickers are placed in a separate, labelled margin so they do
    # not distort the entire layout.
    components = sorted(nx.connected_components(G), key=len, reverse=True)
    main_nodes = list(components[0]) if components else names
    main_graph = G.subgraph(main_nodes).copy()
    pos = nx.spring_layout(main_graph, seed=SEED + 702, k=0.34,
                           iterations=600, weight=None, center=(0.0, 0.0))
    # Normalize the connected component to a stable plotting scale.
    xy = np.array([pos[node] for node in main_nodes], dtype=float)
    xy -= xy.mean(axis=0)
    scale = max(float(np.max(np.abs(xy))), 1e-9)
    xy = xy / scale
    pos = {node: xy[k] for k, node in enumerate(main_nodes)}
    isolated_nodes = [node for node in names if node not in pos]
    for k, node in enumerate(isolated_nodes):
        pos[node] = np.array([1.30, 0.55 - 0.32 * k])
    fig, ax = plt.subplots(figsize=(10.2, 5.4))
    for i, j in sorted(gl_stable_edges | ns_stable_edges):
        u, v = names[i], names[j]
        in_gl, in_ns = (i, j) in gl_stable_edges, (i, j) in ns_stable_edges
        if in_gl and in_ns:
            color, style, width, alpha = "#425F7A", "-", 1.35, 0.82
        elif in_gl:
            color, style, width, alpha = "#9A9A9A", "--", 0.85, 0.58
        else:
            color, style, width, alpha = "#D27A35", ":", 1.45, 0.90
        ax.plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]],
                color=color, linewidth=width, linestyle=style,
                alpha=alpha, zorder=1)
    for sector, color in palette.items():
        nodes = [node for node in names if node_sector[node] == sector]
        if nodes:
            ax.scatter([pos[node][0] for node in nodes], [pos[node][1] for node in nodes],
                       s=185, color=color, edgecolor="white", linewidth=0.65,
                       label=sector, zorder=2)
    display_labels = {
        "ADANIENT":"ADENT", "ADANIPORTS":"ADPOR", "APOLLOHOSP":"APOLL",
        "ASIANPAINT":"ASIAN", "AXISBANK":"AXIS", "BAJAJ-AUTO":"BAUTO",
        "BAJAJFINSV":"BFINV", "BAJFINANCE":"BFIN", "BEL":"BEL",
        "BHARTIARTL":"BHART", "CIPLA":"CIPLA", "COALINDIA":"COAL",
        "DRREDDY":"DRRED", "EICHERMOT":"EICH", "ETERNAL":"ETERN",
        "GRASIM":"GRAS", "HCLTECH":"HCL", "HDFCBANK":"HDFC",
        "HDFCLIFE":"HDFL", "HEROMOTOCO":"HERO", "HINDALCO":"HIND",
        "HINDUNILVR":"HUL", "ICICIBANK":"ICICI", "INDUSINDBK":"INDU",
        "INFY":"INFY", "ITC":"ITC", "JIOFIN":"JIO", "JSWSTEEL":"JSW",
        "KOTAKBANK":"KOTAK", "LT":"LT", "M&M":"M&M", "MARUTI":"MARU",
        "NESTLEIND":"NEST", "NTPC":"NTPC", "ONGC":"ONGC",
        "POWERGRID":"PGRID", "RELIANCE":"REL", "SBILIFE":"SBIL",
        "SBIN":"SBI", "SHRIRAMFIN":"SHRI", "SUNPHARMA":"SUN",
        "TATACONSUM":"TCON", "TATAMOTORS":"TMOT", "TATASTEEL":"TSTL",
        "TCS":"TCS", "TECHM":"TECH", "TITAN":"TITAN", "TRENT":"TRENT",
        "ULTRACEMCO":"ULTRA", "WIPRO":"WIPRO"
    }
    for node in names:
        ax.text(pos[node][0], pos[node][1], display_labels.get(node, node[:4]),
                ha="center", va="center", fontsize=6.2,
                color="white", weight="bold", zorder=3)
    from matplotlib.lines import Line2D
    sector_handles, sector_labels = ax.get_legend_handles_labels()
    edge_handles = [
        Line2D([0], [0], color="#425F7A", lw=1.6, label="Stable under both GL and NS-OR"),
        Line2D([0], [0], color="#9A9A9A", lw=1.0, linestyle="--", label="GL-only stable"),
        Line2D([0], [0], color="#D27A35", lw=1.3, linestyle=":", label="NS-OR-only stable")
    ]
    leg1 = ax.legend(handles=sector_handles, labels=sector_labels,
                     loc="upper left", bbox_to_anchor=(0.01, 0.99),
                     ncol=2, frameon=True, framealpha=0.92, fontsize=6.3,
                     borderpad=0.35, handlelength=1.0, columnspacing=0.8)
    ax.add_artist(leg1)
    ax.legend(handles=edge_handles, loc="lower right", frameon=True,
              framealpha=0.92, fontsize=6.5, borderpad=0.35)
    ax.set_title("NIFTY-50 conditional-dependence network: 80% stability threshold\n100 random half-samples; 50 constituents", fontsize=10, pad=9)
    ax.set_xlim(-1.22, 1.55); ax.set_ylim(-1.18, 1.18)
    ax.set_aspect("auto"); ax.axis("off")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.91, bottom=0.03)
    fig.savefig(FIGURES / "part_b_stable_network.png", dpi=240, bbox_inches="tight"); plt.close(fig)
    return summary


def make_summary(raw: pd.DataFrame, avg: pd.DataFrame, q_map: Dict[str,np.ndarray], c2: Dict[str,float],
                 lasso_check: Dict[str,float], part_b: Dict[str,object] | None) -> None:
    # Compact headline table: best mean F1 for each A condition/method/N.
    best = (avg.sort_values("F1_mean", ascending=False)
               .groupby(["network","generator","N","estimator"], as_index=False).first())
    best.to_csv(RESULTS / "part_a_best_f1_by_condition.csv", index=False)
    summary = {
        "seed": SEED, "p": P, "sample_sizes": SAMPLE_SIZES, "repetitions": N_REPS,
        "part_a_rows": int(len(raw)),
        "part_a_best_f1": best.to_dict(orient="records"),
        "custom_lasso_validation": lasso_check,
        "part_c2": c2,
        "part_b": part_b,
    }
    (RESULTS / "project_summary.json").write_text(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--part-b-prices", type=Path, default=None,
                        help="Optional wide CSV of daily close prices with Date column.")
    parser.add_argument("--part-b-only", action="store_true",
                        help="Run only Part B using --part-b-prices; do not repeat A/C2.")
    args = parser.parse_args()
    if args.part_b_only:
        if args.part_b_prices is None:
            parser.error("--part-b-only requires --part-b-prices PATH")
        print("[Part B] Running real-data analysis...")
        part_b = run_part_b(args.part_b_prices)
        print(json.dumps(part_b, indent=2))
        print("Part B outputs written to", RESULTS)
        return
    print("[1/4] Running Part A simulations...")
    raw, avg, q_map = run_part_a()
    print("  Part A repetitions:", len(raw))
    lasso_check = validate_custom_lasso(q_map)
    print("[2/4] Validating custom coordinate-descent Lasso on a Part A nodewise regression...")
    print("  max coefficient discrepancy:", lasso_check["max_abs_coefficient_difference"])
    print("[3/4] Running Part C2 reweighted Graphical Lasso...")
    c2 = run_part_c2(q_map)
    print("  Part C2:", {k:v for k,v in c2.items() if not isinstance(v,list)})
    part_b = None
    if args.part_b_prices:
        print("[4/4] Running Part B on supplied NIFTY prices...")
        part_b = run_part_b(args.part_b_prices)
        print("  Part B:", part_b)
    else:
        print("[4/4] Part B not run: provide --part-b-prices data/nifty_prices.csv")
    make_summary(raw, avg, q_map, c2, lasso_check, part_b)
    print("Done. Results:", RESULTS)

if __name__ == "__main__":
    main()
