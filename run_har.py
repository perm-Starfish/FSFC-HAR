"""Train-only FPCA, official FSFC DAL + SOFT adaptation, and HAR comparisons."""
import argparse
import contextlib
import io
import json
import platform
import subprocess
import time
import traceback
import warnings
from importlib.metadata import distributions
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.svm import SVC
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from fungcn.ffs.auxiliary_functions_logit import AuxiliaryFunctionsLogit
from fungcn.ffs.solver_logit import SolverLogit
from prepare_har import CHANNELS, SEED


def save_json(path, obj):
    def convert(x):
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, np.generic):
            return x.item()
        raise TypeError(type(x).__name__)
    path.write_text(json.dumps(obj, indent=2, default=convert, allow_nan=False), encoding="utf-8")


class CurveFPCA:
    """Official pointwise scaling + official per-channel eigendecomposition.

    Input: (samples, channels, time). No score whitening or second scaling.
    Stored training statistics/bases are reused unchanged by transform().
    """
    def __init__(self, k):
        self.k = k

    def fit_transform(self, X):
        A = X.transpose(1, 0, 2)
        self.mean = A.mean(axis=1, keepdims=True)
        self.scale = A.std(axis=1, keepdims=True) + 1e-32
        standardized = (A - self.mean) / self.scale
        af = AuxiliaryFunctionsLogit()
        np.testing.assert_allclose(standardized, af.standardize_design_matrix(A))
        scores, _, _, _, _, self.basis, variance = af.compute_coefficients_form(
            standardized, np.zeros(len(X)), self.k)
        self.variance_explained = float(variance[self.k - 1])
        np.testing.assert_allclose(scores, self.transform(X), atol=1e-10)
        return scores

    def transform(self, X):
        A = (X.transpose(1, 0, 2) - self.mean) / self.scale
        return np.einsum("cst,ctk->sck", A, self.basis).reshape(len(X), -1)


def dal(A, y, k, lam1, lam2, weights, sgm, increase):
    """Call unmodified official core; negate its internal coefficient convention."""
    b = 2.0 * y - 1.0
    out = SolverLogit().solver_core(
        A=A, b=b, k=k, m=len(y), n=A.shape[1] // k, wgts=weights,
        lam1=lam1, lam2=lam2, sgm=sgm, sgm_increase=increase, sgm_change=1,
        tol_nwt=1e-6, tol_dal=1e-6, maxiter_nwt=100, maxiter_dal=150,
        use_cg=False, print_lev=0)
    beta = -out.x
    # Independently check the primal group KKT conditions and coefficient sign.
    grad = (A.T @ (expit(A @ beta.ravel()) - y)).reshape(beta.shape)
    w = np.broadcast_to(weights, (len(beta), 1))
    norms = np.linalg.norm(beta, axis=1)
    residual = []
    for j in range(len(beta)):
        if norms[j] > 1e-10:
            r = np.linalg.norm(grad[j] + w[j, 0] * (lam2 * beta[j] + lam1 * beta[j] / norms[j]))
        else:
            r = max(0.0, np.linalg.norm(grad[j]) - w[j, 0] * lam1)
        residual.append(r)
    primal_kkt = max(residual) / (1 + np.linalg.norm(grad))
    diag = {"converged": bool(out.convergence), "iterations": int(out.iters),
            "dual_kkt": float(out.kkt3), "primal_kkt": float(primal_kkt),
            "relative_dual_gap": float(abs(out.prim - out.dual) / max(1, abs(out.prim))),
            "selected": int(np.count_nonzero(out.indx))}
    if not out.convergence or not np.isfinite(beta).all() or not np.isfinite(primal_kkt) or primal_kkt > 1e-3:
        raise RuntimeError(f"DAL convergence check failed: {diag}")
    return beta, np.asarray(out.indx, dtype=bool), diag


def fit_fsfc(A, y, k, alpha, c_lam):
    # Official path parameterization: lam1_max includes the factor 1/alpha.
    lam_max = 0.5 * np.linalg.norm((A.T @ (2 * y - 1)).reshape(9, k), axis=1).max() / alpha
    lam1, lam2 = alpha * c_lam * lam_max, (1 - alpha) * c_lam * lam_max
    increase = max(min(10, 1 + c_lam * 10), 1.1)
    beta, selected, first = dal(A, y, k, lam1, lam2, 1, 0.1 * c_lam / lam_max, increase)
    if not selected.any():
        raise RuntimeError("No active channels; adaptive FSFC is undefined")
    norms = np.linalg.norm(beta[selected], axis=1)
    # Exact SOFT formula from ICML Section 2.4 and solver_path_logit.py.
    if norms.std() <= 1e-12:
        raise RuntimeError("Degenerate SOFT weights (one/equal-norm active channel); excluded")
    weights = (norms.std() / norms).reshape(-1, 1)
    reduced = A[:, np.repeat(selected, k)]
    adapted, active, second = dal(reduced, y, k, lam1, lam2, weights,
                                 0.05 * c_lam / lam_max, increase)
    full_beta = np.zeros((9, k))
    full_beta[selected] = adapted
    final_selected = np.zeros(9, dtype=bool)
    final_selected[np.flatnonzero(selected)] = active
    if not final_selected.any():
        raise RuntimeError("SOFT adaptation selected zero channels")
    return full_beta, final_selected, {"initial": first, "adaptive": second,
                                      "lam1": lam1, "lam2": lam2, "weights": weights.ravel()}


def metrics(y, pred):
    return {"accuracy": float(accuracy_score(y, pred)),
            "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0))}


def main(args):
    output = args.output / ("smoke" if args.smoke else "formal")
    output.mkdir(parents=True, exist_ok=True)
    data = np.load(args.output / "prepared.npz")
    tr, va = data["training_indices"], data["validation_indices"]
    if args.smoke:
        rng = np.random.default_rng(SEED)
        tr = np.sort(rng.choice(tr, min(240, len(tr)), replace=False))
        va = np.sort(rng.choice(va, min(120, len(va)), replace=False))
    X, y = data["X_train"][tr], data["y_train"][tr]
    V, v = data["X_train"][va], data["y_train"][va]
    grid = {"k": [3] if args.smoke else [3, 5, 8],
            "alpha": [0.2] if args.smoke else [0.2, 0.8],
            "c_lam": [0.2] if args.smoke else [0.5, 0.2, 0.05, 0.01],
            "C": [1.0] if args.smoke else [0.1, 1.0, 10.0],
            "gamma": ["scale"] if args.smoke else ["scale", 0.01, 0.1]}
    save_json(output / "search_grid.json", grid)
    packages = {d.metadata["Name"]: d.version for d in distributions()}
    save_json(output / "environment.json", {
        "python": platform.python_version(), "platform": platform.platform(), "seed": SEED,
        "threads": 1, "packages": packages,
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "smoke": args.smoke, "training_rows": tr, "validation_rows": va})
    (output / "official_local_changes.patch").write_text(subprocess.check_output(
        ["git", "diff", "--", "fungcn"], text=True), encoding="utf-8")
    trials, best = [], {}

    def attempt(method, params, fit_predict, preprocessing_seconds):
        started = time.perf_counter()
        row = {"method": method, **params}
        log = io.StringIO()
        try:
            with warnings.catch_warnings(record=True) as caught, contextlib.redirect_stdout(log):
                warnings.simplefilter("always")
                pred, selected, diagnostic = fit_predict()
            row.update(status="ok", **metrics(v, pred), channels=int(selected.sum()),
                       selected_channels=np.array(CHANNELS)[selected].tolist(), diagnostics=diagnostic,
                       warnings=[str(w.message) for w in caught])
            # ConvergenceWarnings are not eligible for model selection.
            if any(issubclass(w.category, ConvergenceWarning) for w in caught):
                row["status"] = "failed"
            if row["status"] == "ok" and (method not in best or row["macro_f1"] > best[method]["macro_f1"]):
                best[method] = dict(row)
        except Exception:
            row.update(status="failed", error=traceback.format_exc(),
                       warnings=[str(w.message) for w in caught])
        row["fit_predict_seconds"] = time.perf_counter() - started
        row["preprocess_seconds"] = preprocessing_seconds
        if log.getvalue():
            row["solver_log"] = log.getvalue()
        trials.append(row)
        save_json(output / "validation_trials.json", trials)
        print(method, params, row["status"], row.get("macro_f1"), flush=True)
        return row

    search_start = time.perf_counter()
    for k in grid["k"]:
        start = time.perf_counter()
        pre = CurveFPCA(k)
        A = pre.fit_transform(X)
        B = pre.transform(V)
        pretime = time.perf_counter() - start
        for C in grid["C"]:
            def lr():
                model = LogisticRegression(C=C, max_iter=3000, random_state=SEED).fit(A, y)
                return model.predict(B), np.ones(9, bool), {"iterations": model.n_iter_.tolist()}
            attempt("Logistic Regression", {"k": k, "C": C}, lr, pretime)
            for gamma in grid["gamma"]:
                def svm():
                    model = SVC(C=C, gamma=gamma, kernel="rbf").fit(A, y)
                    return model.predict(B), np.ones(9, bool), {}
                attempt("SVM", {"k": k, "C": C, "gamma": gamma}, svm, pretime)
        for alpha in grid["alpha"]:
            for c_lam in grid["c_lam"]:
                cache = {}
                def fsfc():
                    beta, mask, diag = fit_fsfc(A, y, k, alpha, c_lam)
                    cache.update(beta=beta, mask=mask, diag=diag)
                    return (A_prediction(B, beta)), mask, diag
                params = {"k": k, "alpha": alpha, "c_lam": c_lam}
                row = attempt("FSFC", params, fsfc, pretime)
                if row["status"] != "ok":
                    continue
                mask = cache["mask"]
                columns = np.repeat(mask, k)
                for C in grid["C"]:
                    for gamma in grid["gamma"]:
                        def reduced_svm():
                            model = SVC(C=C, gamma=gamma, kernel="rbf").fit(A[:, columns], y)
                            return model.predict(B[:, columns]), mask, cache["diag"]
                        hybrid = attempt("FSFC + SVM", {**params, "C": C, "gamma": gamma}, reduced_svm, pretime)
                        hybrid["selector_seconds"] = row["fit_predict_seconds"]
    save_json(output / "validation_trials.json", trials)
    save_json(output / "best_validation.json", best)
    search_times = {}
    for method in best:
        own = [r for r in trials if r["method"] == method]
        preprocessing = sum(next(r["preprocess_seconds"] for r in own if r["k"] == k)
                            for k in sorted({r["k"] for r in own}))
        search_times[method] = preprocessing + sum(r["fit_predict_seconds"] for r in own)
        if method == "FSFC + SVM":
            search_times[method] += sum(r["fit_predict_seconds"] for r in trials if r["method"] == "FSFC")
    save_json(output / "search_timing.json", {"wall_seconds": time.perf_counter() - search_start,
              "attributed_seconds_by_method": search_times,
              "note": "Shared FPCA and FSFC candidates cached; includes validation, logging and checkpoint writes."})
    assert len(best) == 4, "At least one method has no valid candidate; inspect validation_trials.json"
    if args.smoke:
        print("Smoke passed for all four methods; official test was not evaluated.")
        return

    # Choices are saved before accessing test curves. Refit each complete pipeline.
    results, predictions, selected_records = [], [], []
    for method, choice in best.items():
        started = time.perf_counter()
        k = choice["k"]
        pre = CurveFPCA(k)
        A = pre.fit_transform(data["X_train"])
        B = pre.transform(data["X_test"])
        pretime = time.perf_counter() - started
        fit_start = time.perf_counter()
        mask = np.ones(9, bool)
        diag, beta, model = {}, None, None
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            if method.startswith("FSFC"):
                beta, mask, diag = fit_fsfc(A, data["y_train"], k, choice["alpha"], choice["c_lam"])
            if method == "Logistic Regression":
                model = LogisticRegression(C=choice["C"], max_iter=3000, random_state=SEED).fit(A, data["y_train"])
            elif "SVM" in method:
                model = SVC(C=choice["C"], gamma=choice["gamma"], kernel="rbf").fit(A[:, np.repeat(mask, k)], data["y_train"])
        if caught:
            save_json(output / (method.replace(" ", "_") + "_refit_warnings.json"), [str(w.message) for w in caught])
            if any(w.category.__name__ == "ConvergenceWarning" for w in caught):
                raise RuntimeError(f"{method} final fit did not converge")
        fit_time = time.perf_counter() - fit_start
        predict_start = time.perf_counter()
        if method == "FSFC":
            score = B @ beta.ravel()
            pred = (score > 0).astype(int)
        else:
            score = model.decision_function(B[:, np.repeat(mask, k)])
            pred = model.predict(B[:, np.repeat(mask, k)])
        predict_time = time.perf_counter() - predict_start
        elapsed = pretime + fit_time + predict_time
        results.append({"method": method, **metrics(data["y_test"], pred),
                        "channels": int(mask.sum()), "k": k,
                        "validation_macro_f1": choice["macro_f1"],
                        "preprocess_seconds": pretime, "fit_seconds": fit_time,
                        "predict_seconds": predict_time, "runtime_seconds": elapsed})
        results[-1]["search_seconds"] = search_times[method]
        save_json(output / (method.replace(" ", "_") + "_final.json"), {
            "validation_choice": choice, "selected_channels": np.array(CHANNELS)[mask],
            "diagnostics": diag, "variance_explained_mean": pre.variance_explained,
            "confusion_matrix_labels_0_1": confusion_matrix(data["y_test"], pred, labels=[0, 1]),
            "coefficient_norms": np.linalg.norm(beta, axis=1) if beta is not None else None})
        joblib.dump({"preprocessing": vars(pre), "model": model, "beta": beta, "mask": mask},
                    output / (method.replace(" ", "_") + ".joblib"))
        for ch, active in zip(CHANNELS, mask):
            selected_records.append({"method": method, "channel": ch, "selected": bool(active)})
        test_manifest = pd.read_csv(args.output / "split_manifest.csv").query("split == 'test'")
        frame = test_manifest.copy()
        frame["method"], frame["prediction"], frame["decision_score"] = method, pred, score
        if method in ("FSFC", "Logistic Regression"):
            frame["probability_upstairs"] = expit(score)
        predictions.append(frame)
        print("FINAL", results[-1], flush=True)
    pd.DataFrame(results).to_csv(output / "results.csv", index=False)
    pd.concat(predictions).to_csv(output / "test_predictions.csv", index=False)
    pd.DataFrame(selected_records).to_csv(output / "selected_channels.csv", index=False)


def A_prediction(A, beta):
    return (A @ beta.ravel() > 0).astype(int)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/har"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        main(args)
