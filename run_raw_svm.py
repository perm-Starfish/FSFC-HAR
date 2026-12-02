"""Add a standardized, uncompressed SVM baseline without rerunning original models.

Run from the repository root after run_har.py. This is an exploratory extension
after the original test results were observed; parameters still use validation only.
"""
import argparse
import hashlib
import json
import platform
import time
import warnings
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from prepare_har import CHANNELS, SEED
from run_har import metrics, save_json


class SampledCurves:
    """Same pointwise population scaling as CurveFPCA, without any projection."""
    def fit_transform(self, X):
        self.mean = X.mean(axis=0)
        self.scale = X.std(axis=0) + 1e-32
        return self.transform(X)

    def transform(self, X):
        return ((X - self.mean) / self.scale).reshape(len(X), -1)


def main(args):
    source = args.output / "formal"
    output = args.output / ("raw_svm_smoke" if args.smoke else "extended")
    output.mkdir(parents=True, exist_ok=True)
    original_hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in source.iterdir() if p.is_file()}
    data = np.load(args.output / "prepared.npz")
    tr, va = data["training_indices"], data["validation_indices"]
    if args.smoke:
        rng = np.random.default_rng(SEED)
        tr = np.sort(rng.choice(tr, min(240, len(tr)), replace=False))
        va = np.sort(rng.choice(va, min(120, len(va)), replace=False))
    assert not set(data["subject_train"][tr]) & set(data["subject_train"][va])
    grid = {"C": [1.0] if args.smoke else [0.1, 1.0, 10.0],
            "gamma": ["scale"] if args.smoke else ["scale", 0.01, 0.1]}
    save_json(output / "raw_svm_search_grid.json", grid)
    save_json(output / "raw_svm_environment.json", {
        "python": platform.python_version(), "platform": platform.platform(),
        "packages": {p: version(p) for p in ["numpy", "scipy", "scikit-learn", "joblib", "threadpoolctl"]},
        "seed": SEED, "threads": 1, "training_indices": tr, "validation_indices": va,
        "original_result_sha256": original_hashes,
        "prepared_sha256": hashlib.sha256((args.output / "prepared.npz").read_bytes()).hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "note": "Exploratory extension. Original models/metrics/times reused unchanged from formal; raw SVM timed in a later run."})
    started = time.perf_counter()
    pre = SampledCurves()
    A = pre.fit_transform(data["X_train"][tr])
    B = pre.transform(data["X_train"][va])
    pretime = time.perf_counter() - started
    assert A.shape == (len(tr), 1152) and B.shape == (len(va), 1152)
    trials, best = [], None
    search_start = time.perf_counter()
    for C in grid["C"]:
        for gamma in grid["gamma"]:
            tick = time.perf_counter()
            row = {"method": "Raw SVM", "C": C, "gamma": gamma}
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                try:
                    model = SVC(C=C, gamma=gamma, kernel="rbf").fit(A, data["y_train"][tr])
                    pred = model.predict(B)
                    row.update(status="ok" if model.fit_status_ == 0 else "failed",
                               **metrics(data["y_train"][va], pred),
                               iterations=model.n_iter_, resolved_gamma=model._gamma,
                               channels=9, input_dimensions=1152)
                except Exception as exc:
                    row.update(status="failed", error=repr(exc))
            row["warnings"] = [str(w.message) for w in caught]
            if any(w.category.__name__ == "ConvergenceWarning" for w in caught):
                row["status"] = "failed"
            row["fit_predict_seconds"] = time.perf_counter() - tick
            trials.append(row)
            save_json(output / "raw_svm_validation_trials.json", trials)
            print(row, flush=True)
            if row["status"] == "ok" and (best is None or row["macro_f1"] > best["macro_f1"]):
                best = row.copy()
    assert best is not None, "No converged validation candidate"
    # Freeze the choice before transforming or evaluating the official test set.
    save_json(output / "raw_svm_best_validation.json", best)
    search_seconds = pretime + sum(r["fit_predict_seconds"] for r in trials)
    save_json(output / "raw_svm_search_timing.json", {
        "attributed_seconds": search_seconds,
        "wall_seconds_including_checkpoints": pretime + time.perf_counter() - search_start})
    if args.smoke:
        print("Raw SVM smoke passed; no official test evaluation.")
        return

    tick = time.perf_counter()
    pre = SampledCurves()
    A = pre.fit_transform(data["X_train"])
    B = pre.transform(data["X_test"])
    pretime = time.perf_counter() - tick
    tick = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = SVC(C=best["C"], gamma=best["gamma"], kernel="rbf").fit(A, data["y_train"])
    fit_time = time.perf_counter() - tick
    save_json(output / "raw_svm_refit_diagnostics.json", {
        "fit_status": model.fit_status_, "iterations": model.n_iter_,
        "resolved_gamma": model._gamma, "warnings": [str(w.message) for w in caught]})
    assert model.fit_status_ == 0 and not any(w.category.__name__ == "ConvergenceWarning" for w in caught)
    tick = time.perf_counter()
    score, pred = model.decision_function(B), model.predict(B)
    predict_time = time.perf_counter() - tick
    result = {"method": "Raw SVM", **metrics(data["y_test"], pred), "channels": 9,
              "k": None, "input_dimensions": 1152, "validation_macro_f1": best["macro_f1"],
              "preprocess_seconds": pretime, "fit_seconds": fit_time,
              "predict_seconds": predict_time, "runtime_seconds": pretime + fit_time + predict_time,
              "search_seconds": search_seconds}
    joblib.dump({"preprocessing": vars(pre), "model": model}, output / "Raw_SVM.joblib")
    save_json(output / "Raw_SVM_final.json", {"validation_choice": best,
              "confusion_matrix_labels_0_1": confusion_matrix(data["y_test"], pred, labels=[0, 1]),
              "selected_channels": CHANNELS, "results": result})
    manifest = pd.read_csv(args.output / "split_manifest.csv")
    frame = manifest[manifest.split == "test"].copy()
    frame["method"], frame["prediction"], frame["decision_score"] = "Raw SVM", pred, score
    frame.to_csv(output / "raw_svm_test_predictions.csv", index=False)

    # Clearly rename the existing SVM so sampled curves and FPCA are not confused.
    def rename(frame):
        frame["method"] = frame.method.replace({"SVM": "FPCA + SVM"})
        return frame
    old = rename(pd.read_csv(source / "results.csv"))
    old["input_dimensions"] = old.channels * old.k
    pd.concat([pd.DataFrame([result]), old], ignore_index=True).to_csv(output / "results.csv", index=False)
    pd.concat([frame, rename(pd.read_csv(source / "test_predictions.csv"))], ignore_index=True).to_csv(
        output / "test_predictions.csv", index=False)
    selected = pd.DataFrame({"method": "Raw SVM", "channel": CHANNELS, "selected": True})
    pd.concat([selected, rename(pd.read_csv(source / "selected_channels.csv"))]).to_csv(
        output / "selected_channels.csv", index=False)
    choices = json.loads((source / "best_validation.json").read_text())
    choices["FPCA + SVM"] = choices.pop("SVM")
    choices["Raw SVM"] = {**best, "selected_channels": CHANNELS}
    save_json(output / "best_validation.json", choices)

    # Verify persistence, pointwise scaling, unchanged splits, and original files.
    loaded = joblib.load(output / "Raw_SVM.joblib")
    check = SampledCurves()
    check.__dict__.update(loaded["preprocessing"])
    np.testing.assert_allclose(check.mean, data["X_train"].mean(0))
    np.testing.assert_allclose(check.scale, data["X_train"].std(0) + 1e-32)
    np.testing.assert_array_equal(loaded["model"].predict(check.transform(data["X_test"])), pred)
    before = check.mean.copy(), check.scale.copy()
    check.transform(data["X_test"][:2] + 1000)
    np.testing.assert_array_equal(before[0], check.mean)
    np.testing.assert_array_equal(before[1], check.scale)
    assert all(hashlib.sha256((source / name).read_bytes()).hexdigest() == digest
               for name, digest in original_hashes.items())
    save_json(output / "raw_svm_verification.json", {
        "saved_predictions_reproduced": True, "fit_statistics_official_train_only": True,
        "transform_does_not_refit": True, "original_files_unchanged": True,
        "training_validation_subject_disjoint": True, "test_predictions": len(pred)})
    print("FINAL", result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/har"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        main(args)
