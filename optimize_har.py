"""Exploratory higher-rank FPCA study with three subject-disjoint CV folds."""
import argparse
import contextlib
import hashlib
import io
import platform
import subprocess
import time
import traceback
from importlib.metadata import distributions
from pathlib import Path

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits
from run_har import CurveFPCA, fit_fsfc, metrics, save_json
from prepare_har import CHANNELS, SEED


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(smoke):
    root = Path('results/har')
    out = root / ('optimization_smoke' if smoke else 'optimization')
    out.mkdir(parents=True, exist_ok=True)
    protected = {str(p): digest(p) for folder in ('formal', 'extended')
                 for p in (root / folder).glob('*') if p.is_file()}
    data = np.load(root / 'prepared.npz')
    X, y, subjects = data['X_train'], data['y_train'], data['subject_train']
    rng = np.random.default_rng(SEED)
    groups = np.array_split(rng.permutation(np.unique(subjects)), 3)
    folds = np.empty(len(y), int)
    for fold, group in enumerate(groups):
        folds[np.isin(subjects, group)] = fold
    manifest = pd.read_csv(root / 'split_manifest.csv').query("official_split == 'train'").copy()
    assert len(manifest) == len(y)
    manifest['validation_fold'] = folds
    manifest.to_csv(out / 'cv_manifest.csv', index=False)
    ks, cs = ([8, 32], [1.0]) if smoke else ([8, 16, 24, 32], [0.1, 1.0, 10.0])
    save_json(out / 'config.json', {'k': ks, 'C': cs, 'alpha': 0.8, 'c_lam': 0.01,
        'gamma': 'scale', 'seed': SEED, 'fold_subjects': groups, 'smoke': smoke,
        'selection': 'mean fold macro-F1; ties prefer smaller k then smaller C',
        'exploratory': 'Official test has been observed in previous experiments.'})
    save_json(out / 'environment.json', {'python': platform.python_version(), 'threads': 1,
        'commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        'packages': {d.metadata['Name']: d.version for d in distributions()},
        'source_hashes': {p: digest(Path(p)) for p in ['optimize_har.py', 'run_har.py',
            'fungcn/ffs/solver_logit.py', 'fungcn/ffs/auxiliary_functions_logit.py']},
        'prepared_sha256': digest(root / 'prepared.npz'), 'prior_result_hashes': protected})
    trials, fold_info, validation_predictions = [], [], []
    started = time.perf_counter()
    for fold in range(1 if smoke else 3):
        tr, va = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
        assert not set(subjects[tr]) & set(subjects[va])
        assert not set(subjects) & set(data['subject_test'])
        if smoke:
            tr = np.sort(rng.choice(tr, 240, replace=False))
            va = np.sort(rng.choice(va, 120, replace=False))
        for k in ks:
            tick = time.perf_counter()
            pre = CurveFPCA(k)
            A, B = pre.fit_transform(X[tr]), pre.transform(X[va])
            np.testing.assert_allclose(pre.mean, X[tr].transpose(1, 0, 2).mean(1, keepdims=True))
            pretime = time.perf_counter() - tick
            info = {'fold': fold, 'k': k, 'training_rows': len(tr), 'validation_rows': len(va),
                    'variance_explained': pre.variance_explained, 'preprocess_seconds': pretime}
            beta, mask = None, np.ones(9, bool)
            tick = time.perf_counter()
            log = io.StringIO()
            try:
                with contextlib.redirect_stdout(log):
                    beta, mask, diag = fit_fsfc(A, y[tr], k, 0.8, 0.01)
                info.update(status='ok', diagnostics=diag, selected_channels=np.array(CHANNELS)[mask])
            except Exception:
                info.update(status='failed', error=traceback.format_exc())
            info['selector_seconds'] = time.perf_counter() - tick
            info['solver_log'] = log.getvalue()
            fold_info.append(info)
            for method in ['FPCA + SVM', 'FSFC', 'FSFC + SVM']:
                for C in ([None] if method == 'FSFC' else cs):
                    row = {'method': method, 'fold': fold, 'k': k, 'C': C}
                    tick = time.perf_counter()
                    try:
                        if method.startswith('FSFC') and info['status'] != 'ok':
                            raise RuntimeError('Selector failed; see fold_diagnostics.json')
                        active = mask if method.startswith('FSFC') else np.ones(9, bool)
                        columns = np.repeat(active, k)
                        if method == 'FSFC':
                            pred = (B @ beta.ravel() > 0).astype(int)
                        else:
                            model = SVC(C=C, gamma='scale').fit(A[:, columns], y[tr])
                            assert model.fit_status_ == 0
                            pred = model.predict(B[:, columns])
                        row.update(status='ok', **metrics(y[va], pred), channels=int(active.sum()))
                        validation_predictions.extend({'method': method, 'k': k, 'C': C,
                            'fold': fold, 'train_row_0based': int(i), 'label': int(label),
                            'prediction': int(p)} for i, label, p in zip(va, y[va], pred))
                    except Exception:
                        row.update(status='failed', error=traceback.format_exc())
                    row['runtime_seconds'] = pretime + time.perf_counter() - tick
                    if method.startswith('FSFC'):
                        row['runtime_seconds'] += info['selector_seconds']
                    trials.append(row)
            save_json(out / 'validation_trials.json', trials)
            save_json(out / 'fold_diagnostics.json', fold_info)
            print('CV', fold, 'k', k, info['status'], 'variance', pre.variance_explained, flush=True)
    pd.DataFrame(validation_predictions).to_csv(out / 'validation_predictions.csv', index=False)
    summary = []
    frame = pd.DataFrame(trials)
    for (method, k, C), group in frame.groupby(['method', 'k', 'C'], dropna=False, sort=False):
        valid = group.query("status == 'ok'")
        row = {'method': method, 'k': int(k), 'C': None if pd.isna(C) else float(C),
               'successful_folds': len(valid), 'eligible': len(valid) == (1 if smoke else 3)}
        if len(valid):
            row.update(mean_macro_f1=float(valid.macro_f1.mean()),
                std_macro_f1=float(valid.macro_f1.std(ddof=0)),
                mean_channels=float(valid.channels.mean()), mean_runtime_seconds=float(valid.runtime_seconds.mean()))
        summary.append(row)
    summary = pd.DataFrame(summary)
    summary.to_csv(out / 'cv_summary.csv', index=False)
    best = {}
    for method, group in summary.query('eligible').groupby('method'):
        row = group.sort_values(['mean_macro_f1', 'k', 'C'], ascending=[False, True, True]).iloc[0].to_dict()
        row['C'] = None if pd.isna(row['C']) else row['C']
        best[method] = row
    save_json(out / 'best_cv.json', best)  # freeze choices before test access
    save_json(out / 'search_timing.json', {'wall_seconds': time.perf_counter() - started,
        'note': 'Shared FPCA/selector cached. Includes all CV fits, predictions and checkpoint I/O.'})
    assert len(best) == 3, 'No eligible candidate for one or more methods'
    if smoke:
        print('Smoke passed; test was not evaluated.', flush=True)
        return
    results, predictions, selections, verification = [], [], [], {}
    for method, choice in best.items():
        k = int(choice['k'])
        tick = time.perf_counter()
        pre = CurveFPCA(k)
        A, B = pre.fit_transform(X), pre.transform(data['X_test'])
        pretime = time.perf_counter() - tick
        tick = time.perf_counter()
        mask, beta, model, diag = np.ones(9, bool), None, None, {}
        try:
            if method.startswith('FSFC'):
                beta, mask, diag = fit_fsfc(A, y, k, 0.8, 0.01)
            columns = np.repeat(mask, k)
            if method != 'FSFC':
                model = SVC(C=choice['C'], gamma='scale').fit(A[:, columns], y)
                assert model.fit_status_ == 0
        except Exception:
            save_json(out / 'final_failure.json', {'method': method, 'error': traceback.format_exc()})
            raise
        fittime = time.perf_counter() - tick
        tick = time.perf_counter()
        score = B @ beta.ravel() if model is None else model.decision_function(B[:, columns])
        pred = (score > 0).astype(int) if model is None else model.predict(B[:, columns])
        predtime = time.perf_counter() - tick
        name = method.replace(' ', '_')
        joblib.dump({'preprocessing': vars(pre), 'model': model, 'beta': beta, 'mask': mask}, out / (name + '.joblib'))
        saved = joblib.load(out / (name + '.joblib'))
        replay = CurveFPCA(k)
        replay.__dict__.update(saved['preprocessing'])
        scores = replay.transform(data['X_test'])
        replay_pred = (scores @ saved['beta'].ravel() > 0).astype(int) if model is None else saved['model'].predict(scores[:, np.repeat(saved['mask'], k)])
        np.testing.assert_array_equal(pred, replay_pred)
        verification[method] = {'saved_model_predictions_match': True, 'test_rows': len(pred)}
        results.append({'method': method, 'k': k, 'C': choice['C'], **metrics(data['y_test'], pred),
            'channels': int(mask.sum()), 'input_dimensions': int(mask.sum()) * k,
            'cv_macro_f1': choice['mean_macro_f1'], 'cv_std': choice['std_macro_f1'],
            'preprocess_seconds': pretime, 'fit_seconds': fittime, 'predict_seconds': predtime,
            'runtime_seconds': pretime + fittime + predtime})
        save_json(out / (name + '_final.json'), {'choice': choice, 'diagnostics': diag,
            'selected_channels': np.array(CHANNELS)[mask], 'variance_explained': pre.variance_explained,
            'confusion_matrix': confusion_matrix(data['y_test'], pred, labels=[0, 1])})
        test = pd.read_csv(root / 'split_manifest.csv').query("split == 'test'").copy()
        test['method'], test['prediction'], test['decision_score'] = method, pred, score
        predictions.append(test)
        selections.extend({'method': method, 'channel': ch, 'selected': bool(active)} for ch, active in zip(CHANNELS, mask))
        pd.DataFrame(results).to_csv(out / 'results.csv', index=False)
        pd.concat(predictions).to_csv(out / 'test_predictions.csv', index=False)
        print('FINAL', results[-1], flush=True)
    pd.DataFrame(selections).to_csv(out / 'selected_channels.csv', index=False)
    assert all(digest(Path(p)) == h for p, h in protected.items())
    verification['prior_outputs_unchanged'] = True
    verification['subject_disjoint_folds_and_train_only_means'] = True
    save_json(out / 'verification.json', verification)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for method, group in summary.query('eligible').groupby('method'):
        group = group.sort_values('mean_macro_f1', ascending=False).drop_duplicates('k').sort_values('k')
        axes[0].errorbar(group.k, group.mean_macro_f1, yerr=group.std_macro_f1, marker='o', capsize=3, label=method)
    axes[0].set(xlabel='Components per channel', ylabel='CV macro-F1 (mean +/- SD)', xticks=ks)
    axes[0].legend()
    fd = pd.DataFrame(fold_info)
    vg = fd.groupby('k').variance_explained
    axes[1].errorbar(vg.mean().index, vg.mean(), yerr=vg.std(ddof=0), marker='o')
    axes[1].set(xlabel='Components per channel', ylabel='Mean explained variance', xticks=ks)
    fig.tight_layout(); fig.savefig(out / 'cv_components.png', dpi=180); plt.close(fig)
    counts = np.array([[sum(ch in info.get('selected_channels', []) for info in fold_info if info['k'] == k) for ch in CHANNELS] for k in ks])
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.imshow(counts, vmin=0, vmax=3, cmap='Blues', aspect='auto')
    for i in range(len(ks)):
        for j in range(9): ax.text(j, i, str(counts[i, j]), ha='center', va='center')
    ax.set(xticks=range(9), xticklabels=CHANNELS, yticks=range(len(ks)), yticklabels=ks,
           ylabel='Components per channel', title='FSFC selection count across 3 folds (failed fits count as 0)')
    plt.setp(ax.get_xticklabels(), rotation=30, ha='right')
    fig.tight_layout(); fig.savefig(out / 'channel_stability.png', dpi=180); plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, frame in zip(axes, predictions):
        ConfusionMatrixDisplay.from_predictions(frame.label, frame.prediction, labels=[0, 1],
            display_labels=['Downstairs', 'Upstairs'], ax=ax, colorbar=False)
        ax.set_title(frame.method.iloc[0])
    fig.tight_layout(); fig.savefig(out / 'confusion_matrices.png', dpi=180); plt.close(fig)
    table = pd.DataFrame(results)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, fields in zip(axes, [['accuracy', 'macro_f1'], ['channels'], ['runtime_seconds']]):
        table.set_index('method')[fields].plot.bar(ax=ax, rot=20)
    fig.tight_layout(); fig.savefig(out / 'method_comparison.png', dpi=180); plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        main(args.smoke)
