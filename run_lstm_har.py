"""HAR temporal LSTM and FSFC-selected temporal LSTM; exploratory extension.

Unlike the paper's reduced FPC-input LSTM, both models here consume 128 ordered
time points. Two standard PyTorch tanh LSTM layers replace the paper's ReLU LSTM.
Model selection uses the existing subject folds; test never controls stopping.
"""
import argparse
import copy
import hashlib
import json
import platform
import random
import subprocess
import time
import traceback
from importlib.metadata import version
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from threadpoolctl import threadpool_limits
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from prepare_har import CHANNELS, SEED
from run_har import CurveFPCA, fit_fsfc, metrics, save_json


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class TemporalLSTM(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.lstm = nn.LSTM(channels, 50, num_layers=2, batch_first=True)
        self.head = nn.Linear(50, 2)

    def forward(self, x):
        _, (hidden, _) = self.lstm(x)
        return self.head(hidden[-1])


def transform(X, mean, scale, mask):
    # N,C,T -> N,T,C. FPCA is used by the selector only, never as time steps.
    return torch.from_numpy(np.ascontiguousarray(
        ((X - mean) / scale)[:, mask].transpose(0, 2, 1), dtype=np.float32))


def predict(model, X):
    model.eval()
    with torch.no_grad():
        scores = torch.cat([model(x) for (x,) in DataLoader(TensorDataset(X), batch_size=128)])
    assert torch.isfinite(scores).all(), 'Nonfinite prediction'
    return scores.argmax(1).numpy(), scores.softmax(1)[:, 1].numpy(), scores


def train(X, y, lr, seed, epochs, validation=None, patience=8, tag=''):
    seed_all(seed)
    model = TemporalLSTM(X.shape[2])
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(TensorDataset(X, torch.tensor(y, dtype=torch.long)),
                        batch_size=32, shuffle=True, generator=generator)
    history, best_state, best_epoch, best_score, stale = [], None, 0, -1.0, 0
    start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for batch, target in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(batch), target)
            assert torch.isfinite(loss), 'Nonfinite training loss'
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            total += loss.item() * len(target)
        row = {'epoch': epoch, 'train_loss': total / len(y)}
        if validation is not None:
            V, v = validation
            pred, _, scores = predict(model, V)
            row.update(validation_loss=loss_fn(scores, torch.tensor(v)).item(), **metrics(v, pred))
            # Strict improvement, earliest epoch wins ties; no test consulted.
            if row['macro_f1'] > best_score + 1e-12:
                best_score, best_epoch, stale = row['macro_f1'], epoch, 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                stale += 1
        history.append(row)
        if epoch == 1 or epoch % 10 == 0:
            print(tag, 'epoch', epoch, 'loss', round(row['train_loss'], 5),
                  'val_f1', row.get('macro_f1'), flush=True)
        if validation is not None and stale >= patience:
            break
    if validation is not None:
        assert best_state is not None
        model.load_state_dict(best_state)
    else:
        best_epoch = epochs
    assert all(torch.isfinite(p).all() for p in model.parameters())
    return model, {'best_epoch': best_epoch, 'epochs_run': len(history), 'history': history,
        'stopping': 'fixed_epochs' if validation is None else ('patience' if stale >= patience else 'epoch_cap'),
        'fit_seconds': time.perf_counter() - start}


def main(smoke):
    root = Path('results/har')
    out = root / ('lstm_smoke' if smoke else 'lstm')
    out.mkdir(parents=True, exist_ok=True)
    prior = {str(p): sha(p) for folder in ['formal', 'extended', 'optimization']
             for p in (root / folder).iterdir() if p.is_file()}
    data = np.load(root / 'prepared.npz')
    X, y, subjects = data['X_train'], data['y_train'], data['subject_train']
    manifest = pd.read_csv(root / 'optimization/cv_manifest.csv')
    np.testing.assert_array_equal(manifest.subject, subjects)
    np.testing.assert_array_equal(manifest.label, y)
    folds = manifest.validation_fold.to_numpy()
    manifest.to_csv(out / 'cv_manifest.csv', index=False)
    assert not set(subjects) & set(data['subject_test'])
    selector_choice = json.loads((root / 'optimization/best_cv.json').read_text())['FSFC']
    k = int(selector_choice['k'])
    rates = [0.001] if smoke else [0.001, 0.003]
    cap = 2 if smoke else 60
    seeds = [54] if smoke else [54, 55, 56]
    config = {'methods': ['LSTM', 'FSFC + LSTM'], 'learning_rates': rates,
        'layers': 2, 'hidden_units': 50, 'activation': 'standard tanh LSTM with sigmoid gates',
        'batch_size': 32, 'optimizer': 'Adam', 'gradient_clip_norm': 1.0,
        'max_epochs': cap, 'patience': 8, 'cv_seed': SEED, 'final_seeds': seeds,
        'selector': {'k': k, 'alpha': 0.8, 'c_lam': 0.01,
                     'source': 'Previous standalone FSFC choice, selected using official-train CV only'},
        'final_epochs': 'Median of best epochs in the 3 folds for the chosen learning rate',
        'selection': 'Mean fold macro-F1; learning-rate tie prefers smaller rate',
        'input': 'N,128,channels; standardized sampled curves in BOTH models',
        'paper_differences': 'Paper uses reduced FPC representation, ReLU LSTM, 200 epochs. '
            'We use temporal curves, standard PyTorch tanh LSTM, grouped CV and early stopping.',
        'exploratory': True, 'smoke': smoke, 'device': 'cpu', 'threads': 1}
    save_json(out / 'config.json', config)
    save_json(out / 'environment.json', {'python': platform.python_version(), 'platform': platform.platform(),
        'packages': {p: version(p) for p in ['torch', 'numpy', 'scipy', 'scikit-learn', 'pandas']},
        'torch_version': torch.__version__, 'device': 'cpu', 'threads': 1,
        'deterministic_algorithms': True,
        'commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        'source_sha256': {p: sha(Path(p)) for p in ['run_lstm_har.py', 'run_har.py', 'fungcn/ffs/solver_logit.py']},
        'prepared_sha256': sha(root / 'prepared.npz'), 'prior_sha256': prior})
    trials, selectors, oof = [], [], []
    rng = np.random.default_rng(SEED)
    search_start = time.perf_counter()
    for fold in range(1 if smoke else 3):
        tr, va = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
        assert not set(subjects[tr]) & set(subjects[va])
        if smoke:
            tr, va = np.sort(rng.choice(tr, 240, False)), np.sort(rng.choice(va, 120, False))
        tick = time.perf_counter()
        mean, scale = X[tr].mean(0), X[tr].std(0) + 1e-32
        scaling_seconds = time.perf_counter() - tick
        tick = time.perf_counter()
        selector = {'fold': fold, 'k': k}
        try:
            pre = CurveFPCA(k)
            A = pre.fit_transform(X[tr])
            np.testing.assert_allclose(pre.mean[:, 0], mean)
            _, mask, diag = fit_fsfc(A, y[tr], k, 0.8, 0.01)
            selector.update(status='ok', diagnostics=diag, selected_channels=np.array(CHANNELS)[mask])
        except Exception:
            selector.update(status='failed', error=traceback.format_exc())
            mask = None
        selector['seconds'] = time.perf_counter() - tick
        selectors.append(selector)
        save_json(out / 'selector_diagnostics.json', selectors)
        for method in config['methods']:
            active = np.ones(9, bool) if method == 'LSTM' else mask
            for lr in rates:
                tag = f'{method} fold={fold} lr={lr}'
                row = {'method': method, 'fold': fold, 'learning_rate': lr, 'seed': SEED}
                tick = time.perf_counter()
                try:
                    assert active is not None, 'FSFC selector failed'
                    T, V = transform(X[tr], mean, scale, active), transform(X[va], mean, scale, active)
                    prep_seconds = scaling_seconds + time.perf_counter() - tick
                    model, training = train(T, y[tr], lr, SEED, cap,
                                             validation=(V, y[va]), tag=tag)
                    pred, probability, _ = predict(model, V)
                    row.update(status='ok', **metrics(y[va], pred), **training,
                        channels=int(active.sum()), selected_channels=np.array(CHANNELS)[active],
                        preprocess_seconds=prep_seconds,
                        selector_seconds=selector['seconds'] if method != 'LSTM' else 0.0)
                    oof.extend({'method': method, 'fold': fold, 'learning_rate': lr,
                        'train_row_0based': int(i), 'subject': int(subjects[i]), 'label': int(label),
                        'prediction': int(p), 'probability_upstairs': float(q)}
                        for i, label, p, q in zip(va, y[va], pred, probability))
                except Exception:
                    row.update(status='failed', error=traceback.format_exc())
                row['trial_wall_seconds'] = time.perf_counter() - tick
                trials.append(row)
                save_json(out / 'validation_trials.json', trials)
                pd.DataFrame(oof).to_csv(out / 'validation_predictions.csv', index=False)
                print('CV COMPLETE', tag, row['status'], row.get('macro_f1'), flush=True)
    summary = []
    for method in config['methods']:
        for lr in rates:
            rows = [r for r in trials if r['method'] == method and r['learning_rate'] == lr]
            good = [r for r in rows if r['status'] == 'ok']
            row = {'method': method, 'learning_rate': lr, 'successful_folds': len(good),
                   'eligible': len(good) == (1 if smoke else 3)}
            if good:
                row.update(mean_macro_f1=float(np.mean([r['macro_f1'] for r in good])),
                    std_macro_f1=float(np.std([r['macro_f1'] for r in good])),
                    final_epochs=int(np.median([r['best_epoch'] for r in good])))
            summary.append(row)
    table = pd.DataFrame(summary)
    table.to_csv(out / 'cv_summary.csv', index=False)
    best = {}
    for method, group in table.query('eligible').groupby('method'):
        best[method] = group.sort_values(['mean_macro_f1', 'learning_rate'], ascending=[False, True]).iloc[0].to_dict()
    save_json(out / 'best_cv.json', best)
    save_json(out / 'search_timing.json', {'wall_seconds': time.perf_counter() - search_start,
        'note': 'Includes fold preprocessing, FSFC, all candidate training, validation, checkpoint I/O; shared selector cached.'})
    assert len(best) == 2, 'No valid choice; inspect failures'
    if smoke:
        assert all(r['status'] == 'ok' for r in trials)
        print('Smoke passed for both models; test not evaluated.', flush=True)
        return

    # All hyperparameters and epochs are frozen above, before test curves are accessed.
    results, predictions, channel_rows = [], [], []
    for method in config['methods']:
        choice = best[method]
        tick = time.perf_counter()
        mean, scale = X.mean(0), X.std(0) + 1e-32
        mask, diag, selector_seconds = np.ones(9, bool), {}, 0.0
        scaling_seconds = time.perf_counter() - tick
        if method != 'LSTM':
            tick = time.perf_counter()
            pre = CurveFPCA(k)
            A = pre.fit_transform(X)
            _, mask, diag = fit_fsfc(A, y, k, 0.8, 0.01)
            selector_seconds = time.perf_counter() - tick
        tick = time.perf_counter()
        T, V = transform(X, mean, scale, mask), transform(data['X_test'], mean, scale, mask)
        prep_seconds = scaling_seconds + time.perf_counter() - tick
        channel_rows.extend({'method': method, 'channel': ch, 'selected': bool(active)}
                            for ch, active in zip(CHANNELS, mask))
        save_json(out / (method.replace(' ', '_') + '_preprocessing.json'),
            {'choice': choice, 'selected_channels': np.array(CHANNELS)[mask], 'selector_diagnostics': diag,
             'selector_seconds': selector_seconds, 'preprocess_seconds': prep_seconds})
        for seed in seeds:
            tag = f'{method} FINAL seed={seed}'
            model, training = train(T, y, float(choice['learning_rate']), seed,
                                     int(choice['final_epochs']), tag=tag)
            tick = time.perf_counter()
            pred, prob, _ = predict(model, V)
            predict_seconds = time.perf_counter() - tick
            path = out / f'{method.replace(" ", "_")}_seed{seed}.pt'
            torch.save({'state_dict': model.state_dict(), 'mean': torch.tensor(mean),
                'scale': torch.tensor(scale), 'mask': torch.tensor(mask), 'seed': seed,
                'epochs': int(choice['final_epochs']), 'learning_rate': float(choice['learning_rate'])}, path)
            saved = torch.load(path, weights_only=True)
            replay = TemporalLSTM(int(saved['mask'].sum()))
            replay.load_state_dict(saved['state_dict'])
            replay_X = transform(data['X_test'], saved['mean'].numpy(), saved['scale'].numpy(), saved['mask'].numpy())
            rp, rq, _ = predict(replay, replay_X)
            np.testing.assert_array_equal(pred, rp)
            np.testing.assert_allclose(prob, rq, atol=1e-7)
            row = {'method': method, 'seed': seed, **metrics(data['y_test'], pred),
                'channels': int(mask.sum()), 'time_points': 128, 'selector_k': k if method != 'LSTM' else None,
                'epochs': int(choice['final_epochs']), 'learning_rate': float(choice['learning_rate']),
                'cv_macro_f1': choice['mean_macro_f1'], 'cv_std': choice['std_macro_f1'],
                'preprocess_seconds': prep_seconds, 'selector_seconds': selector_seconds,
                'fit_seconds': training['fit_seconds'], 'predict_seconds': predict_seconds,
                'runtime_seconds': prep_seconds + selector_seconds + training['fit_seconds'] + predict_seconds}
            results.append(row)
            save_json(out / (path.stem + '_diagnostics.json'), {**training,
                'saved_predictions_match': True, 'confusion_matrix': confusion_matrix(data['y_test'], pred, labels=[0, 1])})
            test = pd.read_csv(root / 'split_manifest.csv').query("split == 'test'").copy()
            test['method'], test['seed'], test['prediction'], test['probability_upstairs'] = method, seed, pred, prob
            predictions.append(test)
            pd.DataFrame(results).to_csv(out / 'results_by_seed.csv', index=False)
            pd.concat(predictions).to_csv(out / 'test_predictions.csv', index=False)
            print('FINAL', row, flush=True)
    pd.DataFrame(channel_rows).to_csv(out / 'selected_channels.csv', index=False)
    raw = pd.DataFrame(results)
    report = []
    for method, group in raw.groupby('method', sort=False):
        row = {'method': method, 'seeds': len(group), 'channels': int(group.channels.iloc[0]),
            'epochs': int(group.epochs.iloc[0]), 'learning_rate': float(group.learning_rate.iloc[0]),
            'cv_macro_f1': float(group.cv_macro_f1.iloc[0]), 'cv_std': float(group.cv_std.iloc[0])}
        for col in ['accuracy', 'macro_f1', 'runtime_seconds', 'fit_seconds', 'predict_seconds']:
            row[col + '_mean'] = float(group[col].mean())
            row[col + '_std'] = float(group[col].std(ddof=0))
        report.append(row)
    pd.DataFrame(report).to_csv(out / 'results.csv', index=False)
    assert all(sha(Path(p)) == value for p, value in prior.items())
    save_json(out / 'verification.json', {'prior_outputs_unchanged': True,
        'subject_disjoint': True, 'training_only_preprocessing': True,
        'test_not_used_for_stopping_or_seed_selection': True, 'all_saved_predictions_reproduced': True,
        'prediction_rows': sum(len(p) for p in predictions), 'seeds': seeds})
    make_plots(out, trials, raw, predictions)


def make_plots(out, trials, raw, predictions):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, method in zip(axes, ['LSTM', 'FSFC + LSTM']):
        for trial in trials:
            if trial['method'] == method and trial['status'] == 'ok':
                h = pd.DataFrame(trial['history'])
                ax.plot(h.epoch, h.macro_f1, label=f'fold {trial["fold"]}, lr {trial["learning_rate"]}')
        ax.set(title=method, xlabel='Epoch', ylabel='Validation macro-F1')
        ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out / 'learning_curves.png', dpi=180); plt.close(fig)
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    for ax, frame in zip(axes.flat, predictions):
        ConfusionMatrixDisplay.from_predictions(frame.label, frame.prediction, labels=[0, 1],
            display_labels=['Downstairs', 'Upstairs'], ax=ax, colorbar=False)
        ax.set_title(f'{frame.method.iloc[0]}, seed {frame.seed.iloc[0]}')
    fig.tight_layout(); fig.savefig(out / 'confusion_matrices.png', dpi=180); plt.close(fig)
    base = pd.read_csv('results/har/optimization/results.csv')
    combined = [{'method': r.method, 'macro_f1': r.macro_f1, 'std': 0.0,
        'channels': r.channels, 'runtime_seconds': r.runtime_seconds, 'protocol': 'B; single fit'}
        for r in base.itertuples()]
    for method, group in raw.groupby('method', sort=False):
        combined.append({'method': method, 'macro_f1': group.macro_f1.mean(),
            'std': group.macro_f1.std(ddof=0), 'channels': int(group.channels.iloc[0]),
            'runtime_seconds': group.runtime_seconds.mean(), 'protocol': 'C; 3-seed mean; same B folds'})
    frame = pd.DataFrame(combined)
    frame.to_csv(out / 'comparison.csv', index=False)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].bar(frame.method, frame.macro_f1, yerr=frame['std'], capsize=3)
    axes[0].set(ylabel='Test macro-F1; LSTM bars: 3-seed mean +/- SD', ylim=(0, 1.05))
    axes[1].bar(frame.method, frame.channels); axes[1].set_ylabel('Channels')
    axes[2].bar(frame.method, frame.runtime_seconds); axes[2].set_ylabel('Final pipeline seconds (single-seed equivalent)')
    for ax in axes:
        ax.tick_params(axis='x', rotation=25)
    fig.tight_layout(); fig.savefig(out / 'method_comparison.png', dpi=180); plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):
        try:
            main(args.smoke)
        except Exception:
            directory = Path('results/har') / ('lstm_smoke' if args.smoke else 'lstm')
            directory.mkdir(parents=True, exist_ok=True)
            save_json(directory / 'run_failure.json', {'error': traceback.format_exc()})
            raise
