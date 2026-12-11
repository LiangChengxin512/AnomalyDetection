#!/usr/bin/env python3
"""Train and compare the reviewer configurations M0 and M4."""

import argparse
import csv
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F
from sklearn.metrics import roc_auc_score


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DATASETS = ('MBA', 'MSL', 'NAB', 'SMAP', 'SMD', 'SWaT', 'UCR', 'synthetic')
MODELS = ('M0', 'M4')
DEFAULT_OUTPUT = Path('experiments_results/m0_m4_reviewer_eval')
LOSS_FIELDS = (
    'epoch', 'phase1_weight', 'lr', 'train_loss', 'val_loss',
    'significant_improvement', 'stale_epochs', 'stop_triggered',
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--datasets', nargs='+', choices=DATASETS, default=list(DATASETS), help='processed benchmarks')
    parser.add_argument('--models', nargs='+', choices=MODELS, default=list(MODELS), help='models to train')
    parser.add_argument('--seed', type=int, default=1, help='model and cache-generation seed')
    parser.add_argument('--window-size', type=int, default=50, help='causal window length')
    parser.add_argument('--epochs', type=int, default=20, help='maximum epochs')
    parser.add_argument('--batch-size', type=int, default=128, help='training and inference batch size')
    parser.add_argument('--lr', type=float, help='override the dataset-specific src.constants.lr_d value')
    parser.add_argument('--weight-decay', type=float, default=1e-5, help='AdamW weight decay')
    parser.add_argument('--train-val-ratio', type=float, default=0.8, help='fraction of train used for optimizer updates')
    parser.add_argument('--min-epochs', type=int, default=5, help='first epoch eligible to trigger early stopping')
    parser.add_argument('--patience', type=int, default=4, help='consecutive epochs without significant improvement')
    parser.add_argument('--rel-delta', type=float, default=0.005, help='minimum relative improvement in validation loss')
    parser.add_argument('--pa-k-list', type=int, nargs='+', default=[20, 50], help='percentage cutoffs for PA%%K')
    parser.add_argument('--k-select-metric', choices=('unadj_f1', 'pa50_f1', 'pa_f1'), default='unadj_f1', help='labeled M4 selection objective')
    parser.add_argument('--device', choices=('auto', 'cuda', 'mps', 'cpu'), default='auto', help='PyTorch device')
    parser.add_argument('--output-dir', type=Path, help='directory for metrics, checkpoints and log')
    parser.add_argument('--swat-processed-dir', type=Path, help='custom directory containing SWaT train.npy, test.npy and labels.npy')
    parser.add_argument('--self-check', action='store_true', help='run quick protocol and device checks without training')
    parser.add_argument('--eval-only', action='store_true', help='require existing checkpoints for every requested group')
    parser.add_argument('--reuse-ckpt', action='store_true', help='train only groups missing a checkpoint')
    parser.add_argument('--threshold-mode', choices=('val_calibrated', 'pot_train_only'), default='val_calibrated')
    parser.add_argument('--univar-quantile', type=float, default=99.0, help='unlabeled fallback percentile')
    args = parser.parse_args(argv)
    if not 0 < args.univar_quantile < 100:
        parser.error('--univar-quantile must be between 0 and 100')

    for name in ('window_size', 'epochs', 'batch_size', 'min_epochs', 'patience'):
        if getattr(args, name) < 1:
            parser.error(f'--{name.replace("_", "-")} must be positive')
    if not 0 <= args.seed < 2**32:
        parser.error('--seed must be in [0, 2**32)')
    if args.lr is not None and (not math.isfinite(args.lr) or args.lr <= 0):
        parser.error('--lr must be positive and finite')
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        parser.error('--weight-decay must be nonnegative and finite')
    if not 0 < args.train_val_ratio < 1:
        parser.error('--train-val-ratio must be in (0, 1)')
    if not 0 <= args.rel_delta < 1:
        parser.error('--rel-delta must be in [0, 1)')
    if any(k < 0 or k > 100 for k in args.pa_k_list):
        parser.error('--pa-k-list values must be integers in [0, 100]')
    for option, values in (('datasets', args.datasets), ('models', args.models), ('pa-k-list', args.pa_k_list)):
        if len(set(values)) != len(values):
            parser.error(f'--{option} must contain unique values')
    return args


def load_dataset(dataset, swat_dir, seed):
    from src.experiment_utils import DATASET_PREFIX

    custom = dataset == 'SWaT' and swat_dir is not None
    directory = swat_dir.resolve() if custom else ROOT / 'processed' / dataset
    prefix = DATASET_PREFIX.get(dataset, '')
    paths = [directory / f'{prefix}{part}.npy' for part in ('train', 'test', 'labels')]
    if not all(path.is_file() for path in paths) and not custom:
        print(f'[{dataset}] Missing processed arrays. Running preprocess.py with seed {seed}.', flush=True)
        subprocess.run(
            [sys.executable, '-c',
             'import sys; import numpy as np; from preprocess import load_data; '
             'np.random.seed(int(sys.argv[2])); load_data(sys.argv[1])', dataset, str(seed)],
            cwd=ROOT, check=True,
        )
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f'{dataset} missing processed arrays: {", ".join(missing)}')

    def as_matrix(path):
        arr = np.load(path, allow_pickle=False)
        if arr.ndim == 1:
            arr = arr[:, None]
        if arr.ndim != 2 or not all(arr.shape) or not np.isfinite(arr).all():
            raise ValueError(f'{path} must contain a nonempty finite [time, channels] array')
        return arr

    train, test, labels = map(as_matrix, paths)
    if len(train) < 2 or train.shape[1] != test.shape[1]:
        raise ValueError(f'{dataset} needs at least two train rows and matching train/test channel counts')
    if len(labels) != len(test) or labels.shape[1] not in (1, test.shape[1]) or np.any(labels < 0):
        raise ValueError(f'{dataset} labels must be nonnegative and align with test timestamps and channels')
    return train, test, labels.sum(axis=1) >= 1, directory


def anomaly_segments(labels):
    edges = np.flatnonzero(np.diff(labels, prepend=False, append=False))
    return list(zip(edges[::2], edges[1::2]))


def split_test(labels, n_channels):
    segments = anomaly_segments(labels)
    if n_channels == 1:
        return 0, 'univariate_full_test', len(segments)
    if len(segments) < 2:
        return 0, 'train_tail_snr_full_test', len(segments)
    return int(segments[0][1]), 'segment_aware_chronological', len(segments)


@dataclass
class EarlyStopping:
    min_epochs: int
    patience: int
    rel_delta: float
    best_loss: float = math.inf
    best_epoch: int = 0
    stale_epochs: int = 0

    def update(self, val_loss, epoch):
        improved = val_loss < self.best_loss * (1 - self.rel_delta)
        if improved:
            self.best_loss = val_loss
            self.best_epoch = epoch
            self.stale_epochs = 0
        else:
            self.stale_epochs += 1
        return improved, epoch >= self.min_epochs and self.stale_epochs >= self.patience


def build_model(name, channels, args, device, dtype, continuous_mask):
    from src.dlutils import PositionalEncoding
    from src.models import TranAD
    from src.tranad_variants import TranADVariant

    # src.models seeds torch at import time. Set the run seed after its import.
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if name == 'M0':
        model = TranAD(channels)
    else:
        model = TranADVariant(channels, tokens=('C', 'G', 'E'), name='TranAD_C_G_E')
        model.set_continuous_mask(continuous_mask)
    model.n_window = args.window_size
    model.n = model.n_feats * args.window_size
    model.pos_encoder = PositionalEncoding(2 * channels, 0.1, max(args.window_size, 10)).to(device=device, dtype=dtype)
    return model.to(device=device, dtype=dtype)


def window_batches(data, start, stop, window_size, batch_size):
    from src.experiment_utils import convert_to_windows

    for first in range(start, stop, batch_size):
        last = min(first + batch_size, stop)
        chunk = data[max(0, first - window_size + 1):last]
        # The legacy converter ends each window on the preceding row. The extra
        # row lets the final real row become a target; keep one window per timestamp.
        windows = convert_to_windows(torch.cat((chunk, chunk[-1:])), window_size)
        yield windows[-(last - first):]


def reconstruct(model, batch, device):
    src = batch.to(device=device).transpose(0, 1)
    target = src[-1:]
    first, second = model(src, target)
    return first, second, target


def train_model(model, data, train_end, args, device, initial_lr, run_dir, mask):
    optimizer = torch.optim.AdamW(model.parameters(), lr=initial_lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.9)
    early = EarlyStopping(args.min_epochs, args.patience, args.rel_delta)
    best_path = run_dir / 'best.ckpt'
    curve = []
    start_time = perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        phase1_weight = 1.0 / epoch  # epoch + 1 with a zero-based epoch index
        lr = optimizer.param_groups[0]['lr']
        train_loss = 0.0
        for batch in window_batches(data, 0, train_end, args.window_size, args.batch_size):
            optimizer.zero_grad(set_to_none=True)
            first, second, target = reconstruct(model, batch, device)
            loss = phase1_weight * F.mse_loss(first, target) + (1 - phase1_weight) * F.mse_loss(second, target)
            loss.backward()
            optimizer.step()
            train_loss += loss.detach().item() * len(batch)
        train_loss /= train_end
        scheduler.step()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in window_batches(data, train_end, len(data), args.window_size, args.batch_size):
                _, second, target = reconstruct(model, batch, device)
                val_loss += F.mse_loss(second, target).item() * len(batch)
        val_loss /= len(data) - train_end
        if not (math.isfinite(train_loss) and math.isfinite(val_loss)):
            raise FloatingPointError(f'{run_dir.name} produced a nonfinite loss at epoch {epoch}')

        improved, stop = early.update(val_loss, epoch)
        if improved:
            torch.save({
                'model_state_dict': model.state_dict(), 'best_epoch': early.best_epoch,
                'best_val_loss': early.best_loss, 'continuous_mask': None if mask is None else mask.tolist(),
                'window_size': args.window_size, 'n_channels': model.n_feats, 'model': model.name, 'seed': args.seed,
            }, best_path)
        curve.append(dict(zip(LOSS_FIELDS, (
            epoch, phase1_weight, lr, train_loss, val_loss, improved, early.stale_epochs, stop,
        ))))
        print(f'[{run_dir.parent.name}/{run_dir.name}] epoch {epoch}/{args.epochs} '
              f'train={train_loss:.6g} val={val_loss:.6g} best_epoch={early.best_epoch} '
              f'stale={early.stale_epochs}', flush=True)
        if stop:
            break

    checkpoint = torch.load(best_path, map_location='cpu', weights_only=True)
    model.load_state_dict(checkpoint['model_state_dict'])
    if checkpoint['continuous_mask'] is not None:
        model.set_continuous_mask(checkpoint['continuous_mask'])
    model.eval()
    write_csv(run_dir / 'loss_curve.csv', LOSS_FIELDS, curve)
    return {
        'actual_epochs_run': len(curve), 'best_epoch': checkpoint['best_epoch'],
        'early_stopped': len(curve) < args.epochs, 'best_val_loss': checkpoint['best_val_loss'],
        'train_time_sec': perf_counter() - start_time,
    }


def reuse_checkpoint(args, best_path):
    if args.eval_only and not best_path.is_file():
        raise FileNotFoundError(f'--eval-only requires an existing checkpoint: {best_path}')
    return (args.eval_only or args.reuse_ckpt) and best_path.is_file()


def load_for_evaluation(model, best_path, device, epochs_max):
    checkpoint = torch.load(best_path, map_location='cpu', weights_only=True)
    for key, expected in [('model', model.name), ('window_size', model.n_window), ('n_channels', model.n_feats)]:
        if checkpoint.get(key, expected) != expected:
            raise ValueError(f'{best_path}: {key}={checkpoint[key]}, requested {expected}')
    model.load_state_dict(checkpoint['model_state_dict'])
    mask = checkpoint.get('continuous_mask')
    if mask is not None:
        model.set_continuous_mask(mask)
    model.to(device).eval()
    curve = best_path.with_name('loss_curve.csv')
    history = []
    if curve.is_file():
        with curve.open(encoding='utf-8-sig', newline='') as stream:
            history = list(csv.DictReader(stream))
    training = dict(actual_epochs_run=len(history), best_epoch=checkpoint['best_epoch'],
                    early_stopped=bool(history and len(history) != epochs_max and history[-1]['stop_triggered'].lower() == 'true'),
                    best_val_loss=checkpoint['best_val_loss'], train_time_sec=0.0)
    return training, mask, checkpoint.get('seed')


@torch.no_grad()
def residuals(model, data, args, device):
    errors = np.empty(data.shape, dtype=np.float32)
    start = 0
    for batch in window_batches(data, 0, len(data), args.window_size, args.batch_size):
        _, second, target = reconstruct(model, batch, device)
        errors[start:start + len(batch)] = (second - target).square().squeeze(0).cpu().numpy()
        start += len(batch)
    if not np.isfinite(errors).all():
        raise FloatingPointError('Nonfinite reconstruction errors encountered during scoring')
    return errors


def pot_threshold(scores, dataset):
    from src import pot
    from src.constants import lm_d

    previous = pot.lm
    try:
        pot.lm = lm_d[dataset][1]  # use the legacy TranAD settings for the actual dataset
        # A single train minimum is a neutral SPOT stream. Static mode changes
        # the fitted quantile only on a stream value above its initial threshold.
        result, _ = pot.pot_eval(scores, [scores.min()], [0])
    finally:
        pot.lm = previous
    threshold = float(result['threshold'])
    if not math.isfinite(threshold):
        raise FloatingPointError(f'{dataset} POT produced a nonfinite threshold')
    return threshold


def standard_pa(scores, labels, threshold):
    from src.pot import adjust_predicts

    # The legacy backfill skips index 0. Lead with a normal point so a true
    # first-row anomaly can be backfilled by the same adjustment routine.
    return adjust_predicts(np.r_[-np.inf, scores], np.r_[False, labels], threshold)[1:]


def pa_at_percent(raw, segments, percentage):
    adjusted = raw.copy()
    for start, end in segments:
        hits = np.count_nonzero(raw[start:end])
        if hits > 0 and hits * 100 >= percentage * (end - start):
            adjusted[start:end] = True
    return adjusted


def point_metrics(labels, pred, prefix):
    tp = np.count_nonzero(labels & pred)
    fp = np.count_nonzero(~labels & pred)
    positives = np.count_nonzero(labels)
    negatives = len(labels) - positives
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / positives if positives else 0.0
    f1 = 2 * tp / (positives + tp + fp) if positives + tp + fp else 0.0
    return {f'{prefix}_precision': precision, f'{prefix}_recall': recall, f'{prefix}_f1': f1}, fp, negatives


def evaluate_scores(scores, actual, threshold, pa_k_list):
    raw = scores > threshold
    has_both_classes = bool(actual.any() and not actual.all())
    metrics = {}
    for prefix, pred in (('unadj', raw), ('pa', standard_pa(scores, actual, threshold))):
        values, fp, negatives = point_metrics(actual, pred, prefix)
        metrics.update(values)
        metrics[f'{prefix}_balanced_accuracy'] = (
            (values[f'{prefix}_recall'] + (negatives - fp) / negatives) / 2 if has_both_classes else math.nan
        )
    segments = anomaly_segments(actual)
    for percentage in pa_k_list:
        values, _, _ = point_metrics(actual, pa_at_percent(raw, segments, percentage), f'pa{percentage}')
        metrics.update(values)
    metrics['continuous_roc_auc'] = roc_auc_score(actual, scores) if has_both_classes else math.nan
    return metrics


def cumulative_topk(errors, limit=None):
    largest_first = np.sort(errors, axis=1)[:, ::-1]
    return np.cumsum(largest_first[:, :limit], axis=1, dtype=np.float64)


def unlabeled_train_point_threshold(train_scores, quantile=99.0):
    from src.spot import SPOT

    fallback, upper = np.percentile(train_scores, [quantile, 99.5])
    if np.min(train_scores) == np.max(train_scores):
        return float(fallback)
    for level in (0.98, 0.95, 0.90):
        spot = SPOT(q=1e-3)
        spot.fit(train_scores, np.empty(0))
        try:
            spot.initialize(level=level, min_extrema=False, verbose=False)
        except (ArithmeticError, IndexError, ValueError):
            continue
        threshold = spot.extreme_quantile
        if threshold is not None and np.isfinite(threshold):
            # Fewer than ten expected q-tail observations makes extrapolation fragile.
            if len(train_scores) * 1e-3 < 10 and threshold > upper:
                return float(min(fallback, upper))
            return float(threshold)
    return float(fallback)


def validation_counts(scores, labels, thresholds, metric):
    # Sorted lookup gives exact strict-> counts for the whole grid in one pass.
    def hits(values):
        return len(values) - np.searchsorted(np.sort(values), thresholds, side='right')

    fp = hits(scores[~labels])
    tp = hits(scores[labels])
    if metric != 'unadj_f1':
        for start, end in anomaly_segments(labels):
            length = end - start
            detected = hits(scores[start:end])
            required = 1 if metric == 'pa_f1' else (length + 1) // 2
            tp += np.where(detected >= required, length - detected, 0)
    return tp, fp


def select_threshold_on_val(val_scores, val_labels, metric, train_scores=None):
    candidates = np.quantile(val_scores, np.linspace(.5, .999, 200))
    reference = np.median(val_scores)
    if train_scores is not None:
        train_grid = np.quantile(train_scores, np.linspace(.90, .999, 51))
        candidates = np.r_[candidates, train_grid]
        reference = np.median(train_grid)
    thresholds = np.unique(candidates)
    tp, fp = validation_counts(val_scores, val_labels, thresholds, metric)
    f1 = 2 * tp / np.maximum(1, val_labels.sum() + tp + fp)
    precision = tp / np.maximum(1, tp + fp)
    index = np.lexsort((thresholds, np.abs(thresholds - reference), -precision, -f1))[0]
    return float(thresholds[index]), float(f1[index])


def select_topk(train_errors, train_end, val_errors, val_labels, metric, dataset,
                threshold_mode='pot_train_only', quantile=99.0):
    train_sums = cumulative_topk(train_errors)
    val_sums = cumulative_topk(val_errors) if val_errors is not None else None
    best_rank = None
    for index in range(train_sums.shape[1]):
        k = index + 1
        train_scores = train_sums[:, index] / k
        threshold = None
        if val_sums is None:
            from src.tranad_progressive import _tail_snr
            rank = (_tail_snr(train_scores[:train_end], train_scores[train_end:]),)
        else:
            scores = val_sums[:, index] / k
            if threshold_mode == 'val_calibrated':
                threshold, objective = select_threshold_on_val(scores, val_labels, metric, train_scores)
                pred = scores > threshold
                auc = roc_auc_score(val_labels, scores) if np.unique(val_labels).size == 2 else 0.5
                rank = (objective, bool(pred.any() and not pred.all()), auc, -np.count_nonzero(pred & ~val_labels))
            else:
                threshold = pot_threshold(train_scores, dataset)
                tp, fp = validation_counts(scores, val_labels, np.array([threshold]), metric)
                rank = (float(2 * tp[0] / max(1, val_labels.sum() + tp[0] + fp[0])),)
        if best_rank is None or rank > best_rank:
            best_rank = rank
            selected = (k, threshold)
    k, threshold = selected
    if threshold is None:
        scores = train_sums[:, k-1] / k
        threshold = (pot_threshold(scores, dataset) if threshold_mode == 'pot_train_only'
                     else unlabeled_train_point_threshold(scores, quantile))
    return k, threshold, best_rank[0]


def write_csv(path, fields, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_comparison(output, rows, pa_k_list):
    names = ['unadj_f1', *(f'pa{k}_f1' for k in pa_k_list), 'pa_f1',
             'pa_balanced_accuracy', 'continuous_roc_auc', 'selected_topk']
    metadata = ['threshold_mode', 'k_select_metric', 'dataset', 'split_mode', 'eval_range', 'eval_pos_count', 'source_train_test_identical']
    fields = metadata + [f'{prefix}_{name}' for name in names for prefix in ('M0', 'M4', 'M4_minus_M0')]
    datasets = {}
    for row in rows:
        datasets.setdefault(row['dataset'], {})[row['model']] = row
    comparison = []
    for models in datasets.values():
        reference = next(iter(models.values()))
        result = {field: reference[field] for field in metadata}
        for name in names:
            for model, row in models.items():
                result[f'{model}_{name}'] = row[name]
            if all(model in models for model in MODELS):
                result[f'M4_minus_M0_{name}'] = models['M4'][name] - models['M0'][name]
        comparison.append(result)
    write_csv(output / 'm0_m4_paper_comparison.csv', fields, comparison)


def write_run_log(output, args, device, splits, rows):
    from datetime import datetime, timezone

    with (output / 'log.md').open('w', encoding='utf-8') as log:
        print('# M0 与 M4 审稿复现实验', file=log)
        print(f'\n更新于 {datetime.now(timezone.utc).isoformat(timespec="seconds")}。'
              f'设备为 `{device}`，Python {sys.version.split()[0]}，PyTorch {torch.__version__}，NumPy {np.__version__}。'
              f'已完成 {len(rows)}/{len(args.datasets) * len(args.models)} 组。', file=log)
        print('\n运行参数如下。完整协议和跨平台启动方式见项目根目录 `M0_M4_RETRAIN_LOG.md`。\n\n```json', file=log)
        print(json.dumps(vars(args), ensure_ascii=False, indent=2, default=str), file=log)
        print('```\n\n## 本次实际加载的数据和划分\n', file=log)
        print('范围采用原测试数组的零基、左闭右开索引。训练与测试数组完全相同时，该数据源的结果无法作为独立样本评估。\n', file=log)
        print('| 数据集 | D | 训练长度 | 测试长度 | 异常段数 | 划分模式 | 验证范围 | 验证正例 | '
              '评估范围 | 评估正例 | 源训练测试相同 | 缓存目录 |', file=log)
        print('|---|---:|---:|---:|---:|---|---|---:|---|---:|---|---|', file=log)
        for info in splits:
            values = [str(value).replace('|', r'\|') for value in info.values()]
            print('| ' + ' | '.join(values) + ' |', file=log)
        print('\n## 已完成的训练和选择\n', file=log)
        print('| 数据集 | 模型 | 运行轮数 | 最佳轮次 | 早停 | 最佳验证损失 | k* | k 选择模式 | 阈值规则 | 阈值 |', file=log)
        print('|---|---|---:|---:|---|---:|---:|---|---|---:|', file=log)
        for row in rows:
            print('| {dataset} | {model} | {actual_epochs_run} | {best_epoch} | {early_stopped} | '
                  '{best_val_loss:.8g} | {selected_topk} | {k_selection_mode} | {threshold_strategy} | {threshold:.8g} |'.format(**row), file=log)


def output_directory(args, root):
    if args.output_dir is not None:
        return args.output_dir.resolve()
    preferred = root / DEFAULT_OUTPUT
    alternate = root / 'experiment_results' / DEFAULT_OUTPUT.name
    if args.eval_only or args.reuse_ckpt:
        def count(directory):
            return sum((directory / ds / model / 'best.ckpt').is_file()
                       for ds in args.datasets for model in args.models)
        if count(alternate) > count(preferred):
            return alternate
    return preferred


def run(args, device):
    from src.constants import lr_d
    from src.device import get_dtype_for_device

    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    dtype = get_dtype_for_device(device)
    args.output_dir = output_directory(args, ROOT)
    print(f'Reviewer output and checkpoints: {args.output_dir}', flush=True)
    if args.swat_processed_dir is not None:
        args.swat_processed_dir = args.swat_processed_dir.resolve()
    output = args.output_dir
    if args.eval_only:
        for dataset in args.datasets:
            for name in args.models:
                reuse_checkpoint(args, output / dataset / name / 'best.ckpt')
    output.mkdir(parents=True, exist_ok=True)
    rows, splits = [], []
    for dataset in args.datasets:
        train, test, labels, directory = load_dataset(dataset, args.swat_processed_dir, args.seed)
        channels = train.shape[1]
        train_end = max(1, min(len(train) - 1, int(len(train) * args.train_val_ratio)))
        split, mode, segment_count = split_test(labels, channels)
        same_source = np.array_equal(train, test)
        info = {
            'dataset': dataset, 'n_channels': channels, 'train_len': len(train), 'test_len': len(test),
            'anomaly_segments': segment_count, 'split_mode': mode, 'val_range': f'[0,{split})',
            'val_pos_count': int(labels[:split].sum()), 'eval_range': f'[{split},{len(test)})',
            'eval_pos_count': int(labels[split:].sum()), 'source_train_test_identical': same_source,
            'processed_dir': str(directory),
        }
        splits.append(info)
        write_run_log(output, args, device, splits, rows)
        print(f'[{dataset}] D={channels} train_len={len(train)} test_len={len(test)} '
              f'val={info["val_range"]} eval={info["eval_range"]} ({mode})', flush=True)
        if same_source:
            print(f'[{dataset}] Source cache has identical train and test arrays.', file=sys.stderr, flush=True)

        # Only the optimizer's train prefix sets the fixed feature-gate mask.
        fit_data = train[:train_end]
        mask = np.array([np.unique(column).size > 10 for column in fit_data.T]) & (fit_data.std(axis=0) > 1e-3)
        train_tensor = torch.as_tensor(train, dtype=dtype)
        test_tensor = torch.as_tensor(test, dtype=dtype)
        lr = lr_d[dataset] if args.lr is None else args.lr
        for name in args.models:
            run_dir = output / dataset / name
            run_dir.mkdir(parents=True, exist_ok=True)
            model_mask = mask if name == 'M4' else None
            best_path = run_dir / 'best.ckpt'
            reused = reuse_checkpoint(args, best_path)
            model = build_model(name, channels, args, 'cpu' if reused else device, dtype, model_mask)
            seed = args.seed
            if reused:
                training, model_mask, seed = load_for_evaluation(model, best_path, device, args.epochs)
            else:
                training = train_model(model, train_tensor, train_end, args, device, lr, run_dir, model_mask)

            eval_started = perf_counter()
            train_errors = residuals(model, train_tensor, args, device)
            selection_value = math.nan
            if name == 'M0' or channels == 1:
                k = channels
                selection_mode = 'channel_mean' if name == 'M0' else 'fixed_k1'
                train_scores = train_errors.mean(axis=1, dtype=np.float64)
                if args.threshold_mode == 'pot_train_only':
                    threshold = pot_threshold(train_scores, dataset)
                elif split:
                    val_errors = residuals(model, test_tensor[:split], args, device)
                    threshold, selection_value = select_threshold_on_val(
                        val_errors.mean(axis=1, dtype=np.float64), labels[:split], args.k_select_metric, train_scores)
                else:
                    threshold = unlabeled_train_point_threshold(train_scores, args.univar_quantile)
            else:
                val_errors = residuals(model, test_tensor[:split], args, device) if split else None
                k, threshold, selection_value = select_topk(
                    train_errors, train_end, val_errors, labels[:split], args.k_select_metric, dataset,
                    args.threshold_mode, args.univar_quantile,
                )
                selection_mode = args.k_select_metric if split else 'train_tail_snr'
            eval_errors = residuals(model, test_tensor[split:], args, device)
            if name == 'M0':
                scores = eval_errors.mean(axis=1, dtype=np.float64)
            else:
                scores = cumulative_topk(eval_errors, k)[:, -1] / k
            metrics = evaluate_scores(scores, labels[split:], threshold, args.pa_k_list)
            strategy = args.threshold_mode
            if not split and strategy == 'val_calibrated':
                strategy = f'train_spot_q1e3_fallback_p{args.univar_quantile:g}'
            row = {
                **info, 'model': name, 'window_size': args.window_size, 'seed': seed, 'checkpoint_reused': reused,
                'batch_size': args.batch_size, 'epochs_max': args.epochs, 'min_epochs': args.min_epochs,
                'patience': args.patience, 'rel_delta': args.rel_delta, 'lr': lr, 'weight_decay': args.weight_decay,
                'train_val_ratio': args.train_val_ratio, 'train_fit_range': f'[0,{train_end})',
                'early_stop_val_range': f'[{train_end},{len(train)})', 'device': str(device), **training,
                'continuous_channels': '' if model_mask is None else int(np.sum(model_mask)),
                'selected_topk': k, 'k_selection_mode': selection_mode, 'k_selection_value': selection_value,
                'threshold': threshold, 'threshold_mode': args.threshold_mode, 'k_select_metric': args.k_select_metric,
                'threshold_strategy': strategy, 'univar_quantile': args.univar_quantile,
                'eval_time_sec': perf_counter() - eval_started, **metrics,
            }
            rows.append(row)
            write_csv(output / 'm0_m4_detailed_metrics.csv', rows[0].keys(), rows)
            write_comparison(output, rows, args.pa_k_list)
            write_run_log(output, args, device, splits, rows)
    print(f'Completed {len(rows)} runs. Results: {output}', flush=True)


def self_check(device):
    defaults = parse_args([])
    assert defaults.datasets == list(DATASETS) and defaults.models == list(MODELS)
    assert (defaults.window_size, defaults.epochs, defaults.pa_k_list) == (50, 20, [20, 50])
    labels = np.array([True, True, False, True, True, True, True, False, True, False])
    raw = np.array([False, True, True, False, True, False, False, False, False, False])
    segments = anomaly_segments(labels)
    assert segments == [(0, 2), (3, 7), (8, 9)]
    np.testing.assert_array_equal(pa_at_percent(raw, segments, 50), [1, 1, 1, 0, 1, 0, 0, 0, 0, 0])
    np.testing.assert_array_equal(pa_at_percent(raw, segments, 20), [1, 1, 1, 1, 1, 1, 1, 0, 0, 0])
    np.testing.assert_array_equal(pa_at_percent(raw, segments, 0), pa_at_percent(raw, segments, 20))
    np.testing.assert_array_equal(pa_at_percent(raw, segments, 100), raw)
    np.testing.assert_array_equal(standard_pa(raw.astype(float), labels, 0.5), pa_at_percent(raw, segments, 0))
    assert split_test(labels, 2) == (2, 'segment_aware_chronological', 3)
    assert split_test(labels, 1) == (0, 'univariate_full_test', 3)
    assert split_test(labels[:3], 2) == (0, 'train_tail_snr_full_test', 1)
    score = np.array([0.3, 0.4, 0.1, 0.2])
    metrics = evaluate_scores(score, np.array([True, True, False, False]), 0.5, [20, 50])
    assert metrics['continuous_roc_auc'] == 1 and metrics['pa_balanced_accuracy'] == 0.5
    assert math.isnan(evaluate_scores(score, np.ones(4, dtype=bool), 0.5, [20])['continuous_roc_auc'])

    early = EarlyStopping(5, 3, 0.005)
    losses = [1.0, 1.0, 0.9, 0.898, 0.8, 0.799, 0.799, 0.798]
    updates = [early.update(loss, epoch) for epoch, loss in enumerate(losses, 1)]
    assert not any(stop for _, stop in updates[:-1]) and updates[-1] == (False, True)
    assert early.best_epoch == 5 and early.best_loss == 0.8
    batches = list(window_batches(torch.arange(1, 7).unsqueeze(1), 0, 6, 3, 2))
    np.testing.assert_array_equal(torch.cat(batches).squeeze(2), [[1, 1, 1], [1, 1, 2], [1, 2, 3], [2, 3, 4], [3, 4, 5], [4, 5, 6]])

    train = np.repeat(np.linspace(0.01, 0.2, 1000)[:, None], 2, axis=1)
    val = np.array([[0.01, 0.01], [0.3, 0.01], [0.3, 0.01], [0.01, 0.01]])
    k, threshold, f1 = select_topk(train, 800, val, np.array([False, True, True, False]), 'unadj_f1', 'MBA')
    assert k == 1 and f1 == 1 and threshold == pot_threshold(train[:, 0], 'MBA')
    assert select_topk(train, 800, None, None, 'pa_f1', 'MBA')[0] == 1
    assert defaults.threshold_mode == 'val_calibrated' and defaults.k_select_metric == 'unadj_f1'
    assert not defaults.eval_only and not defaults.reuse_ckpt
    for metric, prefix in [('unadj_f1', 'unadj'), ('pa_f1', 'pa'), ('pa50_f1', 'pa50')]:
        scores = np.linspace(0, 1, len(labels))
        tau, objective = select_threshold_on_val(scores, labels, metric, train[:, 0])
        grid = np.unique(np.r_[np.quantile(scores, np.linspace(.5, .999, 200)),
                               np.quantile(train[:, 0], np.linspace(.90, .999, 51))])
        reference = []
        for candidate in grid:
            pred = scores > candidate
            if metric == 'pa_f1':
                pred = standard_pa(scores, labels, candidate)
            elif metric == 'pa50_f1':
                pred = pa_at_percent(pred, segments, 50)
            reference.append(point_metrics(labels, pred, prefix)[0][metric])
        assert tau in grid and objective == max(reference) == reference[np.searchsorted(grid, tau)]
    val_y = np.array([False, True, True, False])
    k, tau, objective = select_topk(train, 800, val, val_y, 'unadj_f1', 'MBA', 'val_calibrated')
    chosen_scores = cumulative_topk(val, k)[:, -1] / k
    assert (tau, objective) == select_threshold_on_val(chosen_scores, val_y, 'unadj_f1', train[:, 0])
    assert objective == 1
    assert unlabeled_train_point_threshold(np.ones(12)) == 1
    assert 0 < unlabeled_train_point_threshold(train[:, 0]) <= np.percentile(train[:, 0], 99.5)
    from tempfile import TemporaryDirectory
    with TemporaryDirectory() as tmp:
        best = Path(tmp) / 'best.ckpt'
        strict = parse_args(['--reuse-ckpt', '--eval-only'])
        reuse = parse_args(['--reuse-ckpt'])
        assert not reuse_checkpoint(reuse, best)
        try:
            reuse_checkpoint(strict, best)
        except FileNotFoundError as exc:
            assert str(best) in str(exc)
        else:
            raise AssertionError('Missing checkpoint accepted by --eval-only')
        model = build_model('M4', 2, defaults, 'cpu', torch.float32, [True, True])
        weights = model.state_dict()
        torch.save(dict(model_state_dict=weights, continuous_mask=[True, False], seed=3,
                        best_epoch=1, best_val_loss=.15), best)
        root = Path(tmp)
        alternate = root / 'experiment_results' / DEFAULT_OUTPUT.name
        local_ckpt = alternate / 'MBA' / 'M0' / 'best.ckpt'
        local_ckpt.parent.mkdir(parents=True)
        local_ckpt.touch()
        assert output_directory(strict, root) == alternate
        assert output_directory(defaults, root) == root / DEFAULT_OUTPUT
        original = best.read_bytes()
        assert reuse_checkpoint(strict, best) and reuse_checkpoint(reuse, best)
        assert not reuse_checkpoint(defaults, best)
        param = next(model.parameters())
        saved_param = param.detach().clone()
        with torch.no_grad():
            param.add_(1)
        metadata, _, seed = load_for_evaluation(model, best, device, 20)
        assert seed == 3 and metadata['best_epoch'] == 1 and metadata['best_val_loss'] == .15
        assert torch.equal(saved_param, next(model.parameters()).detach().cpu())
        assert model.feature_gate.continuous_mask.tolist() == [True, False] and not model.training
        assert metadata['actual_epochs_run'] == 0 and not metadata['early_stopped']
        write_csv(best.with_name('loss_curve.csv'), ['epoch', 'stop_triggered'],
                  [dict(epoch=1, stop_triggered=False), dict(epoch=2, stop_triggered=True)])
        metadata, _, _ = load_for_evaluation(model, best, device, 20)
        assert metadata['actual_epochs_run'] == 2 and metadata['early_stopped']
        assert original == best.read_bytes()
    assert torch.ones(1, device=device).item() == 1
    print(f'Self-check passed on {device}: CLI, window alignment, splits, early stopping, checkpoint reuse, POT, calibration, Top-K and metrics.')


def main():
    args = parse_args()
    from src.device import get_best_device

    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    try:
        device = get_best_device(args.device)
        if args.self_check:
            self_check(device)
        else:
            run(args, device)
    except (OSError, RuntimeError, ValueError, FloatingPointError, subprocess.CalledProcessError) as exc:
        print(f'Error: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
