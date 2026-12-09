"""Đánh giá ABSA 5x4 từ file prediction — nguồn số duy nhất cho README/metadata.

Ví dụ
-----
    python scripts/evaluate.py \
        --gold data/processed/test_clean.csv \
        --pred baseline=data/processed/test_pred_baseline.csv \
        --pred v44=data/processed/test_pred_phobert.csv \
        --out reports/metrics_test_v44.json

    # Ghi thẳng block metric vào models/model_metadata.json (chỉ khi có đúng 1 model)
    python scripts/evaluate.py --gold ... --pred v44=... \
        --write-metadata phobert_absa_v4

Quy ước: model đầu tiên là **reference** cho paired bootstrap (mặc định baseline).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.labels import (  # noqa: E402
    ABSA_COLS,
    DEPRECATED_METRICS,
    METRIC_SCHEMA_VERSION,
    PRIMARY_METRIC,
    compute_absa_metrics,
)

PRED_COLS = [f'pred_absa_{j}' for j in range(5)]

REPORT_ROWS = [
    ('mean_4cls_macro_f1', 'Mean 4-class Macro F1 (PRIMARY)'),
    ('aspect_polarity_macro_f1', 'Macro F1 15 nhãn aspect–polarity'),
    ('aspect_polarity_micro_f1', 'Micro F1 15 nhãn aspect–polarity'),
    ('mean_aspect_polarity_micro_f1', 'Polarity micro trung bình khía cạnh (legacy absa_macro_f1)'),
    ('mean_aspect_negative_f1', 'F1 Negative (trung bình khía cạnh)'),
    ('mean_aspect_neutral_f1', 'F1 Neutral (trung bình khía cạnh)'),
    ('mean_aspect_positive_f1', 'F1 Positive (trung bình khía cạnh)'),
    ('review_exact_match', 'Exact-match cấp review'),
    ('per_cell_accuracy', 'Per-cell accuracy'),
    ('polarity_gold_detected_macro_f1', 'Polarity macro, gold-detected'),
    ('polarity_gold_detected_mean_aspect_f1', 'Polarity macro gold-detected (trung bình khía cạnh)'),
    ('polarity_pred_detected_macro_f1', 'Polarity macro, pred-detected'),
    ('detection_coverage', 'Detection coverage'),
]

BOOTSTRAP_ROWS = [
    'mean_4cls_macro_f1',
    'aspect_polarity_macro_f1',
    'mean_aspect_negative_f1',
    'review_exact_match',
]


def _round(value, ndigits: int = 4):
    if isinstance(value, list):
        return [round(float(v), ndigits) for v in value]
    if isinstance(value, (float, np.floating)):
        return round(float(value), ndigits)
    return value


def _f1(tp, fp, fn):
    tp = np.asarray(tp, dtype=float)
    den = 2.0 * tp + np.asarray(fp, dtype=float) + np.asarray(fn, dtype=float)
    return np.divide(2.0 * tp, den, out=np.zeros_like(den), where=den > 0)


def metrics_from_weights(yt: np.ndarray, yp: np.ndarray, w: np.ndarray) -> dict:
    """Tính metric từ trọng số từng dòng (bootstrap = bincount của index resample).

    ``w = ones`` phải cho cùng kết quả với ``compute_absa_metrics``.
    """
    yt = np.asarray(yt, dtype=int)
    yp = np.asarray(yp, dtype=int)
    w = np.asarray(w, dtype=float)
    n, k = yt.shape
    wsum = float(w.sum())

    per4, per_pol_micro, per_pol_macro = [], [], []
    per_neg, per_neu, per_pos = [], [], []
    per_gold, per_pred = [], []
    pooled_gold = np.zeros((3, 4))
    pooled_pred = np.zeros((4, 3))
    tp_all = fp_all = fn_all = 0.0

    for j in range(k):
        cm = np.bincount(yt[:, j] * 4 + yp[:, j], weights=w, minlength=16).reshape(4, 4)
        tp = np.diag(cm)
        fp = cm.sum(axis=0) - tp
        fn = cm.sum(axis=1) - tp
        f1 = _f1(tp, fp, fn)

        per4.append(float(f1.mean()))
        per_neg.append(float(f1[1]))
        per_neu.append(float(f1[2]))
        per_pos.append(float(f1[3]))
        per_pol_macro.append(float(f1[1:].mean()))

        tp_p = float(tp[1:].sum())
        fp_p = float(fp[1:].sum())
        fn_p = float(fn[1:].sum())
        per_pol_micro.append(float(_f1(tp_p, fp_p, fn_p)))
        tp_all += tp_p
        fp_all += fp_p
        fn_all += fn_p

        # gold-detected: chỉ ô yt>0, dự đoán None (cột 0) bị tính là FN.
        sub = cm[1:, :]
        tp_g = np.array([sub[c - 1, c] for c in (1, 2, 3)])
        fp_g = np.array([sub[:, c].sum() - tp_g[i] for i, c in enumerate((1, 2, 3))])
        fn_g = np.array([sub[c - 1, :].sum() - tp_g[i] for i, c in enumerate((1, 2, 3))])
        per_gold.append(float(_f1(tp_g, fp_g, fn_g).mean()))
        pooled_gold += sub

        # pred-detected: chỉ ô yp>0, dự đoán thừa bị tính là FP.
        sub = cm[:, 1:]
        tp_d = np.array([sub[c, c - 1] for c in (1, 2, 3)])
        fp_d = sub.sum(axis=0) - tp_d
        fn_d = np.array([sub[c, :].sum() - tp_d[i] for i, c in enumerate((1, 2, 3))])
        per_pred.append(float(_f1(tp_d, fp_d, fn_d).mean()))
        pooled_pred += sub

    tp_g = np.array([pooled_gold[c - 1, c] for c in (1, 2, 3)])
    pol_gold_pooled = float(
        _f1(
            tp_g,
            np.array([pooled_gold[:, c].sum() - tp_g[i] for i, c in enumerate((1, 2, 3))]),
            np.array([pooled_gold[c - 1, :].sum() - tp_g[i] for i, c in enumerate((1, 2, 3))]),
        ).mean()
    )
    tp_d = np.array([pooled_pred[c, c - 1] for c in (1, 2, 3)])
    pol_pred_pooled = float(
        _f1(tp_d, pooled_pred.sum(0) - tp_d, np.array([pooled_pred[c, :].sum() - tp_d[i] for i, c in enumerate((1, 2, 3))])).mean()
    )

    cell_correct = (yt == yp)
    exact = (w * cell_correct.all(axis=1)).sum() / wsum
    return {
        'mean_4cls_macro_f1': float(np.mean(per4)),
        'aspect_polarity_micro_f1': float(_f1(tp_all, fp_all, fn_all)),
        'mean_aspect_polarity_micro_f1': float(np.mean(per_pol_micro)),
        'aspect_polarity_macro_f1': float(np.mean(per_pol_macro)),
        'mean_aspect_negative_f1': float(np.mean(per_neg)),
        'mean_aspect_neutral_f1': float(np.mean(per_neu)),
        'mean_aspect_positive_f1': float(np.mean(per_pos)),
        'review_exact_match': float(exact),
        'per_cell_accuracy': float((w[:, None] * cell_correct).sum() / (wsum * k)),
        'polarity_gold_detected_macro_f1': pol_gold_pooled,
        'polarity_gold_detected_mean_aspect_f1': float(np.mean(per_gold)),
        'polarity_pred_detected_macro_f1': pol_pred_pooled,
        'detection_coverage': float((w[:, None] * (yp > 0)).sum() / (wsum * k)),
    }


def _load_gold(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, keep_default_na=False)
    missing = [c for c in ABSA_COLS if c not in df.columns]
    if missing:
        raise ValueError(f'{path}: thiếu cột nhãn {missing}')
    labels = df[ABSA_COLS].astype(int).to_numpy()
    if labels.min() < 0 or labels.max() > 3:
        raise ValueError(f'{path}: nhãn ngoài miền 0..3')
    return df


def _load_pred(path: Path, gold: pd.DataFrame) -> np.ndarray:
    df = pd.read_csv(path, keep_default_na=False)
    missing = [c for c in PRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f'{path}: thiếu cột dự đoán {missing}')
    if 'index' in gold.columns and 'index' in df.columns:
        df = df.set_index('index').reindex(gold['index'].to_numpy())
        if df[PRED_COLS].isna().any().any():
            raise ValueError(f'{path}: index không khớp với gold')
    elif len(df) != len(gold):
        raise ValueError(f'{path}: số dòng {len(df)} != gold {len(gold)}')
    preds = df[PRED_COLS].astype(int).to_numpy()
    if preds.min() < 0 or preds.max() > 3:
        raise ValueError(f'{path}: dự đoán ngoài miền 0..3')
    return preds


def _parse_pred_specs(specs: list[str]) -> list[tuple[str, Path]]:
    out = []
    for spec in specs:
        if '=' not in spec:
            raise ValueError(f'--pred phải có dạng name=path, nhận {spec!r}')
        name, path = spec.split('=', 1)
        if not name.strip():
            raise ValueError(f'--pred thiếu tên: {spec!r}')
        out.append((name.strip(), Path(path)))
    names = [n for n, _ in out]
    if len(set(names)) != len(names):
        raise ValueError(f'trùng tên model: {names}')
    return out


def bootstrap(
    yt: np.ndarray,
    preds: dict[str, np.ndarray],
    n_boot: int,
    seed: int,
    metrics: dict[str, dict] | None = None,
) -> dict:
    """Paired bootstrap: cùng một index resample cho mọi model."""
    if n_boot <= 0:
        return {}
    rng = np.random.default_rng(seed)
    names = list(preds)
    n = len(yt)
    values = {name: {k: np.empty(n_boot) for k in metrics_from_weights(yt[:1], preds[name][:1], np.ones(1))} for name in names}

    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        w = np.bincount(idx, minlength=n).astype(float)
        for name in names:
            m = metrics_from_weights(yt, preds[name], w)
            for k in values[name]:
                values[name][k][b] = m[k]

    point = metrics or {name: compute_absa_metrics(yt, preds[name]) for name in names}
    ref = names[0]
    out = {'n_boot': n_boot, 'seed': seed, 'reference': ref, 'models': {}, 'diff_vs_reference': {}}
    for name in names:
        out['models'][name] = {
            k: {
                'mean': round(float(v.mean()), 4),
                'ci95': [round(float(np.quantile(v, 0.025)), 4), round(float(np.quantile(v, 0.975)), 4)],
            }
            for k, v in values[name].items()
        }
    for name in names[1:]:
        out['diff_vs_reference'][name] = {
            k: {
                'diff': round(float(values[name][k].mean() - values[ref][k].mean()), 4),
                'ci95': [
                    round(float(np.quantile(values[name][k] - values[ref][k], 0.025)), 4),
                    round(float(np.quantile(values[name][k] - values[ref][k], 0.975)), 4),
                ],
                'better': bool(point[name][k] > point[ref][k]),
            }
            for k in values[name]
        }
    return out


def evaluate(
    gold: pd.DataFrame,
    specs: list[tuple[str, Path]],
    n_boot: int = 1000,
    seed: int = 42,
) -> dict:
    yt = gold[ABSA_COLS].astype(int).to_numpy()
    preds = {name: _load_pred(path, gold) for name, path in specs}
    point = {name: compute_absa_metrics(yt, yp) for name, yp in preds.items()}
    return {
        'schema_version': METRIC_SCHEMA_VERSION,
        'primary': PRIMARY_METRIC,
        'deprecated': DEPRECATED_METRICS,
        'n': int(len(yt)),
        'models': {name: {k: _round(v) for k, v in m.items()} for name, m in point.items()},
        'per_aspect_4cls_f1': {name: _round(m['per_aspect_4cls_f1']) for name, m in point.items()},
        'bootstrap': bootstrap(yt, preds, n_boot=n_boot, seed=seed, metrics=point),
    }


def _fmt(value) -> str:
    return f'{value:.4f}' if isinstance(value, (int, float)) else str(value)


def render_markdown(result: dict, per_aspect: bool = False) -> str:
    names = list(result['models'])
    lines = [f"**Gold:** `N={result['n']}` · metric schema v2 · primary `{result['primary']}`", '']
    header = '| Metric | ' + ' | '.join(f'`{n}`' for n in names) + ' |'
    lines += [header, '|' + '---|' * (len(names) + 1)]
    boot = result.get('bootstrap') or {}
    for key, label in REPORT_ROWS:
        cells = []
        for name in names:
            cells.append(_fmt(result['models'][name][key]))
        lines.append(f'| {label} | ' + ' | '.join(cells) + ' |')

    if per_aspect:
        lines += ['', '**4-class macro F1 theo khía cạnh**', '']
        header = '| Aspect | ' + ' | '.join(f'`{n}`' for n in names) + ' |'
        lines += [header, '|' + '---|' * (len(names) + 1)]
        for j, aspect in enumerate(['PERF_FEAT', 'SCREEN_CAM', 'BATTERY', 'PRICE_SER', 'DESIGN_GEN']):
            cells = [_fmt(result['per_aspect_4cls_f1'][name][j]) for name in names]
            lines.append(f'| {aspect} | ' + ' | '.join(cells) + ' |')

    if boot and boot.get('models'):
        ref = boot['reference']
        lines += ['', f'**Paired bootstrap {boot["n_boot"]} lần (seed {boot["seed"]}), so với reference `{ref}`**', '']
        header = '| Metric | Model | Mean | 95% CI | Δ vs ref | Δ 95% CI |'
        lines += [header, '|---|---|---|---|---|---|']
        for key in BOOTSTRAP_ROWS:
            label = dict(REPORT_ROWS)[key]
            for name in names:
                b = boot['models'][name][key]
                if name == ref:
                    diff, ci = '—', '—'
                else:
                    d = boot['diff_vs_reference'][name][key]
                    diff, ci = f'{d["diff"]:+.4f}', f'[`{d["ci95"][0]:+.4f}`, `{d["ci95"][1]:+.4f}`]'
                lines.append(f'| {label} | `{name}` | {b["mean"]:.4f} | [`{b["ci95"][0]:.4f}`, `{b["ci95"][1]:.4f}`] | {diff} | {ci} |')
    return '\n'.join(lines)


def write_metadata_block(block: str, result: dict) -> None:
    path = ROOT / 'models' / 'model_metadata.json'
    meta = json.loads(path.read_text(encoding='utf-8'))
    if block not in meta:
        raise KeyError(f'metadata không có block {block!r}')
    name = next(iter(result['models']))
    for k, v in result['models'][name].items():
        meta[block][k] = v
    meta['metric_schema_version'] = METRIC_SCHEMA_VERSION
    meta.setdefault('metric_schema', {
        'version': METRIC_SCHEMA_VERSION,
        'primary': PRIMARY_METRIC,
        'deprecated': DEPRECATED_METRICS,
    })
    path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description='Đánh giá ABSA 5x4 từ file prediction.')
    ap.add_argument('--gold', required=True, type=Path)
    ap.add_argument('--pred', required=True, action='append', metavar='name=path')
    ap.add_argument('--out', type=Path)
    ap.add_argument('--write-metadata', metavar='BLOCK')
    ap.add_argument('--bootstrap', type=int, default=1000, dest='n_boot')
    ap.add_argument('--no-bootstrap', action='store_true')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--per-aspect', action='store_true')
    ap.add_argument('--quiet', action='store_true')
    args = ap.parse_args(argv)

    specs = _parse_pred_specs(args.pred)
    if args.write_metadata and len(specs) != 1:
        ap.error('--write-metadata chỉ dùng với đúng 1 --pred')
    gold = _load_gold(args.gold)
    result = evaluate(gold, specs, n_boot=0 if args.no_bootstrap else args.n_boot, seed=args.seed)

    if not args.quiet:
        print(render_markdown(result, per_aspect=args.per_aspect))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
        if not args.quiet:
            print(f'\nĐã ghi {args.out}')
    if args.write_metadata:
        write_metadata_block(args.write_metadata, result)
        if not args.quiet:
            print(f'Đã cập nhật models/model_metadata.json [{args.write_metadata}]')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
