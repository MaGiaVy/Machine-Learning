"""Test cho scripts/evaluate.py — harness phải khớp định nghĩa metric của src.labels."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import scripts.evaluate as ev  # noqa: E402
from src.labels import ABSA_COLS, compute_absa_metrics  # noqa: E402

GOLD5 = np.array([
    [3, 0, 1, 2, 0],
    [2, 3, 0, 1, 3],
    [0, 1, 3, 0, 2],
    [3, 0, 1, 2, 3],
    [1, 2, 0, 3, 1],
])
PRED5 = np.array([
    [3, 0, 1, 2, 0],
    [1, 3, 0, 1, 3],
    [0, 1, 3, 0, 2],
    [3, 0, 0, 2, 3],
    [1, 2, 0, 1, 1],
])


def _write_csvs(tmp_path: Path):
    gold = pd.DataFrame(GOLD5, columns=ABSA_COLS)
    gold.insert(0, 'index', [10, 11, 12, 13, 14])
    pred = pd.DataFrame(PRED5, columns=[f'pred_{c}' for c in ABSA_COLS])
    pred.insert(0, 'index', [10, 11, 12, 13, 14])
    gold_path = tmp_path / 'gold.csv'
    pred_path = tmp_path / 'pred.csv'
    gold.to_csv(gold_path, index=False)
    pred.to_csv(pred_path, index=False)
    return gold_path, pred_path


def test_metrics_from_weights_matches_point_metrics():
    a = compute_absa_metrics(GOLD5, PRED5)
    b = ev.metrics_from_weights(GOLD5, PRED5, np.ones(len(GOLD5)))
    for key, value in b.items():
        assert value == pytest.approx(float(a[key])), key


def test_weights_are_scale_invariant():
    base = ev.metrics_from_weights(GOLD5, PRED5, np.ones(len(GOLD5)))
    scaled = ev.metrics_from_weights(GOLD5, PRED5, np.full(len(GOLD5), 3.0))
    for key, value in base.items():
        assert scaled[key] == pytest.approx(value, abs=1e-12), key


def test_load_pred_reorders_by_index(tmp_path: Path):
    gold = pd.DataFrame(GOLD5, columns=ABSA_COLS)
    gold.insert(0, 'index', [10, 11, 12, 13, 14])
    pred = pd.DataFrame(PRED5, columns=[f'pred_{c}' for c in ABSA_COLS])
    pred.insert(0, 'index', [10, 11, 12, 13, 14])
    pred = pred.iloc[::-1].reset_index(drop=True)  # đảo cả index lẫn dữ liệu
    path = tmp_path / 'pred.csv'
    pred.to_csv(path, index=False)

    aligned = ev._load_pred(path, gold)
    assert np.array_equal(aligned, PRED5)


def test_load_pred_rejects_missing_index_and_wrong_length(tmp_path: Path):
    gold = pd.DataFrame(GOLD5, columns=ABSA_COLS)
    gold.insert(0, 'index', [10, 11, 12, 13, 14])
    pred = pd.DataFrame(PRED5[:4], columns=[f'pred_{c}' for c in ABSA_COLS])
    pred.insert(0, 'index', [10, 11, 12, 13])
    path = tmp_path / 'bad.csv'
    pred.to_csv(path, index=False)
    with pytest.raises(ValueError):
        ev._load_pred(path, gold)


def test_parse_pred_specs_rejects_bad_and_duplicate_names():
    with pytest.raises(ValueError):
        ev._parse_pred_specs(['no_equals_sign'])
    with pytest.raises(ValueError):
        ev._parse_pred_specs(['a=x.csv', 'a=y.csv'])


def test_evaluate_and_render_markdown(tmp_path: Path):
    gold_path, pred_path = _write_csvs(tmp_path)
    gold = ev._load_gold(gold_path)
    result = ev.evaluate(gold, [('m', pred_path)], n_boot=50, seed=7)

    expected = compute_absa_metrics(gold[ABSA_COLS].to_numpy(), PRED5)
    assert result['n'] == 5
    assert result['models']['m']['mean_4cls_macro_f1'] == pytest.approx(
        round(float(expected['mean_4cls_macro_f1']), 4)
    )
    assert result['bootstrap']['n_boot'] == 50
    assert 'ci95' in result['bootstrap']['models']['m']['mean_4cls_macro_f1']

    md = ev.render_markdown(result, per_aspect=True)
    assert 'Mean 4-class Macro F1 (PRIMARY)' in md
    assert '`m`' in md
    assert 'BATTERY' in md


def test_main_writes_json_without_bootstrap(tmp_path: Path):
    gold_path, pred_path = _write_csvs(tmp_path)
    out = tmp_path / 'metrics.json'
    code = ev.main([
        '--gold', str(gold_path),
        '--pred', f'm={pred_path}',
        '--out', str(out),
        '--no-bootstrap',
        '--quiet',
    ])
    assert code == 0
    data = json.loads(out.read_text(encoding='utf-8'))
    assert data['bootstrap'] == {}
    assert data['primary'] == 'mean_4cls_macro_f1'


def test_write_metadata_block_updates_only_metrics(tmp_path: Path, monkeypatch):
    models = tmp_path / 'models'
    models.mkdir()
    meta = {
        'version': 'test',
        'metric_schema_version': 1,
        'phobert_absa_v4': {'absa_macro_f1': 0.1, 'calibration': 'giu-nguyen'},
    }
    (models / 'model_metadata.json').write_text(json.dumps(meta), encoding='utf-8')
    monkeypatch.setattr(ev, 'ROOT', tmp_path)

    result = {'models': {'m': {'mean_4cls_macro_f1': 0.7316, 'absa_macro_f1': 0.7942}}}
    ev.write_metadata_block('phobert_absa_v4', result)

    updated = json.loads((models / 'model_metadata.json').read_text(encoding='utf-8'))
    assert updated['metric_schema_version'] == 2
    assert updated['phobert_absa_v4']['mean_4cls_macro_f1'] == 0.7316
    assert updated['phobert_absa_v4']['absa_macro_f1'] == 0.7942
    assert updated['phobert_absa_v4']['calibration'] == 'giu-nguyen'
