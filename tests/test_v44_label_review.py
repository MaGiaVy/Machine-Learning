import numpy as np
import openpyxl
import pandas as pd
import pytest

from src.labels import ABSA_STATE_VI, ASPECT_GROUPS
from src.label_review import (
    apply_label_review,
    average_oof_probs,
    export_review_xlsx,
    rank_label_issues,
)


@pytest.fixture
def tiny_train() -> pd.DataFrame:
    rows = []
    for i in range(6):
        rows.append({
            'index': 100 + i,
            'sentence_clean': f'Review số {i} pin tốt máy mượt',
            'n_star': 5 if i % 2 == 0 else 2,
            'absa_0': 3 if i == 0 else 0,
            'absa_1': 0,
            'absa_2': 3,
            'absa_3': 0,
            'absa_4': 0,
            'asp_0': 1 if i == 0 else 0,
            'asp_1': 0,
            'asp_2': 1,
            'asp_3': 0,
            'asp_4': 0,
        })
    return pd.DataFrame(rows)


def test_average_oof_probs_combines_probs_and_logits():
    rng = np.random.default_rng(42)
    n = 60
    y = rng.integers(0, 4, size=(n, 5))
    raw_p = rng.dirichlet([1.0, 1.0, 1.0, 1.0], size=(n, 5))
    logits = np.log(np.clip(raw_p, 1e-4, 1.0))
    oof = {
        'oof_lr': raw_p,
        'oof_svc_log': logits,
        'oof_h2': raw_p,
        'oof_lgb': raw_p,
        'oof_sem': raw_p,
        'oof_lex_log': logits,
    }
    avg = average_oof_probs(oof, y)
    assert avg.shape == (n, 5, 4)
    assert np.allclose(avg.sum(axis=-1), 1.0, atol=1e-6)
    assert (avg >= 0.0).all() and (avg <= 1.0).all()


def test_rank_flags_obvious_noise():
    y = np.zeros((200, 5), dtype=int)
    for c in range(4):
        y[c * 40 : (c + 1) * 40, :] = c
    p = np.full((200, 5, 4), 0.02)
    for i in range(200):
        for j in range(5):
            p[i, j, y[i, j]] = 0.94
    # Inject an obvious label error on row 0, aspect 2 (BATTERY)
    y[0, 2] = 3
    p[0, 2, :] = [0.94, 0.02, 0.02, 0.02]

    ranked = rank_label_issues(y, p)
    assert len(ranked) >= 1
    assert int(ranked.iloc[0]['row']) == 0
    assert 2 in ranked.iloc[0]['flagged_aspects']
    assert ranked.iloc[0]['suggested'][2] == 0


def _make_ranked_and_probs(n: int = 6):
    probs = np.full((n, 5, 4), 0.05)
    probs[:, :, 0] = 0.85
    probs[:, 2, 1] = 0.82
    probs[:, 2, 0] = 0.08
    ranked = pd.DataFrame([
        {'row': 0, 'score': 0.04, 'flagged_aspects': [2], 'suggested': [0, 0, 1, 0, 0]},
        {'row': 1, 'score': 0.05, 'flagged_aspects': [2], 'suggested': [0, 0, 1, 0, 0]},
        {'row': 2, 'score': 0.06, 'flagged_aspects': [2], 'suggested': [0, 0, 1, 0, 0]},
    ])
    return ranked, probs


def test_export_has_dropdowns(tmp_path, tiny_train):
    ranked, probs = _make_ranked_and_probs()
    out_path = tmp_path / 'review.xlsx'
    n_written = export_review_xlsx(tiny_train, ranked, probs, str(out_path), top_n=3)
    assert n_written == 3

    wb = openpyxl.load_workbook(out_path)
    assert 'Review' in wb.sheetnames and 'HuongDan' in wb.sheetnames
    ws = wb['Review']
    assert ws.freeze_panes == 'A2'
    formulas = [str(dv.formula1) for dv in ws.data_validations.dataValidation]
    assert any('giu,sua,bo' in f for f in formulas)
    assert any('Tiêu cực' in f for f in formulas)


def test_export_then_apply_roundtrip(tmp_path, tiny_train):
    ranked, probs = _make_ranked_and_probs()
    out_path = tmp_path / 'review.xlsx'
    export_review_xlsx(tiny_train, ranked, probs, str(out_path), top_n=3)

    wb = openpyxl.load_workbook(out_path)
    ws = wb['Review']
    headers = {cell.value: idx for idx, cell in enumerate(ws[1], start=1)}
    ws.cell(row=2, column=headers['quyet_dinh'], value='giu')
    ws.cell(row=3, column=headers['quyet_dinh'], value='Sua ')
    ws.cell(row=3, column=headers['nhan_moi_BATTERY'], value=' tiêu cực ')
    ws.cell(row=4, column=headers['quyet_dinh'], value='bo')
    idx_sua = ws.cell(row=3, column=headers['index']).value
    wb.save(out_path)

    df2, summary = apply_label_review(tiny_train, str(out_path))
    assert summary == {
        'n_reviewed': 3,
        'n_giu': 1,
        'n_sua': 1,
        'n_bo': 1,
        'n_label_changes': 1,
        'changes_per_aspect': {
            'PERF_FEAT': 0,
            'SCREEN_CAM': 0,
            'BATTERY': 1,
            'PRICE_SER': 0,
            'DESIGN_GEN': 0,
        },
    }
    assert len(df2) == len(tiny_train) - 1
    assert df2.loc[df2['index'] == idx_sua, 'absa_2'].item() == 1
    assert df2.loc[df2['index'] == idx_sua, 'asp_2'].item() == 1


def test_apply_accepts_english_labels(tmp_path, tiny_train):
    ranked, probs = _make_ranked_and_probs()
    out_path = tmp_path / 'review_en.xlsx'
    export_review_xlsx(tiny_train, ranked, probs, str(out_path), top_n=1)
    wb = openpyxl.load_workbook(out_path)
    ws = wb['Review']
    headers = {cell.value: idx for idx, cell in enumerate(ws[1], start=1)}
    ws.cell(row=2, column=headers['quyet_dinh'], value='sua')
    ws.cell(row=2, column=headers['nhan_moi_BATTERY'], value='None')
    idx_sua = ws.cell(row=2, column=headers['index']).value
    wb.save(out_path)

    df2, summary = apply_label_review(tiny_train, str(out_path))
    assert df2.loc[df2['index'] == idx_sua, 'absa_2'].item() == 0
    assert df2.loc[df2['index'] == idx_sua, 'asp_2'].item() == 0
    assert summary['n_label_changes'] == 1


def test_apply_blank_decision_raises(tmp_path, tiny_train):
    ranked, probs = _make_ranked_and_probs()
    out_path = tmp_path / 'blank.xlsx'
    export_review_xlsx(tiny_train, ranked, probs, str(out_path), top_n=2)
    with pytest.raises(ValueError, match='dòng 2'):
        apply_label_review(tiny_train, str(out_path))


def test_apply_sua_without_label_raises(tmp_path, tiny_train):
    ranked, probs = _make_ranked_and_probs()
    out_path = tmp_path / 'sua_empty.xlsx'
    export_review_xlsx(tiny_train, ranked, probs, str(out_path), top_n=1)
    wb = openpyxl.load_workbook(out_path)
    ws = wb['Review']
    headers = {cell.value: idx for idx, cell in enumerate(ws[1], start=1)}
    ws.cell(row=2, column=headers['quyet_dinh'], value='sua')
    wb.save(out_path)
    with pytest.raises(ValueError, match='dòng 2'):
        apply_label_review(tiny_train, str(out_path))


def test_apply_unknown_index_raises(tmp_path, tiny_train):
    ranked, probs = _make_ranked_and_probs()
    out_path = tmp_path / 'bad_idx.xlsx'
    export_review_xlsx(tiny_train, ranked, probs, str(out_path), top_n=1)
    wb = openpyxl.load_workbook(out_path)
    ws = wb['Review']
    headers = {cell.value: idx for idx, cell in enumerate(ws[1], start=1)}
    ws.cell(row=2, column=headers['index'], value=999999)
    ws.cell(row=2, column=headers['quyet_dinh'], value='giu')
    wb.save(out_path)
    with pytest.raises(ValueError, match='dòng 2'):
        apply_label_review(tiny_train, str(out_path))
