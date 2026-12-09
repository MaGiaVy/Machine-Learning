"""Test cho scripts/error_taxonomy.py — phân loại lỗi phải ổn định và có cờ nhãn thiếu."""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import scripts.error_taxonomy as et  # noqa: E402
from src.labels import ABSA_COLS  # noqa: E402


def _toy_df() -> pd.DataFrame:
    gold = [
        [0, 0, 0, 0, 0],
        [0, 2, 0, 0, 0],
        [0, 0, 1, 0, 0],
    ]
    pred = [
        [3, 0, 0, 0, 0],   # None -> Positive, câu có "game" (PERF_FEAT)
        [0, 1, 0, 0, 0],   # Neutral -> Negative
        [0, 0, 0, 0, 0],   # Negative -> None
    ]
    df = pd.DataFrame(gold, columns=ABSA_COLS)
    for j in range(5):
        df[f'pred_absa_{j}'] = [row[j] for row in pred]
    df['index'] = [0, 1, 2]
    df['sentence_clean'] = ['máy chơi game rất mượt', 'màn hình tạm ổn', 'pin tụt nhanh']
    df['sentence_seg'] = ['máy chơi game rất mượt', 'màn_hình tạm_ổn', 'pin tụt nhanh']
    df['has_conflict'] = [False, False, True]
    return df


def test_build_errors_categories_and_missing_label_flag():
    errors = et.build_errors(_toy_df())
    assert len(errors) == 3
    assert set(errors['category']) == {'NONE_TO_POS', 'NEU_TO_NEG', 'NEG_TO_NONE'}

    fake = errors[errors['category'] == 'NONE_TO_POS'].iloc[0]
    assert fake['aspect'] == 'PERF_FEAT'
    assert bool(fake['aspect_kw']) is True
    assert bool(fake['suspect_missing_label']) is True

    miss = errors[errors['category'] == 'NEG_TO_NONE'].iloc[0]
    assert bool(miss['suspect_missing_label']) is False


def test_render_contains_taxonomy_sections():
    df = _toy_df()
    md = et.render(df, et.build_errors(df), 'val')
    assert '## 1. Nhóm lỗi' in md
    assert '## 3. Ước lượng nhãn thiếu' in md
    assert 'NONE_TO_POS' in md
    assert 'PERF_FEAT' in md
