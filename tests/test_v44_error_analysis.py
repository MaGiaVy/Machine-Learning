import numpy as np
import pytest

from src.error_analysis import decompose_absa_errors


def test_decompose_counts():
    y_t = np.array([[0, 1, 3, 2, 0], [2, 0, 3, 0, 1]])
    y_p = np.array([[1, 0, 1, 2, 0], [2, 0, 3, 0, 1]])
    df = decompose_absa_errors(y_t, y_p)
    r = df.set_index('aspect')
    assert list(r.index) == ['PERF_FEAT', 'SCREEN_CAM', 'BATTERY', 'PRICE_SER', 'DESIGN_GEN']
    assert r.loc['PERF_FEAT', 'det_fp'] == 1
    assert r.loc['SCREEN_CAM', 'det_fn'] == 1
    assert r.loc['BATTERY', 'pol_err'] == 1
    assert r.loc['PRICE_SER', 'correct'] == 2
    assert r.loc['DESIGN_GEN', 'correct'] == 2
    assert (df[['det_fn', 'det_fp', 'pol_err', 'correct']].sum(axis=1) == df['n']).all()


def test_decompose_slice_columns():
    y_t = np.array([
        [0, 1, 3, 0, 0],
        [1, 0, 3, 0, 0],
        [0, 2, 3, 0, 0],
        [3, 0, 1, 0, 0],
    ])
    y_p = np.array([
        [0, 1, 1, 0, 0],
        [1, 0, 3, 0, 0],
        [0, 2, 2, 0, 0],
        [3, 0, 1, 0, 0],
    ])
    df = decompose_absa_errors(y_t, y_p, slice_mask=np.array([True, False, True, False]))
    assert {'f1_macro_4c_slice', 'f1_macro_4c_rest'} <= set(df.columns)
    r = df.set_index('aspect')
    assert r.loc['BATTERY', 'f1_macro_4c_rest'] > r.loc['BATTERY', 'f1_macro_4c_slice']
