import numpy as np
import pytest

from src.aspect_features import (
    LEXICONS_RAW,
    LEXICONS_SEG,
    aspect_clause_texts,
    assign_clause_aspects,
    split_clauses,
)


def test_split_basic():
    assert split_clauses('pin trâu , camera hơi mờ nhưng giá rẻ') == [
        'pin trâu',
        'camera hơi mờ',
        'nhưng giá rẻ',
    ]


def test_split_keeps_domains_and_pii():
    assert split_clauses('vào chụp.net xem [phone] nhé') == ['vào chụp.net xem [phone] nhé']
    assert split_clauses('m.n gọi [url] để mua') == ['m.n gọi [url] để mua']


def test_split_empty():
    assert split_clauses('') == []
    assert split_clauses(None) == []
    assert split_clauses(float('nan')) == []


def test_split_contrast_cues_with_underscores_and_spaces():
    clauses = split_clauses('máy đẹp tuy_nhiên pin yếu chỉ tiếc sạc chậm')
    assert clauses == ['máy đẹp', 'tuy_nhiên pin yếu', 'chỉ tiếc sạc chậm']


def test_assign_seg_and_inherit():
    m = assign_clause_aspects(['pin trâu', 'dùng cả ngày', 'màn_hình đẹp'], LEXICONS_SEG)
    assert m.shape == (3, 5)
    assert m.dtype == bool
    assert m[0, 2] and m[1, 2] and m[2, 1] and not m[1, 1]


def test_assign_raw_multiword():
    m = assign_clause_aspects(['màn hình hơi tối'], LEXICONS_RAW)
    assert m[0, 1]


def test_assign_empty_clauses():
    m = assign_clause_aspects([], LEXICONS_SEG)
    assert m.shape == (0, 5) and m.dtype == bool


def test_aspect_clause_texts_no_kw():
    assert aspect_clause_texts('ừ thì vậy', LEXICONS_SEG) == ['', '', '', '', '']
    assert aspect_clause_texts('', LEXICONS_RAW) == ['', '', '', '', '']


def test_aspect_clause_texts_joins_matching_clauses():
    res = aspect_clause_texts('pin trâu , màn_hình đẹp nhưng pin hơi nóng', LEXICONS_SEG)
    assert len(res) == 5
    assert 'pin trâu' in res[2] and 'pin hơi nóng' in res[2]
    assert 'màn_hình đẹp' in res[1]


@pytest.fixture(scope='module')
def pho():
    from src.modeling import FrozenPhoBertExtractor

    return FrozenPhoBertExtractor(warmup=False)


def test_phobert_extract_aspect_shapes_and_frozen(pho):
    out = pho.extract_aspect(['pin trâu , màn_hình đẹp', '', 'ừ thì vậy'])
    assert set(out.keys()) >= {'mean', 'max', 'cls', 'aspect', 'aspect_mask'}
    assert out['mean'].shape == (3, 768)
    assert out['max'].shape == (3, 768)
    assert out['cls'].shape == (3, 768)
    assert out['aspect'].shape == (3, 5, 768)
    assert out['aspect_mask'].shape == (3, 5)
    assert out['aspect_mask'].dtype == bool
    assert out['aspect_mask'][0, 2] and out['aspect_mask'][0, 1]
    assert not out['aspect_mask'][1].any()
    assert not out['aspect_mask'][2].any()
    assert np.allclose(out['aspect'][1], 0.0)
    assert np.allclose(out['aspect'][2], 0.0)
    assert np.isfinite(out['aspect']).all()
    assert np.isfinite(out['mean']).all() and np.isfinite(out['max']).all()
    assert not any(p.requires_grad for p in pho.encoder.parameters())


def test_phobert_global_mean_matches_v43(pho):
    t = ['máy dùng mượt , pin trâu nhưng camera hơi mờ']
    a = pho.extract_aspect(t)['mean'][0]
    b = pho.extract(t, pooling='mean_last1')[0]
    assert float(a @ b) > 0.98


def test_long_text_truncation_safe(pho):
    out = pho.extract_aspect(['pin trâu , ' * 200 + 'màn_hình đẹp'])
    assert out['aspect_mask'][0, 2] and not out['aspect_mask'][0, 1]
    assert np.isfinite(out['aspect']).all()


def test_frozen_encoder_class_and_empty_list():
    from src.aspect_features import FrozenEncoder

    enc = FrozenEncoder('vinai/phobert-base-v2', max_len=128, lexicons=LEXICONS_SEG)
    assert enc.dim == 768
    assert not any(p.requires_grad for p in enc.encoder.parameters())
    empty = enc.extract_aspect([])
    assert empty['aspect'].shape == (0, 5, 768)
    assert empty['aspect_mask'].shape == (0, 5)


def test_views_npz_roundtrip_aligns_by_index(tmp_path):
    import pandas as pd
    from src.aspect_features import load_views_npz, save_views_npz

    views_by_split = {
        'train': {
            'mean': np.arange(12, dtype=np.float32).reshape(3, 4),
            'aspect_mask': np.array([[True, False], [False, True], [True, True]], dtype=bool),
        },
        'dev': {
            'mean': np.ones((2, 4), dtype=np.float32) * 5.0,
            'aspect_mask': np.array([[False, False], [True, False]], dtype=bool),
        },
    }
    idx_by_split = {
        'train': np.array([10, 20, 30], dtype=np.int64),
        'dev': np.array([100, 200], dtype=np.int64),
    }
    npz_path = tmp_path / 'views.npz'
    save_views_npz(str(npz_path), views_by_split, idx_by_split)

    # Drop row index=20 from train and reorder remaining rows to prove alignment by index
    df_by_split = {
        'train': pd.DataFrame({'index': [30, 10]}),
        'dev': pd.DataFrame({'index': [100, 200]}),
    }
    loaded = load_views_npz(str(npz_path), df_by_split)
    assert loaded['train']['mean'].dtype == np.float32
    assert loaded['train']['aspect_mask'].dtype == bool
    assert np.allclose(loaded['train']['mean'][0], [8, 9, 10, 11], atol=1e-2)
    assert np.allclose(loaded['train']['mean'][1], [0, 1, 2, 3], atol=1e-2)
    assert loaded['train']['aspect_mask'][0].tolist() == [True, True]
    assert loaded['train']['aspect_mask'][1].tolist() == [True, False]

    # Missing index raises ValueError
    with pytest.raises(ValueError, match='999'):
        load_views_npz(str(npz_path), {'train': pd.DataFrame({'index': [10, 999]})})


