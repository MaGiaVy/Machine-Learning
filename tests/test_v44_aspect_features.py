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
