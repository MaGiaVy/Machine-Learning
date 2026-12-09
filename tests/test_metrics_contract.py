"""Hợp đồng metric ABSA schema v2.

Khóa ngữ nghĩa của các metric để lỗi mask/gọi tên không tái diễn:
- mean_4cls_macro_f1 là primary (macro 4 lớp, trung bình theo khía cạnh).
- absa_macro_f1 là alias deprecated của polarity micro-F1 trung bình theo khía cạnh.
- polarity_given_detected_macro_f1 (mask giao) bị lạm phát so với gold-detected.
"""
import numpy as np
import pytest

from src.labels import (
    DEPRECATED_METRICS,
    METRIC_SCHEMA_VERSION,
    PRIMARY_METRIC,
    compute_absa_metrics,
)

# 3 khía cạnh để minh họa; hàm không phụ thuộc số cột.
GOLD = np.array([
    [3, 0, 1],   # Pos, None, Neg
    [2, 3, 0],   # Neu, Pos, None
    [0, 1, 3],   # None, Neg, Pos
    [3, 0, 1],   # Pos, None, Neg
])
PRED = np.array([
    [3, 0, 1],
    [1, 3, 0],   # Neu -> Neg (sai polarity)
    [0, 1, 3],
    [3, 0, 0],   # Neg -> None (bỏ sót khía cạnh)
])


def test_schema_version_and_primary_metric():
    m = compute_absa_metrics(GOLD, PRED)
    assert m['metric_schema_version'] == METRIC_SCHEMA_VERSION == 2
    assert PRIMARY_METRIC == 'mean_4cls_macro_f1'
    assert PRIMARY_METRIC in m
    for key in DEPRECATED_METRICS:
        assert key in m, f'Thiếu alias tương thích {key}'


def test_aliases_point_to_same_value():
    m = compute_absa_metrics(GOLD, PRED)
    assert m['absa_micro_f1'] == m['aspect_polarity_micro_f1']
    assert m['absa_macro_f1'] == m['mean_aspect_polarity_micro_f1']


def test_toy_metrics_exact_values():
    m = compute_absa_metrics(GOLD, PRED)

    # 10/12 ô đúng, 2/4 review đúng cả 3 khía cạnh.
    assert m['per_cell_accuracy'] == pytest.approx(10 / 12)
    assert m['review_exact_match'] == pytest.approx(0.5)

    # Macro 4 lớp: A=0.50, B=0.75, C=0.5833...
    assert m['mean_4cls_macro_f1'] == pytest.approx(11 / 18)
    assert m['per_aspect_4cls_f1'] == pytest.approx([0.5, 0.75, 7 / 12])

    # Polarity micro-F1: A=0.6667, B=1.0, C=0.8 -> trung bình 0.8222...
    assert m['mean_aspect_polarity_micro_f1'] == pytest.approx(37 / 45)
    # Pooled: tp=6, fp=1, fn=2 -> 12/15.
    assert m['aspect_polarity_micro_f1'] == pytest.approx(0.8)
    # Macro trên 15 nhãn aspect-polarity (None làm nền) -> 0.5185...
    assert m['aspect_polarity_macro_f1'] == pytest.approx(14 / 27)

    # Chỉ số theo lớp: Neg=5/9, Neu=0, Pos=1.0.
    assert m['mean_aspect_negative_f1'] == pytest.approx(5 / 9)
    assert m['mean_aspect_neutral_f1'] == 0.0
    assert m['mean_aspect_positive_f1'] == 1.0


def test_legacy_polarity_mask_is_biased_upward():
    """Mask giao (yt>0)&(yp>0) bỏ mất false negative nên phải cao hơn gold-detected."""
    m = compute_absa_metrics(GOLD, PRED)

    # Gold-detected: chỉ chấm ô gold có khía cạnh, dự đoán None bị tính là sai.
    assert m['polarity_gold_detected_macro_f1'] == pytest.approx(5 / 9)
    # Cùng 8 ô đó nhưng bỏ ô gold=Neg/pred=None -> 0.60.
    assert m['polarity_given_detected_macro_f1'] == pytest.approx(0.6)
    assert m['polarity_given_detected_macro_f1'] > m['polarity_gold_detected_macro_f1']

    assert m['polarity_pred_detected_macro_f1'] == pytest.approx(0.6)
    assert m['detection_coverage'] == pytest.approx(7 / 12)


def test_perfect_prediction_saturates_canonical_metrics():
    # Mỗi khía cạnh phải có đủ 4 lớp thì macro 4 lớp mới đạt 1.0
    # (zero_division=0 khiến lớp vắng mặt bị tính F1=0).
    perfect = np.array([[0], [1], [2], [3]])
    m = compute_absa_metrics(perfect, perfect)
    for key in [
        'mean_4cls_macro_f1',
        'aspect_polarity_micro_f1',
        'aspect_polarity_macro_f1',
        'mean_aspect_polarity_micro_f1',
        'mean_aspect_negative_f1',
        'mean_aspect_neutral_f1',
        'mean_aspect_positive_f1',
        'review_exact_match',
        'per_cell_accuracy',
        'polarity_gold_detected_macro_f1',
        'polarity_gold_detected_mean_aspect_f1',
        'polarity_pred_detected_macro_f1',
    ]:
        assert m[key] == 1.0, key
    # 3/4 ô có polarity; ô None không được tính là "detected".
    assert m['detection_coverage'] == pytest.approx(0.75)


def test_detecting_everything_scores_zero_polarity_f1():
    """Đoán có khía cạnh ở mọi ô không được thưởng bởi metric polarity."""
    all_pos = np.full_like(GOLD, 3)
    m = compute_absa_metrics(GOLD, all_pos)
    assert m['detection_coverage'] == 1.0
    assert m['polarity_gold_detected_macro_f1'] < 0.5
