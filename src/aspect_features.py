import re

import numpy as np

from src.labels import ASPECT_KWS

# Đồng bộ nguyên văn với src/modeling.py (_CONTRAST_CUES và _ASPECT_LEXICONS) để tránh nạp torch khi chỉ xử lý text
CONTRAST_CUES: tuple[str, ...] = (
    'nhưng', 'tuy_nhiên', 'tuy nhiên', 'chỉ_tiếc', 'chỉ tiếc', 'mỗi_tội', 'mỗi tội',
    'có_điều', 'có điều', 'nhược_điểm', 'khuyết_điểm', 'tiếc_là', 'trừ_việc', 'nhưng_mà',
)

LEXICONS_SEG: tuple[tuple[str, ...], ...] = (
    # 0 PERF_FEAT
    ('hiệu_năng', 'cấu_hình', 'game', 'chơi', 'mượt', 'lag', 'giật', 'đơ', 'nóng', 'ram', 'rom',
     'bộ_nhớ', 'chip', 'cpu', 'wifi', '4g', 'sóng', 'loa', 'vân_tay', 'cảm_ứng', 'ứng_dụng', 'app',
     'tắt_nguồn', 'sập', 'treo', 'cập_nhật', 'chậm', 'nhanh', 'loạn', 'cuộc_gọi', 'nghe_gọi', 'mic'),
    # 1 SCREEN_CAM
    ('màn_hình', 'màn', 'camera', 'chụp', 'ảnh', 'hình', 'selfie', 'quay', 'video', 'nét',
     'mờ', 'sọc', 'ám', 'màu', 'sáng', 'tối', 'nhòe', 'nhợt_nhạt', 'góc_rộng', 'zoom', 'hiển_thị'),
    # 2 BATTERY
    ('pin', 'sạc', 'trâu', 'tụt', 'hao', 'chai', 'phồng', 'sạc_nhanh', 'cáp', 'củ_sạc',
     'thời_lượng', 'hết_pin', 'nóng_máy', 'sạc_đầy', 'nhanh_hết'),
    # 3 PRICE_SER
    ('giá', 'tiền', 'rẻ', 'đắt', 'mắc', 'tầm_giá', 'nhân_viên', 'tư_vấn', 'bảo_hành', 'đổi_trả',
     'giao_hàng', 'ship', 'shop', 'cửa_hàng', 'thế_giới', 'phụ_kiện', 'tai_nghe', 'ốp', 'quà',
     'khuyến_mãi', 'giảm_giá', 'nhiệt_tình', 'phục_vụ', 'hỗ_trợ', 'dịch_vụ', 'phí'),
    # 4 DESIGN_GEN
    ('thiết_kế', 'đẹp', 'xấu', 'màu', 'mỏng', 'nhẹ', 'nặng', 'cầm', 'lưng', 'viền', 'nhựa', 'kính',
     'ngoại_hình', 'kiểu_dáng', 'tổng_thể', 'nói_chung', 'sản_phẩm', 'máy', 'tốt', 'ổn', 'ok',
     'tuyệt_vời', 'hài_lòng', 'thất_vọng', 'đáng_mua', 'chất_lượng'),
)

LEXICONS_RAW: tuple[tuple[str, ...], ...] = tuple(tuple(ASPECT_KWS[j]) for j in range(5))

_BRACKET_RE = re.compile(r'\[[^\]]*\]')
_PUNCT_SPLIT_RE = re.compile(r'\s*[.,;!?\n]+(?=\s|$)')
_CONTRAST_SPLIT_RE = re.compile(
    r'(?<!\w)(?=(?:' + '|'.join(re.escape(c) for c in sorted(CONTRAST_CUES, key=len, reverse=True)) + r')(?!\w))'
)
_SPACE_RE = re.compile(r'\s+')


def split_clauses(text: str | None) -> list[str]:
    """Tách review thành mệnh đề theo dấu câu có khoảng trắng sau và trước từ chuyển ý, giữ nguyên tên miền và thẻ [...]."""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return []
    s = str(text).strip().lower()
    if not s:
        return []

    # Bảo vệ mọi thẻ dạng [phone], [url], ... khỏi bị tách bên trong dấu ngoặc vuông
    saved: list[str] = []

    def _hold(m: re.Match) -> str:
        saved.append(m.group(0))
        return f'__BRK{len(saved) - 1}__'

    masked = _BRACKET_RE.sub(_hold, s)

    clauses: list[str] = []
    for part in _PUNCT_SPLIT_RE.split(masked):
        part = _SPACE_RE.sub(' ', part).strip()
        if not part:
            continue
        for sub in _CONTRAST_SPLIT_RE.split(part):
            sub = _SPACE_RE.sub(' ', sub).strip()
            if not sub:
                continue
            for k, orig in enumerate(saved):
                sub = sub.replace(f'__BRK{k}__', orig)
            clauses.append(sub)
    return clauses


def assign_clause_aspects(
    clauses: list[str],
    lexicons: tuple[tuple[str, ...], ...],
) -> np.ndarray:
    """Gán ma trận bool (n_clauses, 5) cho từng mệnh đề; mệnh đề không khớp từ khóa sẽ thừa hưởng mệnh đề ngay trước."""
    n = len(clauses)
    mask = np.zeros((n, len(lexicons)), dtype=bool)
    for i, clause in enumerate(clauses):
        c = clause.lower().strip()
        if not c:
            continue
        tok_set = set(c.split())
        padded = f' {c} '
        for j, lex in enumerate(lexicons):
            for kw in lex:
                if ' ' in kw:
                    if f' {kw} ' in padded:
                        mask[i, j] = True
                        break
                elif kw in tok_set:
                    mask[i, j] = True
                    break
        if not mask[i].any() and i > 0 and mask[i - 1].any():
            mask[i] = mask[i - 1]
    return mask


def aspect_clause_texts(
    text: str | None,
    lexicons: tuple[tuple[str, ...], ...],
) -> list[str]:
    """Trả về đúng 5 chuỗi mệnh đề ghép lại cho từng khía cạnh ('' nếu khía cạnh không xuất hiện)."""
    clauses = split_clauses(text)
    if not clauses:
        return [''] * len(lexicons)
    mask = assign_clause_aspects(clauses, lexicons)
    return [
        ' '.join(clauses[i] for i in range(len(clauses)) if mask[i, j])
        for j in range(len(lexicons))
    ]
