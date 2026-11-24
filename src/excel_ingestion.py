"""Universal dirty Excel/CSV ingestion, schema detection, and tabular PII masking."""

from __future__ import annotations

import csv
import os
import re
import unicodedata
import zipfile
from typing import Any, Callable

import chardet
import numpy as np
import openpyxl
import pandas as pd

_MAX_XLSX_UNCOMPRESSED_BYTES = 100 * 1024 * 1024  # 100 MB chống zip-bomb
_ALLOWED_EXTS = {'.xlsx', '.xls', '.csv', '.tsv', '.txt'}
_FORMULA_PREFIXES = ('=', '+', '-', '@', '\t', '\r')

KW_HEADER = [
    'đánh giá', 'nhận xét', 'review', 'comment', 'nội dung', 'sao', 'rating',
    'khách', 'buyer', 'phản hồi', 'ý kiến', 'stt', 'mã', 'ưu điểm',
    'nhược điểm', 'nhóm', 'ghi chú', 'order', 'customer', 'star', 'stars',
    'sđt', 'phone', 'sentiment',
]

KW_GOOD = [
    'đánh giá', 'nhận xét', 'review', 'comment', 'nội dung', 'phản hồi',
    'ý kiến', 'ưu điểm', 'nhược điểm', 'sentiment', 'feedback', 'opinion',
    'nhan_xet', 'nhan xet', 'danh gia', 'phan hoi', 'y kien', 'noi dung',
]

KW_BAD_TOKENS = {
    'id', 'ma', 'mã', 'sdt', 'sđt', 'phone', 'sao', 'star', 'stars',
    'rating', 'name', 'ten', 'tên', 'username', 'khach', 'khách',
    'ngay', 'ngày', 'date', 'time', 'timestamp', 'stt',
    'nhom', 'nhóm', 'khu', 'vực', 'vuc',
    'address', 'zalo', 'cccd', 'cmnd', 'link', 'url', 'contact',
}

_UNCONDITIONAL_BAD_TOKENS = KW_BAD_TOKENS - {'khach', 'khách'}
_IDENTITY_ONLY_TOKENS = {'khach', 'khách', 'buyer', 'customer', 'nguoi', 'người', 'receiver'}
_NON_REVIEW_PHRASES = ('địa chỉ', 'dia chi', 'người nhận', 'nguoi nhan', 'liên hệ', 'lien he', 'ghi chú', 'ghi chu')

_STAR_EXCLUDE_PHRASES = (
    'tại sao', 'tai sao', 'ưu điểm', 'uu diem',
    'nhược điểm', 'nhuoc diem', 'đặc điểm', 'dac diem',
)
_STAR_TOKENS = {'sao', 'star', 'stars', 'rating', 'ratings', 'điểm', 'diem', 'score'}
_STAR_SKIP_NUMERIC_TOKENS = {'stt', 'id', 'ma', 'mã', 'sdt', 'sđt', 'phone', 'tuổi', 'tuoi', 'age'}


def _norm_text(val: Any) -> str:
    return unicodedata.normalize('NFC', str(val)).lower().strip()


def _tokenize_col(col: Any) -> set[str]:
    c_low = _norm_text(col)
    return {tok for tok in re.split(r'[\s_\-\(\)\/]+', c_low) if tok}


def _detect_encoding_bytes(raw: bytes) -> str:
    if raw.startswith(b'\xef\xbb\xbf'):
        return 'utf-8-sig'
    if raw.startswith((b'\xff\xfe', b'\xfe\xff')):
        return 'utf-16'
    det = chardet.detect(raw)
    enc = det.get('encoding') or 'utf-8'
    if enc.lower() == 'ascii':
        return 'utf-8'
    return enc


def _dedupe_columns(cols: list[Any]) -> list[str]:
    seen: dict[str, int] = {}
    out: list[str] = []
    for j, c in enumerate(cols):
        base = str(c).strip() if pd.notna(c) and str(c).strip() != '' else f'Col_{j}'
        cnt = seen.get(base, 0) + 1
        seen[base] = cnt
        out.append(base if cnt == 1 else f'{base}_{cnt}')
    return out


def _check_xlsx_zip_safety(path: str) -> None:
    if not zipfile.is_zipfile(path):
        raise ValueError(f'File .xlsx không phải gói ZIP hợp lệ: {path}')
    with zipfile.ZipFile(path, 'r') as zf:
        total_size = sum(info.file_size for info in zf.infolist())
    if total_size > _MAX_XLSX_UNCOMPRESSED_BYTES:
        raise ValueError(
            f'File .xlsx giải nén vượt giới hạn an toàn ({total_size / 1e6:.1f} MB > {_MAX_XLSX_UNCOMPRESSED_BYTES / 1e6:.0f} MB)'
        )


def _read_html_tables_safe(path: str) -> dict[str, pd.DataFrame]:
    with open(path, 'rb') as f:
        raw = f.read(16384)
    enc = _detect_encoding_bytes(raw)
    try:
        tables = pd.read_html(path, encoding=enc, flavor='lxml')
    except ValueError as exc:
        raise ValueError(f'File HTML không chứa bảng <table> hợp lệ: {path}') from exc
    if not tables:
        raise ValueError(f'File HTML không chứa bảng <table> hợp lệ: {path}')
    # Chọn bảng nhiều ô chữ nhất thay vì lấy mù tables[0]
    best = max(tables, key=lambda t: int((t.astype(str).map(len) > 5).sum().sum()) if not t.empty else 0)
    return {'Sheet1': best}


def read_xls_safe(file_path: str | os.PathLike) -> dict[str, pd.DataFrame]:
    """Read legacy binary BIFF .xls or HTML-disguised .xls safely."""
    path = os.fspath(file_path)
    with open(path, 'rb') as f:
        head = f.read(4096).lower().replace(b'\x00', b'')
    if b'<html' in head or b'<!doctype' in head or b'<table' in head:
        return _read_html_tables_safe(path)
    return pd.read_excel(path, sheet_name=None, engine='xlrd')


def read_csv_safe(file_path: str | os.PathLike) -> dict[str, pd.DataFrame]:
    """Detect encoding & delimiter safely; read via csv.reader (header=None) to avoid banner MultiIndex loss."""
    path = os.fspath(file_path)
    with open(path, 'rb') as f:
        raw = f.read(16384)
    enc = _detect_encoding_bytes(raw)

    txt = raw.decode(enc, errors='ignore')
    lines = [ln for ln in txt.splitlines() if ln.strip()]
    if not lines:
        return {'Sheet1': pd.DataFrame()}
    sample = next(
        (ln for ln in lines[:10] if any(ln.count(d) >= 1 for d in ('\t', ';', ','))),
        lines[0],
    )
    counts = {d: sample.count(d) for d in ('\t', ';', ',')}
    if max(counts.values()) == 0:
        counts = {d: txt.count(d) for d in ('\t', ';', ',')}
    sep = max(('\t', ';', ','), key=lambda d: counts[d]) if max(counts.values()) > 0 else ','

    with open(path, 'r', encoding=enc, errors='replace', newline='') as f:
        rows = [r for r in csv.reader(f, delimiter=sep) if any(cell.strip() != '' for cell in r)]
    if not rows:
        return {'Sheet1': pd.DataFrame()}
    max_cols = max(len(r) for r in rows)
    first_nonempty = sum(1 for c in rows[0] if c.strip() != '')
    # Nếu dòng đầu ít cột hơn bảng chính (dòng banner), giữ header=None để không tạo MultiIndex làm mất cột review
    if len(rows) >= 2 and len(rows[0]) == max_cols and first_nonempty >= max(2, max_cols - 1):
        body = [r + [np.nan] * (max_cols - len(r)) for r in rows[1:]]
        df = pd.DataFrame(body, columns=_dedupe_columns(rows[0])).replace('', np.nan)
    else:
        padded = [r + [np.nan] * (max_cols - len(r)) for r in rows]
        df = pd.DataFrame(padded).replace('', np.nan)
    return {'Sheet1': df}


def read_any_file(file_path: str | os.PathLike) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Read .xlsx, .xls, or .csv/.tsv by magic bytes (with extension whitelist) and return (sheets, metadata)."""
    path = os.fspath(file_path)
    ext = os.path.splitext(path)[1].lower()
    if ext not in _ALLOWED_EXTS:
        raise ValueError(f'Định dạng file không được hỗ trợ: {ext} (chỉ nhận {sorted(_ALLOWED_EXTS)})')

    with open(path, 'rb') as f:
        head_raw = f.read(4096)
    head_low = head_raw.lower().replace(b'\x00', b'')

    meta: dict[str, Any] = {
        'file_path': path,
        'ext': ext,
        'merged_ranges': {},
        'header_loaded': False,
    }

    # Định tuyến theo magic bytes trước để xử lý file đổi đuôi (vd. xlsx đổi thành .xls)
    if head_raw.startswith(b'PK\x03\x04'):
        _check_xlsx_zip_safety(path)
        meta['format'] = 'xlsx'
        sheets: dict[str, pd.DataFrame] = {}
        wb = openpyxl.load_workbook(path, data_only=True)
        try:
            for name in wb.sheetnames:
                ws = wb[name]
                rows = list(ws.iter_rows(values_only=True))
                sheets[name] = pd.DataFrame(rows) if rows else pd.DataFrame()
                meta['merged_ranges'][name] = [
                    (rng.min_row, rng.max_row, rng.min_col, rng.max_col)
                    for rng in ws.merged_cells.ranges
                ]
        finally:
            wb.close()
        return sheets, meta

    if b'<html' in head_low or b'<!doctype' in head_low or b'<table' in head_low:
        meta['format'] = 'html_xls'
        meta['header_loaded'] = True
        return _read_html_tables_safe(path), meta

    if head_raw.startswith(b'\xd0\xcf\x11\xe0'):
        meta['format'] = 'biff_xls'
        meta['header_loaded'] = True
        return pd.read_excel(path, sheet_name=None, engine='xlrd'), meta

    if ext == '.xlsx':
        raise ValueError(f'File có đuôi .xlsx nhưng nội dung không phải gói Excel hợp lệ: {path}')

    meta['format'] = 'csv'
    return read_csv_safe(path), meta


def pick_best_sheet(sheets_dict: dict[str, pd.DataFrame]) -> tuple[str, pd.DataFrame]:
    """Select sheet with highest count of cells longer than 15 characters."""
    if not sheets_dict:
        raise ValueError("No sheets found in input workbook")
    best_name, best_score = None, -1
    for name, df_s in sheets_dict.items():
        if df_s.empty:
            score = 0
        else:
            score = sum(
                int((df_s.iloc[:, j].dropna().astype(str).str.len() > 15).sum())
                for j in range(df_s.shape[1])
            )
        if score > best_score:
            best_name, best_score = name, score
    return best_name, sheets_dict[best_name]


def _count_header_kw(values: list[Any]) -> int:
    cnt = 0
    for val in values:
        if pd.isna(val):
            continue
        s = _norm_text(val)
        if not s or len(s) > 50:
            continue
        if any(k in s for k in KW_HEADER):
            cnt += 1
    return cnt


def detect_header_row(raw_df: pd.DataFrame, max_scan: int = 15) -> int:
    """Detect row index containing the e-commerce table header."""
    if raw_df.empty:
        return 0
    has_int_cols = isinstance(raw_df.columns[0], (int, np.integer))

    best_idx, best_cnt = 0, -1
    for i in range(min(max_scan, len(raw_df))):
        cnt = _count_header_kw(raw_df.iloc[i].dropna().tolist())
        if cnt > best_cnt:
            best_idx, best_cnt = i, cnt

    if not has_int_cols:
        col_names = list(raw_df.columns)
        has_unnamed = any(_norm_text(c).startswith('unnamed:') for c in col_names)
        cols_cnt = _count_header_kw(col_names)
        if not has_unnamed and cols_cnt >= 2 and cols_cnt >= best_cnt:
            return 0

    return best_idx if best_cnt >= 2 else 0


def detect_text_columns(df: pd.DataFrame) -> list[Any]:
    """Identify customer review text columns using tokenized bad-word exclusion (safe for duplicate col names)."""
    text_cols: list[Any] = []
    for j, col in enumerate(df.columns):
        c_low = _norm_text(col)
        col_tokens = _tokenize_col(col)
        has_good_kw = any(g in c_low for g in KW_GOOD)

        if col_tokens & _UNCONDITIONAL_BAD_TOKENS:
            continue
        if not has_good_kw and (
            (col_tokens & _IDENTITY_ONLY_TOKENS)
            or any(ph in c_low for ph in _NON_REVIEW_PHRASES)
        ):
            continue

        col_str = df.iloc[:, j].dropna().astype(str).str.strip()
        col_str = col_str[col_str != '']
        if len(col_str) == 0:
            continue

        mean_len = float(col_str.str.len().mean())
        if (has_good_kw and mean_len > 2) or mean_len > 25:
            text_cols.append(col)
    return text_cols


def detect_star_column(df: pd.DataFrame) -> Any:
    """Identify 1..5 star rating column by tokenized keyword or numeric distribution."""
    for j, col in enumerate(df.columns):
        c_low = _norm_text(col)
        if any(ex in c_low for ex in _STAR_EXCLUDE_PHRASES):
            continue
        tokens = _tokenize_col(col)
        if tokens & _STAR_TOKENS:
            col_str = df.iloc[:, j].dropna().astype(str).str.strip()
            if len(col_str) == 0 or float(col_str.str.len().mean()) <= 15:
                return col

    for j, col in enumerate(df.columns):
        tokens = _tokenize_col(col)
        if tokens & _STAR_SKIP_NUMERIC_TOKENS:
            continue
        s = pd.to_numeric(df.iloc[:, j], errors='coerce').dropna()
        if len(s) >= 3 and (len(s) / max(len(df), 1)) >= 0.5 and float(s.between(1, 5).mean()) >= 0.8:
            return col
    return None


def _extract_header_with_rows(
    raw_df: pd.DataFrame, header_row: int | None = None
) -> tuple[pd.DataFrame, list[int], int]:
    if raw_df.empty:
        return raw_df.copy(), [], 1

    has_int_cols = isinstance(raw_df.columns[0], (int, np.integer))
    excel_row_offset = 1 if has_int_cols else 2

    if header_row is None:
        header_row = detect_header_row(raw_df)
    if header_row < 0 or header_row >= len(raw_df):
        raise ValueError(f'header_row={header_row} vượt ngoài phạm vi bảng (0..{len(raw_df) - 1})')

    if header_row == 0 and not has_int_cols:
        df_c = raw_df.copy()
        df_c.columns = _dedupe_columns(list(df_c.columns))
        excel_rows = pd.Series(np.arange(len(raw_df)) + excel_row_offset, index=df_c.index)
        header_excel_row = 1
    else:
        df_c = raw_df.iloc[header_row + 1:].copy()
        df_c.columns = _dedupe_columns(list(raw_df.iloc[header_row]))
        excel_rows = pd.Series(
            np.arange(header_row + 1, len(raw_df)) + excel_row_offset,
            index=df_c.index,
        )
        header_excel_row = header_row + excel_row_offset

    # Drop completely empty rows while preserving each surviving row's 1-based Excel row index.
    non_empty_mask = ~df_c.apply(
        lambda r: all(pd.isna(v) or str(v).strip() == '' for v in r),
        axis=1,
    )
    df_c = df_c[non_empty_mask]
    excel_rows = excel_rows[non_empty_mask]

    # Filter repeated mid-page header rows where >= 2 values match column headers.
    col_low = [_norm_text(c) for c in df_c.columns]
    keep_mask = ~df_c.apply(
        lambda r: sum(
            1 for v, c in zip(r, col_low)
            if pd.notna(v) and _norm_text(v) == c and c != ''
        ) >= 2,
        axis=1,
    )
    df_clean = df_c[keep_mask].reset_index(drop=True)
    kept_excel_rows = excel_rows[keep_mask].tolist()
    return df_clean, kept_excel_rows, header_excel_row


def extract_header_frame(raw_df: pd.DataFrame, header_row: int | None = None) -> pd.DataFrame:
    """Slice title offset rows, drop empty rows, and remove repeated mid-page header rows."""
    df_clean, _, _ = _extract_header_with_rows(raw_df, header_row=header_row)
    return df_clean


def _resolve_merged_ranges(
    meta: dict[str, Any] | None, sheet_name: str | None
) -> list[tuple[int, int, int, int]]:
    if not meta or 'merged_ranges' not in meta:
        return []
    mr_map = meta['merged_ranges']
    if sheet_name is not None:
        raw_ranges = mr_map.get(sheet_name, [])
    elif len(mr_map) == 1:
        raw_ranges = next(iter(mr_map.values()))
    else:
        raw_ranges = []

    norm_ranges: list[tuple[int, int, int, int]] = []
    for rng in raw_ranges:
        if isinstance(rng, (tuple, list)) and len(rng) == 4:
            norm_ranges.append((int(rng[0]), int(rng[1]), int(rng[2]), int(rng[3])))
        else:
            norm_ranges.append((int(rng.min_row), int(rng.max_row), int(rng.min_col), int(rng.max_col)))
    return norm_ranges


def build_clean_table(
    raw_df: pd.DataFrame,
    header_row: int | None = None,
    meta: dict[str, Any] | None = None,
    sheet_name: str | None = None,
) -> pd.DataFrame:
    """Clean table, unmerge exact merged ranges only, and build unified review_text."""
    df_clean, kept_excel_rows, header_excel_row = _extract_header_with_rows(raw_df, header_row=header_row)

    merged_ranges = _resolve_merged_ranges(meta, sheet_name)
    for min_r, max_r, min_c, max_c in merged_ranges:
        if max_r <= header_excel_row:
            continue
        row_positions = [pos for pos, er in enumerate(kept_excel_rows) if min_r <= er <= max_r]
        if not row_positions:
            continue
        col_positions = [c - 1 for c in range(min_c, max_c + 1) if 0 <= c - 1 < df_clean.shape[1]]
        if not col_positions:
            continue

        top_val = df_clean.iloc[row_positions[0], col_positions[0]]
        for c_idx in col_positions:
            col_slice = df_clean.iloc[row_positions, c_idx].ffill()
            if pd.notna(top_val):
                col_slice = col_slice.fillna(top_val)
            df_clean.iloc[row_positions, c_idx] = col_slice

    txt_cols = detect_text_columns(df_clean)
    if len(txt_cols) >= 2:
        df_clean['review_text'] = df_clean[txt_cols].apply(
            lambda r: '. '.join(str(x).strip() for x in r if pd.notna(x) and str(x).strip() != ''),
            axis=1,
        )
    elif len(txt_cols) == 1:
        df_clean['review_text'] = df_clean[txt_cols[0]].fillna('').astype(str)
    else:
        df_clean['review_text'] = ''

    return df_clean


def _classify_pii_column(col: Any, text_cols: set[Any]) -> str | None:
    if col in text_cols:
        return None
    c_low = _norm_text(col)
    if any(g in c_low for g in KW_GOOD):
        return None

    tokens = _tokenize_col(col)
    c_space = re.sub(r'[\s_\-]+', ' ', c_low).strip()

    if (
        tokens & {'sđt', 'sdt', 'phone', 'tel', 'mobile', 'hotline', 'zalo', 'contact'}
        or ('điện thoại' in c_space) or ('dien thoai' in c_space)
        or ('liên hệ' in c_space) or ('lien he' in c_space)
    ):
        return '[PHONE]'

    if (
        c_space in {
            'mã đơn', 'ma don', 'mã đơn hàng', 'ma don hang', 'mã đh', 'ma dh',
            'order id', 'orderid', 'order code', 'order sn', 'ordersn', 'order no', 'order number',
        }
        or ('order' in tokens and bool(tokens & {'id', 'code', 'sn', 'no', 'number'}))
        or (bool(tokens & {'mã', 'ma'}) and bool(tokens & {'đơn', 'don', 'đh', 'dh'}))
    ):
        return '[ORDER_ID]'

    if (
        c_space in {
            'tên người mua', 'ten nguoi mua', 'khách hàng', 'khach hang', 'khách',
            'người mua', 'nguoi mua', 'người nhận', 'nguoi nhan', 'buyer', 'buyer name',
            'customer', 'customer name', 'username', 'user name', 'họ tên', 'ho ten',
            'full name', 'tên khách hàng', 'ten khach hang',
        }
        or bool(tokens & {'username', 'buyer', 'receiver', 'cccd', 'cmnd'})
        or (bool(tokens & {'tên', 'ten', 'name'}) and not bool(tokens & {'sản', 'san', 'phẩm', 'pham', 'product', 'shop'}))
        or ('khách' in tokens or 'khach' in tokens)
        or ('người nhận' in c_space or 'nguoi nhan' in c_space)
    ):
        return '[PERSON]'

    if ('địa chỉ' in c_space) or ('dia chi' in c_space) or ('address' in tokens):
        return '[ADDRESS]'

    if tokens & {'link', 'url'}:
        return '[URL]'

    if tokens & {'email', 'mail'}:
        return '[EMAIL]'

    return None


def sanitize_excel_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Chống Excel Formula Injection: thêm tiền tố ' cho ô chuỗi bắt đầu bằng =, +, -, @, tab, CR."""
    out = df.copy()
    for j in range(out.shape[1]):
        if out.iloc[:, j].dtype == object or pd.api.types.is_string_dtype(out.iloc[:, j]):
            out.iloc[:, j] = out.iloc[:, j].apply(
                lambda v: ("'" + v) if isinstance(v, str) and v.startswith(_FORMULA_PREFIXES) else v
            )
    return out


def mask_tabular_pii(
    df: pd.DataFrame, text_clean_fn: Callable[[str], str] | None = None
) -> pd.DataFrame:
    """Mask PII metadata columns (safe for duplicate col names) and optionally clean/mask review text columns."""
    out = df.copy()
    if out.columns.duplicated().any():
        out.columns = _dedupe_columns(list(out.columns))
    detected_txt = set(detect_text_columns(out))

    for j, col in enumerate(out.columns):
        token = _classify_pii_column(col, detected_txt)
        if token is not None:
            col_s = out.iloc[:, j]
            non_empty = col_s.notna() & (col_s.astype(str).str.strip() != '')
            out[col] = col_s.astype(object)
            out.loc[non_empty, col] = token

    if text_clean_fn is not None:
        text_targets = list(detected_txt)
        for extra in ('review_text', 'combined_review', 'sentence'):
            if extra in out.columns and extra not in detected_txt:
                text_targets.append(extra)
        for col in text_targets:
            out[col] = out[col].apply(
                lambda x: text_clean_fn(str(x)) if pd.notna(x) and str(x).strip() != '' else ''
            )

    return out
