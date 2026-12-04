import os
from typing import Any

import numpy as np
import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation
import pandas as pd

from src.labels import ABSA_STATES, ABSA_STATE_VI, ASPECT_GROUPS

_PROB_KEYS = ('oof_lr', 'oof_h2', 'oof_lgb', 'oof_sem')
_LOGIT_KEYS = ('oof_svc_log', 'oof_lex_log')

_LABEL_LOOKUP: dict[str, int] = {
    **{lbl.strip().lower(): i for i, lbl in enumerate(ABSA_STATE_VI)},
    **{lbl.strip().lower(): i for i, lbl in enumerate(ABSA_STATES)},
}
_VALID_DECISIONS = frozenset({'giu', 'sua', 'bo'})


def average_oof_probs(oof: dict[str, np.ndarray], y: np.ndarray) -> np.ndarray:
    """Quy đổi logits SVC/Lex sang xác suất bằng ABSATemperatureScaler trên OOF rồi lấy trung bình 6 view."""
    from src.modeling import ABSATemperatureScaler

    ya = np.asarray(y, dtype=int)
    views: list[np.ndarray] = []
    for k in _PROB_KEYS:
        if k in oof:
            views.append(np.asarray(oof[k], dtype=np.float64))
    for k in _LOGIT_KEYS:
        if k in oof:
            logits = np.asarray(oof[k], dtype=np.float64)
            scaler = ABSATemperatureScaler().fit(logits, ya)
            views.append(scaler.predict_probs(logits))
    if not views:
        raise ValueError('Không tìm thấy mảng OOF hợp lệ nào trong từ điển đầu vào.')
    avg = np.mean(views, axis=0)
    avg = np.clip(avg, 1e-7, 1.0)
    return avg / avg.sum(axis=-1, keepdims=True)


def rank_label_issues(y: np.ndarray, pred_probs: np.ndarray) -> pd.DataFrame:
    """Chạy cleanlab.filter.find_label_issues cho từng khía cạnh và xếp hạng review nghi gán nhãn sai."""
    from cleanlab.filter import find_label_issues

    ya = np.asarray(y, dtype=int)
    pp = np.asarray(pred_probs, dtype=np.float64)
    n, n_asp = ya.shape
    flagged_by_row: dict[int, list[int]] = {}

    for j in range(n_asp):
        p_j = np.clip(pp[:, j, :], 1e-7, 1.0)
        p_j = p_j / p_j.sum(axis=-1, keepdims=True)
        issue_idx = find_label_issues(
            labels=ya[:, j],
            pred_probs=p_j,
            filter_by='prune_by_noise_rate',
            return_indices_ranked_by='self_confidence',
        )
        for row_i in issue_idx:
            flagged_by_row.setdefault(int(row_i), []).append(j)

    rows: list[dict[str, Any]] = []
    for row_i, asp_list in flagged_by_row.items():
        self_confs = [float(pp[row_i, j, ya[row_i, j]]) for j in range(n_asp)]
        suggested = [int(np.argmax(pp[row_i, j])) for j in range(n_asp)]
        rows.append({
            'row': row_i,
            'score': round(min(self_confs), 6),
            'flagged_aspects': sorted(asp_list),
            'suggested': suggested,
        })

    if not rows:
        return pd.DataFrame(columns=['row', 'score', 'flagged_aspects', 'suggested'])
    return pd.DataFrame(rows).sort_values(['score', 'row'], ascending=[True, True]).reset_index(drop=True)


def export_review_xlsx(
    df_train: pd.DataFrame,
    ranked: pd.DataFrame,
    pred_probs: np.ndarray,
    out_path: str,
    top_n: int = 300,
) -> int:
    """Xuất top_n review nghi sai nhãn ra Excel có dropdown quyết định & nhãn mới."""
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    subset = ranked.head(int(top_n)).reset_index(drop=True)
    pp = np.asarray(pred_probs, dtype=np.float64)

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = 'Review'

    headers = ['index', 'sentence_clean', 'n_star', 'diem_nghi_ngo']
    aspect_col_spans: dict[int, tuple[int, int, int]] = {}
    for j, code in enumerate(ASPECT_GROUPS):
        c0 = len(headers) + 1
        headers.extend([f'nhan_hien_tai_{code}', f'goi_y_{code}', f'tin_cay_{code}'])
        aspect_col_spans[j] = (c0, c0 + 1, c0 + 2)
    quyet_dinh_col = len(headers) + 1
    headers.append('quyet_dinh')
    nhan_moi_start = len(headers) + 1
    for code in ASPECT_GROUPS:
        headers.append(f'nhan_moi_{code}')
    headers.append('ghi_chu')

    header_fill = PatternFill(fill_type='solid', start_color='D9E1F2', end_color='D9E1F2')
    flag_fill = PatternFill(fill_type='solid', start_color='FFF2CC', end_color='FFF2CC')
    header_font = Font(bold=True)

    ws.append(headers)
    for col_i in range(1, len(headers) + 1):
        cell = ws.cell(row=1, column=col_i)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)

    for idx_pos, rec in subset.iterrows():
        row_i = int(rec['row'])
        tr_row = df_train.iloc[row_i]
        flagged_set = set(rec['flagged_aspects'])
        suggested = list(rec['suggested'])

        row_vals: list[Any] = [
            int(tr_row['index']),
            str(tr_row['sentence_clean']),
            int(tr_row['n_star']) if pd.notna(tr_row['n_star']) else None,
            round(float(rec['score']), 4),
        ]
        for j in range(len(ASPECT_GROUPS)):
            cur_lbl = int(tr_row[f'absa_{j}'])
            sug_lbl = int(suggested[j])
            sug_conf = round(float(pp[row_i, j, sug_lbl]), 3)
            row_vals.extend([ABSA_STATE_VI[cur_lbl], ABSA_STATE_VI[sug_lbl], sug_conf])
        row_vals.extend([''] * (1 + len(ASPECT_GROUPS) + 1))
        ws.append(row_vals)

        excel_row = idx_pos + 2
        ws.cell(row=excel_row, column=2).alignment = Alignment(wrap_text=True, vertical='top')
        for j in flagged_set:
            for c_idx in aspect_col_spans[j]:
                ws.cell(row=excel_row, column=c_idx).fill = flag_fill

    ws.freeze_panes = 'A2'
    ws.column_dimensions['A'].width = 10
    ws.column_dimensions['B'].width = 56
    ws.column_dimensions['C'].width = 8
    ws.column_dimensions['D'].width = 14
    for col_i in range(5, len(headers) + 1):
        ws.column_dimensions[get_column_letter(col_i)].width = 16

    n_written = len(subset)
    if n_written > 0:
        last_row = n_written + 1
        dv_dec = DataValidation(type='list', formula1='"giu,sua,bo"', allow_blank=True)
        ws.add_data_validation(dv_dec)
        q_col = get_column_letter(quyet_dinh_col)
        dv_dec.add(f'{q_col}2:{q_col}{last_row}')

        dv_lbl = DataValidation(
            type='list',
            formula1='"' + ','.join(ABSA_STATE_VI) + '"',
            allow_blank=True,
        )
        ws.add_data_validation(dv_lbl)
        for j in range(len(ASPECT_GROUPS)):
            col_l = get_column_letter(nhan_moi_start + j)
            dv_lbl.add(f'{col_l}2:{col_l}{last_row}')

    ws_guide = wb.create_sheet('HuongDan')
    guide_lines = [
        'HƯỚNG DẪN DUYỆT NHÃN CLEANLAB (CHỈ ÁP DỤNG TRÊN TẬP TRAIN — KHÔNG ĐỤNG DEV/TEST)',
        '1. Mở sheet "Review". Các ô tô vàng là khía cạnh cleanlab nghi gán nhãn sai.',
        '2. Đọc cột sentence_clean và n_star, đối chiếu nhan_hien_tai_* với goi_y_*.',
        '3. Bắt buộc chọn cột quyet_dinh cho TẤT CẢ các dòng: giu / sua / bo.',
        '4. Nếu chọn "sua": chỉ điền các cột nhan_moi_* cần thay đổi (khía cạnh để trống = giữ nguyên nhãn cũ).',
        '5. Nếu chọn "bo": chỉ dùng cho câu rác/không thể xác định nhãn. Lưu đè đúng file này khi hoàn tất.',
    ]
    for r_i, text in enumerate(guide_lines, start=1):
        c = ws_guide.cell(row=r_i, column=1, value=text)
        if r_i == 1:
            c.font = Font(bold=True, size=12)
    ws_guide.column_dimensions['A'].width = 96

    wb.save(out_path)
    return n_written


def _is_blank(val: Any) -> bool:
    return val is None or (isinstance(val, float) and np.isnan(val)) or str(val).strip() == ''


def apply_label_review(df_train: pd.DataFrame, xlsx_path: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Đọc kết quả nhóm duyệt từ Excel, kiểm tra nghiêm từng dòng rồi trả DataFrame train đã sửa + summary."""
    wb = openpyxl.load_workbook(xlsx_path, data_only=True)
    if 'Review' not in wb.sheetnames:
        raise ValueError("File Excel thiếu sheet 'Review'.")
    ws = wb['Review']

    header_cells = [cell.value for cell in ws[1]]
    col_map = {str(v).strip(): i for i, v in enumerate(header_cells) if v is not None}
    required_cols = ['index', 'quyet_dinh'] + [f'nhan_moi_{c}' for c in ASPECT_GROUPS]
    missing = [c for c in required_cols if c not in col_map]
    if missing:
        raise ValueError(f'File Excel thiếu cột bắt buộc: {missing}')

    valid_indices = set(df_train['index'].astype(int).tolist())
    seen_indices: set[int] = set()
    actions: list[tuple[int, str, dict[int, int]]] = []
    errors: list[str] = []

    for excel_row in range(2, ws.max_row + 1):
        row_vals = [ws.cell(row=excel_row, column=c + 1).value for c in range(len(header_cells))]
        if all(_is_blank(v) for v in row_vals):
            continue

        raw_idx = row_vals[col_map['index']]
        try:
            rec_idx = int(raw_idx)
        except (TypeError, ValueError):
            errors.append(f'Lỗi dòng {excel_row}: giá trị index không hợp lệ ({raw_idx!r}).')
            continue

        if rec_idx not in valid_indices:
            errors.append(f'Lỗi dòng {excel_row}: index={rec_idx} không tồn tại trong train_clean.csv.')
            continue
        if rec_idx in seen_indices:
            errors.append(f'Lỗi dòng {excel_row}: index={rec_idx} bị lặp lại trong file Excel.')
            continue
        seen_indices.add(rec_idx)

        raw_dec = row_vals[col_map['quyet_dinh']]
        if _is_blank(raw_dec):
            errors.append(f'Lỗi dòng {excel_row}: cột quyet_dinh đang để trống (phải là giu/sua/bo).')
            continue
        dec = str(raw_dec).strip().lower()
        if dec not in _VALID_DECISIONS:
            errors.append(f'Lỗi dòng {excel_row}: quyet_dinh={raw_dec!r} không hợp lệ (chỉ nhận giu/sua/bo).')
            continue

        edits: dict[int, int] = {}
        row_bad = False
        if dec == 'sua':
            for j, code in enumerate(ASPECT_GROUPS):
                raw_lbl = row_vals[col_map[f'nhan_moi_{code}']]
                if _is_blank(raw_lbl):
                    continue
                key = str(raw_lbl).strip().lower()
                if key not in _LABEL_LOOKUP:
                    errors.append(
                        f'Lỗi dòng {excel_row}: nhan_moi_{code}={raw_lbl!r} không thuộc {ABSA_STATE_VI}.'
                    )
                    row_bad = True
                else:
                    edits[j] = _LABEL_LOOKUP[key]
            if not row_bad and not edits:
                errors.append(f'Lỗi dòng {excel_row}: chọn quyet_dinh="sua" nhưng chưa điền cột nhan_moi_* nào.')
                continue

        if not row_bad:
            actions.append((rec_idx, dec, edits))

    if errors:
        raise ValueError('Phát hiện lỗi trong file review nhãn:\n' + '\n'.join(errors))

    df_out = df_train.copy()
    idx_to_pos = {int(idx_v): pos for pos, idx_v in enumerate(df_out['index'].astype(int).tolist())}
    drop_positions: list[int] = []
    n_giu = n_sua = n_bo = n_label_changes = 0
    changes_per_aspect = {code: 0 for code in ASPECT_GROUPS}

    for rec_idx, dec, edits in actions:
        pos = idx_to_pos[rec_idx]
        if dec == 'giu':
            n_giu += 1
        elif dec == 'bo':
            n_bo += 1
            drop_positions.append(pos)
        elif dec == 'sua':
            n_sua += 1
            for j, new_lbl in edits.items():
                old_lbl = int(df_out.iloc[pos][f'absa_{j}'])
                df_out.iat[pos, df_out.columns.get_loc(f'absa_{j}')] = int(new_lbl)
                if f'asp_{j}' in df_out.columns:
                    df_out.iat[pos, df_out.columns.get_loc(f'asp_{j}')] = int(new_lbl > 0)
                if new_lbl != old_lbl:
                    n_label_changes += 1
                    changes_per_aspect[ASPECT_GROUPS[j]] += 1

    if drop_positions:
        df_out = df_out.drop(index=df_out.index[drop_positions]).reset_index(drop=True)

    summary = {
        'n_reviewed': len(actions),
        'n_giu': n_giu,
        'n_sua': n_sua,
        'n_bo': n_bo,
        'n_label_changes': n_label_changes,
        'changes_per_aspect': changes_per_aspect,
    }
    return df_out, summary
