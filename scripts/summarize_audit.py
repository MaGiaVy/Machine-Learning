"""Tổng hợp audit bất đồng + ước lượng trần điều chỉnh trên df_val.

CẢNH BÁO: đây là ước lượng **upper bound**, vì chỉ audit các ô model làm sai.
Không phải metric chính thức, không dùng cho test.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.labels import ABSA_COLS, ASPECT_GROUPS, compute_absa_metrics  # noqa: E402
from src.modeling import split_dev_three_way  # noqa: E402

PRED_COLS = [f'pred_absa_{j}' for j in range(5)]


def main() -> int:
    dev = pd.read_csv(ROOT / 'data' / 'processed' / 'dev_pred_phobert.csv', keep_default_na=False)
    _, _, val = split_dev_three_way(dev, random_state=42)
    audit = pd.read_csv(ROOT / 'reports' / 'audit_disagreements.csv', keep_default_na=False)

    gold = val[ABSA_COLS].astype(int).to_numpy()
    yt = gold.copy()
    yp = val[PRED_COLS].astype(int).to_numpy()
    idx_to_row = {int(v): i for i, v in enumerate(val['index'])}

    adjusted = 0
    for _, a in audit.iterrows():
        if a['verdict'] != 'model_dung':
            continue
        j = ASPECT_GROUPS.index(a['aspect'])
        row = idx_to_row[int(a['index'])]
        yt[row, j] = yp[row, j] if a['case'] == 'design_none' else 0
        adjusted += 1

    before = compute_absa_metrics(gold, yp)
    after = compute_absa_metrics(yt, yp)

    rows = []
    for case, label in (('design_none', 'DESIGN_GEN: gold=None, pred có polarity'),
                        ('price_neg_miss', 'PRICE_SER: gold=Negative, pred=None')):
        sub = audit[audit['case'] == case]
        n = len(sub)
        ok = int((sub['verdict'] == 'model_dung').sum())
        bad = int((sub['verdict'] == 'model_sai').sum())
        unclear = n - ok - bad
        rows.append({'case': label, 'n': n, 'model_dung': ok, 'model_sai': bad,
                     'khong_ro': unclear, 'ti_le_model_dung': round(ok / n, 4)})

    metrics = [
        ('mean_4cls_macro_f1', 'Mean 4-class Macro F1 (primary)'),
        ('aspect_polarity_macro_f1', 'Macro F1 15 nhãn'),
        ('mean_aspect_negative_f1', 'F1 Negative'),
        ('mean_aspect_neutral_f1', 'F1 Neutral'),
        ('review_exact_match', 'Exact-match'),
        ('per_cell_accuracy', 'Per-cell accuracy'),
    ]

    lines = [
        '# Audit bất đồng nhãn — `df_val`',
        '',
        '> **AI-assisted, chưa được người duyệt.** Chỉ dùng để ước lượng trần lỗi do nhãn thiếu.',
        '> Không phải metric chính thức; không áp dụng cho test.',
        '',
        '## 1. Kết quả audit',
        '',
        '| Ca | Ô | Model đúng | Model sai | Không rõ | % model đúng |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for r in rows:
        lines.append(f"| {r['case']} | {r['n']} | {r['model_dung']} | {r['model_sai']} | {r['khong_ro']} | {r['ti_le_model_dung']:.1%} |")

    lines += [
        '',
        f'Đã sửa {adjusted} ô theo hướng "model đúng" để tính what-if.',
        '',
        '## 2. What-if trên val (upper bound)',
        '',
        '| Metric | Val hiện tại | Val sau khi sửa | Δ |',
        '|---|---:|---:|---:|',
    ]
    for key, label in metrics:
        b, a = float(before[key]), float(after[key])
        lines.append(f'| {label} | {b:.4f} | {a:.4f} | {a - b:+.4f} |')

    lines += [
        '',
        '## 3. Cách dùng',
        '',
        '- 29/49 ô DESIGN_GEN và 9/13 ô PRICE_SER cho thấy gold nhiều khả năng thiếu/sai nhãn.',
        '- Con số "sau khi sửa" là **trần**, vì chỉ audit ô model sai; không được trích như metric chính thức.',
        '- Việc cần làm: người duyệt lại 62 ô trong `reports/audit_disagreements.csv` (đổi `annotator` khi duyệt xong).',
    ]

    out = ROOT / 'reports' / 'audit_summary.md'
    out.write_text('\n'.join(lines), encoding='utf-8')
    print('\n'.join(lines))
    print(f'\nĐã ghi {out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
