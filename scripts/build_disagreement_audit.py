"""Xuất các ô bất đồng giữa gold và prediction để audit thủ công (AI-assisted).

    python scripts/build_disagreement_audit.py
    # -> reports/audit_disagreements.csv

Mỗi dòng là 1 ô (review, aspect) mà model và gold bất đồng, kèm cột trống
`verdict` / `reason` để người (hoặc AI có ghi chú) điền.

Quy ước verdict:
- `model_dung`  : prediction bảo vệ được; nhiều khả năng gold thiếu nhãn.
- `model_sai`   : prediction sai; gold đúng.
- `khong_ro`    : câu quá mơ hồ, không kết luận.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.labels import ASPECT_GROUPS  # noqa: E402
from src.modeling import split_dev_three_way  # noqa: E402

PRED_COLS = [f'pred_absa_{j}' for j in range(5)]

# Các ca cần audit. Chỉ chọn ô bất đồng, không lấy mẫu ngẫu nhiên.
CASES = {
    'design_none': {
        'aspect': 'DESIGN_GEN',
        'keep': lambda gold, pred: gold == 0 and pred > 0,
        'question': 'Câu có nhận xét thiết kế/ngoại hình/tổng thể (GENERAL) không?',
    },
    'price_neg_miss': {
        'aspect': 'PRICE_SER',
        'keep': lambda gold, pred: gold == 1 and pred == 0,
        'question': 'Câu có phàn nàn về giá/dịch vụ/bảo hành/giao hàng không?',
    },
}


def build_audit(df: pd.DataFrame, presets: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Trả (audit_rows, summary) cho các preset."""
    rows, summaries = [], []
    for preset in presets:
        cfg = CASES[preset]
        j = ASPECT_GROUPS.index(cfg['aspect'])
        sub = df[df.apply(lambda r: cfg['keep'](int(r[f'absa_{j}']), int(r[PRED_COLS[j]])), axis=1)]
        for _, r in sub.iterrows():
            rows.append({
                'case': preset,
                'aspect': cfg['aspect'],
                'index': int(r['index']),
                'gold': int(r[f'absa_{j}']),
                'pred': int(r[PRED_COLS[j]]),
                'confidence': round(float(r.get(f'absa_conf_{j}', float('nan'))), 4),
                'has_conflict': bool(r.get('has_conflict', False)),
                'sentence': str(r.get('sentence_clean') or r.get('sentence', '')).strip(),
                'verdict': '',
                'reason': '',
                'annotator': 'AI-assisted',
                'guideline_version': 1,
            })
        summaries.append({'case': preset, 'aspect': cfg['aspect'], 'n_cells': len(sub),
                          'question': cfg['question']})
    return pd.DataFrame(rows), pd.DataFrame(summaries)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description='Xuất ô bất đồng gold/pred để audit.')
    ap.add_argument('--pred', type=Path, default=ROOT / 'data' / 'processed' / 'dev_pred_phobert.csv')
    ap.add_argument('--split', choices=['val', 'calib', 'eyeball', 'all'], default='val')
    ap.add_argument('--cases', nargs='+', default=list(CASES))
    ap.add_argument('--out-csv', type=Path, default=ROOT / 'reports' / 'audit_disagreements.csv')
    args = ap.parse_args(argv)

    df = pd.read_csv(args.pred, keep_default_na=False)
    eye, cal, val = split_dev_three_way(df, random_state=42)
    df = {'val': val, 'calib': cal, 'eyeball': eye, 'all': df}[args.split]

    audit, summary = build_audit(df, args.cases)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    audit.to_csv(args.out_csv, index=False, encoding='utf-8-sig')
    print(summary.to_string(index=False))
    print(f'\nĐã ghi {len(audit)} ô -> {args.out_csv}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
