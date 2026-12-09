"""Phân loại lỗi ABSA trên df_val (không dùng test).

    python scripts/error_taxonomy.py --split val \
        --out-md reports/v44_val_error_taxonomy.md \
        --out-csv reports/v44_val_errors.csv

Mỗi dòng lỗi = 1 ô (review, aspect). Nhóm lỗi dùng để quyết định bước tiếp theo:
Neutral, bỏ sót khía cạnh, bịa khía cạnh, lật cực, lệch mức độ.
"""
from __future__ import annotations

import argparse
import sys
import unicodedata
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.labels import ABSA_COLS, ASPECT_GROUPS, _ASPECT_KW_PATTERNS  # noqa: E402
from src.modeling import split_dev_three_way  # noqa: E402

STATE = {0: 'None', 1: 'Negative', 2: 'Neutral', 3: 'Positive'}
PRED_COLS = [f'pred_absa_{j}' for j in range(5)]

CATEGORY_TO_GROUP = {
    'NEU_TO_NEG': 'Neutral bị đoán sai',
    'NEU_TO_POS': 'Neutral bị đoán sai',
    'NEG_TO_NEU': 'Lệch mức độ (Neg↔Neu, Pos↔Neu)',
    'POS_TO_NEU': 'Lệch mức độ (Neg↔Neu, Pos↔Neu)',
    'NEG_TO_POS': 'Lật cực Neg↔Pos',
    'POS_TO_NEG': 'Lật cực Neg↔Pos',
    'NEG_TO_NONE': 'Bỏ sót khía cạnh (gold có, pred None)',
    'NEU_TO_NONE': 'Bỏ sót khía cạnh (gold có, pred None)',
    'POS_TO_NONE': 'Bỏ sót khía cạnh (gold có, pred None)',
    'NONE_TO_NEG': 'Bịa khía cạnh (gold None, pred có)',
    'NONE_TO_NEU': 'Bịa khía cạnh (gold None, pred có)',
    'NONE_TO_POS': 'Bịa khía cạnh (gold None, pred có)',
}

GROUP_ORDER = [
    'Neutral bị đoán sai',
    'Bỏ sót khía cạnh (gold có, pred None)',
    'Bịa khía cạnh (gold None, pred có)',
    'Lật cực Neg↔Pos',
    'Lệch mức độ (Neg↔Neu, Pos↔Neu)',
]

CONTRAST = r'nhưng|tuy nhiên|mặc dù|song|tuy '


def _category(yt: int, yp: int) -> str:
    if yt == 2:
        return {1: 'NEU_TO_NEG', 3: 'NEU_TO_POS', 0: 'NEU_TO_NONE'}[yp]
    if yt == 1:
        return {0: 'NEG_TO_NONE', 2: 'NEG_TO_NEU', 3: 'NEG_TO_POS'}[yp]
    if yt == 3:
        return {0: 'POS_TO_NONE', 1: 'POS_TO_NEG', 2: 'POS_TO_NEU'}[yp]
    return {1: 'NONE_TO_NEG', 2: 'NONE_TO_NEU', 3: 'NONE_TO_POS'}[yp]


def _select_split(df: pd.DataFrame, which: str) -> pd.DataFrame:
    eye, cal, val = split_dev_three_way(df, random_state=42)
    return {'eyeball': eye, 'calib': cal, 'val': val, 'all': df}[which]


def build_errors(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for j, aspect in enumerate(ASPECT_GROUPS):
        for _, r in df.iterrows():
            yt, yp = int(r[f'absa_{j}']), int(r[PRED_COLS[j]])
            if yt == yp:
                continue
            sentence = str(r.get('sentence_clean') or r.get('sentence', '')).strip()
            text = unicodedata.normalize('NFC', sentence).lower()
            kw_hit = bool(_ASPECT_KW_PATTERNS[j].search(text))
            rows.append({
                'index': int(r['index']),
                'aspect': aspect,
                'gold': STATE[yt],
                'pred': STATE[yp],
                'category': _category(yt, yp),
                'group': CATEGORY_TO_GROUP[_category(yt, yp)],
                'confidence': round(float(r.get(f'absa_conf_{j}', float('nan'))), 4),
                'has_conflict': bool(r.get('has_conflict', False)),
                'aspect_kw': kw_hit,
                'suspect_missing_label': bool(yt == 0 and kw_hit),
                'n_words': len(str(r.get('sentence_seg', '')).split()),
                'sentence': sentence,
            })
    return pd.DataFrame(rows)


def _slice_stats(df: pd.DataFrame, errors: pd.DataFrame, name: str, mask: pd.Series) -> dict:
    cells = int(mask.sum()) * 5
    err = int((errors['index'].isin(df.loc[mask, 'index'])).sum())
    return {'slice': name, 'reviews': int(mask.sum()), 'cells': cells, 'errors': err,
            'error_rate': round(err / cells, 4) if cells else 0.0}


def render(df: pd.DataFrame, errors: pd.DataFrame, split: str, max_examples: int = 3) -> str:
    n_reviews, n_cells = len(df), len(df) * 5
    rate = len(errors) / n_cells if n_cells else 0.0
    lines = [
        f'# Phân tích lỗi ABSA — `{split}` (N={n_reviews}, {n_cells} ô)',
        '',
        f'- Số ô sai: **{len(errors)}** / {n_cells} (**{rate:.2%}**)',
        f'- Số review có ít nhất 1 ô sai: **{errors["index"].nunique()}** / {n_reviews}',
        '',
        '## 1. Nhóm lỗi',
        '',
        '| Nhóm | Số ô | % lỗi |',
        '|---|---:|---:|',
    ]
    for group in GROUP_ORDER:
        cnt = int((errors['group'] == group).sum())
        lines.append(f'| {group} | {cnt} | {cnt / len(errors):.1%} |' if len(errors) else f'| {group} | 0 | 0% |')

    lines += ['', '## 2. Loại lỗi chi tiết', '', '| Loại | Số ô | % lỗi |', '|---|---:|---:|']
    for cat, cnt in errors['category'].value_counts().items():
        lines.append(f'| `{cat}` | {cnt} | {cnt / len(errors):.1%} |')

    fake = errors[errors['group'] == 'Bịa khía cạnh (gold None, pred có)'] if len(errors) else errors
    lines += [
        '',
        '## 3. Ước lượng nhãn thiếu (nhóm "bịa khía cạnh")',
        '',
        'UIT-ViSFD không gán nhãn mọi khía cạnh được nhắc trong câu. Nếu câu có từ khóa của '
        'khía cạnh mà gold là `None`, nhiều khả năng đó là **nhãn thiếu**, không phải model bịa.',
        '',
    ]
    if len(fake):
        kw = int(fake['aspect_kw'].sum())
        lines += [
            f'- Tổng ô "bịa": **{len(fake)}**',
            f'- Có từ khóa aspect trong câu (nghi nhãn thiếu): **{kw}** ({kw / len(fake):.1%})',
            f'- Không có từ khóa (model bịa thật): **{len(fake) - kw}**',
            '',
            '| Aspect | Ô "bịa" | Có từ khóa | % nghi nhãn thiếu |',
            '|---|---:|---:|---:|',
        ]
        for aspect in ASPECT_GROUPS:
            sub = fake[fake['aspect'] == aspect]
            if len(sub):
                lines.append(f'| {aspect} | {len(sub)} | {int(sub["aspect_kw"].sum())} | {sub["aspect_kw"].mean():.1%} |')
    else:
        lines.append('- Không có ô "bịa" trong lát cắt này.')

    lines += ['', '## 4. Lỗi theo khía cạnh', '', '| Aspect | Số ô sai | Tỉ lệ sai | Nhóm lỗi chính |', '|---|---:|---:|---|']
    for aspect in ASPECT_GROUPS:
        sub = errors[errors['aspect'] == aspect]
        top = sub['group'].value_counts().head(1)
        main = f'{top.index[0]} ({top.iloc[0]})' if len(top) else '—'
        lines.append(f'| {aspect} | {len(sub)} | {len(sub) / n_reviews:.2%} | {main} |')

    contrast = df['sentence_clean'].fillna('').str.lower().str.contains(CONTRAST, regex=True)
    n_words = df['sentence_seg'].fillna('').str.split().str.len()
    med = int(n_words.median())
    slices = [
        _slice_stats(df, errors, 'Có dấu hiệu đối lập (nhưng/tuy nhiên/mặc dù)', contrast),
        _slice_stats(df, errors, 'Không có dấu hiệu đối lập', ~contrast),
        _slice_stats(df, errors, f'Câu ngắn (≤{med} token, median)', n_words <= med),
        _slice_stats(df, errors, f'Câu dài (>{med} token)', n_words > med),
        _slice_stats(df, errors, 'has_conflict=True', df['has_conflict'].astype(bool)),
        _slice_stats(df, errors, 'has_conflict=False', ~df['has_conflict'].astype(bool)),
    ]
    lines += ['', '## 5. Lỗi theo lát cắt', '', '| Lát cắt | Review | Ô | Ô sai | Tỉ lệ sai |', '|---|---:|---:|---:|---:|']
    for s in slices:
        lines.append(f'| {s["slice"]} | {s["reviews"]} | {s["cells"]} | {s["errors"]} | {s["error_rate"]:.2%} |')

    lines += ['', '## 6. Ví dụ', '']
    for cat in errors['category'].value_counts().index:
        sub = errors[errors['category'] == cat].head(max_examples)
        lines += [f'### `{cat}` ({int((errors["category"] == cat).sum())} ô)', '']
        for _, e in sub.iterrows():
            sent = e['sentence'].replace('|', '/')
            if len(sent) > 180:
                sent = sent[:177] + '...'
            lines.append(f'- **{e["aspect"]}** · gold `{e["gold"]}` → pred `{e["pred"]}` · conf `{e["confidence"]}` · `#{e["index"]}`')
            lines.append(f'  > {sent}')
        lines.append('')
    return '\n'.join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description='Phân loại lỗi ABSA trên dev/val (không dùng test).')
    ap.add_argument('--pred', type=Path, default=ROOT / 'data' / 'processed' / 'dev_pred_phobert.csv')
    ap.add_argument('--split', choices=['val', 'calib', 'eyeball', 'all'], default='val')
    ap.add_argument('--out-md', type=Path, default=ROOT / 'reports' / 'v44_val_error_taxonomy.md')
    ap.add_argument('--out-csv', type=Path, default=ROOT / 'reports' / 'v44_val_errors.csv')
    ap.add_argument('--max-examples', type=int, default=3)
    args = ap.parse_args(argv)

    df = pd.read_csv(args.pred, keep_default_na=False)
    df = _select_split(df, args.split)
    errors = build_errors(df)
    md = render(df, errors, args.split, max_examples=args.max_examples)

    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(md, encoding='utf-8')
    errors.to_csv(args.out_csv, index=False, encoding='utf-8-sig')
    print(md.split('## 2.')[0])
    print(f'Đã ghi {args.out_md} và {args.out_csv}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
