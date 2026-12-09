"""Kiểm tra phát hành v4.1: .gitignore, fingerprint, needs_review, NB04/05/06 và số liệu README."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.labels import ABSA_COLS, parse_visfd_labels, review_exact_match

ROOT = Path(__file__).resolve().parents[1]


def _load_meta() -> dict:
    return json.loads((ROOT / 'models' / 'model_metadata.json').read_text(encoding='utf-8'))


def test_gitignore_blocks_heavy_artifacts():
    text = (ROOT / '.gitignore').read_text(encoding='utf-8')
    for pat in ['*.pt', 'phobert/', 'phobert_absa_eval_v4*.zip', '.tmp_run/']:
        assert pat in text, f'.gitignore thiếu {pat}'


def _content_fingerprint(df: pd.DataFrame) -> str:
    """Hash index + text sạch + 5 nhãn ABSA; đổi text/nhãn là fingerprint đổi."""
    payload = df[['index', 'sentence_clean'] + ABSA_COLS].sort_values('index')
    return hashlib.sha256(pd.util.hash_pandas_object(payload, index=False).values.tobytes()).hexdigest()[:16]


def test_split_fingerprints_and_sizes():
    proc = ROOT / 'data' / 'processed'
    tr = pd.read_csv(proc / 'train_clean.csv', keep_default_na=False)
    dv = pd.read_csv(proc / 'dev_clean.csv', keep_default_na=False)
    te = pd.read_csv(proc / 'test_clean.csv', keep_default_na=False)
    assert (len(tr), len(dv), len(te)) == (7762, 1110, 2224)
    assert _content_fingerprint(tr) == '69535da29d81075c'
    assert _content_fingerprint(te) == '5426f52e8ad1d999'
    assert not (set(dv['sentence_clean']) & set(te['sentence_clean']))


def test_test_clean_labels_match_raw_official_split():
    """Nhãn test phải bằng đúng nhãn parse từ raw Test.csv, không được sửa tay."""
    raw = pd.read_csv(ROOT / 'data' / 'raw' / 'Test.csv', keep_default_na=False)
    te = pd.read_csv(ROOT / 'data' / 'processed' / 'test_clean.csv', keep_default_na=False)
    assert (raw['index'].to_numpy() == te['index'].to_numpy()).all()
    parsed = np.array([
        parse_visfd_labels(lbl, cmt)['absa']
        for lbl, cmt in zip(raw['label'], raw['comment'])
    ])
    assert np.array_equal(parsed, te[ABSA_COLS].to_numpy())


def test_needs_review_rate_matches_budget_and_metadata():
    meta = _load_meta()
    info = meta['needs_review_test']
    te = pd.read_csv(ROOT / 'data' / 'processed' / 'test_pred_phobert.csv')
    rate = float(te['needs_review'].astype(bool).mean())
    assert abs(rate - info['test_flag_rate']) < 1e-3
    assert abs(rate - info['review_budget']) < 0.04  # 2-sigma finite-sample bound on n=300 df_calib
    cal_acc_path = ROOT / 'models' / 'phobert_absa_v4' / 'calibration_accurate.json'
    cal_fast = json.loads((ROOT / 'models' / 'phobert_absa_v4' / 'calibration.json').read_text(encoding='utf-8'))
    if cal_acc_path.exists() and 'modes' in meta:
        cal_acc = json.loads(cal_acc_path.read_text(encoding='utf-8'))
        assert cal_acc['review_conf_threshold'] == info['review_conf_threshold']
        assert cal_fast['review_conf_threshold'] == meta['modes']['fast']['calibration']['review_conf_threshold']
    else:
        assert cal_fast['review_conf_threshold'] == info['review_conf_threshold']


def test_review_exact_match_and_consistency():
    y = np.array([[0, 1, 0, 0, 3], [3, 3, 3, 0, 0]])
    p = np.array([[0, 1, 0, 0, 3], [3, 3, 2, 0, 0]])
    assert review_exact_match(y, p) == 0.5
    te = pd.read_csv(ROOT / 'data' / 'processed' / 'test_pred_phobert.csv')
    yt = te[[f'absa_{j}' for j in range(5)]].to_numpy()
    yp = te[[f'pred_absa_{j}' for j in range(5)]].to_numpy()
    exact = review_exact_match(yt, yp)
    err = _load_meta()['needs_review_test']['test_error_rate']
    assert abs((1.0 - err) - exact) < 0.002


def test_nb04_has_error_analysis_conclusion_and_nb06_no_legacy_key():
    nb4 = json.loads((ROOT / 'notebooks' / '04_phobert_multitask.ipynb').read_text(encoding='utf-8'))
    md = [''.join(c['source']) for c in nb4['cells'] if c['cell_type'] == 'markdown']
    hit = [t for t in md if t.lstrip().startswith('### Kết luận phân tích lỗi')]
    assert hit and len(hit[0].splitlines()) >= 4
    nb6_txt = (ROOT / 'notebooks' / '06_excel_auto_detector.ipynb').read_text(encoding='utf-8')
    assert 'low_conf_threshold' not in nb6_txt


def test_sample_excel_has_mixed_state_and_aspect_review_columns():
    df = pd.read_excel(ROOT / 'data' / 'processed' / 'sample_excel_predicted.xlsx', keep_default_na=False)
    for col in ['Du_Doan_Cam_Xuc', 'Khia_Canh_Can_Kiem', 'Muc_Do_Khieu_Nai_Ngam', 'Model_Su_Dung']:
        assert col in df.columns, col
    assert set(df['Muc_Do_Khieu_Nai_Ngam']) <= {'N/A', 'Không', 'Nhẹ', 'Cao'}
    assert 'Hỗn hợp' in set(df['Du_Doan_Cam_Xuc'])


def test_actionable_keywords_unique_across_clusters_and_no_fragments():
    ins = pd.read_csv(ROOT / 'data' / 'processed' / 'actionable_insights.csv')
    seen = {}
    for _, r in ins.iterrows():
        for kw in [k.strip() for k in str(r['extracted_keywords']).split(',') if k.strip()]:
            assert kw not in seen, f"'{kw}' lặp ở cụm {seen[kw]} và {r['cluster_id']}"
            seen[kw] = r['cluster_id']
    assert not ({'bảo', 'triệu', 'nghìn', 'đồng', 'lúc'} & set(seen))


def test_readme_numbers_match_metadata_and_limitations():
    meta = _load_meta()
    ph = meta['phobert_absa_v4']
    rv = meta['needs_review_test']
    ci = ph['paired_bootstrap_ci_vs_baseline']['diff_ci95']
    readme = (ROOT / 'README.md').read_text(encoding='utf-8')
    for s in [
        f"{ph['absa_macro_f1']:.4f}",
        f"{ph['mean_4cls_macro_f1']:.4f}",
        f"{ci[0]:.4f}",
        f"{ci[1]:.4f}",
        f"{rv['test_flag_rate'] * 100:.1f}%",
        f"{1.0 - rv['test_error_rate']:.4f}",
    ]:
        assert s in readme, f'README thiếu hoặc lệch số {s}'
    low = readme.lower()
    assert '## hạn chế' in low and '## tải weights' in low
    for kw in ['synthetic', 'seed', 'surrogate', 'neutral', 'dev_pred_phobert']:
        assert kw in low, f'README thiếu nội dung về {kw}'


def test_pre_app_text_cleaner_dos_threadsafe_and_pd_na():
    import time
    from concurrent.futures import ThreadPoolExecutor
    from src.text_cleaner import clean_text, segment_words

    assert clean_text(pd.NA) == ''
    for payload in ['kg ' * 15000, 'm ' * 15000, 'https://' + '.' * 8000 + 'a', 'foo.com/' + '.' * 8000 + 'a']:
        t0 = time.perf_counter()
        _ = clean_text(payload)
        assert (time.perf_counter() - t0) < 0.5, f'ReDoS/O(N^2) regression on payload len={len(payload)}'

    sample = 'Đặt đơn [ORDER_ID] trải nghiệm tốt nhưng pin tụt nhanh'
    expected = segment_words(sample)
    with ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(lambda _: segment_words(sample), range(64)))
    assert all(r == expected for r in results)


def test_pre_app_excel_ingestion_edge_cases_and_security(tmp_path):
    import pytest
    from src.excel_ingestion import (
        build_clean_table, detect_text_columns, mask_tabular_pii,
        read_any_file, sanitize_excel_dataframe,
    )

    # 1. CSV banner line must not become MultiIndex and drop review column
    banner_csv = tmp_path / 'banner.csv'
    banner_csv.write_text(
        'Báo cáo tháng 11\nSTT,Khách hàng,Số sao,Đánh giá\n1,Nguyễn Văn A,5,Pin tụt nhanh quá\n',
        encoding='utf-8',
    )
    sheets, _ = read_any_file(banner_csv)
    df_c = build_clean_table(sheets['Sheet1'])
    assert len(df_c) == 1 and 'Pin tụt nhanh' in df_c.loc[0, 'review_text']

    # 2. Duplicate column names & header_row out-of-bounds
    dup_df = pd.DataFrame([['Pin kém', 'Rất tệ', 'Nguyễn A', '123 Lê Lợi Q1']], columns=['Đánh giá', 'Đánh giá', 'Người nhận', 'Địa chỉ giao hàng'])
    masked = mask_tabular_pii(dup_df)
    assert masked.loc[0, 'Người nhận'] == '[PERSON]'
    assert masked.loc[0, 'Địa chỉ giao hàng'] == '[ADDRESS]'
    assert 'Địa chỉ giao hàng' not in detect_text_columns(masked)
    assert 'Đánh giá' in detect_text_columns(masked)  # short review mean_len=7 still detected
    with pytest.raises(ValueError):
        build_clean_table(dup_df, header_row=99)

    # 3. HTML UTF-8 without <meta> preserves Vietnamese, and HTML without <table> raises ValueError
    html_ok = tmp_path / 'viet.xls'
    html_ok.write_text('<html><body><table><tr><th>Nhận xét</th><th>Sao</th></tr><tr><td>Pin tụt rất nhanh</td><td>2</td></tr></table></body></html>', encoding='utf-8')
    sh_ok, _ = read_any_file(html_ok)
    assert 'Pin tụt rất nhanh' in str(sh_ok['Sheet1'].iloc[0, 0])

    html_no_tbl = tmp_path / 'empty.xls'
    html_no_tbl.write_text('<html><body><p>No table</p></body></html>', encoding='utf-8')
    with pytest.raises(ValueError):
        read_any_file(html_no_tbl)

    # 4. Formula Injection sanitization
    inj = pd.DataFrame({'review_text': ['=CMD|calc', '+1+1', '@SUM(A1)', 'Bình thường']})
    safe = sanitize_excel_dataframe(inj)
    assert list(safe['review_text']) == ["'=CMD|calc", "'+1+1", "'@SUM(A1)", 'Bình thường']


def test_pre_app_labels_modeling_and_shap_v3_contract():
    import json as _json
    import joblib
    import pytest
    from src.labels import build_absa_postprocess, classify_silent_complaint_levels, review_exact_match
    from src.modeling import ABSATemperatureScaler

    # 1D single-review input, out-of-range star (100 -> N/A), length mismatch
    cnt, lv, hi = classify_silent_complaint_levels(5, [0, 1, 0, 0, 3])
    assert int(cnt[0]) == 1 and lv[0] == 'Nhẹ' and not bool(hi[0])
    _, lv_bad, _ = classify_silent_complaint_levels([100], [[0, 1, 0, 0, 0]])
    assert lv_bad[0] == 'N/A'
    with pytest.raises(ValueError):
        classify_silent_complaint_levels([5, 4], [[0, 1, 0, 0, 0]])
    assert review_exact_match([], []) == 0.0

    # 2D (5, 4) single-review logits & invalid temps
    sc = ABSATemperatureScaler([0.7, 0.7, 0.7, 0.7, 0.7])
    probs_1 = sc.predict_probs(np.zeros((5, 4)))
    assert probs_1.shape == (5, 4) and np.allclose(probs_1.sum(axis=-1), 1.0)
    with pytest.raises(ValueError):
        ABSATemperatureScaler([0.0, 1.0, 1.0, 1.0, 1.0])

    # Postprocess JSON-safe None when fallback & '(nghi sót)' when pred==0 with low conf
    post = build_absa_postprocess([[0, 1, 3, 0, 0]], [[0.40, 0.90, 0.90, 0.90, 0.90]], [5], [False], conf_th=0.5057)
    assert post['overall_sentiment'] == ['Hỗn hợp']
    assert 'Hieu_Nang_Cau_Hinh (nghi sót)' in post['aspects_to_review'][0]
    post_fb = build_absa_postprocess([[0, 1, 0, 0, 0]], None, [5], [False])
    assert post_fb['min_aspect_conf'] == [None]
    _json.dumps(post_fb, allow_nan=False)

    # Verify lr_sentiment.pkl uses v3 class index 0=Negative (not 1=Neutral)
    lr_v3 = joblib.load(ROOT / 'models' / 'lr_sentiment.pkl')
    assert list(lr_v3.classes_) == [0, 1, 2]
    tfidf = joblib.load(ROOT / 'models' / 'tfidf_vectorizer.pkl')
    p_neg_word = lr_v3.predict_proba(tfidf.transform(['pin tụt nhanh quá thất_vọng']))[0]
    assert int(np.argmax(p_neg_word)) == 0
