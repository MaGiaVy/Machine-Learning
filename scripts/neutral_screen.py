"""Screen Neutral trên val: post-hoc multiplier + meta class-weight boost.

Baseline tái tạo từ bundle v4.4 + cache hiện tại (0.7322, không phải 0.7345 đã lưu).
Chỉ dùng val/calib, không chạm test.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.linear_model import LogisticRegression

ROOT = Path(r'D:\E-commerce_ver2')
sys.path.insert(0, str(ROOT))

from src.aspect_features import (  # noqa: E402
    LEXICONS_SEG,
    aspect_clause_texts,
    build_aspect_view,
    load_views_npz,
)
from src.labels import ABSA_COLS, ASPECT_GROUPS, compute_absa_metrics  # noqa: E402
from src.modeling import (  # noqa: E402
    ABSATemperatureScaler,
    build_hybrid_features,
    compute_absa_class_weights,
    extract_domain_features,
    predict_ml_absa_logits,
    predict_two_stage_probs,
    split_dev_three_way,
)

PROC = ROOT / 'data' / 'processed'
OUT = ROOT / 'reports' / 'neutral_screen_val.csv'


def build_meta_features(l1: dict, order: list[str], X_dom: np.ndarray, mode: str = 'logit') -> np.ndarray:
    blocks = []
    for k in order:
        p = l1[k]
        if mode == 'logit':
            blocks.append(np.log(np.clip(p, 1e-4, 1.0 - 1e-4)).reshape(p.shape[0], -1))
        else:
            blocks.append(p.reshape(p.shape[0], -1))
    blocks.append(X_dom)
    return np.hstack(blocks)


def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    m = compute_absa_metrics(y, p.argmax(-1))
    return {
        'primary': m['mean_4cls_macro_f1'],
        'neg_f1': m['mean_aspect_negative_f1'],
        'neu_f1': m['mean_aspect_neutral_f1'],
        'pos_f1': m['mean_aspect_positive_f1'],
        'macro15': m['aspect_polarity_macro_f1'],
        'exact': m['review_exact_match'],
        'per_cell': m['per_cell_accuracy'],
    }


def fit_meta(Z_oof, Y_tr, Z_cal, Y_cal, weights: dict):
    models = [
        LogisticRegression(C=0.1, class_weight=weights[j], tol=1e-4, max_iter=1500, random_state=42).fit(Z_oof, Y_tr[:, j])
        for j in range(5)
    ]
    sc = ABSATemperatureScaler().fit(predict_ml_absa_logits(models, Z_cal), Y_cal)
    return models, sc


def main() -> int:
    print('Loading bundle...')
    b = joblib.load(ROOT / 'models' / 'phobert_ml_absa_v44_accurate.pkl')

    df_train = pd.read_csv(PROC / 'train_clean.csv', keep_default_na=False)
    df_dev = pd.read_csv(PROC / 'dev_clean.csv', keep_default_na=False)
    _, df_calib, df_val = split_dev_three_way(df_dev, random_state=42)
    cal_idx = df_calib.index.to_numpy()
    val_idx = df_val.index.to_numpy()
    Y_tr = df_train[ABSA_COLS].astype(int).values
    Y_cal = df_calib[ABSA_COLS].astype(int).values
    Y_val = df_val[ABSA_COLS].astype(int).values

    tr_seg = df_train['sentence_seg'].fillna('').tolist()
    dv_seg = df_dev['sentence_seg'].fillna('').tolist()
    X_tr_w = b['tfidf'].transform(tr_seg)
    X_dv_w = b['tfidf'].transform(dv_seg)
    X_tr_c = b['char_tfidf'].transform(tr_seg)
    X_dv_c = b['char_tfidf'].transform(dv_seg)
    X_tr_d = extract_domain_features(tr_seg)
    X_dv_d = extract_domain_features(dv_seg)

    npz = np.load(PROC / 'phobert_frozen_embeddings.npz')
    E_tr = np.hstack([npz['train_mean_last1'], npz['train_max_last1']]).astype(np.float32)
    E_dv = np.hstack([npz['dev_mean_last1'], npz['dev_max_last1']]).astype(np.float32)
    X_tr_H = build_hybrid_features(E_tr, X_tr_w, emb_weight=b['emb_weight'], X_char_tfidf=X_tr_c,
                                   char_weight=b['char_weight'], X_domain=X_tr_d, domain_weight=b['domain_weight'])
    X_dv_H = build_hybrid_features(E_dv, X_dv_w, emb_weight=b['emb_weight'], X_char_tfidf=X_dv_c,
                                   char_weight=b['char_weight'], X_domain=X_dv_d, domain_weight=b['domain_weight'])
    X_tr_lex = hstack([X_tr_w, X_tr_c * b['char_weight'], csr_matrix(X_tr_d * b['domain_weight'])], format='csr')
    X_dv_lex = hstack([X_dv_w, X_dv_c * b['char_weight'], csr_matrix(X_dv_d * b['domain_weight'])], format='csr')
    X_tr_gb = np.hstack([b['svd_gbdt']['emb'].transform(E_tr).astype(np.float32),
                         b['svd_gbdt']['tf'].transform(X_tr_w).astype(np.float32), X_tr_d])
    X_dv_gb = np.hstack([b['svd_gbdt']['emb'].transform(E_dv).astype(np.float32),
                         b['svd_gbdt']['tf'].transform(X_dv_w).astype(np.float32), X_dv_d])

    print('Loading aspect views...')
    dfs_all = {'train': df_train, 'dev': df_dev}
    pho = load_views_npz(str(PROC / 'phobert_aspect_views.npz'), dfs_all)
    bge = load_views_npz(str(PROC / 'bge_m3_frozen_views.npz'), dfs_all)
    asp_oof = np.load(PROC / 'v44_aspect_oof_cache.npz')
    tr_cl = [aspect_clause_texts(t, LEXICONS_SEG) for t in tr_seg]
    dv_cl = [aspect_clause_texts(t, LEXICONS_SEG) for t in dv_seg]
    X_tr_cl = [b['tfidf'].transform([r[j] for r in tr_cl]) for j in range(5)]
    X_dv_cl = [b['tfidf'].transform([r[j] for r in dv_cl]) for j in range(5)]
    X_tr_pa = [build_aspect_view(j, pho['train']['aspect'], pho['train']['aspect_mask'], pho['train']['mean'], X_tr_cl[j], X_tr_d, **b['pho_aspect_cfg']) for j in range(5)]
    X_dv_pa = [build_aspect_view(j, pho['dev']['aspect'], pho['dev']['aspect_mask'], pho['dev']['mean'], X_dv_cl[j], X_dv_d, **b['pho_aspect_cfg']) for j in range(5)]
    X_tr_ba = [build_aspect_view(j, bge['train']['aspect'], bge['train']['aspect_mask'], bge['train']['mean'], X_tr_cl[j], X_tr_d, **b['bge_aspect_cfg']) for j in range(5)]
    X_dv_ba = [build_aspect_view(j, bge['dev']['aspect'], bge['dev']['aspect_mask'], bge['dev']['mean'], X_dv_cl[j], X_dv_d, **b['bge_aspect_cfg']) for j in range(5)]

    svc_sc = ABSATemperatureScaler.from_dict({'temps': b['l1_svc_temps']})
    lex_sc = ABSATemperatureScaler.from_dict({'temps': b['l1_lex_temps']})
    oc = np.load(PROC / 'v44_oof_cache_orig.npz')
    oof_l1 = {
        'lr': oc['oof_lr'], 'svc': svc_sc.predict_probs(oc['oof_svc_log']), 'h2': oc['oof_h2'],
        'gbdt': oc['oof_lgb'], 'sem': oc['oof_sem'], 'lex': lex_sc.predict_probs(oc['oof_lex_log']),
        'pho_aspect': asp_oof['oof_pho_aspect'], 'bge_aspect': asp_oof['oof_bge_aspect'],
    }
    dv_l1 = {
        'lr': np.stack([m.predict_proba(X_dv_H) for m in b['l1_lr']], axis=1),
        'svc': svc_sc.predict_probs(predict_ml_absa_logits(b['l1_svc'], X_dv_H)),
        'h2': predict_two_stage_probs(b['l1_h2_det'], b['l1_h2_pol'], X_dv_H),
        'gbdt': np.stack([m.predict_proba(X_dv_gb) for m in b['l1_gbdt']], axis=1),
        'sem': np.stack([m.predict_proba(E_dv) for m in b['l1_sem']], axis=1),
        'lex': lex_sc.predict_probs(predict_ml_absa_logits(b['l1_lex'], X_dv_lex)),
        'pho_aspect': np.stack([b['l1_pho_aspect'][j].predict_proba(X_dv_pa[j]) for j in range(5)], axis=1),
        'bge_aspect': np.stack([b['l1_bge_aspect'][j].predict_proba(X_dv_ba[j]) for j in range(5)], axis=1),
    }
    Z_oof = build_meta_features(oof_l1, b['l1_order'], X_tr_d, mode=b['meta_feature_mode'])
    Z_dv = build_meta_features(dv_l1, b['l1_order'], X_dv_d, mode=b['meta_feature_mode'])

    w_mild_np = compute_absa_class_weights(Y_tr, power=0.25).numpy()
    w_mild = [{c: float(w_mild_np[j, c]) for c in range(4)} for j in range(5)]

    rows = []

    def add(name, p_val, note=''):
        m = metrics(Y_val, p_val)
        rows.append({'variant': name, **m, 'note': note})
        print(f"{name:38s} primary={m['primary']:.4f} neg={m['neg_f1']:.4f} neu={m['neu_f1']:.4f} pos={m['pos_f1']:.4f}")

    # Baseline: meta model hiện tại trong bundle
    base_sc = ABSATemperatureScaler.from_dict({'temps': b['temps']})
    p_base = base_sc.predict_probs(predict_ml_absa_logits(b['meta_models'], Z_dv))
    add('baseline_bundle', p_base[val_idx])

    # Post-hoc multiplier, chọn alpha trên calib
    grid = [0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.5, 1.7, 2.0]
    best = None
    for alpha in grid:
        p = p_base.copy()
        p[..., 2] *= alpha
        p /= p.sum(-1, keepdims=True)
        m_cal = metrics(Y_cal, p[cal_idx])
        if best is None or m_cal['primary'] > best[1]:
            best = (alpha, m_cal['primary'])
    alpha_best = best[0]
    p = p_base.copy()
    p[..., 2] *= alpha_best
    p /= p.sum(-1, keepdims=True)
    add(f'posthoc_neu_x{alpha_best}', p[val_idx], 'alpha chọn trên calib')

    # Retrain meta với Neutral weight boost
    for alpha in [1.2, 1.5, 2.0, 3.0]:
        w = [dict(d) for d in w_mild]
        for j in range(5):
            w[j][2] *= alpha
        models, sc = fit_meta(Z_oof, Y_tr, Z_dv[cal_idx], Y_cal, w)
        p = sc.predict_probs(predict_ml_absa_logits(models, Z_dv))
        add(f'meta_neu_weight_x{alpha}', p[val_idx])

    # Meta class weight power 0.5
    w5_np = compute_absa_class_weights(Y_tr, power=0.5).numpy()
    w5 = [{c: float(w5_np[j, c]) for c in range(4)} for j in range(5)]
    models, sc = fit_meta(Z_oof, Y_tr, Z_dv[cal_idx], Y_cal, w5)
    p = sc.predict_probs(predict_ml_absa_logits(models, Z_dv))
    add('meta_power_0.5', p[val_idx])

    # Meta balanced
    wb = [{c: (len(Y_tr) / (4 * np.bincount(Y_tr[:, j], minlength=4)[c])) for c in range(4)} for j in range(5)]
    models, sc = fit_meta(Z_oof, Y_tr, Z_dv[cal_idx], Y_cal, wb)
    p = sc.predict_probs(predict_ml_absa_logits(models, Z_dv))
    add('meta_balanced', p[val_idx])

    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False, encoding='utf-8-sig')
    print(f'\nSaved {OUT}')
    print(df.to_string(index=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
