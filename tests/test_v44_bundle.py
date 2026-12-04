import joblib
import numpy as np
import pytest
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from src.aspect_features import LEXICONS_SEG, aspect_clause_texts, build_aspect_view
from src.modeling import (
    ABSATemperatureScaler,
    build_hybrid_features,
    extract_domain_features,
    load_phobert_ml_bundle,
    predict_phobert_ml_probs,
)


class _DummyPhoExtractor:
    """Stub encoder nhanh (dim=8) đúng giao diện FrozenPhoBertExtractor cho unit test bundle."""

    dim = 8

    def extract(self, texts, batch_size=32, pooling='mean_max'):
        n = len(texts)
        rng = np.random.default_rng(7)
        d = 16 if pooling == 'mean_max' else 8
        return rng.normal(size=(n, d)).astype(np.float32)

    def extract_aspect(self, texts, batch_size=32, progress_every=0):
        n = len(texts)
        rng = np.random.default_rng(11)
        mean = rng.normal(size=(n, 8)).astype(np.float32)
        mx = rng.normal(size=(n, 8)).astype(np.float32)
        asp = rng.normal(size=(n, 5, 8)).astype(np.float32)
        msk = np.ones((n, 5), dtype=bool)
        for i, t in enumerate(texts):
            if not str(t).strip():
                asp[i] = 0.0
                msk[i] = False
        return {'mean': mean, 'max': mx, 'cls': mean, 'aspect': asp, 'aspect_mask': msk}


def _fit_tiny_v44_bundle(tmp_path, mode='fast'):
    texts = [
        'pin trâu , màn_hình đẹp , chơi game mượt',
        'pin tụt nhanh , camera mờ , giá đắt',
        'máy tạm ổn , thiết_kế bình_thường',
        'nhân_viên nhiệt_tình , sạc nhanh , rất thích',
    ] * 10
    n = len(texts)
    rng = np.random.default_rng(42)
    Y = rng.integers(0, 4, size=(n, 5))

    ext = _DummyPhoExtractor()
    res = ext.extract_aspect(texts)
    emb = np.hstack([res['mean'], res['max']])
    word_vec = TfidfVectorizer(max_features=20).fit(texts)
    char_vec = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 4), max_features=20).fit(texts)
    X_w = word_vec.transform(texts)
    X_c = char_vec.transform(texts)
    X_d = extract_domain_features(texts)
    X_H = build_hybrid_features(emb, X_w, emb_weight=1.2, X_char_tfidf=X_c, char_weight=0.8, X_domain=X_d, domain_weight=0.4)

    l1_lr = [LogisticRegression(max_iter=200, random_state=42).fit(X_H, Y[:, j]) for j in range(5)]
    l1_svc = [LinearSVC(max_iter=500, random_state=42).fit(X_H, Y[:, j]) for j in range(5)]
    clause_rows = [aspect_clause_texts(t, LEXICONS_SEG) for t in texts]
    l1_pho_asp = []
    for j in range(5):
        X_cl_j = word_vec.transform([row[j] for row in clause_rows])
        X_aj = build_aspect_view(j, res['aspect'], res['aspect_mask'], res['mean'], X_cl_j, X_d)
        l1_pho_asp.append(LogisticRegression(max_iter=200, random_state=42).fit(X_aj, Y[:, j]))

    l1_order = ['lr', 'svc', 'pho_aspect']
    n_meta_feats = len(l1_order) * 20 + X_d.shape[1]
    Z_fake = rng.normal(size=(n, n_meta_feats))
    meta_models = [LogisticRegression(max_iter=200, random_state=42).fit(Z_fake, Y[:, j]) for j in range(5)]

    payload = {
        'backbone': 'vinai/phobert-base-v2',
        'architecture': 'stacking_v44',
        'mode': mode,
        'max_len': 128,
        'pooling': 'mean_max',
        'feature_mode': 'hybrid_tfidf',
        'emb_weight': 1.2,
        'char_weight': 0.8,
        'domain_weight': 0.4,
        'use_domain': True,
        'family': 'StackingL2_v44',
        'model_name': f'FrozenPhoBERT_ML_v44_{mode}',
        'meta_feature_mode': 'logit',
        'l1_order': l1_order,
        'l1_lr': l1_lr,
        'l1_svc': l1_svc,
        'l1_svc_temps': [1.0] * 5,
        'l1_pho_aspect': l1_pho_asp,
        'pho_aspect_cfg': {'emb_weight': 1.2, 'domain_weight': 0.4},
        'meta_models': meta_models,
        'temps': [1.0] * 5,
        'class_multipliers': None,
        'review_conf_threshold': 0.45,
        'tfidf': word_vec,
        'char_tfidf': char_vec,
    }
    if mode == 'accurate':
        payload['bge_model_name'] = 'dummy-bge'
        payload['bge_max_len'] = 128
    path = tmp_path / f'v44_{mode}.pkl'
    joblib.dump(payload, path)
    return str(path), ext


def test_build_aspect_view_shape():
    X = build_aspect_view(
        2,
        np.ones((4, 5, 8), dtype=np.float32),
        np.ones((4, 5), dtype=bool),
        np.ones((4, 8), dtype=np.float32),
        csr_matrix(np.ones((4, 3), dtype=np.float32)),
        np.ones((4, 30), dtype=np.float32),
    )
    assert X.shape == (4, 8 + 1 + 8 + 3 + 30)
    assert isinstance(X, csr_matrix)


def test_v44_fast_bundle_predicts(tmp_path):
    path, ext = _fit_tiny_v44_bundle(tmp_path, mode='fast')
    bundle = load_phobert_ml_bundle(path, extractor=ext, warmup=False)
    assert bundle['architecture'] == 'stacking_v44'
    assert bundle['mode'] == 'fast'
    probs, pred = predict_phobert_ml_probs(bundle, ['pin trâu', ''])
    assert probs.shape == (2, 5, 4)
    assert np.allclose(probs.sum(axis=-1), 1.0, atol=1e-6)
    assert pred.shape == (2, 5)
    assert np.isfinite(probs).all()


def test_v44_accurate_requires_clean_texts(tmp_path):
    path, ext = _fit_tiny_v44_bundle(tmp_path, mode='accurate')
    bundle = load_phobert_ml_bundle(path, extractor=ext, bge_encoder=_DummyPhoExtractor(), warmup=False)
    with pytest.raises(ValueError, match='clean_texts'):
        predict_phobert_ml_probs(bundle, ['pin trâu'], clean_texts=None)


def test_v43_bundle_path_unchanged(tmp_path):
    texts = ['pin trâu', 'máy lag', 'camera đẹp', 'giá rẻ'] * 10
    n = len(texts)
    rng = np.random.default_rng(1)
    Y = rng.integers(0, 4, size=(n, 5))
    ext = _DummyPhoExtractor()
    emb = ext.extract(texts, pooling='mean_max')
    word_vec = TfidfVectorizer(max_features=15).fit(texts)
    X_w = word_vec.transform(texts)
    X_d = extract_domain_features(texts)
    X_H = build_hybrid_features(emb, X_w, emb_weight=1.2, X_domain=X_d, domain_weight=0.4)
    l1_lr = [LogisticRegression(max_iter=200, random_state=42).fit(X_H, Y[:, j]) for j in range(5)]
    l1_svc = [LinearSVC(max_iter=500, random_state=42).fit(X_H, Y[:, j]) for j in range(5)]
    Z = rng.normal(size=(n, 40 + X_d.shape[1]))
    meta = [LogisticRegression(max_iter=200, random_state=42).fit(Z, Y[:, j]) for j in range(5)]
    p = tmp_path / 'v43.pkl'
    joblib.dump({
        'backbone': 'vinai/phobert-base-v2',
        'architecture': 'stacking_v43',
        'max_len': 128,
        'pooling': 'mean_max',
        'feature_mode': 'hybrid_tfidf',
        'emb_weight': 1.2,
        'char_weight': 0.8,
        'domain_weight': 0.4,
        'use_domain': True,
        'family': 'StackingL2_v43',
        'model_name': 'FrozenPhoBERT_ML_Ensemble',
        'meta_feature_mode': 'logit',
        'l1_lr': l1_lr,
        'l1_svc': l1_svc,
        'l1_svc_temps': [1.0] * 5,
        'meta_models': meta,
        'temps': [1.0] * 5,
        'class_multipliers': None,
        'review_conf_threshold': 0.45,
        'tfidf': word_vec,
    }, p)
    bundle = load_phobert_ml_bundle(str(p), extractor=ext, warmup=False)
    probs, pred = predict_phobert_ml_probs(bundle, ['pin trâu', 'máy lag'])
    assert probs.shape == (2, 5, 4) and np.allclose(probs.sum(-1), 1.0, atol=1e-6)
    assert pred.shape == (2, 5)
