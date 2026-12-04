import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.optimize import minimize
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from transformers import AutoModel

MAX_LEN = 256
MAX_LEN_ABSA = 128
PII_TOKENS = ['[PHONE]', '[ORDER_ID]', '[EMAIL]', '[URL]', '[PERSON]']
PII_SEED_PHRASES = {
    '[PHONE]': 'số điện_thoại',
    '[ORDER_ID]': 'mã đơn_hàng',
    '[EMAIL]': 'email',
    '[URL]': 'đường_dẫn',
    '[PERSON]': 'khách_hàng',
}


def _build_safe_strata(df: pd.DataFrame, min_count: int) -> pd.Series | None:
    sent = df['sentiment'].astype(str)
    if 'aspect_group' not in df.columns:
        vc = sent.value_counts()
        return sent if (vc >= 2).all() and len(vc) > 1 else None

    comb = sent + '_' + df['aspect_group'].astype(str)
    vc = comb.value_counts()
    rare = vc[vc < min_count].index
    strat = comb.where(~comb.isin(rare), sent)

    # Collapse any lone fallback sentiment stratum (< 2 samples) into sentiment-only
    vc2 = strat.value_counts()
    too_small = vc2[vc2 < 2].index
    if len(too_small) > 0:
        bad_sents = set(sent[strat.isin(too_small)])
        strat = strat.where(~sent.isin(bad_sents), sent)
        vc3 = strat.value_counts()
        if (vc3 < 2).any() or len(vc3) < 2:
            vc_s = sent.value_counts()
            return sent if (vc_s >= 2).all() and len(vc_s) > 1 else None
    return strat


def split_dev_three_way(
    df_dev: pd.DataFrame,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split Dev (~1,112 rows) into disjoint Eyeball (250), Calib (300), and Blackbox (rest/562)."""
    strat1 = _build_safe_strata(df_dev, min_count=3)
    df_eyeball, df_rest = train_test_split(
        df_dev, train_size=250, stratify=strat1, random_state=random_state
    )
    strat2 = _build_safe_strata(df_rest, min_count=2)
    df_calib, df_blackbox = train_test_split(
        df_rest, train_size=300, stratify=strat2, random_state=random_state
    )
    return df_eyeball, df_calib, df_blackbox


class ViSFDDataset(Dataset):
    """Tokenizes segmented text without padding so dynamic_collate_fn pads per batch."""

    def __init__(self, texts, tokenizer, sents=None, aspects=None, absa_targets=None, max_len: int = MAX_LEN):
        self.texts = list(texts)
        self.tokenizer = tokenizer
        self.sents = None if sents is None else list(sents)
        self.aspects = None if aspects is None else np.asarray(aspects, dtype=np.float32)
        self.absa_targets = None if absa_targets is None else np.asarray(absa_targets, dtype=np.int64)
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        enc = self.tokenizer(
            str(self.texts[idx]),
            max_length=self.max_len,
            padding=False,
            truncation=True,
            return_tensors='pt',
        )
        item = {
            'input_ids': enc['input_ids'].squeeze(0),
            'attention_mask': enc['attention_mask'].squeeze(0),
        }
        if self.sents is not None:
            item['sentiment'] = torch.tensor(int(self.sents[idx]), dtype=torch.long)
        if self.aspects is not None:
            item['aspects'] = torch.tensor(self.aspects[idx], dtype=torch.float32)
        if self.absa_targets is not None:
            item['absa'] = torch.tensor(self.absa_targets[idx], dtype=torch.long)
        return item


class PhoBertMultiTask(nn.Module):
    """Shared PhoBERT encoder with 3-class Sentiment head and 5-class Multi-Label Aspect head."""

    def __init__(self, model_name_or_dir: str = 'vinai/phobert-base-v2', config=None, dropout: float = 0.3):
        super().__init__()
        if config is not None:
            self.encoder = AutoModel.from_config(config)
        else:
            self.encoder = AutoModel.from_pretrained(model_name_or_dir)
        hidden = self.encoder.config.hidden_size
        self.drop = nn.Dropout(dropout)
        self.sent_head = nn.Linear(hidden, 3)
        self.asp_head = nn.Linear(hidden, 5)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls_vec = self.drop(out.last_hidden_state[:, 0, :])
        return self.sent_head(cls_vec), self.asp_head(cls_vec)


class PhoBertABSA(nn.Module):
    """Shared PhoBERT encoder with 5x4 True ABSA head (None, Negative, Neutral, Positive)."""

    def __init__(self, model_name_or_dir: str = 'vinai/phobert-base-v2', config=None, dropout: float = 0.2):
        super().__init__()
        if config is not None:
            self.encoder = AutoModel.from_config(config)
        else:
            self.encoder = AutoModel.from_pretrained(model_name_or_dir)
        hidden = self.encoder.config.hidden_size
        self.drop = nn.Dropout(dropout)
        self.absa_head = nn.Linear(hidden, 20)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls_vec = self.drop(out.last_hidden_state[:, 0, :])
        return self.absa_head(cls_vec).view(-1, 5, 4)


def init_semantic_pii_embeddings(encoder: nn.Module, tokenizer) -> dict[str, int]:
    """Register PII special tokens and initialize each embedding from its Vietnamese semantic phrase."""
    vocab = tokenizer.get_vocab()
    missing = [tok for tok in PII_TOKENS if tok not in vocab]
    if missing:
        tokenizer.add_tokens(missing, special_tokens=True)

    emb_layer = encoder.get_input_embeddings()
    if emb_layer.weight.shape[0] < len(tokenizer):
        encoder.resize_token_embeddings(len(tokenizer))
        emb_layer = encoder.get_input_embeddings()

    tok_ids = {}
    unk_id = tokenizer.unk_token_id
    with torch.no_grad():
        weight = emb_layer.weight
        for tok, phrase in PII_SEED_PHRASES.items():
            tok_id = tokenizer.convert_tokens_to_ids(tok)
            ref_ids = [i for i in tokenizer.encode(phrase, add_special_tokens=False) if i != unk_id]
            if not ref_ids:
                ref_ids = tokenizer.encode(phrase, add_special_tokens=False)
            if tok_id is not None and tok_id != unk_id and ref_ids:
                weight[tok_id].copy_(weight[ref_ids].mean(dim=0))
                tok_ids[tok] = tok_id
    return tok_ids


def dynamic_collate_fn(batch: list[dict], pad_id: int = 1, max_len: int = MAX_LEN) -> dict[str, torch.Tensor]:
    """Pad batch sequences dynamically up to max_len and stack available targets."""
    batch_max = min(max_len, max(torch.as_tensor(item['input_ids']).numel() for item in batch))
    ids_list, mask_list = [], []
    for item in batch:
        ids = torch.as_tensor(item['input_ids'], dtype=torch.long).reshape(-1)[:batch_max]
        mask = torch.as_tensor(item['attention_mask'], dtype=torch.long).reshape(-1)[:batch_max]
        pad_n = batch_max - ids.shape[0]
        if pad_n > 0:
            ids = torch.cat([ids, torch.full((pad_n,), pad_id, dtype=torch.long)])
            mask = torch.cat([mask, torch.zeros(pad_n, dtype=torch.long)])
        ids_list.append(ids)
        mask_list.append(mask)

    out = {
        'input_ids': torch.stack(ids_list),
        'attention_mask': torch.stack(mask_list),
    }
    if 'sentiment' in batch[0]:
        out['sentiment'] = torch.stack([torch.as_tensor(item['sentiment'], dtype=torch.long) for item in batch])
    if 'aspects' in batch[0]:
        out['aspects'] = torch.stack([torch.as_tensor(item['aspects'], dtype=torch.float32) for item in batch])
    if 'absa' in batch[0]:
        out['absa'] = torch.stack([torch.as_tensor(item['absa'], dtype=torch.long) for item in batch])
    return out


def _to_numpy(x) -> np.ndarray:
    if torch.is_tensor(x):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / exps.sum(axis=-1, keepdims=True)


def _sigmoid(logits: np.ndarray) -> np.ndarray:
    return np.where(
        logits >= 0,
        1.0 / (1.0 + np.exp(-np.clip(logits, -80.0, 80.0))),
        np.exp(np.clip(logits, -80.0, 80.0)) / (1.0 + np.exp(np.clip(logits, -80.0, 80.0))),
    )


class TemperatureScaler:
    """Post-hoc temperature scaling fitted on df_calib logits for sentiment and multi-label aspects."""

    def __init__(self, temp_sent: float = 1.0, temp_asp: float = 1.0):
        self.temp_sent = float(temp_sent)
        self.temp_asp = float(temp_asp)

    def fit(self, sent_logits, asp_logits, y_sent, y_aspects) -> 'TemperatureScaler':
        z_s = _to_numpy(sent_logits).astype(np.float64)
        y_s = _to_numpy(y_sent).astype(np.int64)
        z_a = _to_numpy(asp_logits).astype(np.float64)
        y_a = _to_numpy(y_aspects).astype(np.float64)

        def _nll_sent(t_arr):
            scaled = z_s / t_arr[0]
            shifted = scaled - scaled.max(axis=-1, keepdims=True)
            log_probs = shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))
            return float(-log_probs[np.arange(len(y_s)), y_s].mean())

        def _bce_asp(t_arr):
            x = z_a / t_arr[0]
            return float(np.mean(np.maximum(x, 0.0) - x * y_a + np.log1p(np.exp(-np.abs(x)))))

        res_s = minimize(_nll_sent, x0=[1.0], method='L-BFGS-B', bounds=[(0.05, 10.0)])
        res_a = minimize(_bce_asp, x0=[1.0], method='L-BFGS-B', bounds=[(0.05, 10.0)])
        self.temp_sent = round(float(res_s.x[0]), 6)
        self.temp_asp = round(float(res_a.x[0]), 6)
        return self

    def predict_probs(self, sent_logits, asp_logits) -> tuple[np.ndarray, np.ndarray]:
        z_s = _to_numpy(sent_logits).astype(np.float64) / self.temp_sent
        z_a = _to_numpy(asp_logits).astype(np.float64) / self.temp_asp
        return _softmax(z_s), _sigmoid(z_a)

    def to_dict(self) -> dict[str, float]:
        return {'temp_sent': self.temp_sent, 'temp_asp': self.temp_asp}

    @classmethod
    def from_dict(cls, data: dict) -> 'TemperatureScaler':
        return cls(temp_sent=data.get('temp_sent', 1.0), temp_asp=data.get('temp_asp', 1.0))


def tune_calib_thresholds(sent_probs, asp_probs, y_sent, y_aspects) -> dict[str, float]:
    """Tune aspect_threshold for multi-label macro F1 and low_conf_threshold balancing precision/FPR."""
    sp = _to_numpy(sent_probs)
    ap = _to_numpy(asp_probs)
    ys = _to_numpy(y_sent).astype(int)
    ya = _to_numpy(y_aspects).astype(int)

    best_asp_th, best_asp_f1 = 0.5, -1.0
    for th in np.round(np.arange(0.30, 0.71, 0.02), 2):
        f1 = f1_score(ya, (ap >= th).astype(int), average='macro', zero_division=0)
        if f1 > best_asp_f1 + 1e-9 or (abs(f1 - best_asp_f1) <= 1e-9 and abs(th - 0.5) < abs(best_asp_th - 0.5)):
            best_asp_th, best_asp_f1 = float(th), float(f1)

    sent_pred = sp.argmax(axis=-1)
    asp_pred = (ap >= best_asp_th).astype(int)
    is_error = (sent_pred != ys) | (asp_pred != ya).any(axis=-1)
    sent_conf = sp.max(axis=-1)
    asp_conf = ap.max(axis=-1)

    best_conf_th, best_score, best_prec, best_fpr = 0.55, -1e9, 0.0, 0.0
    n_ok = max(int((~is_error).sum()), 1)
    for th in np.round(np.arange(0.35, 0.76, 0.02), 2):
        flagged = (sent_conf < th) | (asp_conf < th)
        tp = int((flagged & is_error).sum())
        fp = int((flagged & ~is_error).sum())
        prec = tp / max(int(flagged.sum()), 1)
        fpr = fp / n_ok
        f1_err = f1_score(is_error, flagged, zero_division=0) if is_error.any() else 0.0
        score = f1_err - (0.5 * (fpr - 0.35) if fpr > 0.35 else 0.0) - 0.1 * fpr
        if score > best_score:
            best_conf_th, best_score, best_prec, best_fpr = float(th), float(score), float(prec), float(fpr)

    return {
        'aspect_threshold': round(best_asp_th, 4),
        'low_conf_threshold': round(best_conf_th, 4),
        'calib_aspect_macro_f1': round(best_asp_f1, 4),
        'calib_review_precision': round(best_prec, 4),
        'calib_review_fpr': round(best_fpr, 4),
    }


def multilabel_to_primary_aspect(asp_probs, threshold: float = 0.5) -> np.ndarray:
    """Return highest-scoring active aspect >= threshold, falling back to argmax when all < threshold."""
    ap = _to_numpy(asp_probs)
    active = ap >= threshold
    masked = np.where(active, ap, -1.0)
    return np.where(active.any(axis=-1), masked.argmax(axis=-1), ap.argmax(axis=-1))


def compute_absa_class_weights(y_train_5x4, power: float = 0.5) -> torch.Tensor:
    """Compute smoothed inverse-frequency class weights (5, 4) normalized to mean=1 per aspect."""
    y = np.asarray(y_train_5x4, dtype=np.int64)
    weights = np.ones((5, 4), dtype=np.float32)
    n = len(y)
    for j in range(5):
        cnt = np.bincount(y[:, j], minlength=4).astype(np.float64)
        w = (n / np.maximum(4.0 * cnt, 1.0)) ** power
        w = np.where(cnt > 0, w, 0.0)
        if w.sum() > 0:
            w = w / (w[cnt > 0].mean())
        weights[j] = w.astype(np.float32)
    return torch.tensor(weights, dtype=torch.float32)


class ABSATemperatureScaler:
    """Post-hoc temperature scaling fitted independently for 5 ABSA heads (T_0..T_4) on df_calib."""

    def __init__(self, temps: list[float] | None = None):
        vals = [1.0] * 5 if temps is None else [float(t) for t in temps]
        if len(vals) != 5 or any(t <= 0 or not np.isfinite(t) for t in vals):
            raise ValueError(f'temps phải gồm đúng 5 số dương hữu hạn, nhận {vals}')
        self.temps = vals

    def fit(self, absa_logits, y_absa) -> 'ABSATemperatureScaler':
        z = _to_numpy(absa_logits).astype(np.float64)
        y = _to_numpy(y_absa).astype(np.int64)
        idx = np.arange(len(y))
        fitted = []
        for j in range(5):
            zj, yj = z[:, j, :], y[:, j]

            def _nll(t_arr):
                sc = zj / t_arr[0]
                sh = sc - sc.max(axis=-1, keepdims=True)
                lp = sh - np.log(np.exp(sh).sum(axis=-1, keepdims=True))
                return float(-lp[idx, yj].mean())

            res = minimize(_nll, x0=[1.0], method='L-BFGS-B', bounds=[(0.05, 10.0)])
            fitted.append(round(float(res.x[0]), 6))
        self.temps = fitted
        return self

    def predict_probs(self, absa_logits) -> np.ndarray:
        z = _to_numpy(absa_logits).astype(np.float64)
        squeeze = False
        if z.ndim == 2 and z.shape == (5, 4):
            z = z[np.newaxis, :, :]
            squeeze = True
        if z.ndim != 3 or z.shape[1:] != (5, 4):
            raise ValueError(f'absa_logits phải có shape (N, 5, 4) hoặc (5, 4), nhận {z.shape}')
        probs = np.empty_like(z, dtype=np.float64)
        for j in range(5):
            probs[:, j, :] = _softmax(z[:, j, :] / self.temps[j])
        return probs[0] if squeeze else probs

    def to_dict(self) -> dict:
        return {'temps': self.temps}

    @classmethod
    def from_dict(cls, data: dict) -> 'ABSATemperatureScaler':
        return cls(temps=data.get('temps', [1.0] * 5))


def load_phobert_absa_mmap(save_dir: str, dropout: float = 0.2, warmup: bool = True) -> dict | None:
    """Nạp PhoBertABSA v4 offline zero-copy (meta + mmap + strict=True) dùng chung cho NB06 & FastAPI."""
    import json
    import os
    from transformers import AutoConfig, AutoTokenizer

    weights_p = os.path.join(save_dir, 'phobert_absa_best.pt')
    calib_p = os.path.join(save_dir, 'calibration.json')
    if not (os.path.exists(weights_p) and os.path.exists(calib_p)):
        return None
    tok = AutoTokenizer.from_pretrained(save_dir)
    cfg = AutoConfig.from_pretrained(save_dir)
    cfg.vocab_size = len(tok)
    with torch.device('meta'):
        model = PhoBertABSA(config=cfg, dropout=dropout)
    sd = torch.load(weights_p, map_location='cpu', mmap=True, weights_only=True)
    model.load_state_dict(sd, strict=True, assign=True)
    emb = model.encoder.embeddings
    emb.position_ids = torch.arange(cfg.max_position_embeddings, dtype=torch.long).expand((1, -1))
    emb.token_type_ids = torch.zeros(emb.position_ids.size(), dtype=torch.long)
    # Kiểm chứng 0 meta tensor còn sót (ngăn lỗi đặt nhầm file .pt v3)
    meta_left = [n for n, t in list(model.named_parameters()) + list(model.named_buffers()) if t.device.type == 'meta']
    if meta_left:
        raise RuntimeError(f'Còn meta tensor chưa nạp: {meta_left[:5]}')
    model.eval()
    with open(calib_p, encoding='utf-8') as f:
        c_info = json.load(f)
    scaler = ABSATemperatureScaler.from_dict(c_info)
    if warmup:
        w_enc = tok(['Máy dùng tốt pin khoẻ'], padding=True, truncation=True, max_length=MAX_LEN_ABSA, return_tensors='pt')
        with torch.no_grad():
            _ = model(w_enc['input_ids'], w_enc['attention_mask'])
    return {
        'model': model,
        'tokenizer': tok,
        'scaler': scaler,
        'review_conf_threshold': float(c_info['review_conf_threshold']),
    }


def _l2_normalize_rows(arr: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.maximum(norms, 1e-12)


class FrozenPhoBertExtractor:
    """Đóng băng hoàn toàn vinai/phobert-base-v2 (0 fine-tune) chỉ để trích xuất đặc trưng 768 chiều cho ML cổ điển."""

    def __init__(self, model_name: str = 'vinai/phobert-base-v2', max_len: int = MAX_LEN_ABSA, warmup: bool = True):
        from transformers import AutoModel, AutoTokenizer

        self.model_name = model_name
        self.max_len = int(max_len)
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
            self.encoder = AutoModel.from_pretrained(model_name, add_pooling_layer=False, local_files_only=True)
        except Exception:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.encoder = AutoModel.from_pretrained(model_name, add_pooling_layer=False)

        # Khởi tạo trung bình ngữ nghĩa tĩnh cho 5 thẻ PII (không huấn luyện, không cập nhật gradient)
        init_semantic_pii_embeddings(self.encoder, self.tokenizer)
        for p in self.encoder.parameters():
            p.requires_grad = False
        self.encoder.eval()

        if warmup:
            self.extract(['Máy dùng tốt pin khoẻ'], batch_size=1, pooling='mean_last4')

    def extract(
        self,
        texts,
        batch_size: int = 64,
        pooling: str = 'mean_last4',
        return_all: bool = False,
        progress_every: int = 0,
    ) -> np.ndarray | dict[str, np.ndarray]:
        """Trích xuất embedding 768d chuẩn hóa L2 bằng length-sorted batching dưới torch.inference_mode()."""
        seq = ['' if (t is None or (isinstance(t, float) and t != t)) else str(t) for t in texts]
        n = len(seq)
        if n == 0:
            empty = np.empty((0, 768), dtype=np.float32)
            return {'mean_last4': empty, 'mean_last1': empty, 'cls_last1': empty} if return_all else empty

        order = sorted(range(n), key=lambda i: len(seq[i]))
        sorted_texts = [seq[i] for i in order]

        need_m4 = return_all or pooling in ('mean_last4', 'mean_max', 'mean4_max1')
        need_m1 = return_all or pooling in ('mean_last1', 'mean_max')
        need_mx = return_all or pooling in ('max_last1', 'mean_max', 'mean4_max1')
        need_cls = return_all or pooling == 'cls_last1'

        out_m4 = np.empty((n, 768), dtype=np.float32) if need_m4 else None
        out_m1 = np.empty((n, 768), dtype=np.float32) if need_m1 else None
        out_mx = np.empty((n, 768), dtype=np.float32) if need_mx else None
        out_cls = np.empty((n, 768), dtype=np.float32) if need_cls else None

        with torch.inference_mode():
            for start in range(0, n, batch_size):
                end = min(start + batch_size, n)
                enc = self.tokenizer(
                    sorted_texts[start:end],
                    padding=True,
                    truncation=True,
                    max_length=self.max_len,
                    return_tensors='pt',
                )
                out = self.encoder(
                    input_ids=enc['input_ids'],
                    attention_mask=enc['attention_mask'],
                    output_hidden_states=need_m4,
                )
                mask = enc['attention_mask'].unsqueeze(-1).to(torch.float32)
                denom = mask.sum(dim=1).clamp(min=1.0)
                h1 = out.last_hidden_state

                if out_m4 is not None:
                    h4 = torch.stack(out.hidden_states[-4:], dim=0).mean(dim=0)
                    out_m4[start:end] = ((h4 * mask).sum(dim=1) / denom).cpu().numpy()
                if out_m1 is not None:
                    out_m1[start:end] = ((h1 * mask).sum(dim=1) / denom).cpu().numpy()
                if out_mx is not None:
                    # Masked max-pooling: loại padding bằng -1e4 để giữ đỉnh tín hiệu cục bộ cho ABSA
                    h1_masked = h1.masked_fill(mask == 0, -1e4)
                    out_mx[start:end] = h1_masked.max(dim=1).values.cpu().numpy()
                if out_cls is not None:
                    out_cls[start:end] = h1[:, 0, :].cpu().numpy()

                if progress_every and (end % progress_every < batch_size or end == n):
                    print(f'  Extracted {end}/{n} ({end / n * 100:.1f}%)', flush=True)

        inv = np.empty(n, dtype=np.int64)
        inv[order] = np.arange(n)

        if return_all:
            return {
                'mean_last4': _l2_normalize_rows(out_m4[inv]),
                'mean_last1': _l2_normalize_rows(out_m1[inv]),
                'max_last1': _l2_normalize_rows(out_mx[inv]),
                'cls_last1': _l2_normalize_rows(out_cls[inv]),
            }
        if pooling == 'mean_last4':
            return _l2_normalize_rows(out_m4[inv])
        if pooling == 'mean_last1':
            return _l2_normalize_rows(out_m1[inv])
        if pooling == 'max_last1':
            return _l2_normalize_rows(out_mx[inv])
        if pooling == 'cls_last1':
            return _l2_normalize_rows(out_cls[inv])
        if pooling == 'mean_max':
            return np.hstack([_l2_normalize_rows(out_m1[inv]), _l2_normalize_rows(out_mx[inv])])
        if pooling == 'mean4_max1':
            return np.hstack([_l2_normalize_rows(out_m4[inv]), _l2_normalize_rows(out_mx[inv])])
        raise ValueError(f'pooling không hợp lệ: {pooling}')

    def extract_aspect(
        self,
        texts: list[str],
        batch_size: int = 32,
        progress_every: int = 0,
    ) -> dict[str, np.ndarray]:
        """Trích xuất vector toàn câu + 5 vector pooling theo mệnh đề trong đúng 1 lượt forward đóng băng."""
        from src.aspect_features import LEXICONS_SEG, extract_aspect_pooled

        return extract_aspect_pooled(
            self.tokenizer,
            self.encoder,
            texts,
            lexicons=LEXICONS_SEG,
            max_len=self.max_len,
            batch_size=batch_size,
            progress_every=progress_every,
        )


_CONTRAST_CUES = (
    'nhưng', 'tuy_nhiên', 'tuy nhiên', 'chỉ_tiếc', 'chỉ tiếc', 'mỗi_tội', 'mỗi tội',
    'có_điều', 'có điều', 'nhược_điểm', 'khuyết_điểm', 'tiếc_là', 'trừ_việc', 'nhưng_mà',
)
_NEGATION_CUES = ('không', 'chưa', 'chẳng', 'chả', 'kém', 'hơi', 'ít', 'thiếu', 'mất', 'lỗi')
_POS_WORDS = (
    'tốt', 'đẹp', 'mượt', 'nhanh', 'ổn', 'ok', 'trâu', 'khỏe', 'khoẻ', 'rẻ', 'hợp_lý',
    'nhiệt_tình', 'hài_lòng', 'tuyệt_vời', 'xịn', 'ngon', 'êm', 'nét', 'sắc_nét', 'thích',
    'đáng', 'chắc_chắn', 'sang', 'gọn', 'nhẹ', 'yêu_thích', 'tốt_đẹp', 'chuẩn',
)
_NEG_WORDS = (
    'tệ', 'chán', 'lag', 'đơ', 'giật', 'nóng', 'tụt', 'hao', 'yếu', 'mờ', 'xấu', 'lỗi',
    'chậm', 'đắt', 'mắc', 'kém', 'hỏng', 'hư', 'sọc', 'ám', 'rè', 'nhỏ', 'thất_vọng',
    'tức_giận', 'bực', 'khó_chịu', 'treo', 'sập', 'tắt_nguồn', 'rớt', 'văng', 'loạn',
    'nhanh_hết', 'chai', 'phồng', 'chói', 'tối', 'nhòe', 'trầy', 'xước', 'hở', 'ọp_ẹp',
)
_NEU_WORDS = (
    'tạm', 'tạm_ổn', 'bình_thường', 'tương_đối', 'chấp_nhận', 'trung_bình', 'khá',
    'cũng_được', 'đủ_dùng', 'tạm_được', 'cơ_bản', 'tùy', 'chưa_rõ',
)
_ASPECT_LEXICONS = (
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


def extract_domain_features(seg_texts: list[str]) -> np.ndarray:
    """Trích xuất 30 đặc trưng cấu trúc câu, chuyển ý 'nhưng', phủ định và từ điển 5 khía cạnh (0 leakage)."""
    n = len(seg_texts)
    feats = np.zeros((n, 30), dtype=np.float32)
    for i, raw in enumerate(seg_texts):
        s = '' if raw is None else str(raw).lower()
        toks = s.split()
        n_tok = len(toks)
        tok_set = set(toks)

        # 0..4: Độ dài & dấu câu
        feats[i, 0] = np.log1p(n_tok) / 5.0
        feats[i, 1] = np.log1p(len(s)) / 6.0
        feats[i, 2] = min(s.count('!'), 5) / 5.0
        feats[i, 3] = min(s.count('?'), 5) / 5.0
        feats[i, 4] = min(s.count(',') + s.count('.'), 10) / 10.0

        # 5..9: Chuyển ý & phủ định & cực tính toàn câu
        has_contrast = 0.0
        split_pos = -1
        for cue in _CONTRAST_CUES:
            pos = s.find(cue)
            if pos >= 0:
                has_contrast = 1.0
                if split_pos < 0 or pos < split_pos:
                    split_pos = pos
        feats[i, 5] = has_contrast
        feats[i, 6] = min(sum(1 for t in toks if t in _NEGATION_CUES), 5) / 5.0
        pos_all = sum(1 for t in toks if t in _POS_WORDS)
        neg_all = sum(1 for t in toks if t in _NEG_WORDS)
        neu_all = sum(1 for t in toks if t in _NEU_WORDS)
        feats[i, 7] = min(pos_all, 8) / 8.0
        feats[i, 8] = min(neg_all, 8) / 8.0
        feats[i, 9] = min(neu_all, 5) / 5.0

        # 10..14: Tín hiệu vế sau 'nhưng/tuy nhiên' & tỷ số khen/chê
        if split_pos >= 0:
            after_toks = s[split_pos:].split()
            feats[i, 10] = len(after_toks) / max(n_tok, 1)
            feats[i, 11] = min(sum(1 for t in after_toks if t in _POS_WORDS), 5) / 5.0
            feats[i, 12] = min(sum(1 for t in after_toks if t in _NEG_WORDS), 5) / 5.0
            feats[i, 13] = min(sum(1 for t in after_toks if t in _NEU_WORDS), 3) / 3.0
        feats[i, 14] = (pos_all - neg_all) / max(pos_all + neg_all, 1)

        # 15..29: 5 khía cạnh × 3 đặc trưng (tần suất từ khóa, khớp sau vế đối lập, mật độ chuẩn hóa)
        after_set = set(s[split_pos:].split()) if split_pos >= 0 else set()
        for j, lex in enumerate(_ASPECT_LEXICONS):
            hits = sum(1 for t in toks if t in lex)
            after_hits = sum(1 for t in after_set if t in lex) if after_set else 0
            feats[i, 15 + 3 * j] = min(hits, 6) / 6.0
            feats[i, 15 + 3 * j + 1] = 1.0 if after_hits > 0 else 0.0
            feats[i, 15 + 3 * j + 2] = 1.0 if any(k in tok_set for k in lex) else 0.0
    return feats


def build_hybrid_features(
    emb: np.ndarray,
    X_tfidf,
    emb_weight: float = 1.0,
    X_char_tfidf=None,
    char_weight: float = 1.0,
    X_domain: np.ndarray | None = None,
    domain_weight: float = 0.5,
):
    """Ghép đặc trưng PhoBERT đóng băng (768d hoặc 1536d) + Word/Char TF-IDF + Domain Features cho ML cổ điển."""
    from scipy.sparse import csr_matrix, hstack

    emb_arr = np.asarray(emb, dtype=np.float32)
    if emb_arr.ndim == 1:
        emb_arr = emb_arr.reshape(1, -1)
    blocks = [csr_matrix(emb_arr * float(emb_weight))]
    if X_tfidf is not None:
        blocks.append(X_tfidf)
    if X_char_tfidf is not None:
        blocks.append(X_char_tfidf * float(char_weight))
    if X_domain is not None:
        dom_arr = np.asarray(X_domain, dtype=np.float32)
        if dom_arr.ndim == 1:
            dom_arr = dom_arr.reshape(1, -1)
        blocks.append(csr_matrix(dom_arr * float(domain_weight)))
    if len(blocks) == 1:
        return emb_arr
    return hstack(blocks, format='csr')


def predict_ml_absa_logits(models_5: list, X) -> np.ndarray:
    """Trả về ma trận điểm thô (N, 5, 4) cho mọi họ ML cổ điển (LogisticRegression, LinearSVC, LightGBM, XGBoost, CatBoost)."""
    logits_list = []
    for clf in models_5:
        if hasattr(clf, 'decision_function'):
            sc = np.asarray(clf.decision_function(X), dtype=np.float64)
            if sc.ndim == 1:
                sc = np.column_stack([-sc, sc])
        else:
            probs = np.clip(np.asarray(clf.predict_proba(X), dtype=np.float64), 1e-7, 1.0)
            sc = np.log(probs)
        logits_list.append(sc)
    return np.stack(logits_list, axis=1)


def predict_two_stage_probs(stage1_det_5: list, stage2_pol_5: list, X) -> np.ndarray:
    """Suy diễn xác suất 5×4 theo mô hình 2-Stage Hierarchical ML: P(0)=1-p_det, P(c)=p_det*P(pol=c|det)."""
    n = X.shape[0]
    probs = np.zeros((n, 5, 4), dtype=np.float64)
    for j in range(5):
        m1 = stage1_det_5[j]
        if hasattr(m1, 'predict_proba'):
            p_det = np.asarray(m1.predict_proba(X)[:, 1], dtype=np.float64)
        else:
            sc1 = np.asarray(m1.decision_function(X), dtype=np.float64)
            p_det = 1.0 / (1.0 + np.exp(-np.clip(sc1, -30.0, 30.0)))

        m2 = stage2_pol_5[j]
        if hasattr(m2, 'predict_proba'):
            p_pol = np.asarray(m2.predict_proba(X), dtype=np.float64)
        else:
            sc2 = np.asarray(m2.decision_function(X), dtype=np.float64)
            p_pol = _softmax(sc2)

        probs[:, j, 0] = 1.0 - p_det
        probs[:, j, 1:4] = p_det[:, np.newaxis] * p_pol
    return np.clip(probs, 1e-7, 1.0)


def apply_class_multipliers(probs: np.ndarray, multipliers: np.ndarray | None) -> np.ndarray:
    """Áp hệ số điều chỉnh lớp (5, 4) học trên Train OOF và chuẩn hóa lại tổng xác suất về 1."""
    if multipliers is None:
        return probs
    mult = np.asarray(multipliers, dtype=np.float64)
    adj = np.clip(probs, 1e-7, 1.0) * mult[np.newaxis, :, :]
    return adj / np.maximum(adj.sum(axis=-1, keepdims=True), 1e-12)


def load_phobert_ml_bundle(
    bundle_path: str,
    extractor: FrozenPhoBertExtractor | None = None,
    warmup: bool = True,
    bge_encoder=None,
) -> dict | None:
    """Nạp gói mô hình Máy học (Frozen PhoBERT/bge-m3 Feature Extractor + Classical ML 5x4 + Calibration) cho NB06 & FastAPI."""
    import os
    import joblib

    if not os.path.exists(bundle_path):
        return None
    bundle = joblib.load(bundle_path)
    ext = extractor if extractor is not None else FrozenPhoBertExtractor(
        model_name=bundle.get('backbone', 'vinai/phobert-base-v2'),
        max_len=int(bundle.get('max_len', MAX_LEN_ABSA)),
        warmup=warmup,
    )
    out = {
        'extractor': ext,
        'tfidf': bundle.get('tfidf'),
        'char_tfidf': bundle.get('char_tfidf'),
        'use_domain': bool(bundle.get('use_domain', False)),
        'feature_mode': bundle['feature_mode'],
        'pooling': bundle.get('pooling', 'mean_last1'),
        'emb_weight': float(bundle.get('emb_weight', 2.0)),
        'char_weight': float(bundle.get('char_weight', 1.0)),
        'domain_weight': float(bundle.get('domain_weight', 0.5)),
        'family': bundle['family'],
        'model_name': bundle.get('model_name', 'FrozenPhoBERT_ML_Ensemble'),
        'review_conf_threshold': float(bundle['review_conf_threshold']),
        'temps': list(bundle['temps']),
        'scaler': ABSATemperatureScaler.from_dict({'temps': bundle['temps']}),
        'class_multipliers': bundle.get('class_multipliers'),
    }
    if bundle.get('architecture') in ('stacking_v43', 'stacking_v44'):
        arch = bundle['architecture']
        out['architecture'] = arch
        out['l1_lr'] = bundle['l1_lr']
        out['l1_svc'] = bundle['l1_svc']
        out['l1_svc_scaler'] = ABSATemperatureScaler.from_dict({'temps': bundle['l1_svc_temps']})
        out['l1_h2_det'] = bundle.get('l1_h2_det')
        out['l1_h2_pol'] = bundle.get('l1_h2_pol')
        out['l1_gbdt'] = bundle.get('l1_gbdt')
        out['svd_gbdt'] = bundle.get('svd_gbdt')
        out['l1_sem'] = bundle.get('l1_sem')
        out['l1_lex'] = bundle.get('l1_lex')
        out['l1_lex_scaler'] = (
            ABSATemperatureScaler.from_dict({'temps': bundle['l1_lex_temps']})
            if 'l1_lex_temps' in bundle else None
        )
        out['meta_feature_mode'] = bundle.get('meta_feature_mode', 'prob')
        out['meta_models'] = bundle['meta_models']
        out['blend_weights'] = bundle.get('blend_weights')
        if arch == 'stacking_v44':
            out['mode'] = bundle.get('mode', 'fast')
            out['l1_order'] = list(bundle['l1_order'])
            out['l1_pho_aspect'] = bundle.get('l1_pho_aspect')
            out['pho_aspect_cfg'] = bundle.get('pho_aspect_cfg', {'emb_weight': 1.2, 'domain_weight': 0.4})
            out['l1_bge_sem'] = bundle.get('l1_bge_sem')
            out['l1_bge_aspect'] = bundle.get('l1_bge_aspect')
            out['bge_aspect_cfg'] = bundle.get('bge_aspect_cfg', {'emb_weight': 1.2, 'domain_weight': 0.4})
            out['l1_pho_prompt'] = bundle.get('l1_pho_prompt')
            out['l1_bge_prompt'] = bundle.get('l1_bge_prompt')
            out['prompt_max_len'] = int(bundle.get('prompt_max_len', 160))
            if out['mode'] == 'accurate':
                if bge_encoder is not None:
                    out['bge'] = bge_encoder
                else:
                    from src.aspect_features import LEXICONS_RAW, FrozenEncoder
                    out['bge'] = FrozenEncoder(
                        bundle.get('bge_model_name', 'BAAI/bge-m3'),
                        max_len=int(bundle.get('bge_max_len', MAX_LEN_ABSA)),
                        lexicons=LEXICONS_RAW,
                    )
    elif 'lr_models' in bundle and 'svc_models' in bundle:
        out['architecture'] = 'soft_voting_v42'
        out['lr_models'] = bundle['lr_models']
        out['svc_models'] = bundle['svc_models']
        out['lr_scaler'] = ABSATemperatureScaler.from_dict({'temps': bundle['lr_temps']})
        out['svc_scaler'] = ABSATemperatureScaler.from_dict({'temps': bundle['svc_temps']})
        out['alpha'] = float(bundle.get('alpha', 0.5))
    else:
        out['architecture'] = 'single'
        out['models'] = bundle['models']
    return out


def predict_phobert_ml_probs(
    bundle: dict,
    seg_texts: list[str],
    batch_size: int = 32,
    precomputed_emb: np.ndarray | None = None,
    clean_texts: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Suy diễn xác suất 5x4 đã hiệu chuẩn bằng Frozen PhoBERT/bge-m3 Feature Extractor + Classical ML."""
    arch = bundle.get('architecture', 'single')
    if arch == 'stacking_v44':
        from scipy.sparse import csr_matrix, hstack
        from src.aspect_features import LEXICONS_SEG, aspect_clause_texts, build_aspect_view

        if bundle.get('mode') == 'accurate' and clean_texts is None:
            raise ValueError('Chế độ accurate yêu cầu truyền clean_texts.')

        pho_res = bundle['extractor'].extract_aspect(seg_texts, batch_size=batch_size)
        emb = np.hstack([pho_res['mean'], pho_res['max']])
        X_dom = extract_domain_features(seg_texts) if bundle.get('use_domain') else np.zeros((len(seg_texts), 0), dtype=np.float32)
        X_tf = bundle['tfidf'].transform(seg_texts)
        X_ch = bundle['char_tfidf'].transform(seg_texts) if bundle.get('char_tfidf') is not None else None
        X = build_hybrid_features(
            emb, X_tf,
            emb_weight=bundle['emb_weight'],
            X_char_tfidf=X_ch,
            char_weight=bundle.get('char_weight', 1.0),
            X_domain=X_dom if bundle.get('use_domain') else None,
            domain_weight=bundle.get('domain_weight', 0.5),
        )

        l1_order = bundle['l1_order']
        need_clauses = ('pho_aspect' in l1_order) or ('bge_aspect' in l1_order)
        X_cl_list = None
        if need_clauses:
            clause_rows = [aspect_clause_texts(t, LEXICONS_SEG) for t in seg_texts]
            X_cl_list = [bundle['tfidf'].transform([row[j] for row in clause_rows]) for j in range(5)]

        bge_res = None
        if bundle.get('mode') == 'accurate' and bundle.get('bge') is not None and (
            'bge_sem' in l1_order or 'bge_aspect' in l1_order
        ):
            clean_low = ['' if t is None else str(t).lower() for t in clean_texts]
            bge_res = bundle['bge'].extract_aspect(clean_low, batch_size=batch_size)

        def _fmt_meta(p_arr: np.ndarray) -> np.ndarray:
            if bundle.get('meta_feature_mode') == 'logit':
                return np.log(np.clip(p_arr, 1e-4, 1.0 - 1e-4)).reshape(len(seg_texts), -1)
            return p_arr.reshape(len(seg_texts), -1)

        l1_blocks = []
        for view_name in l1_order:
            if view_name == 'lr':
                p = np.stack([m.predict_proba(X) for m in bundle['l1_lr']], axis=1)
            elif view_name == 'svc':
                p = bundle['l1_svc_scaler'].predict_probs(predict_ml_absa_logits(bundle['l1_svc'], X))
            elif view_name == 'h2':
                p = predict_two_stage_probs(bundle['l1_h2_det'], bundle['l1_h2_pol'], X)
            elif view_name == 'gbdt':
                X_gb = np.hstack([
                    bundle['svd_gbdt']['emb'].transform(emb).astype(np.float32),
                    bundle['svd_gbdt']['tf'].transform(X_tf).astype(np.float32),
                    X_dom,
                ])
                p = np.stack([m.predict_proba(X_gb) for m in bundle['l1_gbdt']], axis=1)
            elif view_name == 'sem':
                p = np.stack([m.predict_proba(emb) for m in bundle['l1_sem']], axis=1)
            elif view_name == 'lex':
                lex_parts = [X_tf]
                if X_ch is not None:
                    lex_parts.append(X_ch * float(bundle.get('char_weight', 0.8)))
                if bundle.get('use_domain'):
                    lex_parts.append(csr_matrix(X_dom * float(bundle.get('domain_weight', 0.4))))
                X_lex = hstack(lex_parts, format='csr')
                p = bundle['l1_lex_scaler'].predict_probs(predict_ml_absa_logits(bundle['l1_lex'], X_lex))
            elif view_name == 'pho_aspect':
                cfg = bundle.get('pho_aspect_cfg', {'emb_weight': 1.2, 'domain_weight': 0.4})
                p = np.stack([
                    bundle['l1_pho_aspect'][j].predict_proba(
                        build_aspect_view(
                            j, pho_res['aspect'], pho_res['aspect_mask'], pho_res['mean'],
                            X_cl_list[j], X_dom,
                            emb_weight=cfg['emb_weight'], domain_weight=cfg['domain_weight'],
                        )
                    )
                    for j in range(5)
                ], axis=1)
            elif view_name == 'bge_sem':
                E_bge = np.hstack([bge_res['cls'], bge_res['mean']])
                p = np.stack([m.predict_proba(E_bge) for m in bundle['l1_bge_sem']], axis=1)
            elif view_name == 'bge_aspect':
                cfg = bundle.get('bge_aspect_cfg', {'emb_weight': 1.2, 'domain_weight': 0.4})
                p = np.stack([
                    bundle['l1_bge_aspect'][j].predict_proba(
                        build_aspect_view(
                            j, bge_res['aspect'], bge_res['aspect_mask'], bge_res['mean'],
                            X_cl_list[j], X_dom,
                            emb_weight=cfg['emb_weight'], domain_weight=cfg['domain_weight'],
                        )
                    )
                    for j in range(5)
                ], axis=1)
            else:
                raise ValueError(f'Không nhận diện được Level-1 view "{view_name}" trong stacking_v44.')
            l1_blocks.append(_fmt_meta(p))

        if bundle.get('use_domain'):
            l1_blocks.append(X_dom)
        Z_meta = np.hstack(l1_blocks)
        meta_logits = predict_ml_absa_logits(bundle['meta_models'], Z_meta)
        probs = bundle['scaler'].predict_probs(meta_logits)
        probs_adj = apply_class_multipliers(probs, bundle.get('class_multipliers'))
        return probs_adj, probs_adj.argmax(axis=-1).astype(int)

    emb = (
        precomputed_emb
        if precomputed_emb is not None
        else bundle['extractor'].extract(seg_texts, batch_size=batch_size, pooling=bundle['pooling'])
    )
    X_dom = extract_domain_features(seg_texts) if bundle.get('use_domain') else None
    if bundle['feature_mode'] == 'hybrid_tfidf':
        X_tf = bundle['tfidf'].transform(seg_texts)
        X_ch = bundle['char_tfidf'].transform(seg_texts) if bundle.get('char_tfidf') is not None else None
        X = build_hybrid_features(
            emb, X_tf,
            emb_weight=bundle['emb_weight'],
            X_char_tfidf=X_ch,
            char_weight=bundle.get('char_weight', 1.0),
            X_domain=X_dom,
            domain_weight=bundle.get('domain_weight', 0.5),
        )
    else:
        X = emb

    if arch == 'stacking_v43':
        def _fmt_meta(p_arr: np.ndarray) -> np.ndarray:
            if bundle.get('meta_feature_mode') == 'logit':
                return np.log(np.clip(p_arr, 1e-4, 1.0 - 1e-4)).reshape(len(seg_texts), -1)
            return p_arr.reshape(len(seg_texts), -1)

        p_lr = np.stack([m.predict_proba(X) for m in bundle['l1_lr']], axis=1)
        p_svc = bundle['l1_svc_scaler'].predict_probs(predict_ml_absa_logits(bundle['l1_svc'], X))
        l1_blocks = [_fmt_meta(p_lr), _fmt_meta(p_svc)]
        if bundle.get('l1_h2_det') is not None and bundle.get('l1_h2_pol') is not None:
            p_h2 = predict_two_stage_probs(bundle['l1_h2_det'], bundle['l1_h2_pol'], X)
            l1_blocks.append(_fmt_meta(p_h2))
        if bundle.get('l1_gbdt') is not None and bundle.get('svd_gbdt') is not None:
            X_gb = np.hstack([
                bundle['svd_gbdt']['emb'].transform(emb).astype(np.float32),
                bundle['svd_gbdt']['tf'].transform(X_tf).astype(np.float32),
                X_dom if X_dom is not None else np.zeros((len(seg_texts), 0), dtype=np.float32),
            ])
            p_gb = np.stack([m.predict_proba(X_gb) for m in bundle['l1_gbdt']], axis=1)
            l1_blocks.append(_fmt_meta(p_gb))
        if bundle.get('l1_sem') is not None:
            p_sem = np.stack([m.predict_proba(emb) for m in bundle['l1_sem']], axis=1)
            l1_blocks.append(_fmt_meta(p_sem))
        if bundle.get('l1_lex') is not None and bundle.get('l1_lex_scaler') is not None:
            from scipy.sparse import csr_matrix, hstack
            lex_parts = [X_tf]
            if X_ch is not None:
                lex_parts.append(X_ch * float(bundle.get('char_weight', 0.8)))
            if X_dom is not None:
                lex_parts.append(csr_matrix(X_dom * float(bundle.get('domain_weight', 0.4))))
            X_lex = hstack(lex_parts, format='csr')
            p_lex = bundle['l1_lex_scaler'].predict_probs(predict_ml_absa_logits(bundle['l1_lex'], X_lex))
            l1_blocks.append(_fmt_meta(p_lex))
        if X_dom is not None:
            l1_blocks.append(X_dom)
        Z_meta = np.hstack(l1_blocks)
        meta_logits = predict_ml_absa_logits(bundle['meta_models'], Z_meta)
        probs = bundle['scaler'].predict_probs(meta_logits)
    elif arch == 'soft_voting_v42' or ('lr_models' in bundle and 'svc_models' in bundle):
        p_lr = bundle['lr_scaler'].predict_probs(predict_ml_absa_logits(bundle['lr_models'], X))
        p_svc = bundle['svc_scaler'].predict_probs(predict_ml_absa_logits(bundle['svc_models'], X))
        alpha = bundle['alpha']
        probs_raw = alpha * p_lr + (1.0 - alpha) * p_svc
        probs = bundle['scaler'].predict_probs(np.log(np.clip(probs_raw, 1e-7, 1.0)))
    else:
        probs = bundle['scaler'].predict_probs(predict_ml_absa_logits(bundle['models'], X))

    probs_adj = apply_class_multipliers(probs, bundle.get('class_multipliers'))
    return probs_adj, probs_adj.argmax(axis=-1).astype(int)


def tune_absa_calib_threshold(absa_probs, y_absa, review_budget: float = 0.15) -> dict[str, float]:
    """Tune low_conf_threshold on min_j(max_c P(absa_j == c)) using df_calib."""
    ap = _to_numpy(absa_probs)
    ya = _to_numpy(y_absa).astype(int)
    pred = ap.argmax(axis=-1)
    is_error = (pred != ya).any(axis=-1)
    min_conf = ap.max(axis=-1).min(axis=-1)

    best_th, best_score, best_prec, best_fpr = 0.55, -1e9, 0.0, 0.0
    n_ok = max(int((~is_error).sum()), 1)
    for th in np.round(np.arange(0.35, 0.86, 0.02), 2):
        flagged = min_conf < th
        tp = int((flagged & is_error).sum())
        fp = int((flagged & ~is_error).sum())
        prec = tp / max(int(flagged.sum()), 1)
        fpr = fp / n_ok
        f1_err = f1_score(is_error, flagged, zero_division=0) if is_error.any() else 0.0
        score = f1_err - (0.5 * (fpr - 0.35) if fpr > 0.35 else 0.0) - 0.1 * fpr
        if score > best_score:
            best_th, best_score, best_prec, best_fpr = float(th), float(score), float(prec), float(fpr)

    # Nguong theo ngan sach: gan co dung review_budget (vd 15%) review co min_conf thap nhat tren df_calib
    rv_th = float(np.quantile(min_conf, review_budget))
    rv_flag = min_conf < rv_th
    rv_tp = int((rv_flag & is_error).sum())
    return {
        'low_conf_threshold': round(best_th, 4),
        'calib_review_precision': round(best_prec, 4),
        'calib_review_fpr': round(best_fpr, 4),
        'review_budget': review_budget,
        'review_conf_threshold': round(rv_th, 4),
        'calib_budget_precision': round(rv_tp / max(int(rv_flag.sum()), 1), 4),
        'calib_budget_error_recall': round(rv_tp / max(int(is_error.sum()), 1), 4),
    }
