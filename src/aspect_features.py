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
_PUNCT_CAPTURE_RE = re.compile(r'(\s*[.,;!?\n]+(?=\s|$))')
_CONTRAST_SPLIT_RE = re.compile(
    r'(?<!\w)(?=(?:' + '|'.join(re.escape(c) for c in sorted(CONTRAST_CUES, key=len, reverse=True)) + r')(?!\w))',
    flags=re.IGNORECASE,
)
_SPACE_RE = re.compile(r'\s+')


def _segment_preserving_case_and_punct(text: str | None) -> list[tuple[str, bool]]:
    """Tách văn bản thành chuỗi (chunk, is_clause) giữ nguyên chữ hoa/thường và dấu câu cho encoder có phân biệt hoa thường."""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return []
    s = str(text).strip()
    if not s:
        return []

    saved: list[str] = []

    def _hold(m: re.Match) -> str:
        saved.append(m.group(0))
        return f'__BRK{len(saved) - 1}__'

    masked = _BRACKET_RE.sub(_hold, s)
    raw_parts = _PUNCT_CAPTURE_RE.split(masked)

    chunks: list[tuple[str, bool]] = []
    for idx, part in enumerate(raw_parts):
        if idx % 2 == 1:
            delim = _SPACE_RE.sub(' ', part).strip()
            if delim:
                chunks.append((delim, False))
            continue
        part = _SPACE_RE.sub(' ', part).strip()
        if not part:
            continue
        for sub in _CONTRAST_SPLIT_RE.split(part):
            sub = _SPACE_RE.sub(' ', sub).strip()
            if not sub:
                continue
            for k, orig in enumerate(saved):
                sub = sub.replace(f'__BRK{k}__', orig)
            chunks.append((sub, True))
    return chunks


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


def _l2_norm_rows(arr: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.maximum(norms, 1e-12)


def extract_aspect_pooled(
    tokenizer,
    encoder,
    texts: list[str],
    lexicons: tuple[tuple[str, ...], ...],
    max_len: int = 128,
    batch_size: int = 32,
    progress_every: int = 0,
) -> dict[str, np.ndarray]:
    """1 lượt forward duy nhất qua encoder đóng băng để lấy global (mean/max/cls) và 5 vector pooling theo mệnh đề."""
    import torch

    n = len(texts)
    n_asp = len(lexicons)
    dim = int(encoder.config.hidden_size)
    if n == 0:
        return {
            'mean': np.empty((0, dim), dtype=np.float32),
            'max': np.empty((0, dim), dtype=np.float32),
            'cls': np.empty((0, dim), dtype=np.float32),
            'aspect': np.empty((0, n_asp, dim), dtype=np.float32),
            'aspect_mask': np.zeros((0, n_asp), dtype=bool),
        }

    cls_id = tokenizer.cls_token_id if tokenizer.cls_token_id is not None else tokenizer.bos_token_id
    sep_id = tokenizer.sep_token_id if tokenizer.sep_token_id is not None else tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    max_body = max(int(max_len) - 1, 1)

    all_ids: list[list[int]] = []
    all_spans: list[list[tuple[int, int, np.ndarray]]] = []
    for raw in texts:
        chunks = _segment_preserving_case_and_punct(raw)
        clause_texts = [c.lower() for c, is_cl in chunks if is_cl]
        cmask = assign_clause_aspects(clause_texts, lexicons)
        ids: list[int] = [int(cls_id)]
        spans: list[tuple[int, int, np.ndarray]] = []
        ci = 0
        for chunk, is_cl in chunks:
            if len(ids) >= max_body:
                break
            c_ids = tokenizer(chunk, add_special_tokens=False)['input_ids']
            s = len(ids)
            if c_ids:
                ids.extend(c_ids)
            e = min(len(ids), max_body)
            if is_cl:
                if e > s:
                    spans.append((s, e, cmask[ci]))
                ci += 1
        ids = ids[:max_body] + [int(sep_id)]
        all_ids.append(ids)
        all_spans.append(spans)

    order = sorted(range(n), key=lambda i: len(all_ids[i]))
    out_mean = np.zeros((n, dim), dtype=np.float32)
    out_max = np.zeros((n, dim), dtype=np.float32)
    out_cls = np.zeros((n, dim), dtype=np.float32)
    out_asp = np.zeros((n, n_asp, dim), dtype=np.float32)
    out_mask = np.zeros((n, n_asp), dtype=bool)

    device = next(encoder.parameters()).device
    encoder.eval()

    with torch.inference_mode():
        for b_start in range(0, n, batch_size):
            b_end = min(b_start + batch_size, n)
            b_orig = order[b_start:b_end]
            b_seqs = [all_ids[i] for i in b_orig]
            b_max = max(len(s) for s in b_seqs)

            inp = torch.full((len(b_seqs), b_max), int(pad_id), dtype=torch.long, device=device)
            att = torch.zeros((len(b_seqs), b_max), dtype=torch.long, device=device)
            for bi, seq in enumerate(b_seqs):
                L = len(seq)
                inp[bi, :L] = torch.tensor(seq, dtype=torch.long, device=device)
                att[bi, :L] = 1

            h = encoder(input_ids=inp, attention_mask=att).last_hidden_state.detach().cpu().to(torch.float32).numpy()

            for bi, orig_i in enumerate(b_orig):
                seq_len = len(b_seqs[bi])
                out_cls[orig_i] = h[bi, 0]
                valid = h[bi, :seq_len]
                out_mean[orig_i] = valid.mean(axis=0)
                out_max[orig_i] = valid.max(axis=0)

                spans = all_spans[orig_i]
                if spans:
                    for j in range(n_asp):
                        parts = [h[bi, s:e] for s, e, m in spans if m[j]]
                        if parts:
                            v = np.concatenate(parts, axis=0).mean(axis=0)
                            norm = float(np.linalg.norm(v))
                            if norm > 1e-12:
                                out_asp[orig_i, j] = v / norm
                                out_mask[orig_i, j] = True

            if progress_every and (b_end % progress_every < batch_size or b_end == n):
                print(f'  Aspect-pooled {b_end}/{n} ({b_end / n * 100:.1f}%)', flush=True)

    return {
        'mean': _l2_norm_rows(out_mean).astype(np.float32),
        'max': _l2_norm_rows(out_max).astype(np.float32),
        'cls': _l2_norm_rows(out_cls).astype(np.float32),
        'aspect': out_asp,
        'aspect_mask': out_mask,
    }


class FrozenEncoder:
    """Bộ trích xuất đặc trưng đóng băng tổng quát cho mọi encoder HuggingFace (PhoBERT, bge-m3, ...)."""

    def __init__(
        self,
        model_name: str,
        max_len: int = 128,
        lexicons: tuple[tuple[str, ...], ...] = LEXICONS_RAW,
        device: str = 'cpu',
        cache_dir: str | None = None,
    ):
        import os
        from transformers import AutoModel, AutoTokenizer

        self.model_name = model_name
        self.max_len = int(max_len)
        self.lexicons = lexicons

        # Dùng thư mục cache trên ổ D (nếu có VOC_HF_CACHE hoặc <repo>/.hf_cache) cho model lớn như bge-m3 để không đầy ổ C
        if cache_dir is None:
            env_cache = os.environ.get('VOC_HF_CACHE')
            if env_cache:
                cache_dir = env_cache
            elif model_name != 'vinai/phobert-base-v2':
                repo_cache = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), '.hf_cache')
                if os.path.isdir(repo_cache):
                    cache_dir = repo_cache

        kw_cache = {'cache_dir': cache_dir} if cache_dir else {}

        def _load_model(local_only: bool):
            try:
                return AutoModel.from_pretrained(model_name, add_pooling_layer=False, local_files_only=local_only, **kw_cache)
            except TypeError:
                return AutoModel.from_pretrained(model_name, local_files_only=local_only, **kw_cache)

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True, **kw_cache)
            self.encoder = _load_model(local_only=True)
        except Exception:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, **kw_cache)
            self.encoder = _load_model(local_only=False)

        for p in self.encoder.parameters():
            p.requires_grad = False
        self.encoder.eval()
        self.encoder.to(device)
        self.dim = int(self.encoder.config.hidden_size)

    def to(self, device: str) -> 'FrozenEncoder':
        self.encoder.to(device)
        return self

    def extract_aspect(
        self,
        texts: list[str],
        batch_size: int = 32,
        progress_every: int = 0,
    ) -> dict[str, np.ndarray]:
        return extract_aspect_pooled(
            self.tokenizer,
            self.encoder,
            texts,
            lexicons=self.lexicons,
            max_len=self.max_len,
            batch_size=batch_size,
            progress_every=progress_every,
        )


def save_views_npz(
    path: str,
    views_by_split: dict[str, dict[str, np.ndarray]],
    index_by_split: dict[str, np.ndarray],
) -> None:
    """Lưu các view embedding (float16) và mask (bool) kèm {split}_index để căn chỉnh chính xác kể cả khi lọc dòng."""
    import os

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    payload: dict[str, np.ndarray] = {}
    for split, views in views_by_split.items():
        if split not in index_by_split:
            raise ValueError(f'Thiếu mảng index cho split "{split}".')
        idx_arr = np.asarray(index_by_split[split], dtype=np.int64)
        payload[f'{split}_index'] = idx_arr
        for vname, arr in views.items():
            a = np.asarray(arr)
            if a.shape[0] != len(idx_arr):
                raise ValueError(f'Độ dài {split}_{vname} ({a.shape[0]}) không khớp index ({len(idx_arr)}).')
            if a.dtype == np.bool_:
                payload[f'{split}_{vname}'] = a.astype(np.bool_)
            elif np.issubdtype(a.dtype, np.floating):
                payload[f'{split}_{vname}'] = a.astype(np.float16)
            else:
                payload[f'{split}_{vname}'] = a
    np.savez(path, **payload)


def load_views_npz(
    path: str,
    df_by_split: dict[str, object],
) -> dict[str, dict[str, np.ndarray]]:
    """Nạp cache .npz và căn đúng thứ tự cột `index` của từng DataFrame; báo ValueError nếu thiếu index nào."""
    out: dict[str, dict[str, np.ndarray]] = {}
    with np.load(path) as npz:
        keys = set(npz.files)
        for split, df in df_by_split.items():
            idx_key = f'{split}_index'
            if idx_key not in keys:
                raise ValueError(f'File {path} thiếu khóa "{idx_key}".')
            saved_idx = npz[idx_key].astype(np.int64)
            pos_map = {int(v): i for i, v in enumerate(saved_idx.tolist())}
            req_idx = [int(v) for v in df['index'].tolist()]
            missing = [v for v in req_idx if v not in pos_map]
            if missing:
                raise ValueError(
                    f'File {path} thiếu {len(missing)} index của split "{split}" (vd: {missing[:5]}).'
                )
            take = np.array([pos_map[v] for v in req_idx], dtype=np.int64)

            prefix = f'{split}_'
            split_out: dict[str, np.ndarray] = {}
            for k in sorted(keys):
                if not k.startswith(prefix) or k == idx_key:
                    continue
                vname = k[len(prefix):]
                arr = npz[k][take]
                if arr.dtype == np.float16:
                    arr = arr.astype(np.float32)
                split_out[vname] = arr
            out[split] = split_out
    return out


def build_aspect_view(
    j: int,
    aspect_emb: np.ndarray,
    aspect_mask: np.ndarray,
    X_global: np.ndarray,
    X_clause_tfidf_j,
    X_domain: np.ndarray,
    emb_weight: float = 1.2,
    domain_weight: float = 0.4,
):
    """Ghép [aspect_emb[:, j]*w, aspect_mask[:, j:j+1], X_global, X_clause_tfidf_j, X_domain*dw] thành csr_matrix."""
    from scipy.sparse import csr_matrix, hstack

    asp_j = np.asarray(aspect_emb[:, j, :], dtype=np.float32) * float(emb_weight)
    msk_j = np.asarray(aspect_mask[:, j : j + 1], dtype=np.float32)
    glob = np.asarray(X_global, dtype=np.float32)
    dom = np.asarray(X_domain, dtype=np.float32) * float(domain_weight)
    return hstack(
        [csr_matrix(asp_j), csr_matrix(msk_j), csr_matrix(glob), X_clause_tfidf_j, csr_matrix(dom)],
        format='csr',
    )



