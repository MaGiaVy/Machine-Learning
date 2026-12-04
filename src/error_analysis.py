import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from src.labels import ASPECT_GROUPS

_LABELS_4C = [0, 1, 2, 3]


def _f1_4c(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) == 0:
        return float('nan')
    return float(f1_score(y_true, y_pred, average='macro', labels=_LABELS_4C, zero_division=0))


def decompose_absa_errors(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    slice_mask: np.ndarray | None = None,
) -> pd.DataFrame:
    """Tách lỗi ABSA 5x4 theo từng khía cạnh thành phát hiện (det_fn/det_fp) và cực tính (pol_err)."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    if yt.ndim != 2 or yp.ndim != 2 or yt.shape != yp.shape or yt.shape[1] != len(ASPECT_GROUPS):
        raise ValueError(f'y_true và y_pred phải cùng shape (N, 5), nhận {yt.shape} và {yp.shape}')

    mask = None
    if slice_mask is not None:
        mask = np.asarray(slice_mask, dtype=bool)
        if mask.shape != (yt.shape[0],):
            raise ValueError(f'slice_mask phải có shape ({yt.shape[0]},), nhận {mask.shape}')

    rows = []
    n = yt.shape[0]
    for j, asp in enumerate(ASPECT_GROUPS):
        t = yt[:, j]
        p = yp[:, j]
        det_fn = int(((t > 0) & (p == 0)).sum())
        det_fp = int(((t == 0) & (p > 0)).sum())
        pol_err = int(((t > 0) & (p > 0) & (t != p)).sum())
        correct = int((t == p).sum())
        row = {
            'aspect': asp,
            'n': n,
            'det_fn': det_fn,
            'det_fp': det_fp,
            'pol_err': pol_err,
            'correct': correct,
            'f1_macro_4c': round(_f1_4c(t, p), 4),
        }
        if mask is not None:
            row['f1_macro_4c_slice'] = round(_f1_4c(t[mask], p[mask]), 4)
            row['f1_macro_4c_rest'] = round(_f1_4c(t[~mask], p[~mask]), 4)
        rows.append(row)
    return pd.DataFrame(rows)
