"""不重訓 PCA 的 Quantile 掃描；沿用原 Stage 2 的定義和同分排序。"""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
from pathlib import Path

import numpy as np


def digest_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as file:
        for b in iter(lambda: file.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def image_id(path: Path, sha256: str) -> str:
    payload = (str(path.resolve()) + '\0' + sha256).encode('utf-8')
    return hashlib.sha256(payload).hexdigest()[:20]


def q_label(q: float) -> str:
    # Q95 / Q95.5 / Q95.25；格式化不影響實際傳入 quantile 的值。
    p = f'{q * 100:.9f}'.rstrip('0').rstrip('.')
    return f'Q{p}'


@dataclass(frozen=True)
class Candidate:
    image_id: str
    name: str
    path: str
    errors: np.ndarray


def rank_for_q(train_errors: np.ndarray, candidates: list[Candidate], q: float, k: int):
    """原 Stage2：tau=np.quantile(train,q)，ratio=np.mean(candidate_error>tau)。"""
    if train_errors.size == 0:
        raise ValueError('沒有 Training Patch Errors')
    tau = float(np.quantile(train_errors, q))
    records = []
    for cand in candidates:
        errors = cand.errors
        if errors.size == 0 or not np.isfinite(errors).all():
            raise ValueError(f'候選圖 Error 無效：{cand.path}')
        score = float(np.mean(errors > tau))
        records.append({'image_id': cand.image_id, 'image_name': cand.name,
                        'image_path': cand.path, 'score': score})
    # 與 image_selection.stage2.select_stage2 完全一致：score 降序，同分以 str(path) 升序。
    records.sort(key=lambda x: (-x['score'], str(x['image_path'])))
    for i, row in enumerate(records, 1):
        row.update({'rank': i, 'selected': i <= k})
    return tau, records


def scan(train_errors: np.ndarray, candidates: list[Candidate], quantiles: list[float], k: int):
    scores, thresholds, selections = [], [], []
    for q in quantiles:
        tau, rank = rank_for_q(train_errors, candidates, q, k)
        qname = q_label(q)
        for r in rank:
            scores.append({'quantile': qname, 'q': q, 'threshold_tau': tau, **r})
        vals = np.asarray([r['score'] for r in rank])
        selected = rank[:k]
        thresholds.append({'quantile': qname, 'q': q, 'threshold_tau': tau,
                           'candidate_count': len(rank), 'selected_count': len(selected),
                           'zero_score_count': int(np.count_nonzero(vals == 0)),
                           'unique_score_count': int(len(np.unique(vals))),
                           'topk_margin': float(vals[k-1] - vals[k]) if len(vals) > k else None})
        selection_row = {'quantile': qname, 'q': q, 'threshold_tau': tau,
                         'selected_count': len(selected)}
        for i in range(1, k+1):
            selection_row[f'rank_{i}'] = selected[i-1]['image_name'] if i <= len(selected) else ''
            selection_row[f'rank_{i}_id'] = selected[i-1]['image_id'] if i <= len(selected) else ''
        selections.append(selection_row)
    return scores, thresholds, selections
